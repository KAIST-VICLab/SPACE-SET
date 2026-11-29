"""Frozen DINOv3 intermediate features and independent trainable GAN heads.

The extractor belongs with the frozen loss networks, outside discriminator
DDP/checkpoints. The discriminator receives features only and owns no teacher.
Layer indices count transformer block outputs from one: hidden_states[0] is
the embedding output in the supported Hugging Face DINOv3 implementation.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from reflow_dino_normalization import dino_image_normalization


DEFAULT_LAYER_INDICES = (2, 5, 9, 13, 17, 21)


def _positive_integer(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _layers(values):
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)) or not values:
        raise ValueError("layer_indices must be a nonempty sequence of one-based block indices")
    indices = tuple(_positive_integer(value, "layer index") for value in values)
    if len(set(indices)) != len(indices):
        raise ValueError("layer_indices must not contain duplicates")
    return indices


def _config_value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


class FrozenDinoIntermediateFeatures(nn.Module):
    """Extract normalized patch features without learning teacher parameters.

    ``extract(images)`` preserves image gradients; ``encode_target(images)``
    and ``extract(images, detach=True)`` disable them. RGB inputs use [-1,1]
    and native resolution, normally 512x512. No resize or clamp is applied:
    the caller owns any straight-through bounding policy for generated RGB.
    Each selected raw block output uses the teacher's shared final LayerNorm,
    then drops CLS/register tokens. Results are FP32 [B,L,N,C].
    """

    def __init__(self, teacher: nn.Module, layer_indices=DEFAULT_LAYER_INDICES, *,
                 microbatch_size: int = 1, feature_checkpointing: bool = True):
        super().__init__()
        if not isinstance(teacher, nn.Module):
            raise TypeError("teacher must be a DINOv3 nn.Module")
        config = getattr(teacher, "config", None)
        if (_config_value(config, "model_type") != "dinov3_vit"
                or _config_value(config, "patch_size") != 16):
            raise ValueError("Intermediate features require Hugging Face DINOv3 ViT/16")
        self.feature_dim = _positive_integer(_config_value(config, "hidden_size"), "teacher hidden_size")
        self.num_hidden_layers = _positive_integer(
            _config_value(config, "num_hidden_layers"), "teacher num_hidden_layers")
        self.layer_indices = _layers(layer_indices)
        if max(self.layer_indices) > self.num_hidden_layers:
            raise ValueError("layer_indices exceed the teacher's transformer depth")
        self.num_register_tokens = _config_value(config, "num_register_tokens", 0)
        if type(self.num_register_tokens) is not int or self.num_register_tokens < 0:
            raise ValueError("teacher num_register_tokens must be a nonnegative integer")
        if not isinstance(getattr(teacher, "norm", None), nn.Module):
            raise ValueError("DINOv3 teacher must expose its shared final norm module")
        self.microbatch_size = _positive_integer(microbatch_size, "microbatch_size")
        if type(feature_checkpointing) is not bool:
            raise ValueError("feature_checkpointing must be a boolean")
        self.feature_checkpointing = feature_checkpointing
        self.patch_size = 16
        self.teacher = teacher.eval().requires_grad_(False)
        self.image_normalization = dino_image_normalization(teacher)
        self.register_buffer("image_mean", torch.tensor(self.image_normalization.mean).view(1, 3, 1, 1),
                             persistent=False)
        self.register_buffer("image_std", torch.tensor(self.image_normalization.std).view(1, 3, 1, 1),
                             persistent=False)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def requires_grad_(self, requires_grad: bool = True):
        # Loss wrappers may temporarily freeze/unfreeze their children. This
        # component is always a frozen feature network, never an optimizer head.
        return super().requires_grad_(False)

    def metadata(self):
        metadata = {
            "type": "frozen_dinov3_intermediate_patch_features",
            "layer_indices": list(self.layer_indices),
            "layer_indexing": "one_based_transformer_block_outputs",
            "zero_based_block_indices": [index - 1 for index in self.layer_indices],
            "feature_dim": self.feature_dim,
            "patch_size": self.patch_size,
            "num_register_tokens": self.num_register_tokens,
            "normalization": "shared_teacher_final_layernorm_per_selected_block",
            "special_tokens": "exclude_cls_and_registers",
            "preprocessing": "native_resolution_minus_one_to_one_then_imagenet_normalize",
            "prediction_clamped": False,
            "teacher_frozen": True,
            "target_detached": True,
            "microbatch_size": self.microbatch_size,
            "feature_checkpointing": self.feature_checkpointing,
            "teacher_resolved_revision": _config_value(self.teacher.config, "_commit_hash"),
        }
        if self.image_normalization.profile != "imagenet":
            metadata.update({
                "preprocessing": "native_resolution_minus_one_to_one_then_" + self.image_normalization.profile + "_normalize",
                "image_normalization": self.image_normalization.profile,
                "image_mean": list(self.image_normalization.mean),
                "image_std": list(self.image_normalization.std),
            })
        return metadata

    def _extract_chunk(self, images: Tensor):
        pixels = ((images.float() + 1.) * .5 - self.image_mean.float()) / self.image_std.float()
        parameter = next(self.teacher.parameters(), None)
        if parameter is not None:
            pixels = pixels.to(dtype=parameter.dtype)
        output = self.teacher(pixel_values=pixels, output_hidden_states=True, return_dict=True)
        states = output.get("hidden_states") if isinstance(output, Mapping) else getattr(output, "hidden_states", None)
        if not isinstance(states, (tuple, list)) or len(states) != self.num_hidden_layers + 1:
            raise RuntimeError("DINOv3 hidden_states must contain embeddings followed by every block output")
        patch_count = images.shape[-2] // self.patch_size * (images.shape[-1] // self.patch_size)
        prefix = 1 + self.num_register_tokens
        expected_shape = (images.shape[0], prefix + patch_count, self.feature_dim)
        selected = []
        for index in self.layer_indices:
            state = states[index]
            if not isinstance(state, Tensor) or tuple(state.shape) != expected_shape:
                raise RuntimeError(f"DINOv3 block {index} must have shape {expected_shape}")
            selected.append(self.teacher.norm(state)[:, prefix:, :].float())
        return torch.stack(selected, dim=1)

    def extract(self, images: Tensor, *, detach: bool = False):
        if not isinstance(images, Tensor):
            raise TypeError("DINOv3 images must be a Tensor")
        if images.ndim != 4 or images.shape[0] < 1 or images.shape[1] != 3:
            raise ValueError("DINOv3 images must have nonempty shape [B,3,H,W]")
        if not torch.is_floating_point(images):
            raise TypeError("DINOv3 images must be floating point")
        if any(size < self.patch_size or size % self.patch_size for size in images.shape[-2:]):
            raise ValueError("DINOv3 image dimensions must be positive multiples of 16")
        if type(detach) is not bool:
            raise ValueError("detach must be a boolean")
        self.teacher.eval()
        with torch.no_grad() if detach else nullcontext():
            chunks = []
            for chunk in images.split(self.microbatch_size, dim=0):
                if self.feature_checkpointing and torch.is_grad_enabled() and chunk.requires_grad:
                    features = checkpoint(self._extract_chunk, chunk, use_reentrant=False)
                else:
                    features = self._extract_chunk(chunk)
                chunks.append(features)
            return torch.cat(chunks, dim=0)

    def encode_target(self, images: Tensor):
        return self.extract(images, detach=True)

    def forward(self, images: Tensor, *, detach: bool = False):
        return self.extract(images, detach=detach)


class DinoMultiLayerDiscriminator(nn.Module):
    """One independent, spatially shared MLP head per frozen DINO layer.

    Accepts [B,L,N,C], returns [B,L,N] raw logits. All modules and optimizer
    parameters belong to the heads; no teacher is registered or checkpointed.
    """

    def __init__(self, feature_dim: int = 1024, layer_indices=DEFAULT_LAYER_INDICES,
                 hidden_dim: int = 512):
        super().__init__()
        self.feature_dim = _positive_integer(feature_dim, "feature_dim")
        self.hidden_dim = _positive_integer(hidden_dim, "hidden_dim")
        self.layer_indices = _layers(layer_indices)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(self.feature_dim), nn.Linear(self.feature_dim, self.hidden_dim),
                          nn.SiLU(), nn.Linear(self.hidden_dim, 1))
            for _ in self.layer_indices
        ])
        self.backbone_trainable = False
        self.metadata = {
            "type": "dinov3_multi_layer_discriminator_heads",
            "feature_dim": self.feature_dim,
            "hidden_dim": self.hidden_dim,
            "layer_indices": list(self.layer_indices),
            "layer_indexing": "one_based_transformer_block_outputs",
            "classifier": "independent_per_layer_layernorm_linear_silu_linear",
            "input": "stacked_frozen_dino_patch_features_B_L_N_C",
            "output": "logits_B_L_N",
            "teacher_in_discriminator": False,
        }

    def forward(self, features: Tensor):
        if not isinstance(features, Tensor):
            raise TypeError("DINO discriminator features must be a Tensor")
        if (features.ndim != 4 or features.shape[0] < 1 or features.shape[2] < 1
                or features.shape[1] != len(self.layer_indices) or features.shape[3] != self.feature_dim):
            raise ValueError(f"DINO discriminator requires [B,{len(self.layer_indices)},N,{self.feature_dim}] features")
        if not torch.is_floating_point(features):
            raise TypeError("DINO discriminator features must be floating point")
        return torch.stack([head(features[:, index].to(dtype=next(head.parameters()).dtype)).squeeze(-1)
                            for index, head in enumerate(self.heads)], dim=1)

    def classifier_parameters(self):
        return self.heads.parameters()

    def backbone_parameters(self):
        return iter(())

    def optimizer_parameter_groups(self, learning_rate: float = 5e-5, weight_decay: float = 0.):
        if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Discriminator learning rate must be finite and positive")
        if isinstance(weight_decay, bool) or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Discriminator weight decay must be finite and nonnegative")
        parameters = [parameter for parameter in self.heads.parameters() if parameter.requires_grad]
        if not parameters:
            raise ValueError("DINO discriminator optimizer requires trainable heads")
        return [{"name": "dino_gan_heads", "params": parameters,
                 "lr": float(learning_rate), "weight_decay": float(weight_decay)}]


__all__ = ["DEFAULT_LAYER_INDICES", "FrozenDinoIntermediateFeatures", "DinoMultiLayerDiscriminator"]
