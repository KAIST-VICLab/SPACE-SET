"""SAR-conditioned pixel PatchGAN and optical-only SDXL discriminator.

``SARConditionalPatchDiscriminator`` learns local realism from aligned
``[optical, SAR]`` pixel pairs.  Its default convolutional architecture has a
70-pixel receptive field and needs no external pretrained weights.

The optional optical-only discriminator keeps a small subset of SDXL:

* the frozen VAE ``encoder`` and ``quant_conv`` turn RGB ``[-1, 1]`` images
  into deterministic posterior-mean latents;
* ``time_proj``, ``time_embedding``, ``conv_in``, and the first few U-Net down
  blocks provide pretrained image features; and
* a per-position LayerNorm/MLP maps the final feature map to PatchGAN logits.

Neither the VAE decoder nor the U-Net mid/up/output layers are registered on
the resulting module.  They can therefore be released as soon as construction
finishes and never enter discriminator checkpoints or optimizers.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

SDXL_BASE_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"


def _config_value(module: nn.Module, name: str, default: Any = None) -> Any:
    """Read a value from either a diffusers config or a tiny test double."""

    config = getattr(module, "config", None)
    if isinstance(config, Mapping):
        return config.get(name, default)
    return getattr(config, name, default)


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _module_dtype(module: nn.Module, fallback: torch.dtype) -> torch.dtype:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.dtype
    buffer = next(module.buffers(), None)
    return fallback if buffer is None else buffer.dtype


def _module_device(module: nn.Module) -> torch.device | None:
    parameter = next(module.parameters(), None)
    if parameter is not None:
        return parameter.device
    buffer = next(module.buffers(), None)
    return None if buffer is None else buffer.device


def _has_cross_attention(block: nn.Module) -> bool:
    declared = getattr(block, "has_cross_attention", None)
    if declared is not None:
        return bool(declared)
    return "crossattn" in type(block).__name__.lower()


def _cross_attention_dimension_from_block(block: nn.Module) -> int | None:
    """Best-effort fallback for custom/diffusers cross-attention blocks."""

    direct = getattr(block, "cross_attention_dim", None)
    if isinstance(direct, int) and direct > 0:
        return direct

    for module in block.modules():
        dimension = getattr(module, "cross_attention_dim", None)
        if isinstance(dimension, int) and dimension > 0:
            return dimension
        attention = getattr(module, "attn2", None)
        projection = getattr(attention, "to_k", None)
        in_features = getattr(projection, "in_features", None)
        if isinstance(in_features, int) and in_features > 0:
            return in_features
    return None


def _configured_cross_attention_dimensions(
    unet: nn.Module,
    blocks: Sequence[nn.Module],
) -> tuple[int | None, ...]:
    configured = _config_value(unet, "cross_attention_dim")
    if isinstance(configured, int):
        candidates: list[int | None] = [configured] * len(blocks)
    elif isinstance(configured, Sequence) and not isinstance(configured, str):
        values = tuple(configured)
        if len(values) == 1:
            candidates = [values[0]] * len(blocks)
        elif len(values) >= len(blocks):
            candidates = list(values[: len(blocks)])
        else:
            candidates = [None] * len(blocks)
    else:
        candidates = [None] * len(blocks)

    dimensions: list[int | None] = []
    for index, (block, candidate) in enumerate(zip(blocks, candidates)):
        if not _has_cross_attention(block):
            dimensions.append(None)
            continue
        dimension = candidate if isinstance(candidate, int) else None
        if dimension is None or dimension < 1:
            dimension = _cross_attention_dimension_from_block(block)
        if dimension is None:
            raise ValueError(
                "Could not infer encoder context width for retained cross-"
                f"attention down block {index}; expose config.cross_attention_dim"
            )
        dimensions.append(int(dimension))
    return tuple(dimensions)


def _feature_channels(unet: nn.Module, retained_blocks: Sequence[nn.Module]) -> int:
    configured = _config_value(unet, "block_out_channels")
    if isinstance(configured, Sequence) and not isinstance(configured, str):
        values = tuple(configured)
        if len(values) >= len(retained_blocks):
            channels = int(values[len(retained_blocks) - 1])
            if channels > 0:
                return channels

    block = retained_blocks[-1]
    direct = getattr(block, "out_channels", None)
    if isinstance(direct, int) and direct > 0:
        return direct
    resnets = getattr(block, "resnets", None)
    if resnets:
        last = resnets[-1]
        direct = getattr(last, "out_channels", None)
        if isinstance(direct, int) and direct > 0:
            return direct
        convolution = getattr(last, "conv2", None)
        direct = getattr(convolution, "out_channels", None)
        if isinstance(direct, int) and direct > 0:
            return direct
    raise ValueError(
        "Could not infer the last retained U-Net down block's output channels; "
        "expose config.block_out_channels on the U-Net"
    )


class SpatialMLPClassifier(nn.Module):
    """Apply the same LayerNorm/MLP classifier at every spatial position."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.input_dim = _positive_integer(input_dim, "classifier input_dim")
        self.hidden_dim = _positive_integer(hidden_dim, "classifier_hidden_dim")
        self.norm = nn.LayerNorm(self.input_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.input_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 4 or features.shape[1] != self.input_dim:
            raise ValueError(
                "PatchGAN classifier expects BCHW features with "
                f"C={self.input_dim}, got {tuple(features.shape)}"
            )
        positions = features.permute(0, 2, 3, 1)
        return self.mlp(self.norm(positions)).squeeze(-1)


class SARConditionalPatchDiscriminator(nn.Module):
    """Convolutional PatchGAN over aligned optical RGB and observed SAR.

    Inputs use BCHW tensors in ``[-1, 1]`` with matching batch/spatial sizes.
    Optical RGB is concatenated with detached SAR pixels before the first
    convolution, so every patch logit can assess their local correspondence.
    The default three stride-two blocks followed by two stride-one convolutions
    produce ``[B, 30, 30]`` logits from 256-pixel inputs (70-pixel receptive field).

    Instance normalization has no running statistics and never mixes examples.
    This makes microbatching and zero-weight dummy rows safe for gated training.
    Generator gradients pass through frozen discriminator weights into optical
    pixels; SAR is always an observation, never an optimization target.
    """

    def __init__(
        self,
        *,
        sar_channels: int = 3,
        base_channels: int = 64,
        num_layers: int = 3,
        microbatch_size: int = 1,
        backbone_trainable: bool = True,
        validate_input_values: bool = True,
    ) -> None:
        super().__init__()
        self.sar_channels = _positive_integer(sar_channels, "sar_channels")
        self.base_channels = _positive_integer(base_channels, "base_channels")
        self.num_layers = _positive_integer(num_layers, "num_layers")
        self.microbatch_size = _positive_integer(microbatch_size, "microbatch_size")
        self.validate_input_values = bool(validate_input_values)
        self.minimum_image_size = 3 * (2**self.num_layers)

        layers: list[nn.Module] = [
            nn.Conv2d(3 + self.sar_channels, self.base_channels, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
        ]
        channels = self.base_channels
        for index in range(1, self.num_layers + 1):
            next_channels = self.base_channels * min(2**index, 8)
            layers.extend(
                (
                    nn.Conv2d(
                        channels, next_channels, 4,
                        stride=2 if index < self.num_layers else 1,
                        padding=1,
                    ),
                    nn.InstanceNorm2d(
                        next_channels, affine=False, track_running_stats=False
                    ),
                    nn.LeakyReLU(0.2, inplace=False),
                )
            )
            channels = next_channels
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Conv2d(channels, 1, 4, 1, 1)
        # Conventional PatchGAN initialization, with every input channel active.
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        self.metadata = {
            "architecture": type(self).__name__,
            "input": "concatenated_optical_rgb_and_paired_sar_minus_one_to_one",
            "optical_channels": 3,
            "sar_channels": self.sar_channels,
            "base_channels": self.base_channels,
            "num_layers": self.num_layers,
            "receptive_field": 9 * (2**self.num_layers) - 2,
            "normalization": "instance_without_running_statistics",
            "microbatch_size": self.microbatch_size,
            "validate_input_values": self.validate_input_values,
            "sar_condition_detached": True,
        }
        self.set_trainable(backbone_trainable)

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate all hidden convolution parameters."""

        return iter(self.backbone.parameters())

    def classifier_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate parameters of the final patch-logit convolution."""

        return iter(self.classifier.parameters())

    def set_trainable(
        self, backbone_trainable: bool = True
    ) -> SARConditionalPatchDiscriminator:
        self.backbone_trainable = bool(backbone_trainable)
        self.backbone.requires_grad_(self.backbone_trainable)
        self.classifier.requires_grad_(True)
        self.train(self.training)
        return self

    def train(self, mode: bool = True) -> SARConditionalPatchDiscriminator:
        super().train(mode)
        if not getattr(self, "backbone_trainable", False):
            self.backbone.eval()
        return self

    def _validate_inputs(self, optical_rgb: Tensor, sar_condition: Tensor) -> None:
        for name, value, channels in (
            ("optical RGB", optical_rgb, 3),
            ("SAR condition", sar_condition, self.sar_channels),
        ):
            if not isinstance(value, Tensor):
                raise TypeError(f"PatchGAN {name} must be a torch.Tensor")
            if value.ndim != 4 or value.shape[1] != channels:
                raise ValueError(
                    f"PatchGAN {name} expects BCHW with {channels} channels, "
                    f"got {tuple(value.shape)}"
                )
            if value.shape[0] < 1:
                raise ValueError(f"PatchGAN {name} requires a non-empty batch")
            if min(value.shape[-2:]) < self.minimum_image_size:
                raise ValueError(
                    f"PatchGAN {name} spatial dimensions must be at least "
                    f"{self.minimum_image_size} for {self.num_layers} layers"
                )
            if not torch.is_floating_point(value):
                raise TypeError(f"PatchGAN {name} must be floating point")
            if self.validate_input_values:
                detached = value.detach()
                if not bool(torch.isfinite(detached).all()):
                    raise ValueError(f"PatchGAN {name} must contain only finite values")
                if bool((detached < -1).any()) or bool((detached > 1).any()):
                    raise ValueError(f"PatchGAN {name} must use the [-1, 1] range")
        if (
            optical_rgb.shape[0] != sar_condition.shape[0]
            or optical_rgb.shape[-2:] != sar_condition.shape[-2:]
        ):
            raise ValueError("PatchGAN optical and SAR batch/spatial dimensions must match")
        if optical_rgb.device != sar_condition.device:
            raise ValueError("PatchGAN optical and SAR inputs must be on the same device")

    def forward(self, optical_rgb: Tensor, sar_condition: Tensor) -> Tensor:
        self._validate_inputs(optical_rgb, sar_condition)
        input_dtype = _module_dtype(self.backbone, optical_rgb.dtype)
        logits = []
        for optical_chunk, sar_chunk in zip(
            optical_rgb.split(self.microbatch_size, dim=0),
            sar_condition.detach().split(self.microbatch_size, dim=0),
        ):
            paired_pixels = torch.cat(
                (optical_chunk.to(dtype=input_dtype), sar_chunk.to(dtype=input_dtype)),
                dim=1,
            )
            logits.append(self.classifier(self.backbone(paired_pixels)).squeeze(1))
        return torch.cat(logits, dim=0)


class SDXLOpticalPatchDiscriminator(nn.Module):
    """Patch discriminator that observes only generated or real optical RGB.

    Args:
        vae: An ``AutoencoderKL``-compatible SDXL VAE.  Only ``encoder`` and
            ``quant_conv`` are retained and they are always frozen/eval.
        unet: A ``UNet2DConditionModel``-compatible SDXL U-Net.  Only its time
            projection/embedding, input convolution, and first
            ``num_down_blocks`` down blocks are retained.
        num_down_blocks: Number of leading down blocks to retain.  One is the
            recommended/default lightweight setup and avoids SDXL cross-attn.
        retained_down_blocks: Descriptive alias for ``num_down_blocks`` used by
            the training configuration.  Supplying both requires equal values.
        classifier_hidden_dim: Width of the newly initialized patch MLP.
        fixed_timestep: The fixed SDXL noise timestep used to condition its
            retained ResNet blocks.  Clean RGB inputs normally use zero.
        microbatch_size: Maximum images evaluated together by the frozen VAE
            and retained U-Net.
        backbone_trainable: Whether retained U-Net parameters train alongside
            the always-trainable MLP.  This never unfreezes the VAE.
        trainable_dtype: Optional dtype applied only to the retained U-Net and
            new MLP.  Factory loading uses fp16 for the full source model and
            then fp32 here, avoiding a full-size fp32 U-Net allocation.
        validate_input_values: Check finite values and the ``[-1, 1]`` range.
            Disable only when a hot training path already enforces that
            contract and checks the resulting scalar losses.

    ``forward`` returns one logit per final spatial position with shape
    ``[batch, height, width]``.  It intentionally accepts no SAR image or text
    conditioning.  If a retained block has cross-attention, a one-token,
    all-zero context of the correct width is supplied internally.
    """

    def __init__(
        self,
        vae: nn.Module,
        unet: nn.Module,
        *,
        num_down_blocks: int | None = None,
        retained_down_blocks: int | None = None,
        classifier_hidden_dim: int = 256,
        fixed_timestep: float = 0.0,
        microbatch_size: int = 1,
        backbone_trainable: bool = True,
        trainable_dtype: torch.dtype | None = None,
        validate_input_values: bool = True,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if (
            num_down_blocks is not None
            and retained_down_blocks is not None
            and num_down_blocks != retained_down_blocks
        ):
            raise ValueError(
                "num_down_blocks and retained_down_blocks disagree: "
                f"{num_down_blocks} != {retained_down_blocks}"
            )
        requested_down_blocks = (
            retained_down_blocks
            if retained_down_blocks is not None
            else num_down_blocks
        )
        if requested_down_blocks is None:
            requested_down_blocks = 1
        num_down_blocks = _positive_integer(requested_down_blocks, "num_down_blocks")
        classifier_hidden_dim = _positive_integer(
            classifier_hidden_dim, "classifier_hidden_dim"
        )
        microbatch_size = _positive_integer(microbatch_size, "microbatch_size")
        if not math.isfinite(float(fixed_timestep)) or float(fixed_timestep) < 0:
            raise ValueError("fixed_timestep must be finite and nonnegative")
        if (
            trainable_dtype is not None
            and not torch.empty((), dtype=trainable_dtype).is_floating_point()
        ):
            raise TypeError("trainable_dtype must be a floating-point torch dtype")

        vae_encoder = getattr(vae, "encoder", None)
        vae_quant_conv = getattr(vae, "quant_conv", None)
        if not isinstance(vae_encoder, nn.Module) or not isinstance(
            vae_quant_conv, nn.Module
        ):
            raise TypeError("SDXL VAE must expose encoder and quant_conv modules")

        time_projection = getattr(unet, "time_proj", None)
        time_embedding = getattr(unet, "time_embedding", None)
        conv_in = getattr(unet, "conv_in", None)
        source_down_blocks = getattr(unet, "down_blocks", None)
        if not all(
            isinstance(module, nn.Module)
            for module in (time_projection, time_embedding, conv_in)
        ):
            raise TypeError(
                "SDXL U-Net must expose time_proj, time_embedding, and conv_in"
            )
        if not isinstance(source_down_blocks, (nn.ModuleList, list, tuple)):
            raise TypeError("SDXL U-Net must expose a sequence of down_blocks")
        if num_down_blocks > len(source_down_blocks):
            raise ValueError(
                f"num_down_blocks={num_down_blocks} exceeds the U-Net's "
                f"{len(source_down_blocks)} down blocks"
            )
        retained_blocks = tuple(source_down_blocks[:num_down_blocks])
        if not all(isinstance(block, nn.Module) for block in retained_blocks):
            raise TypeError("Every retained U-Net down block must be an nn.Module")

        latent_channels = _config_value(vae, "latent_channels")
        if latent_channels is None:
            latent_channels = getattr(conv_in, "in_channels", None)
        if not isinstance(latent_channels, int) or latent_channels < 1:
            raise ValueError("SDXL VAE config must expose a positive latent_channels")
        conv_in_channels = getattr(conv_in, "in_channels", latent_channels)
        if conv_in_channels != latent_channels:
            raise ValueError(
                "VAE/U-Net latent channel mismatch: "
                f"VAE={latent_channels}, U-Net conv_in={conv_in_channels}"
            )

        scaling_factor = _config_value(vae, "scaling_factor")
        if scaling_factor is None:
            raise ValueError("SDXL VAE config must expose scaling_factor")
        scaling_factor = float(scaling_factor)
        shift_factor = float(_config_value(vae, "shift_factor", 0.0) or 0.0)
        if not math.isfinite(scaling_factor) or scaling_factor <= 0:
            raise ValueError("VAE scaling_factor must be finite and positive")
        if not math.isfinite(shift_factor):
            raise ValueError("VAE shift_factor must be finite")

        # Register only the exact source-model pieces used by forward().  The
        # source VAE decoder and U-Net mid/up/output layers are not retained.
        self.vae_encoder = vae_encoder
        self.vae_quant_conv = vae_quant_conv
        self.time_projection = time_projection
        self.time_embedding = time_embedding
        self.conv_in = conv_in
        self.down_blocks = nn.ModuleList(retained_blocks)

        # Loading the complete SDXL source in fp16/bf16 avoids a transient
        # multi-gigabyte fp32 allocation.  Only the small retained U-Net prefix
        # is upcast after truncation for stable Adam optimization.  The frozen
        # VAE encoder deliberately stays in its source/loading dtype.
        source_backbone_dtype = _module_dtype(self.conv_in, torch.float32)
        self.trainable_dtype = trainable_dtype or source_backbone_dtype
        if trainable_dtype is not None:
            for module in self._backbone_modules():
                module.to(dtype=trainable_dtype)

        self.latent_channels = int(latent_channels)
        self.latent_scaling_factor = scaling_factor
        self.latent_shift_factor = shift_factor
        self.num_down_blocks = num_down_blocks
        # Descriptive alias used by the trainer/config surface.
        self.retained_down_blocks = num_down_blocks
        self.classifier_hidden_dim = classifier_hidden_dim
        self.fixed_timestep = float(fixed_timestep)
        self.microbatch_size = microbatch_size
        self.validate_input_values = bool(validate_input_values)
        self.center_input_sample = bool(
            _config_value(unet, "center_input_sample", False)
        )
        self.cross_attention_dimensions = _configured_cross_attention_dimensions(
            unet, retained_blocks
        )

        feature_channels = _feature_channels(unet, retained_blocks)
        self.feature_channels = feature_channels
        self.classifier = SpatialMLPClassifier(feature_channels, classifier_hidden_dim)

        # New parameters should initially follow the retained U-Net's placement
        # and dtype.  A later model.to(...) still moves all retained pieces.
        reference_device = _module_device(self.conv_in)
        reference_dtype = self.trainable_dtype
        if reference_device is not None:
            self.classifier.to(device=reference_device, dtype=reference_dtype)
        else:
            self.classifier.to(dtype=reference_dtype)

        self.provenance = dict(provenance or {})
        self.metadata = {
            "architecture": type(self).__name__,
            "input": "optical_rgb_minus_one_to_one",
            "latent_mode": "posterior_mean",
            "latent_channels": self.latent_channels,
            "latent_scaling_factor": self.latent_scaling_factor,
            "latent_shift_factor": self.latent_shift_factor,
            "num_down_blocks": self.num_down_blocks,
            "down_block_types": tuple(
                type(block).__name__ for block in self.down_blocks
            ),
            "cross_attention_dimensions": self.cross_attention_dimensions,
            "feature_channels": self.feature_channels,
            "classifier_hidden_dim": self.classifier_hidden_dim,
            "fixed_timestep": self.fixed_timestep,
            "microbatch_size": self.microbatch_size,
            "validate_input_values": self.validate_input_values,
            "trainable_dtype": str(self.trainable_dtype),
        }

        self.backbone_trainable = False
        self.set_trainable(bool(backbone_trainable))

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = SDXL_BASE_MODEL,
        *,
        revision: str | None = None,
        variant: str | None = "fp16",
        unet_subfolder: str = "unet",
        vae_subfolder: str = "vae",
        num_down_blocks: int | None = None,
        retained_down_blocks: int | None = None,
        classifier_hidden_dim: int = 256,
        fixed_timestep: float = 0.0,
        microbatch_size: int = 1,
        backbone_trainable: bool = True,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        torch_dtype: torch.dtype = torch.float16,
        trainable_dtype: torch.dtype | None = torch.float32,
        validate_input_values: bool = True,
    ) -> SDXLOpticalPatchDiscriminator:
        """Load SDXL components with diffusers, then retain only used layers.

        ``variant='fp16'`` and ``torch_dtype=float16`` load the complete source
        models without a transient fp32 U-Net allocation.  After truncation,
        ``trainable_dtype=float32`` upcasts only the retained U-Net prefix and
        new classifier for stable Adam optimization.  The frozen VAE encoder
        remains in ``torch_dtype`` so generator gradients pass through it at a
        low memory cost.
        """

        from diffusers import AutoencoderKL, UNet2DConditionModel

        loading_kwargs: dict[str, Any] = {
            "cache_dir": cache_dir,
            "local_files_only": local_files_only,
            "torch_dtype": torch_dtype,
        }
        if revision is not None:
            loading_kwargs["revision"] = revision
        if variant is not None:
            loading_kwargs["variant"] = variant

        vae = AutoencoderKL.from_pretrained(
            model_name_or_path,
            subfolder=vae_subfolder,
            **loading_kwargs,
        )
        unet = UNet2DConditionModel.from_pretrained(
            model_name_or_path,
            subfolder=unet_subfolder,
            **loading_kwargs,
        )
        provenance = {
            "model_name_or_path": model_name_or_path,
            "revision": revision,
            "variant": variant,
            "unet_subfolder": unet_subfolder,
            "vae_subfolder": vae_subfolder,
            "torch_dtype": str(torch_dtype),
            "trainable_dtype": str(trainable_dtype),
            "cache_dir": cache_dir,
            "local_files_only": bool(local_files_only),
        }
        discriminator = cls(
            vae,
            unet,
            num_down_blocks=num_down_blocks,
            retained_down_blocks=retained_down_blocks,
            classifier_hidden_dim=classifier_hidden_dim,
            fixed_timestep=fixed_timestep,
            microbatch_size=microbatch_size,
            backbone_trainable=backbone_trainable,
            trainable_dtype=trainable_dtype,
            validate_input_values=validate_input_values,
            provenance=provenance,
        )
        # No source model is stored on ``discriminator``.  These local
        # references (and all decoder/mid/up layers reachable only through
        # them) become collectible on return.
        del vae, unet
        return discriminator

    def _backbone_modules(self) -> tuple[nn.Module, ...]:
        return (
            self.time_projection,
            self.time_embedding,
            self.conv_in,
            *tuple(self.down_blocks),
        )

    @staticmethod
    def _unique_parameters(modules: Sequence[nn.Module]) -> Iterator[nn.Parameter]:
        seen: set[int] = set()
        for module in modules:
            for parameter in module.parameters():
                identity = id(parameter)
                if identity not in seen:
                    seen.add(identity)
                    yield parameter

    def backbone_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate parameters belonging to the retained pretrained U-Net."""

        return self._unique_parameters(self._backbone_modules())

    def classifier_parameters(self) -> Iterator[nn.Parameter]:
        """Iterate parameters belonging to the new LayerNorm/MLP head."""

        return iter(self.classifier.parameters())

    def set_trainable(
        self, backbone_trainable: bool = True
    ) -> SDXLOpticalPatchDiscriminator:
        """Set retained U-Net trainability; the VAE stays frozen regardless."""

        self.backbone_trainable = bool(backbone_trainable)
        self.vae_encoder.requires_grad_(False)
        self.vae_quant_conv.requires_grad_(False)
        for parameter in self.backbone_parameters():
            parameter.requires_grad_(self.backbone_trainable)
        self.classifier.requires_grad_(True)
        # Keep module modes consistent when toggled after train()/eval().
        self.train(self.training)
        return self

    def train(self, mode: bool = True) -> SDXLOpticalPatchDiscriminator:
        """Honor parent mode while keeping all frozen feature modules in eval."""

        super().train(mode)
        self.vae_encoder.eval()
        self.vae_quant_conv.eval()
        if not getattr(self, "backbone_trainable", False):
            for module in self._backbone_modules():
                module.eval()
        return self

    def _validate_optical_rgb(self, optical_rgb: Tensor) -> None:
        if not isinstance(optical_rgb, Tensor):
            raise TypeError("PatchGAN optical input must be a torch.Tensor")
        if optical_rgb.ndim != 4:
            raise ValueError(
                "PatchGAN expects optical RGB in BCHW format, got "
                f"{tuple(optical_rgb.shape)}"
            )
        if optical_rgb.shape[0] < 1:
            raise ValueError("PatchGAN requires a non-empty optical batch")
        if optical_rgb.shape[1] != 3:
            raise ValueError(
                "PatchGAN observes optical RGB only and requires 3 channels, "
                f"got {optical_rgb.shape[1]}"
            )
        if not torch.is_floating_point(optical_rgb):
            raise TypeError("PatchGAN optical RGB must be floating point")
        # Numeric checks synchronize CUDA. The standalone module keeps them on
        # by default, while the trainer can disable them after explicitly
        # bounding its hot-path inputs and checking the resulting scalar loss.
        if not self.validate_input_values:
            return
        detached = optical_rgb.detach()
        if not bool(torch.isfinite(detached).all()):
            raise ValueError("PatchGAN optical RGB must contain only finite values")
        minimum = float(detached.amin())
        maximum = float(detached.amax())
        if minimum < -1.0 or maximum > 1.0:
            raise ValueError(
                "PatchGAN optical RGB must use the [-1, 1] range; observed "
                f"[{minimum:.6g}, {maximum:.6g}]"
            )

    def _encode_optical_chunk(self, optical_rgb: Tensor) -> Tensor:
        # Do not use no_grad: frozen VAE weights must still pass adversarial
        # gradients from the classifier back into generated optical pixels.
        self.vae_encoder.eval()
        self.vae_quant_conv.eval()
        encoder_dtype = _module_dtype(self.vae_encoder, optical_rgb.dtype)
        encoded = self.vae_encoder(optical_rgb.to(dtype=encoder_dtype))
        if not isinstance(encoded, Tensor):
            raise TypeError("SDXL VAE encoder must return a tensor")
        quant_dtype = _module_dtype(self.vae_quant_conv, encoded.dtype)
        moments = self.vae_quant_conv(encoded.to(dtype=quant_dtype))
        if not isinstance(moments, Tensor) or moments.ndim != 4:
            raise RuntimeError("SDXL VAE quant_conv must return BCHW moments")
        expected_channels = 2 * self.latent_channels
        if moments.shape[1] != expected_channels:
            raise RuntimeError(
                "SDXL VAE posterior moments must contain mean and log-variance "
                f"({expected_channels} channels), got {moments.shape[1]}"
            )
        posterior_mean = moments[:, : self.latent_channels]
        return (posterior_mean - self.latent_shift_factor) * self.latent_scaling_factor

    def encode_optical(self, optical_rgb: Tensor) -> Tensor:
        """Return deterministic, scaled posterior-mean SDXL latents."""

        self._validate_optical_rgb(optical_rgb)
        chunks = [
            self._encode_optical_chunk(chunk)
            for chunk in optical_rgb.split(self.microbatch_size, dim=0)
        ]
        return torch.cat(chunks, dim=0)

    def _time_embedding(self, batch_size: int, sample: Tensor) -> Tensor:
        timesteps = torch.full(
            (batch_size,),
            self.fixed_timestep,
            device=sample.device,
            dtype=torch.float32,
        )
        projected = self.time_projection(timesteps)
        if not isinstance(projected, Tensor):
            raise TypeError("SDXL U-Net time_proj must return a tensor")
        embedding_dtype = _module_dtype(self.time_embedding, sample.dtype)
        embedding = self.time_embedding(projected.to(dtype=embedding_dtype))
        if not isinstance(embedding, Tensor):
            raise TypeError("SDXL U-Net time_embedding must return a tensor")
        return embedding.to(dtype=sample.dtype)

    @staticmethod
    def _down_block_hidden(output: Any, index: int) -> Tensor:
        if isinstance(output, Tensor):
            return output
        if isinstance(output, (tuple, list)) and output:
            hidden = output[0]
            if isinstance(hidden, Tensor):
                return hidden
        hidden = getattr(output, "sample", None)
        if isinstance(hidden, Tensor):
            return hidden
        raise TypeError(
            f"Retained SDXL down block {index} did not return a hidden tensor"
        )

    def _extract_feature_chunk(self, latents: Tensor) -> Tensor:
        conv_dtype = _module_dtype(self.conv_in, latents.dtype)
        hidden = latents.to(dtype=conv_dtype)
        if self.center_input_sample:
            hidden = (2.0 * hidden) - 1.0
        hidden = self.conv_in(hidden)
        time_embedding = self._time_embedding(hidden.shape[0], hidden)

        for index, (block, context_dim) in enumerate(
            zip(self.down_blocks, self.cross_attention_dimensions)
        ):
            if context_dim is None:
                output = block(hidden_states=hidden, temb=time_embedding)
            else:
                zero_context = hidden.new_zeros((hidden.shape[0], 1, context_dim))
                output = block(
                    hidden_states=hidden,
                    temb=time_embedding,
                    encoder_hidden_states=zero_context,
                )
            hidden = self._down_block_hidden(output, index)
        return hidden

    def extract_features(self, optical_rgb: Tensor) -> Tensor:
        """Encode optical RGB and return the last retained U-Net feature map."""

        self._validate_optical_rgb(optical_rgb)
        features = []
        for chunk in optical_rgb.split(self.microbatch_size, dim=0):
            latents = self._encode_optical_chunk(chunk)
            features.append(self._extract_feature_chunk(latents))
        return torch.cat(features, dim=0)

    def forward(self, optical_rgb: Tensor) -> Tensor:
        self._validate_optical_rgb(optical_rgb)
        logits = []
        classifier_dtype = _module_dtype(self.classifier, optical_rgb.dtype)
        for chunk in optical_rgb.split(self.microbatch_size, dim=0):
            latents = self._encode_optical_chunk(chunk)
            features = self._extract_feature_chunk(latents)
            logits.append(self.classifier(features.to(dtype=classifier_dtype)))
        return torch.cat(logits, dim=0)


def _validate_patch_logits(
    logits: Tensor,
    name: str,
    *,
    check_finite: bool = True,
) -> None:
    if not isinstance(logits, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if logits.ndim != 3:
        raise ValueError(
            f"{name} must have PatchGAN shape [B,H,W], got {tuple(logits.shape)}"
        )
    if logits.numel() == 0 or min(logits.shape) < 1:
        raise ValueError(f"{name} must be non-empty")
    if not torch.is_floating_point(logits):
        raise TypeError(f"{name} must be floating point")
    if check_finite and not bool(torch.isfinite(logits.detach()).all()):
        raise ValueError(f"{name} must contain only finite values")


def patchgan_generator_loss(
    fake_logits: Tensor,
    *,
    check_finite: bool = True,
) -> Tensor:
    """Stable non-saturating logistic generator loss, ``softplus(-D(G))``.

    Set ``check_finite=False`` only in a synchronized training hot path that
    validates the resulting scalar loss itself.
    """

    _validate_patch_logits(
        fake_logits,
        "fake_logits",
        check_finite=check_finite,
    )
    return F.softplus(-fake_logits.float()).mean()


def patchgan_discriminator_loss(
    real_logits: Tensor,
    fake_logits: Tensor,
    *,
    check_finite: bool = True,
) -> Tensor:
    """Stable logistic D loss for real-positive and fake-negative logits.

    Set ``check_finite=False`` only in a synchronized training hot path that
    validates the resulting scalar loss itself.
    """

    _validate_patch_logits(
        real_logits,
        "real_logits",
        check_finite=check_finite,
    )
    _validate_patch_logits(
        fake_logits,
        "fake_logits",
        check_finite=check_finite,
    )
    if real_logits.shape != fake_logits.shape:
        raise ValueError(
            "real_logits and fake_logits must have identical [B,H,W] shapes, "
            f"got {tuple(real_logits.shape)} and {tuple(fake_logits.shape)}"
        )
    real_term = F.softplus(-real_logits.float()).mean()
    fake_term = F.softplus(fake_logits.float()).mean()
    return real_term + fake_term


@dataclass(frozen=True)
class PatchGANLosses:
    """Named non-saturating PatchGAN loss terms for logging/debugging."""

    discriminator: Tensor
    generator: Tensor
    real: Tensor
    fake: Tensor

    @classmethod
    def from_logits(cls, real_logits: Tensor, fake_logits: Tensor) -> PatchGANLosses:
        _validate_patch_logits(real_logits, "real_logits")
        _validate_patch_logits(fake_logits, "fake_logits")
        if real_logits.shape != fake_logits.shape:
            raise ValueError(
                "real_logits and fake_logits must have identical [B,H,W] shapes"
            )
        real = F.softplus(-real_logits.float()).mean()
        fake = F.softplus(fake_logits.float()).mean()
        generator = F.softplus(-fake_logits.float()).mean()
        return cls(
            discriminator=real + fake,
            generator=generator,
            real=real,
            fake=fake,
        )


__all__ = [
    "SDXL_BASE_MODEL",
    "PatchGANLosses",
    "SARConditionalPatchDiscriminator",
    "SDXLOpticalPatchDiscriminator",
    "SpatialMLPClassifier",
    "patchgan_discriminator_loss",
    "patchgan_generator_loss",
]
