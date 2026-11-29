"""Multilayer DINO perceptual guidance for the complete training curriculum.

The perceptual objective and GAN may select different timestep subsets. Keep
feature extraction stateless so the trainer can evaluate the frozen teacher
independently for each subset and attach the existing small projection heads.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from reflow_dino_gan import FrozenDinoIntermediateFeatures
from reflow_pixelgen import PixelGenPerceptualLoss, PixelGenPerceptualOutput


class FinalMultilayerPerceptualLoss(nn.Module):
    """Retain LPIPS and replace final-layer DINO with mean multilayer cosine.

    Matching ``PixelGenPerceptualLoss``, return full-batch loss vectors gated
    by ``timesteps >= threshold``. Empty subsets return differentiable zeros
    without calling either teacher. DINO is always frozen, but prediction
    gradients pass through its selected block outputs. Targets are detached.

    Inputs remain unclamped RGB in [-1, 1] nominal range. The public ``features``
    extractor can also serve the head-only GAN on its own selected image batch;
    this wrapper holds no per-batch cache or timestep-zero restriction.
    """

    def __init__(self, original: PixelGenPerceptualLoss, layer_indices):
        super().__init__()
        self.original = original
        self.features = FrozenDinoIntermediateFeatures(
            original.dino_teacher,
            layer_indices=layer_indices,
            microbatch_size=original.microbatch_size,
            feature_checkpointing=original.feature_checkpointing,
        )
        self.dino_model_type = original.dino_model_type
        self.dino_shared_with_repa = original.dino_shared_with_repa
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def requires_grad_(self, requires_grad: bool = True):
        return super().requires_grad_(False)

    def metadata(self) -> dict:
        return {
            **self.original.metadata(),
            "dino_features": "selected_block_normalized_patch_tokens_no_cls_or_registers",
            "dino_layers": list(self.features.layer_indices),
            "dino_layer_indexing": "one_based_transformer_block_outputs",
            "dino_layer_reduction": "mean",
            "dino_normalization": "shared_teacher_final_layernorm_per_selected_block",
            "dino_prediction_clamped": False,
            "dino_target_clamped": False,
            "dino_features_shared_with_adversarial": False,
            "dino_teacher_shared_with_adversarial": True,
            "dino_timestep_selection": "greater_than_or_equal_to_threshold",
        }

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        timesteps: torch.Tensor,
        threshold: float = 0.3,
    ) -> PixelGenPerceptualOutput:
        if prediction.ndim != 4 or prediction.shape[1] != 3:
            raise ValueError("prediction must have shape [B,3,H,W]")
        if target.shape != prediction.shape:
            raise ValueError("target and prediction shapes must match")
        if not torch.is_floating_point(prediction) or not torch.is_floating_point(target):
            raise TypeError("prediction and target must be floating point")
        batch_size, _, height, width = prediction.shape
        if batch_size < 1 or height < 1 or width < 1:
            raise ValueError("images must have nonempty batch and spatial dimensions")
        if height % self.features.patch_size or width % self.features.patch_size:
            raise ValueError("image dimensions must be divisible by 16")
        if timesteps.shape != (batch_size,):
            raise ValueError("timesteps must have shape [B]")
        if target.device != prediction.device or timesteps.device != prediction.device:
            raise ValueError("prediction, target and timesteps must share a device")
        if not torch.isfinite(timesteps).all() or torch.any((timesteps < 0) | (timesteps > 1)):
            raise ValueError("timesteps must be finite and lie in [0,1]")
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and lie in [0,1]")

        mask = timesteps >= threshold
        indices = mask.nonzero(as_tuple=False).flatten()
        zeros = prediction.float().flatten(1).mean(dim=1) * 0.0
        lpips_per_sample = zeros
        dino_per_sample = zeros
        if indices.numel():
            selected_prediction = prediction.index_select(0, indices)
            selected_target = target.detach().index_select(0, indices)
            lpips_chunks, dino_chunks = [], []
            for pred_chunk, target_chunk in zip(
                selected_prediction.split(self.original.microbatch_size),
                selected_target.split(self.original.microbatch_size),
            ):
                if self.original.lpips_network is not None:
                    lpips_chunks.append(self.original._prediction_forward(
                        self.original._lpips_values, pred_chunk, target_chunk,
                    ))
                target_features = self.features.encode_target(target_chunk)
                predicted_features = self.features.extract(pred_chunk)
                dino_chunks.append((1.0 - F.cosine_similarity(
                    predicted_features, target_features, dim=-1, eps=1e-8,
                )).mean(dim=(1, 2)))
            if lpips_chunks:
                lpips_per_sample = zeros.index_copy(0, indices, torch.cat(lpips_chunks))
            dino_per_sample = zeros.index_copy(0, indices, torch.cat(dino_chunks))
        return PixelGenPerceptualOutput(
            lpips_per_sample=lpips_per_sample,
            dino_per_sample=dino_per_sample,
            selected_mask=mask,
            selected_count=mask.sum(),
        )


__all__ = ["FinalMultilayerPerceptualLoss"]
