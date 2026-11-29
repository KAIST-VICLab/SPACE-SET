"""Small scratch SAR CNN and timestep gate for the PiT pixel residual.

This module receives the *same* normalized/augmented SAR as the main student
adapter. It owns no sampler, preprocessing statistics, or pretrained weights.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


SAR_PIXEL_SKIP_VARIANT = "sar_cnn64x4_timestep_gate_v1"


def sar_pixel_skip_config(*, cnn_gradient_checkpointing: bool = True) -> dict:
    """Complete immutable recipe, separate from the legacy PiT architecture."""
    if type(cnn_gradient_checkpointing) is not bool:
        raise TypeError("cnn_gradient_checkpointing must be a boolean")
    return {
        "enabled": True,
        "variant": SAR_PIXEL_SKIP_VARIANT,
        "version": 1,
        "input_channels": 3,
        "input_range": [-1., 1.],
        "input_normalization": "same_as_raw_sar_adapter_no_additional_normalization",
        "hidden_channels": 64,
        "conv_layers": 4,
        "kernel_size": 3,
        "stride": 1,
        "padding": 1,
        "activation": "silu",
        "cnn_initialization": "pytorch_conv2d_default_random",
        "cnn_gradient_checkpointing": cnn_gradient_checkpointing,
        "projection_channels": 16,
        "projection_kernel_size": 1,
        "projection_initialization": "zero_weight_and_bias",
        "gate_input": "backbone_time_embedding",
        "gate_hidden_size": 32,
        "gate_output": "per_sample_scalar_sigmoid_spatial_channel_broadcast",
        "gate_initial_value": .1,
        "injection": "add_after_pixel_embedding_before_first_pit_block",
        "condition_mask": "presence_times_cfg_keep_applied_to_final_residual",
        "learning_rate_scale": 1.,
        "pretrained": False,
    }


def normalize_sar_pixel_skip_config(config: Mapping | None) -> dict | None:
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError("sar_pixel_skip_config must be a mapping or None")
    value = dict(config)
    if type(value.get("enabled", False)) is not bool:
        raise TypeError("sar_pixel_skip_config.enabled must be a boolean")
    expected = sar_pixel_skip_config(cnn_gradient_checkpointing=value.get("cnn_gradient_checkpointing", True))
    if set(value) - set(expected):
        raise ValueError("Unknown sar_pixel_skip_config options")
    if not value.get("enabled", False):
        if set(value) - {"enabled"}:
            raise ValueError("Disabled SAR pixel skip must not specify an active recipe")
        return None
    merged = {**expected, **value}
    # Reject bool/int substitutions as well as numerical/configuration drift.
    for key, wanted in expected.items():
        actual = merged[key]
        if type(actual) is not type(wanted) or actual != wanted:
            raise ValueError(f"Unsupported sar_pixel_skip_config field: {key}")
    return merged


def config_from_args(args) -> dict | None:
    enabled = getattr(args, "sar_pixel_skip", False)
    if type(enabled) is not bool:
        raise TypeError("sar_pixel_skip must be a boolean")
    variant = getattr(args, "sar_pixel_skip_variant", SAR_PIXEL_SKIP_VARIANT)
    if variant != SAR_PIXEL_SKIP_VARIANT:
        raise ValueError("Unsupported SAR pixel skip variant")
    return sar_pixel_skip_config() if enabled else None


class SARPixelSkip(nn.Module):
    """Four full-resolution convolutions with zero projection and scalar gate."""

    def __init__(self, time_dim: int, pixel_dim: int = 16, *, cnn_gradient_checkpointing: bool = True):
        super().__init__()
        if type(time_dim) is not int or time_dim < 1:
            raise ValueError("SAR pixel skip time_dim must be positive")
        if type(pixel_dim) is not int or pixel_dim != 16:
            raise ValueError("SAR pixel skip requires the 16-channel PiT embedding")
        self.time_dim = time_dim
        self.pixel_dim = pixel_dim
        if type(cnn_gradient_checkpointing) is not bool:
            raise TypeError("cnn_gradient_checkpointing must be a boolean")
        self.cnn_gradient_checkpointing = cnn_gradient_checkpointing
        layers = []
        channels = 3
        for _ in range(4):
            layers.extend((nn.Conv2d(channels, 64, 3, stride=1, padding=1), nn.SiLU()))
            channels = 64
        self.cnn = nn.Sequential(*layers)
        self.projection = nn.Conv2d(64, pixel_dim, 1)
        self.gate = nn.Sequential(nn.Linear(time_dim, 32), nn.SiLU(), nn.Linear(32, 1), nn.Sigmoid())
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)
        nn.init.zeros_(self.gate[2].weight)
        nn.init.constant_(self.gate[2].bias, math.log(.1 / .9))
        self.last_metrics = {}

    def forward(self, sar_rgb: Tensor, time_embedding: Tensor, keep_mask: Tensor,
                *, flow_t: Tensor | float | None = None) -> Tensor:
        if not isinstance(sar_rgb, Tensor) or sar_rgb.ndim != 4 or sar_rgb.shape[1] != 3:
            raise ValueError("SAR pixel skip expects [B,3,H,W] SAR")
        batch = sar_rgb.shape[0]
        if (not isinstance(time_embedding, Tensor)
                or time_embedding.shape not in ((batch, self.time_dim), (batch, 1, self.time_dim))):
            raise ValueError("SAR pixel skip timestep embedding shape differs")
        if not isinstance(keep_mask, Tensor) or keep_mask.shape != (batch,):
            raise ValueError("SAR pixel skip expects a [B] presence/CFG mask")
        if not sar_rgb.is_floating_point() or not time_embedding.is_floating_point():
            raise TypeError("SAR and timestep embedding must be floating point")
        if sar_rgb.device != time_embedding.device or sar_rgb.device != keep_mask.device:
            raise ValueError("SAR pixel skip inputs must be on the same device")
        # No image-specific renormalization, ImageNet transform, resize or crop.
        cnn_input = sar_rgb.to(dtype=self.cnn[0].weight.dtype)
        if self.cnn_gradient_checkpointing and self.training and torch.is_grad_enabled():
            # Recompute only the full-resolution CNN during backward. The
            # non-reentrant implementation supports SAR inputs without grad
            # and preserves the caller's autocast context for recomputation.
            features = checkpoint(self.cnn, cnn_input, use_reentrant=False)
        else:
            features = self.cnn(cnn_input)
        projected = self.projection(features)
        gate = self.gate(time_embedding.reshape(batch, self.time_dim).to(dtype=self.gate[0].weight.dtype))
        # Always execute the graph, including all-null batches/ranks. Mask the
        # *output* so convolution/projection biases cannot leak SAR into CFG.
        residual = projected * gate.to(projected).view(batch, 1, 1, 1)
        residual = residual * keep_mask.to(residual).view(batch, 1, 1, 1)
        self.last_metrics = {
            "gate_mean": gate.detach().float().mean(),
            "effective_residual_rms": residual.detach().float().square().mean().sqrt(),
        }
        if flow_t is not None:
            times = torch.as_tensor(flow_t, device=gate.device).detach().float()
            times = times.expand(batch) if times.ndim == 0 else times
            if times.shape != (batch,):
                raise ValueError("SAR skip diagnostic flow_t must be a scalar or [B]")
            for label, low, high in (("t0_025", 0., .25), ("t025_05", .25, .5),
                                     ("t05_075", .5, .75), ("t075_1", .75, 1.)):
                selected = (times >= low) & ((times <= high) if high == 1. else (times < high))
                # Additive sums/counts support correct rank/microbatch reduction
                # even when a bin is empty on one rank. No device synchronization.
                self.last_metrics[f"gate_{label}_sum"] = (gate.detach().float().flatten() * selected).sum()
                self.last_metrics[f"gate_{label}_count"] = selected.float().sum()
        return residual


__all__ = ["SAR_PIXEL_SKIP_VARIANT", "sar_pixel_skip_config", "normalize_sar_pixel_skip_config",
           "config_from_args", "SARPixelSkip"]
