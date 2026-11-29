"""Timestep-conditioned convolutional variance after a frozen RGB projection.

Only the confidence branch's independent RGB projection copy is frozen. Its
input is never detached: after the zero-initialized output convolution starts
learning, variance gradients can reach the shared denoising features. The
generator's original RGB prediction projection is not modified.
"""

from __future__ import annotations

import copy
import math
from numbers import Real
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from reflow_uknow import VARIANCE_EPS, _positive_integer, _positive_size


class FrozenRGBConvVarianceHead(nn.Module):
    """Predict per-channel velocity variance with a 7x7 spatial receptive field.

Input features are the same final normalized/AdaLN features used by the RGB
head. The frozen Linear copy is unpatchified without interpolation, then three
stride-one 3x3 convolutions see both its RGB features and physical flow time.
Replicate padding avoids introducing a zero border. No normalization is used.

The final convolution starts with zero weights and a constant Softplus bias;
initial variance consequently has no patch pattern. At this initialization the
variance branch has zero input gradient; this changes as the output convolution
learns. There is no detach or no_grad barrier in the forward path.
"""

    requires_timestep = True

    def __init__(
        self,
        hidden_size: int,
        patch_size: int = 16,
        channels: int = 3,
        bias: bool = True,
        hidden_channels: int = 32,
        initial_variance: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_size = _positive_integer(hidden_size, "hidden_size")
        self.patch_size = _positive_integer(patch_size, "patch_size")
        self.channels = _positive_integer(channels, "channels")
        self.hidden_channels = _positive_integer(hidden_channels, "hidden_channels")
        if not isinstance(bias, bool):
            raise ValueError("bias must be a bool")
        if (
            isinstance(initial_variance, bool)
            or not isinstance(initial_variance, Real)
            or not math.isfinite(float(initial_variance))
            or initial_variance <= VARIANCE_EPS
        ):
            raise ValueError(f"initial_variance must be finite and > {VARIANCE_EPS}")
        self.initial_variance = float(initial_variance)
        self.proj = nn.Linear(hidden_size, patch_size * patch_size * channels, bias=bias)
        self.proj.requires_grad_(False)
        self.convs = nn.Sequential(
            nn.Conv2d(channels + 1, hidden_channels, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1, padding_mode="replicate"),
            nn.SiLU(),
            nn.Conv2d(hidden_channels, channels, 3, padding=1, padding_mode="replicate"),
        )
        nn.init.zeros_(self.convs[-1].weight)
        # Stable inverse Softplus, including large user-selected initial values.
        inverse_softplus = self.initial_variance + math.log(-math.expm1(-self.initial_variance))
        nn.init.constant_(self.convs[-1].bias, inverse_softplus)

    @classmethod
    def from_prediction_projection(
        cls,
        projection: nn.Linear,
        patch_size: int,
        channels: int = 3,
        hidden_channels: int = 32,
        initial_variance: float = 0.05,
    ) -> "FrozenRGBConvVarianceHead":
        """Deep-copy and freeze only the auxiliary projection, preserving source."""
        if not isinstance(projection, nn.Linear):
            raise TypeError("projection must be an nn.Linear")
        patch_size = _positive_integer(patch_size, "patch_size")
        channels = _positive_integer(channels, "channels")
        if projection.out_features != channels * patch_size * patch_size:
            raise ValueError("projection output size must equal channels * patch_size**2")
        head = cls(
            projection.in_features,
            patch_size,
            channels,
            projection.bias is not None,
            hidden_channels,
            initial_variance,
        ).to(device=projection.weight.device, dtype=projection.weight.dtype)
        head.proj = copy.deepcopy(projection)
        head.proj.requires_grad_(False)
        return head

    def requires_grad_(self, requires_grad: bool = True) -> "FrozenRGBConvVarianceHead":
        """Enable/disable the conv branch without unfreezing the RGB copy."""
        super().requires_grad_(requires_grad)
        self.proj.requires_grad_(False)
        return self

    @property
    def config(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "patch_size": self.patch_size,
            "channels": self.channels,
            "bias": self.proj.bias is not None,
            "hidden_channels": self.hidden_channels,
            "initial_variance": self.initial_variance,
        }

    def forward(
        self,
        hidden_tokens: Tensor,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
        *,
        timestep: Tensor,
    ) -> Tensor:
        grid_height, grid_width = _positive_size(grid_size, "grid_size")
        output_height, output_width = _positive_size(output_size, "output_size")
        if (output_height, output_width) != (
            grid_height * self.patch_size,
            grid_width * self.patch_size,
        ):
            raise ValueError("output_size must equal grid_size * patch_size")
        if not isinstance(hidden_tokens, Tensor) or not hidden_tokens.is_floating_point():
            raise TypeError("hidden_tokens must be a floating-point tensor")
        if (
            hidden_tokens.ndim != 3
            or hidden_tokens.shape[0] < 1
            or tuple(hidden_tokens.shape[1:]) != (grid_height * grid_width, self.hidden_size)
        ):
            raise ValueError("hidden_tokens must have shape [B, grid_height*grid_width, hidden_size]")
        if hidden_tokens.device != self.proj.weight.device:
            raise ValueError("hidden_tokens and projection must share a device")
        if not isinstance(timestep, Tensor) or not timestep.is_floating_point():
            raise TypeError("timestep must be a floating-point tensor")
        batch = hidden_tokens.shape[0]
        if timestep.shape != (batch,):
            raise ValueError("timestep must have shape [B]")
        if timestep.device != hidden_tokens.device:
            raise ValueError("timestep and hidden_tokens must share a device")
        if not torch.isfinite(timestep).all() or not ((timestep >= 0) & (timestep <= 1)).all():
            raise ValueError("timestep must contain finite physical flow times in [0, 1]")

        # Frozen weights still propagate derivatives to the shared features.
        rgb = self.proj(hidden_tokens.to(dtype=self.proj.weight.dtype))
        rgb = rgb.reshape(
            batch, grid_height, grid_width, self.patch_size, self.patch_size, self.channels
        ).permute(0, 5, 1, 3, 2, 4).reshape(
            batch, self.channels, output_height, output_width
        )
        rgb = rgb.to(dtype=self.convs[0].weight.dtype)
        time_map = timestep.to(dtype=rgb.dtype).reshape(batch, 1, 1, 1).expand(
            batch, 1, output_height, output_width
        )
        logits = self.convs(torch.cat((rgb, time_map), dim=1))
        return F.softplus(logits.float()).clamp_min(VARIANCE_EPS)


__all__ = ["FrozenRGBConvVarianceHead"]
