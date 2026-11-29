"""U-Know-DiffPAN beta-NLL with a trainable full-resolution variance output.

The variance projection receives the same final normalized/time-conditioned
features as the EO RGB projection. Its parameters are initialized by copying
that RGB projection, but subsequently train independently. There is no feature
detach: both output branches can update their shared backbone.

The loss follows U-Know-DiffPAN's ``utils/loss_utils.py:beta_nll_loss``. Only
the outer variance**beta multiplier is detached, not the variance inside the
Gaussian NLL. The caller determines the prediction domain (velocity for the
existing flow-matching trainer); copying an RGB projection is an initialization
choice, not a claim that its initial raw outputs are calibrated variances.
"""

from __future__ import annotations

import copy
import math
from numbers import Real
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


# Unlike an additive epsilon, this leaves ordinary Softplus values unchanged.
# A tiny positive floor prevents underflow and unbounded reciprocal derivatives
# when a copied prediction projection produces very negative variance logits.
VARIANCE_EPS = 1e-6


def _positive_integer(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _positive_size(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list, torch.Size)) or len(value) != 2:
        raise ValueError(f"{name} must contain two positive integers")
    return tuple(_positive_integer(v, name) for v in value)


class PixelVarianceHead(nn.Module):
    """Linear patch output with one positive variance per RGB pixel/channel.

    ``hidden_tokens`` must be the RGB head's shared preprojection features,
    after its existing LayerNorm/AdaLN. No additional normalization, spatial
    interpolation, or input detachment is performed here. The channel ordering
    matches ``reflow_pixel_model.unpatchify_rgb`` exactly.
    """

    def __init__(
        self,
        hidden_size: int,
        patch_size: int = 16,
        channels: int = 3,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = _positive_integer(hidden_size, "hidden_size")
        self.patch_size = _positive_integer(patch_size, "patch_size")
        self.channels = _positive_integer(channels, "channels")
        if not isinstance(bias, bool):
            raise ValueError("bias must be a bool")
        self.proj = nn.Linear(hidden_size, patch_size * patch_size * channels, bias=bias)

    @classmethod
    def from_prediction_projection(
        cls,
        projection: nn.Linear,
        patch_size: int,
        channels: int = 3,
    ) -> "PixelVarianceHead":
        """Copy the existing EO RGB Linear weights/bias into a new branch.

        The copied parameters preserve source dtype/device and do not share
        storage with the RGB head. The new branch is always trainable, even if
        the supplied projection happens to be frozen during initialization.
        """
        if not isinstance(projection, nn.Linear):
            raise TypeError("projection must be an nn.Linear")
        patch_size = _positive_integer(patch_size, "patch_size")
        channels = _positive_integer(channels, "channels")
        if projection.out_features != patch_size * patch_size * channels:
            raise ValueError("projection output size must equal channels * patch_size**2")
        head = cls(projection.in_features, patch_size, channels, projection.bias is not None)
        head.proj = copy.deepcopy(projection)
        head.proj.requires_grad_(True)
        return head

    @property
    def config(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "patch_size": self.patch_size,
            "channels": self.channels,
            "bias": self.proj.bias is not None,
        }

    def forward(
        self,
        hidden_tokens: Tensor,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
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
        # The cast preserves the graph into the shared features under AMP.
        logits = self.proj(hidden_tokens.to(dtype=self.proj.weight.dtype))
        batch = hidden_tokens.shape[0]
        # Patch components are ordered (patch_row, patch_col, channel), and
        # tokens are ordered (grid_row, grid_col), just like EO RGB output.
        logits = logits.reshape(
            batch, grid_height, grid_width, self.patch_size, self.patch_size, self.channels
        ).permute(0, 5, 1, 3, 2, 4).reshape(
            batch, self.channels, output_height, output_width
        )
        return F.softplus(logits.float()).clamp_min(VARIANCE_EPS)


def uknow_beta_nll_loss(
    prediction: Tensor,
    target: Tensor,
    variance: Tensor,
    beta: float = 0.5,
) -> Tensor:
    """Mean FP32 beta-NLL with only the outer variance multiplier detached.

    The three inputs have matching BCHW shapes; variance is channel-specific.
    Exactly as in U-Know-DiffPAN, beta=0 is ordinary Gaussian NLL and beta=1
    cancels the variance weighting in the direct prediction derivative. The
    variance branch itself remains differentiable for every beta.
    """
    for name, value in (("prediction", prediction), ("target", target), ("variance", variance)):
        if not isinstance(value, Tensor) or not value.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
    if prediction.ndim != 4 or min(prediction.shape) < 1:
        raise ValueError("prediction must have nonempty BCHW shape")
    if target.shape != prediction.shape or variance.shape != prediction.shape:
        raise ValueError("target and variance must match prediction shape")
    if target.device != prediction.device or variance.device != prediction.device:
        raise ValueError("prediction, target and variance must share a device")
    if isinstance(beta, bool) or not isinstance(beta, Real) or not math.isfinite(float(beta)) or beta < 0:
        raise ValueError("beta must be a finite nonnegative real number")
    beta = float(beta)
    mean, actual, q = prediction.float(), target.float(), variance.float()
    if not torch.isfinite(q).all() or not (q > 0).all():
        raise ValueError("variance must contain finite positive values in FP32")
    loss = 0.5 * ((actual - mean).square() / q + q.log())
    if beta > 0:
        loss = loss * q.detach().pow(beta)
    return loss.mean()


__all__ = ["VARIANCE_EPS", "PixelVarianceHead", "uknow_beta_nll_loss"]
