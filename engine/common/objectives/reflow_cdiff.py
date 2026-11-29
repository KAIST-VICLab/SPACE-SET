"""Literal confidence-weighted residual norm for ReFlow pixel fine-tuning.

This is deliberately *not* Gaussian beta-NLL.  For velocity residual
``e = target_velocity - predicted_velocity`` the unreduced expression is

    z = e * confidence**beta - beta * log(confidence) + tau.

The default loss is the batch mean of ``||z||_2 / sqrt(C*H*W)``.  This RMS
reduction normalizes the literal, unsquared L2 norm by a constant so its scale
does not grow with image resolution.  ``reduction="l2"`` omits that constant.
The log term is INSIDE the norm and the residual is signed; neither may be
moved or squared without changing the objective.  Consequently this loss is
not simply weighted MSE and its minimizer at fixed confidence can be shifted.

At beta=1 the direct prediction derivative still contains confidence.  By
default confidence is differentiable in both the multiplier and log term.
Detaching the head's feature input only blocks the confidence branch's path
into the shared backbone, not the weighted prediction gradient or head update.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


CDIFF_NORM_REDUCTIONS = ("rms", "l2")
DEFAULT_MIN_CONFIDENCE = 1e-3
DEFAULT_MAX_CONFIDENCE = 10.0
DEFAULT_INITIAL_CONFIDENCE = 1.0


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real number")
    return result


def validate_confidence_bounds(
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_confidence: float = DEFAULT_MAX_CONFIDENCE,
    initial_confidence: float = DEFAULT_INITIAL_CONFIDENCE,
) -> tuple[float, float, float]:
    """Validate positive confidence (a weight, not an inverse variance)."""
    lower = _finite_real(min_confidence, "min_confidence")
    upper = _finite_real(max_confidence, "max_confidence")
    initial = _finite_real(initial_confidence, "initial_confidence")
    if not 0 < lower < initial < upper:
        raise ValueError(
            "confidence bounds must satisfy "
            "0 < min_confidence < initial_confidence < max_confidence"
        )
    return lower, upper, initial


def _positive_size(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (tuple, list, torch.Size)) or len(value) != 2:
        raise ValueError(f"{name} must contain two positive integers")
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in value):
        raise ValueError(f"{name} must contain two positive integers")
    return int(value[0]), int(value[1])


class SpatialConfidenceHead(nn.Module):
    """Predict one positive, RGB-shared confidence value per image pixel.

    The trainer selects raw EO tokens or the shared RGB preprojection feature
    after the existing LayerNorm and time AdaLN. Detachment occurs here, after
    that selected endpoint; the confidence head does not duplicate normalization.
    A zero-initialized 3x3 convolution acts on the spatial EO token grid.  Its
    logits are bilinearly resized before a positive softplus parameterization.
    At initialization every pixel has confidence 1 by default.  Together with
    tau=0 this starts the new objective without an additive residual offset.
    Confidence is an unnormalized positive weight, not a probability.
    """

    def __init__(
        self,
        hidden_size: int,
        *,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        max_confidence: float = DEFAULT_MAX_CONFIDENCE,
        initial_confidence: float = DEFAULT_INITIAL_CONFIDENCE,
        detach_context: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(hidden_size, bool) or not isinstance(hidden_size, int) or hidden_size < 1:
            raise ValueError("hidden_size must be a positive integer")
        if not isinstance(detach_context, bool):
            raise ValueError("detach_context must be a bool")
        self.hidden_size = hidden_size
        (
            self.min_confidence,
            self.max_confidence,
            self.initial_confidence,
        ) = validate_confidence_bounds(min_confidence, max_confidence, initial_confidence)
        self.detach_context = detach_context
        self.proj = nn.Conv2d(hidden_size, 1, kernel_size=3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        # Stable inverse softplus, including unusually large initial weights.
        positive_initial = self.initial_confidence - self.min_confidence
        self._initial_logit = positive_initial + math.log(-math.expm1(-positive_initial))

    @property
    def config(self) -> dict[str, Any]:
        return {
            "hidden_size": self.hidden_size,
            "min_confidence": self.min_confidence,
            "max_confidence": self.max_confidence,
            "initial_confidence": self.initial_confidence,
            "detach_context": self.detach_context,
        }

    def forward(
        self,
        hidden_tokens: Tensor,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
    ) -> Tensor:
        grid_height, grid_width = _positive_size(grid_size, "grid_size")
        output_height, output_width = _positive_size(output_size, "output_size")
        if not isinstance(hidden_tokens, Tensor) or not hidden_tokens.is_floating_point():
            raise TypeError("hidden_tokens must be a floating-point tensor")
        if (
            hidden_tokens.ndim != 3
            or hidden_tokens.shape[0] < 1
            or hidden_tokens.shape[1:] != (grid_height * grid_width, self.hidden_size)
        ):
            raise ValueError("hidden_tokens must have shape [B, grid_height*grid_width, hidden_size]")
        context = hidden_tokens.detach() if self.detach_context else hidden_tokens
        context = context.transpose(1, 2).reshape(
            hidden_tokens.shape[0], self.hidden_size, grid_height, grid_width
        )
        raw_confidence = self.proj(context.to(dtype=self.proj.weight.dtype))
        # Keep logarithms and the positive parameterization at least FP32 even
        # when model features and convolution weights are BF16/FP16.
        if raw_confidence.dtype in (torch.float16, torch.bfloat16):
            raw_confidence = raw_confidence.float()
        raw_confidence = F.interpolate(
            raw_confidence,
            size=(output_height, output_width),
            mode="bilinear",
            align_corners=False,
        )
        confidence = F.softplus(raw_confidence + self._initial_logit) + self.min_confidence
        return confidence.clamp(min=self.min_confidence, max=self.max_confidence)


def reflow_cdiff_literal_loss(
    predicted_velocity: Tensor,
    target_velocity: Tensor,
    confidence: Tensor,
    *,
    beta: float | Tensor = 1.0,
    tau: float = 0.0,
    reduction: str = "rms",
    detach_multiplier: bool = False,
) -> Tensor:
    """Compute mean normalized/unnormalized per-image unsquared residual L2.

    ``confidence`` is [B,1,H,W] (RGB-shared) or matches the prediction shape.
    ``beta`` is a nonnegative scalar, a [B] tensor, or a [B,1,1,1] tensor.
    The optional multiplier detach applies only to ``confidence**beta`` in
    the residual product; ``-beta*log(confidence)`` always stays differentiable.
    No stop-gradient is used by default, matching the requested literal loss.
    """
    for name, value in (
        ("predicted_velocity", predicted_velocity),
        ("target_velocity", target_velocity),
        ("confidence", confidence),
    ):
        if not isinstance(value, Tensor) or not value.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
    if predicted_velocity.ndim != 4 or min(predicted_velocity.shape) < 1:
        raise ValueError("predicted_velocity must have nonempty BCHW shape")
    if target_velocity.shape != predicted_velocity.shape:
        raise ValueError("target_velocity must match predicted_velocity shape")
    batch, channels, height, width = predicted_velocity.shape
    if confidence.shape not in ((batch, 1, height, width), predicted_velocity.shape):
        raise ValueError("confidence must be [B,1,H,W] or match predicted_velocity shape")
    if target_velocity.device != predicted_velocity.device or confidence.device != predicted_velocity.device:
        raise ValueError("prediction, target and confidence must share a device")
    if not torch.isfinite(confidence).all() or not (confidence > 0).all():
        raise ValueError("confidence must contain finite positive values")
    if reduction not in CDIFF_NORM_REDUCTIONS:
        raise ValueError(f"reduction must be one of {CDIFF_NORM_REDUCTIONS}")
    if not isinstance(detach_multiplier, bool):
        raise ValueError("detach_multiplier must be a bool")
    tau = _finite_real(tau, "tau")
    # Preserve float64 for exact numerical checks; use FP32 in mixed precision.
    dtype = torch.float64 if any(
        value.dtype == torch.float64 for value in (predicted_velocity, target_velocity, confidence)
    ) else torch.float32
    if isinstance(beta, Tensor):
        if not beta.is_floating_point():
            raise TypeError("beta tensor must be floating-point")
        if beta.ndim == 0:
            beta_value = beta
        elif tuple(beta.shape) in ((batch,), (batch, 1, 1, 1)):
            beta_value = beta.reshape(batch, 1, 1, 1)
        else:
            raise ValueError("beta tensor must be scalar, [B], or [B,1,1,1]")
        if not torch.isfinite(beta_value).all() or not (beta_value >= 0).all():
            raise ValueError("beta must contain finite nonnegative values")
        beta_value = beta_value.to(device=predicted_velocity.device, dtype=dtype)
    else:
        beta_value = _finite_real(beta, "beta")
        if beta_value < 0:
            raise ValueError("beta must be nonnegative")
    c = confidence.to(dtype=dtype)
    confidence_power = c.pow(beta_value)
    multiplier = confidence_power.detach() if detach_multiplier else confidence_power
    residual = target_velocity.to(dtype=dtype) - predicted_velocity.to(dtype=dtype)
    z = residual * multiplier - beta_value * c.log() + tau
    # vector_norm has a finite zero subgradient at z==0; sqrt(mean(z**2))
    # introduces an undefined sqrt derivative there if implemented directly.
    per_image = torch.linalg.vector_norm(z.flatten(1), ord=2, dim=1)
    if reduction == "rms":
        per_image = per_image / math.sqrt(channels * height * width)
    return per_image.mean()


__all__ = [
    "CDIFF_NORM_REDUCTIONS",
    "DEFAULT_MIN_CONFIDENCE",
    "DEFAULT_MAX_CONFIDENCE",
    "DEFAULT_INITIAL_CONFIDENCE",
    "SpatialConfidenceHead",
    "reflow_cdiff_literal_loss",
    "validate_confidence_bounds",
]
