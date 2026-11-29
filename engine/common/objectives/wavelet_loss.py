"""Differentiable, dependency-free 2-D Haar losses for RGB reconstruction.

The implementation is intentionally stateless: it has no parameters or buffers
to wrap with DDP, and it promotes half-precision inputs to FP32 before taking
small wavelet-coefficient differences.  The four fixed Haar filters are applied
in one grouped convolution.  This avoids the many strided-view forward and
backward kernels produced by a literal slicing implementation at 512x512.
"""

from __future__ import annotations

import math
from numbers import Real
from typing import NamedTuple, Sequence

import torch
import torch.nn.functional as F


# One tiny immutable tensor is cached per device/dtype/channel combination.
# Each distributed worker has its own Python process and therefore its own
# cache; these tensors are constants, not model state that DDP must broadcast.
_HAAR_FILTER_CACHE: dict[
    tuple[torch.device, torch.dtype, int], torch.Tensor
] = {}


def _haar_analysis_filters(image: torch.Tensor) -> torch.Tensor:
    """Return grouped-convolution Haar filters matching ``image``."""
    channels = image.shape[1]
    key = (image.device, image.dtype, channels)
    filters = _HAAR_FILTER_CACHE.get(key)
    if filters is None:
        base_filters = image.new_tensor(
            (
                (((0.5, 0.5), (0.5, 0.5)),),
                (((-0.5, 0.5), (-0.5, 0.5)),),
                (((-0.5, -0.5), (0.5, 0.5)),),
                (((0.5, -0.5), (-0.5, 0.5)),),
            )
        )
        filters = base_filters.repeat(channels, 1, 1, 1).contiguous()
        filters.requires_grad_(False)
        _HAAR_FILTER_CACHE[key] = filters
    return filters


class HaarBands(NamedTuple):
    """One level of an orthonormal separable Haar transform."""

    ll: torch.Tensor
    lh: torch.Tensor
    hl: torch.Tensor
    hh: torch.Tensor


class WaveletLossComponents(NamedTuple):
    """Per-example low-pass and detail-band distances."""

    lowpass: torch.Tensor
    detail: torch.Tensor

    @property
    def total(self) -> torch.Tensor:
        return self.lowpass + self.detail


def _validate_levels(levels: int) -> None:
    if isinstance(levels, bool) or not isinstance(levels, int) or levels < 1:
        raise ValueError("Haar wavelet levels must be a positive integer")


def _expand_level_weights(
    weights: float | Sequence[float],
    levels: int,
    name: str,
) -> tuple[float, ...]:
    if isinstance(weights, Real):
        values = (float(weights),) * levels
    else:
        values = tuple(float(value) for value in weights)
        if len(values) != levels:
            raise ValueError(
                f"{name} must contain exactly {levels} values, got "
                f"{len(values)}"
            )
    if any(not math.isfinite(value) or value < 0.0 for value in values):
        raise ValueError(f"{name} values must be finite and nonnegative")
    return values


def _loss_compute_dtype(
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> torch.dtype:
    """Use FP32 under AMP while preserving FP64 for numerical tests."""
    if prediction.dtype == torch.float64 or target.dtype == torch.float64:
        return torch.float64
    return torch.float32


def _haar_dwt2_coefficients(
    image: torch.Tensor,
    *,
    padding_mode: str = "error",
) -> torch.Tensor:
    """Return Haar coefficients as ``[B, C, 4, H/2, W/2]``."""
    if image.ndim != 4:
        raise ValueError(
            "Haar DWT expects a BCHW tensor, got shape "
            f"{tuple(image.shape)}"
        )
    if not torch.is_floating_point(image):
        raise TypeError("Haar DWT expects a floating-point tensor")
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError("Haar DWT requires non-empty batch and channel axes")
    height, width = image.shape[-2:]
    if height < 2 or width < 2:
        raise ValueError(
            "Each Haar level requires both spatial axes to be at least 2, "
            f"got HxW={height}x{width}"
        )
    if padding_mode not in {"error", "replicate"}:
        raise ValueError("padding_mode must be 'error' or 'replicate'")

    pad_bottom = height % 2
    pad_right = width % 2
    if pad_bottom or pad_right:
        if padding_mode == "error":
            raise ValueError(
                "Haar DWT spatial axes must be even at every level; got "
                f"HxW={height}x{width}. Use padding_mode='replicate' only "
                "when odd-sized inputs are intentional."
            )
        image = F.pad(
            image,
            (0, pad_right, 0, pad_bottom),
            mode="replicate",
        )

    # Output channels are group-major: [LL, LH, HL, HH] for every input
    # channel.  A single convolution also gives autograd one efficient input
    # gradient operation instead of four strided slice-backward operations.
    coefficients = F.conv2d(
        image,
        _haar_analysis_filters(image),
        stride=2,
        groups=image.shape[1],
    )
    coefficients = coefficients.reshape(
        image.shape[0],
        image.shape[1],
        4,
        coefficients.shape[-2],
        coefficients.shape[-1],
    )
    return coefficients


def haar_dwt2(
    image: torch.Tensor,
    *,
    padding_mode: str = "error",
) -> HaarBands:
    """Apply one channel-independent orthonormal 2-D Haar analysis level.

    ``LH`` is high-pass along width, ``HL`` along height, and ``HH`` along
    both axes.  With the default ``padding_mode='error'``, both spatial axes
    must be even.  ``padding_mode='replicate'`` extends an odd right/bottom
    edge by one pixel; prediction and target should always use the same mode.
    """
    coefficients = _haar_dwt2_coefficients(
        image,
        padding_mode=padding_mode,
    )
    ll, lh, hl, hh = coefficients.unbind(dim=2)
    return HaarBands(ll=ll, lh=lh, hl=hl, hh=hh)


def multiscale_haar_wavelet_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    levels: int = 3,
    lowpass_weights: float | Sequence[float] = 1.0,
    detail_weights: float | Sequence[float] = 1.0,
    padding_mode: str = "error",
    input_scale: float = 1.0,
) -> WaveletLossComponents:
    r"""Return per-example multi-scale Haar reconstruction components.

    For each pyramid level ``s``, this implements

    ``alpha[s] * mean(abs(LL_s(error))) + beta[s] * sum_b
    mean(abs(b_s(error)))``, where ``b`` is ``LH``, ``HL``, or ``HH`` and
    ``error = prediction - target``.  Transforming the error is exactly
    equivalent to transforming prediction and target separately because the
    Haar transform is linear.

    Each band is reduced over channel and spatial dimensions independently
    for each example.  This resolution-independent normalization keeps scale
    weights interpretable; the three detail-band means are summed, matching
    the formula rather than averaged.

    ``input_scale`` is applied to ``prediction - target`` after promotion to
    the loss compute dtype.  The pixel trainer uses ``0.5`` to express its
    nominal ``[-1, 1]`` RGB error in an unclamped affine ``[0, 1]`` scale.
    """
    _validate_levels(levels)
    if prediction.shape != target.shape:
        raise ValueError(
            "Wavelet-loss prediction and target shapes must match: "
            f"{tuple(prediction.shape)} != {tuple(target.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError(
            "Wavelet loss expects BCHW tensors, got shape "
            f"{tuple(prediction.shape)}"
        )
    if prediction.device != target.device:
        raise ValueError("Wavelet-loss prediction and target must share a device")
    if not torch.is_floating_point(prediction) or not torch.is_floating_point(
        target
    ):
        raise TypeError("Wavelet loss expects floating-point tensors")
    if not math.isfinite(input_scale) or input_scale <= 0.0:
        raise ValueError("input_scale must be finite and positive")

    lowpass_weights = _expand_level_weights(
        lowpass_weights,
        levels,
        "lowpass_weights",
    )
    detail_weights = _expand_level_weights(
        detail_weights,
        levels,
        "detail_weights",
    )

    compute_dtype = _loss_compute_dtype(prediction, target)
    # TensorIterator promotes ``target`` inside the subtraction, avoiding a
    # separate full-resolution target-cast allocation under AMP. Applying the
    # positive input scale after L1 reduction is identical by Haar linearity.
    current_error = prediction.to(compute_dtype) - target
    lowpass_per_example = current_error.new_zeros(current_error.shape[0])
    detail_per_example = current_error.new_zeros(current_error.shape[0])

    for lowpass_weight, detail_weight in zip(
        lowpass_weights,
        detail_weights,
    ):
        coefficients = _haar_dwt2_coefficients(
            current_error,
            padding_mode=padding_mode,
        )
        # Reduce all four equally-sized bands together. This replaces four
        # abs/reduction paths with one while retaining one mean per band. The
        # three detail means are still summed, not averaged.
        band_errors = coefficients.abs().mean(dim=(1, 3, 4))
        lowpass_error = band_errors[:, 0]
        detail_error = band_errors[:, 1:].sum(dim=1)
        lowpass_per_example = (
            lowpass_per_example + lowpass_weight * lowpass_error
        )
        detail_per_example = (
            detail_per_example + detail_weight * detail_error
        )
        current_error = coefficients[:, :, 0]

    return WaveletLossComponents(
        lowpass=input_scale * lowpass_per_example,
        detail=input_scale * detail_per_example,
    )


def multiscale_haar_wavelet_mean_components(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    levels: int = 3,
    lowpass_weights: float | Sequence[float] = 1.0,
    detail_weights: float | Sequence[float] = 1.0,
    sample_weights: torch.Tensor | None = None,
    validate_sample_weights: bool = True,
    padding_mode: str = "error",
    input_scale: float = 1.0,
) -> WaveletLossComponents:
    """Return batch-mean components through the fast training reduction path.

    Positive per-example ``sample_weights`` are folded into the image error
    before the linear Haar transform.  L1 homogeneity makes this exactly the
    batch mean of the weighted per-example objective, while scalar reductions
    use the GPU much more efficiently than one large reduction per example and
    band.  This function is intended for equal-sized DDP training batches.
    """
    _validate_levels(levels)
    if prediction.shape != target.shape:
        raise ValueError(
            "Wavelet-loss prediction and target shapes must match: "
            f"{tuple(prediction.shape)} != {tuple(target.shape)}"
        )
    if prediction.ndim != 4:
        raise ValueError(
            "Wavelet loss expects BCHW tensors, got shape "
            f"{tuple(prediction.shape)}"
        )
    if prediction.device != target.device:
        raise ValueError("Wavelet-loss prediction and target must share a device")
    if not torch.is_floating_point(prediction) or not torch.is_floating_point(
        target
    ):
        raise TypeError("Wavelet loss expects floating-point tensors")
    if not math.isfinite(input_scale) or input_scale <= 0.0:
        raise ValueError("input_scale must be finite and positive")

    lowpass_weights = _expand_level_weights(
        lowpass_weights,
        levels,
        "lowpass_weights",
    )
    detail_weights = _expand_level_weights(
        detail_weights,
        levels,
        "detail_weights",
    )
    compute_dtype = _loss_compute_dtype(prediction, target)
    current_error = prediction.to(compute_dtype) - target
    if sample_weights is not None:
        if sample_weights.numel() != current_error.shape[0]:
            raise ValueError(
                "sample_weights must contain one value per example, got "
                f"{sample_weights.numel()} for batch {current_error.shape[0]}"
            )
        sample_weights = sample_weights.detach().reshape(-1).to(current_error)
        if validate_sample_weights:
            if not torch.isfinite(sample_weights).all():
                raise ValueError("sample_weights must be finite")
            if (sample_weights < 0.0).any():
                raise ValueError("sample_weights must be nonnegative")
        current_error = current_error * sample_weights.view(-1, 1, 1, 1)

    lowpass = current_error.new_zeros(())
    detail = current_error.new_zeros(())
    for lowpass_weight, detail_weight in zip(
        lowpass_weights,
        detail_weights,
    ):
        coefficients = _haar_dwt2_coefficients(
            current_error,
            padding_mode=padding_mode,
        )
        ll = coefficients[:, :, 0]
        if lowpass_weight > 0.0:
            lowpass = lowpass + lowpass_weight * ll.abs().mean()
        if detail_weight > 0.0:
            # All three bands have the same number of elements, so three
            # times their joint mean equals the sum of their separate means.
            detail = (
                detail
                + 3.0
                * detail_weight
                * coefficients[:, :, 1:].abs().mean()
            )
        current_error = ll

    return WaveletLossComponents(
        lowpass=input_scale * lowpass,
        detail=input_scale * detail,
    )


def multiscale_haar_wavelet_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    levels: int = 3,
    lowpass_weights: float | Sequence[float] = 1.0,
    detail_weights: float | Sequence[float] = 1.0,
    sample_weights: torch.Tensor | None = None,
    padding_mode: str = "error",
    input_scale: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Reduce the sum of low-pass and detail Haar loss components.

    Optional ``sample_weights`` are applied before the batch reduction and
    are deliberately *not* renormalized by their sum. Thus, with equal local
    batch sizes, DDP's gradient average is the global mean of the same weighted
    per-example objective.
    """
    if reduction not in {"none", "mean", "sum"}:
        raise ValueError("reduction must be 'none', 'mean', or 'sum'")
    components = multiscale_haar_wavelet_components(
        prediction,
        target,
        levels=levels,
        lowpass_weights=lowpass_weights,
        detail_weights=detail_weights,
        padding_mode=padding_mode,
        input_scale=input_scale,
    )
    per_example = components.total

    if sample_weights is not None:
        if sample_weights.numel() != per_example.numel():
            raise ValueError(
                "sample_weights must contain one value per example, got "
                f"{sample_weights.numel()} for batch {per_example.numel()}"
            )
        sample_weights = sample_weights.detach().reshape(-1).to(per_example)
        per_example = per_example * sample_weights

    if reduction == "none":
        return per_example
    if reduction == "sum":
        return per_example.sum()
    return per_example.mean()


def velocity_aware_timestep_weights(
    flow_timesteps: torch.Tensor,
    *,
    gamma: float = 1.0,
    eps: float = 0.02,
    validate_values: bool = True,
) -> torch.Tensor:
    r"""Return VAPA-style weights for this repo's data-directed flow time.

    Here ``x_t = t*x0 + (1-t)*gamma*noise``, so larger ``t`` means cleaner
    states. An L1 x0-space distance acquires the temporal factor
    ``max(1-t, eps)**(-gamma)`` when aligned with the model's velocity-space
    objective. ``gamma=1`` matches the norm order of the signed wavelet L1.
    """
    if flow_timesteps.ndim != 1:
        raise ValueError("flow_timesteps must be a one-dimensional tensor")
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError("velocity-aware gamma must be finite and nonnegative")
    if not math.isfinite(eps) or not 0.0 < eps <= 1.0:
        raise ValueError("velocity-aware eps must lie in (0, 1]")
    timesteps = flow_timesteps.detach().float()
    if validate_values:
        if not torch.isfinite(timesteps).all():
            raise ValueError("flow_timesteps must be finite")
        if (timesteps < 0.0).any() or (timesteps > 1.0).any():
            raise ValueError("flow_timesteps must lie in [0, 1]")
    return (1.0 - timesteps).clamp_min(eps).pow(-gamma)


__all__ = [
    "HaarBands",
    "WaveletLossComponents",
    "haar_dwt2",
    "multiscale_haar_wavelet_components",
    "multiscale_haar_wavelet_mean_components",
    "multiscale_haar_wavelet_loss",
    "velocity_aware_timestep_weights",
]
