"""Fixed multiscale color transfer for an EO refiner's inference output.

This independently implements the mathematical color correction used in the
official StableSR and DiffBIR repositories:
https://github.com/IceClear/StableSR/blob/main/scripts/wavelet_color_fix.py
https://github.com/XPixelGroup/DiffBIR/blob/main/diffbir/utils/common.py

It is not a claim to reproduce GenDR-Pix's undisclosed FixMod implementation.
There are no learned weights, downsampling, or random operations. The registered
EO image before FixMod is the intended color reference; SAR and ground truth
are not inference color references. Both inputs must use the same value range.
The result keeps the fixed image's high frequencies and replaces its low
frequencies with those of the reference (or interpolates by ``strength``).
It is therefore a color correction, not a targeted patch-grid suppression.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import Tensor
from torch.nn import functional as F


def _validate_levels(levels: int) -> int:
    if isinstance(levels, bool) or not isinstance(levels, Integral):
        raise ValueError("levels must be an integer from 1 through 8")
    if not 1 <= levels <= 8:
        raise ValueError("levels must be an integer from 1 through 8")
    return int(levels)


def _validate_image(image: Tensor, name: str) -> None:
    if not isinstance(image, Tensor) or not image.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if image.ndim != 4 or image.shape[1] != 3 or any(size == 0 for size in image.shape):
        raise ValueError(f"{name} must have nonempty RGB BCHW shape")
    if not bool(torch.isfinite(image).all()):
        raise ValueError(f"{name} must contain only finite values")


def _lowpass_fp32(image: Tensor, levels: int) -> Tensor:
    # The separable binomial filter is [1, 2, 1] outer [1, 2, 1] / 16.
    taps = image.new_tensor([0.25, 0.5, 0.25])
    kernel = torch.outer(taps, taps).reshape(1, 1, 3, 3).expand(3, 1, 3, 3)
    for level in range(levels):
        dilation = 1 << level
        padded = F.pad(image, (dilation,) * 4, mode="replicate")
        image = F.conv2d(padded, kernel, dilation=dilation, groups=3)
    return image


def wavelet_lowpass(image: Tensor, *, levels: int = 5) -> Tensor:
    """Return the full-resolution low band as FP32, without clamping.

    Five levels use successive dilation radii 1, 2, 4, 8, and 16 with replicate
    boundary padding. This is an undecimated multiscale filter, not Haar DWT.
    """
    levels = _validate_levels(levels)
    _validate_image(image, "image")
    with torch.autocast(device_type=image.device.type, enabled=False):
        return _lowpass_fp32(image.float(), levels)


def wavelet_color_fix(
    fixed: Tensor,
    reference: Tensor,
    *,
    levels: int = 5,
    strength: float = 1.0,
) -> Tensor:
    """Transfer reference low-frequency color to ``fixed`` in FP32.

    Computes ``fixed + strength * lowpass(reference - fixed)``. Linearity makes
    strength 1 equivalent to ``high(fixed) + low(reference)``. Inputs are never
    modified, and no clamp or value-range conversion is performed. This permits
    either RGB [0, 1] or model [-1, 1] convention when both inputs agree.
    """
    levels = _validate_levels(levels)
    if (isinstance(strength, bool) or not isinstance(strength, Real)
            or not math.isfinite(strength) or not 0.0 <= strength <= 1.0):
        raise ValueError("strength must be finite and between 0 and 1")
    _validate_image(fixed, "fixed")
    _validate_image(reference, "reference")
    if fixed.shape != reference.shape or fixed.device != reference.device:
        raise ValueError("fixed and reference must have the same shape and device")
    with torch.autocast(device_type=fixed.device.type, enabled=False):
        fixed_fp32 = fixed.float()
        if strength == 0:
            return fixed_fp32.clone()
        correction = _lowpass_fp32(reference.float() - fixed_fp32, levels)
        return fixed_fp32 + float(strength) * correction
