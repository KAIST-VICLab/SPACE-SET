"""PixRestore's detached normalization of a rank-local non-GAN scalar sum."""
from __future__ import annotations

import math

import torch


def pixrestore_non_gan_loss(base_loss, weighted_gan, *, power=.5, eps=.01):
    """Return (backward total, normalized base, detached denominator).

    Apply once AFTER loss coefficients, timestep weights and batch reductions.
    This is not per-term, per-image, gradient-norm or cross-rank normalization.
    PixRestore config/train uses power=.5 and the flow constructor's eps=.01.
    Source: csslc/PixRestore commit909ca06, pixrestore/flow.py:295-297.
    """
    for name, loss in (("base_loss", base_loss), ("weighted_gan", weighted_gan)):
        if not isinstance(loss, torch.Tensor) or loss.ndim != 0 or not loss.is_floating_point():
            raise ValueError(f"{name} must be a floating-point scalar tensor")
    if base_loss.device != weighted_gan.device:
        raise ValueError("Generator loss terms must share a device")
    if (isinstance(power, bool) or not math.isfinite(power) or not 0 <= power <= 1
            or isinstance(eps, bool) or not math.isfinite(eps) or eps <= 0):
        raise ValueError("Use a finite power in [0,1] and positive eps")
    # Keep mixed-precision division stable while retaining float64 for audits.
    base = base_loss.float() if base_loss.dtype in (torch.float16, torch.bfloat16) else base_loss
    denominator = (base.detach() + eps).pow(power)
    normalized = base / denominator
    return normalized + weighted_gan, normalized, denominator
