"""Differentiable spatial CKA penalty between EO and SAR REPA projections."""
from __future__ import annotations

from numbers import Integral

import torch
from torch import Tensor
from torch.nn import functional as F


_EPS = 1e-8


def repa_decoupling_loss(
    eo_projection: Tensor,
    sar_projection: Tensor,
    *,
    keep_mask: Tensor | None = None,
    max_tokens: int | None = 256,
) -> Tensor:
    """Penalize per-image linear CKA of spatial EO/SAR representations.

    Inputs are matching ``[B,N,D]`` token grids; their channel widths may differ.
    Each token is L2-normalized, then tokens are centered across spatial positions
    separately for each image/branch. The penalty is the Frobenius cosine of the
    resulting spatial Gram matrices, i.e. linear CKA itself, NOT ``1 - CKA``.
    Minimizing it discourages matching spatial Gram structure. Both branches
    remain differentiable; neither is detached.

    At most ``max_tokens`` matching positions are selected with deterministic,
    evenly spaced rounded indices before spatial centering. ``None`` disables
    this approximation. No random-number generator is used. All computation is
    float32 with autocast disabled; the returned scalar is float32.

    A centered Gram norm at or below 1e-8 is treated as degenerate and contributes
    a differentiable zero. CFG-dropped samples also contribute zero, retaining
    the ORIGINAL batch size as the denominator, including when all are dropped.
    This is the ordinary biased CKA statistic, not an unbiased HSIC estimator;
    a low value alone does not establish semantic modality separation.
    """
    if not isinstance(eo_projection, Tensor) or not isinstance(sar_projection, Tensor):
        raise TypeError("EO and SAR projections must be tensors")
    if eo_projection.ndim != 3 or sar_projection.ndim != 3:
        raise ValueError("EO and SAR projections must have shape [B,N,D]")
    batch, tokens, eo_channels = eo_projection.shape
    if batch < 1 or tokens < 2 or eo_channels < 1 or sar_projection.shape[2] < 1:
        raise ValueError("CKA requires B>=1, N>=2, and positive channel dimensions")
    if eo_projection.shape[:2] != sar_projection.shape[:2]:
        raise ValueError("EO and SAR projections must have matching batch and token counts")
    if not eo_projection.is_floating_point() or not sar_projection.is_floating_point():
        raise TypeError("EO and SAR projections must be floating-point tensors")
    if eo_projection.device != sar_projection.device:
        raise ValueError("EO and SAR projections must be on the same device")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, Integral):
            raise TypeError("max_tokens must be an integer >=2 or None")
        if max_tokens < 2:
            raise ValueError("max_tokens must be >=2 or None")
        max_tokens = int(max_tokens)

    mask = None
    if keep_mask is not None:
        if not isinstance(keep_mask, Tensor):
            raise TypeError("keep_mask must be a tensor with shape [B]")
        if keep_mask.ndim != 1 or keep_mask.shape[0] != batch:
            raise ValueError("keep_mask must have shape [B]")
        mask = keep_mask.detach().to(device=eo_projection.device)
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("keep_mask must contain only 0/1 or boolean values")

    with torch.autocast(device_type=eo_projection.device.type, enabled=False):
        eo = eo_projection.float()
        sar = sar_projection.float()
        if max_tokens is not None and tokens > max_tokens:
            positions = torch.linspace(
                0, tokens - 1, steps=max_tokens, device=eo.device, dtype=torch.float32
            ).round().to(torch.long)
            eo = eo.index_select(1, positions)
            sar = sar.index_select(1, positions)

        eo = F.normalize(eo, dim=-1, eps=_EPS)
        sar = F.normalize(sar, dim=-1, eps=_EPS)
        eo = eo - eo.mean(dim=1, keepdim=True)
        sar = sar - sar.mean(dim=1, keepdim=True)
        eo_gram = eo @ eo.transpose(1, 2)
        sar_gram = sar @ sar.transpose(1, 2)
        eo_norm = torch.linalg.vector_norm(eo_gram, dim=(1, 2))
        sar_norm = torch.linalg.vector_norm(sar_gram, dim=(1, 2))
        numerator = (eo_gram * sar_gram).sum(dim=(1, 2))
        denominator = eo_norm.clamp_min(_EPS) * sar_norm.clamp_min(_EPS)
        per_sample = (numerator / denominator).clamp(0.0, 1.0)
        nondegenerate = (eo_norm > _EPS) & (sar_norm > _EPS)
        per_sample = per_sample * nondegenerate.to(dtype=per_sample.dtype)
        if mask is not None:
            per_sample = per_sample * mask.to(dtype=per_sample.dtype)
        return per_sample.mean()


__all__ = ["repa_decoupling_loss"]
