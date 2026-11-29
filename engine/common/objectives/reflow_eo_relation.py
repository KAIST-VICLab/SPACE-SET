"""Match SAR and EO patch relations with an optional detached EO target."""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F


_EPS = 1e-8


def sar_eo_relation_loss(
    sar_tokens: Tensor,
    eo_target: Tensor,
    *,
    keep_mask: Tensor | None = None,
    detach_eo: bool = True,
) -> Tensor:
    """Return mean squared disagreement of off-diagonal cosine relations.

    Inputs are spatially corresponding ``[B,N,D]`` representations; channel
    widths may differ. Each token is L2-normalized independently, and all
    ordered pairs of distinct positions contribute equally within each image.
    There is no token sampling, spatial centering, or learnable projection.

    By default EO is detached and gradients reach SAR only. ``detach_eo=False``
    keeps both gradient paths with exactly the same scalar loss and scale.
    Computation and the returned scalar are float32, including inside an outer
    autocast context.
    Optional binary ``keep_mask[B]`` excludes CFG-dropped images while keeping
    the ORIGINAL batch size as the denominator. If every image is dropped,
    the result remains a differentiable zero connected to every active input.
    """
    if type(detach_eo) is not bool:
        raise TypeError("detach_eo must be a boolean")
    if not isinstance(sar_tokens, Tensor) or not isinstance(eo_target, Tensor):
        raise TypeError("SAR and EO representations must be tensors")
    if sar_tokens.ndim != 3 or eo_target.ndim != 3:
        raise ValueError("SAR and EO representations must have shape [B,N,D]")
    batch, tokens, channels = sar_tokens.shape
    if batch < 1 or tokens < 2 or channels < 1 or eo_target.shape[2] < 1:
        raise ValueError("Relation loss requires B>=1, N>=2, and positive channel dimensions")
    if sar_tokens.shape[:2] != eo_target.shape[:2]:
        raise ValueError("SAR and EO representations must have matching batch and token counts")
    if not sar_tokens.is_floating_point() or not eo_target.is_floating_point():
        raise TypeError("SAR and EO representations must be floating-point tensors")
    if sar_tokens.device != eo_target.device:
        raise ValueError("SAR and EO representations must be on the same device")

    mask = None
    if keep_mask is not None:
        if not isinstance(keep_mask, Tensor):
            raise TypeError("keep_mask must be a tensor with shape [B]")
        if keep_mask.ndim != 1 or keep_mask.shape[0] != batch:
            raise ValueError("keep_mask must have shape [B]")
        if keep_mask.is_complex():
            raise TypeError("keep_mask must contain real 0/1 or boolean values")
        mask = keep_mask.detach().to(device=sar_tokens.device)
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("keep_mask must contain only 0/1 or boolean values")

    with torch.autocast(device_type=sar_tokens.device.type, enabled=False):
        sar = F.normalize(sar_tokens.float(), dim=-1, eps=_EPS)
        eo = F.normalize((eo_target.detach() if detach_eo else eo_target).float(), dim=-1, eps=_EPS)
        sar_relation = sar @ sar.transpose(1, 2)
        eo_relation = eo @ eo.transpose(1, 2)
        squared_error = (sar_relation - eo_relation).square()
        diagonal = torch.eye(tokens, dtype=torch.bool, device=sar_tokens.device)
        per_sample = squared_error.masked_fill(diagonal, 0.0).sum(dim=(1, 2))
        per_sample = per_sample / (tokens * (tokens - 1))
        if mask is not None:
            per_sample = per_sample * mask.to(dtype=per_sample.dtype)
        return per_sample.mean()


__all__ = ["sar_eo_relation_loss"]
