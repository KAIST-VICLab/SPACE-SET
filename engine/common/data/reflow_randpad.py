"""Paired random reflection padding for a SAR-conditioned discriminator."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def paired_randpad(
    sar: Tensor,
    real: Tensor,
    fake: Tensor,
    *,
    period: int = 8,
    offsets: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Apply the same randomly shifted reflection padding to each paired sample.

    Each input is BCHW. SAR may have a different channel count from EO, but
    all inputs must share batch size, spatial dimensions, and device. The
    output spatial size is always ``(H + period, W + period)``. For each
    sample, left and top padding are independently uniform in
    ``[0, period - 1]``; right and bottom padding fill the remainder to
    ``period``. This covers every phase of a stride-``period`` discriminator.

    ``offsets`` optionally supplies an integer tensor of shape ``(B, 2)``
    ordered ``(left, top)`` for deterministic reuse or testing. When omitted,
    offsets are sampled using ``generator`` (the default CPU RNG otherwise).
    Padding preserves autograd for all inputs. The caller must detach fake
    EO specifically when calculating the discriminator update.
    """

    if isinstance(period, bool) or not isinstance(period, int) or period < 1:
        raise ValueError("period must be a positive integer")
    for name, value in (("sar", sar), ("real", real), ("fake", fake)):
        if not isinstance(value, Tensor) or value.ndim != 4:
            raise ValueError(f"{name} must be a BCHW tensor")
        if value.shape[0] < 1 or value.shape[1] < 1:
            raise ValueError(f"{name} must have a nonempty batch and channels")
        if value.shape[0] != sar.shape[0] or value.shape[-2:] != sar.shape[-2:]:
            raise ValueError("sar, real, and fake must share batch and spatial dimensions")
        if value.device != sar.device:
            raise ValueError("sar, real, and fake must be on the same device")
    if real.shape[1] != fake.shape[1]:
        raise ValueError("real and fake EO must have the same channel count")
    if min(sar.shape[-2:]) <= period:
        raise ValueError("input height and width must exceed period for reflection padding")

    batch_size = sar.shape[0]
    if offsets is None:
        # F.pad takes Python padding sizes. Sampling on CPU by default avoids
        # a device synchronization for every image in a CUDA training batch.
        sampling_device = generator.device if generator is not None else "cpu"
        offsets = torch.randint(
            period, (batch_size, 2), generator=generator, device=sampling_device
        )
    elif generator is not None:
        raise ValueError("supply either offsets or generator, not both")
    if not isinstance(offsets, Tensor) or offsets.shape != (batch_size, 2):
        raise ValueError("offsets must be an integer tensor with shape (B, 2)")
    if offsets.dtype not in (
        torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64
    ):
        raise ValueError("offsets must have an integer dtype")
    offsets_cpu = offsets.detach().to(device="cpu", dtype=torch.long)
    if bool(((offsets_cpu < 0) | (offsets_cpu >= period)).any()):
        raise ValueError("each left/top offset must be in [0, period)")
    pads = [
        (left, period - left, top, period - top)
        for left, top in offsets_cpu.tolist()
    ]

    def pad_batch(value: Tensor) -> Tensor:
        return torch.stack(
            [F.pad(sample, pad, mode="reflect") for sample, pad in zip(value, pads)]
        )

    return pad_batch(sar), pad_batch(real), pad_batch(fake)
