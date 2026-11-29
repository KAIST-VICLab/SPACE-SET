"""Masked Fourier amplitude supervision for periodic optical-image artifacts.

The FFT is taken over the full, unpadded image.  For a spatial patch period P,
the mask selects the union of horizontal and vertical frequency bands centered
on multiples of H/P and W/P in the unshifted spectrum, including DC and the
frequency axes.  Bands wrap around the spectrum and include both endpoints.

The default half-width of one bin gives three-bin-wide bands.  This is an
explicit experiment setting, not a claim about the original paper's band width.
There is no resizing, windowing, clamping, phase loss, or logarithmic transform.
"""

from __future__ import annotations

import torch
from torch import Tensor


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def build_mfs_mask(
    height: int,
    width: int,
    *,
    period: int = 16,
    band_half_width: int = 1,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return an HxW boolean mask of periodic horizontal/vertical FFT bands.

    ``period`` is measured in image pixels, while ``band_half_width`` is
    measured in FFT bins.  Image dimensions must be divisible by the period so
    every harmonic lands exactly on a bin.  The band width must remain smaller
    than the harmonic spacing in each dimension, leaving unselected bins.
    """

    height = _positive_integer(height, "height")
    width = _positive_integer(width, "width")
    period = _positive_integer(period, "period")
    if (
        isinstance(band_half_width, bool)
        or not isinstance(band_half_width, int)
        or band_half_width < 0
    ):
        raise ValueError(
            "band_half_width must be a nonnegative integer, "
            f"got {band_half_width!r}"
        )
    if height % period or width % period:
        raise ValueError(
            f"Image dimensions {(height, width)} must be divisible by period {period}"
        )

    row_spacing, column_spacing = height // period, width // period
    if 2 * band_half_width + 1 >= min(row_spacing, column_spacing):
        raise ValueError(
            "MFS band width must be smaller than harmonic spacing in both "
            f"dimensions: width={2 * band_half_width + 1}, "
            f"spacing={(row_spacing, column_spacing)}"
        )

    row_remainder = torch.arange(height, device=device) % row_spacing
    column_remainder = torch.arange(width, device=device) % column_spacing
    row_distance = torch.minimum(row_remainder, row_spacing - row_remainder)
    column_distance = torch.minimum(
        column_remainder, column_spacing - column_remainder
    )
    return (row_distance[:, None] <= band_half_width) | (
        column_distance[None, :] <= band_half_width
    )


def masked_fourier_amplitude_loss_per_sample(
    prediction: Tensor,
    target: Tensor,
    *,
    period: int = 16,
    band_half_width: int = 1,
) -> Tensor:
    """Return one masked Fourier amplitude L1 loss per RGB image.

    Inputs are matching nonempty BCHW floating tensors in the same image range
    and on the same device.  Orthonormal FFTs and reductions run in float32 even
    under mixed precision, including for non-power-of-two spatial dimensions.
    Each result averages over RGB channels and selected frequency bins only.
    Target images are detached; prediction gradients are preserved.  Time
    gating, batch reduction, loss weighting, and warmup belong to the caller.
    """

    if not isinstance(prediction, Tensor) or not isinstance(target, Tensor):
        raise TypeError("prediction and target must be torch tensors")
    if prediction.ndim != 4 or target.ndim != 4:
        raise ValueError("prediction and target must be BCHW RGB tensors")
    if prediction.shape != target.shape:
        raise ValueError(
            "prediction and target must have matching shapes, "
            f"got {tuple(prediction.shape)} and {tuple(target.shape)}"
        )
    if prediction.shape[1] != 3 or any(size < 1 for size in prediction.shape):
        raise ValueError("prediction and target must be nonempty BCHW RGB tensors")
    if not prediction.is_floating_point() or not target.is_floating_point():
        raise TypeError("prediction and target must have floating-point dtypes")
    if prediction.device != target.device:
        raise ValueError("prediction and target must be on the same device")

    mask = build_mfs_mask(
        prediction.shape[-2],
        prediction.shape[-1],
        period=period,
        band_half_width=band_half_width,
        device=prediction.device,
    )
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction_amplitude = torch.fft.fft2(
            prediction.float(), dim=(-2, -1), norm="ortho"
        ).abs()
        target_amplitude = torch.fft.fft2(
            target.detach().float(), dim=(-2, -1), norm="ortho"
        ).abs()
        amplitude_difference = (prediction_amplitude - target_amplitude).abs()
        return amplitude_difference[..., mask].mean(dim=(1, 2))
