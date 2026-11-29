"""Local GT-relative excess-power supervision at periodic FFT harmonics.

All nonoverlapping square crops contribute equally.  Each RGB channel is
linearly detrended, tapered with a symmetric Hann window, and transformed with
an orthonormal FFT.  Only power above the detached GT at nonzero harmonic bands
is penalized.  This is an experimental companion to the existing MFS loss.
"""

from __future__ import annotations

import math
from numbers import Real

import torch
from torch import Tensor


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def build_peak_mask(
    height: int,
    width: int,
    *,
    period: int = 16,
    band_half_width: int = 1,
    device: torch.device | str | None = None,
) -> Tensor:
    """Return the union of nonzero row/column harmonic bands, without FFT shift.

    ``period`` is in spatial pixels and ``band_half_width`` in FFT bins.  Band
    endpoints are inclusive.  Distances wrap periodically, making the mask
    symmetric under frequency negation.  The zero-centered row and column
    bands are omitted individually *before* taking their union: a pure-axis
    peak such as (0, W/period) is still selected by its nonzero column band.

    Dimensions must be divisible by period, period must be at least two, and
    full band width must be strictly smaller than both harmonic spacings.
    """

    height = _positive_integer(height, "height")
    width = _positive_integer(width, "width")
    period = _positive_integer(period, "period")
    if period < 2:
        raise ValueError("period must be at least 2 to have nonzero harmonics")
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
            f"FFT dimensions {(height, width)} must be divisible by period {period}"
        )
    row_spacing, column_spacing = height // period, width // period
    full_band_width = 2 * band_half_width + 1
    if full_band_width >= min(row_spacing, column_spacing):
        raise ValueError(
            "Peak band width must be smaller than harmonic spacing in both "
            f"dimensions: width={full_band_width}, "
            f"spacing={(row_spacing, column_spacing)}"
        )

    def nonzero_bands(size: int, spacing: int) -> Tensor:
        bins = torch.arange(size, device=device)
        remainder = bins % spacing
        distance_to_harmonic = torch.minimum(remainder, spacing - remainder)
        distance_to_zero = torch.minimum(bins, size - bins)
        return (distance_to_harmonic <= band_half_width) & (
            distance_to_zero > band_half_width
        )

    return nonzero_bands(height, row_spacing)[:, None] | nonzero_bands(
        width, column_spacing
    )[None, :]


def peak_log_power_excess_per_sample(
    prediction: Tensor,
    target: Tensor,
    *,
    period: int = 16,
    crop_size: int = 128,
    band_half_width: int = 1,
    eps: float = 1e-6,
    margin: float = 0.0,
) -> Tensor:
    """Return one float32 local harmonic excess loss per original RGB image.

    Inputs must be matching nonempty floating BCHW RGB tensors on one device,
    in the same image range.  H and W must each be divisible by ``crop_size``;
    every square tile is included, with no resizing, padding, or clamping.

    Per tile/channel, subtract the least-squares plane (mean plus centered
    horizontal/vertical linear components), multiply by a separable symmetric
    Hann window, then compute float32 orthonormal FFT power P.  The loss is
    mean(ReLU(log(P_prediction + eps) - log(P_GT + eps) - margin)) over selected
    bins, RGB channels, and tiles.  Margin is nonnegative, in natural-log-power
    units.  Window power is not renormalized.  GT is detached, and autocast is
    disabled for preprocessing, FFTs, and reduction.  Batch/time reduction,
    warmup, and the outer loss weight belong to the caller.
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
    crop_size = _positive_integer(crop_size, "crop_size")
    batch, channels, height, width = prediction.shape
    if height % crop_size or width % crop_size:
        raise ValueError(
            f"Image dimensions {(height, width)} must be divisible by "
            f"crop_size {crop_size}; all square tiles must fit exactly"
        )
    for value, name, minimum_inclusive in (
        (eps, "eps", False),
        (margin, "margin", True),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or (value < 0 if minimum_inclusive else value <= 0)
        ):
            bound = "nonnegative" if minimum_inclusive else "positive"
            raise ValueError(f"{name} must be finite and {bound}, got {value!r}")

    mask = build_peak_mask(
        crop_size,
        crop_size,
        period=period,
        band_half_width=band_half_width,
        device=prediction.device,
    )
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        coordinates = torch.linspace(
            -1, 1, crop_size, device=prediction.device, dtype=torch.float32
        )
        # Recenter explicitly to preserve orthogonality in float32 arithmetic.
        coordinates = coordinates - coordinates.mean()
        x, y = coordinates[None, :], coordinates[:, None]
        coordinate_power = coordinates.square().mean()
        taper = torch.hann_window(
            crop_size,
            periodic=False,
            device=prediction.device,
            dtype=torch.float32,
        )
        window = taper[:, None] * taper[None, :]

        def selected_power(images: Tensor) -> Tensor:
            # B,C,tile_y,pixel_y,tile_x,pixel_x -> B,tile,C,pixel_y,pixel_x.
            tiles = (
                images.float()
                .reshape(
                    batch,
                    channels,
                    height // crop_size,
                    crop_size,
                    width // crop_size,
                    crop_size,
                )
                .permute(0, 2, 4, 1, 3, 5)
                .reshape(batch, -1, channels, crop_size, crop_size)
            )
            centered = tiles - tiles.mean(dim=(-2, -1), keepdim=True)
            x_slope = (centered * x).mean(dim=(-2, -1), keepdim=True)
            y_slope = (centered * y).mean(dim=(-2, -1), keepdim=True)
            detrended = centered - (x_slope * x + y_slope * y) / coordinate_power
            spectrum = torch.fft.fft2(
                detrended * window, dim=(-2, -1), norm="ortho"
            )[..., mask]
            return spectrum.real.square() + spectrum.imag.square()

        prediction_power = selected_power(prediction)
        target_power = selected_power(target.detach())
        excess = (
            (prediction_power + eps).log() - (target_power + eps).log() - margin
        ).relu()
        return excess.mean(dim=(1, 2, 3))
