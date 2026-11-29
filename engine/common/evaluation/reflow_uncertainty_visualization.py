"""CPU rendering of validation uncertainty with fixed or per-image color scales.

The U-Know head predicts variance, not a confidence probability.  Its direct
prediction-gradient multiplier is q**(beta - 1); the displayed confidence map
averages that multiplier over RGB channels.  These maps describe the conditional
head at the reported denoiser evaluation, not uncertainty of the CFG combination.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import Tensor


# Standard 256-entry viridis palette, embedded to avoid a Matplotlib runtime
# dependency in the training environment.
_VIRIDIS_RGB = np.frombuffer(
    bytes.fromhex(
        "44015444025544035745055845065a45085b46095c460b5e460c5f460e61470f62471163471265471466471567471669"
        "47186a48196b481a6c481c6e481d6f481e70482071482172482273482374472575472676472777472878472a79472b7a"
        "472c7b462d7c462f7c46307d46317e45327f45347f453580453681443781443982433a83433b83433c84423d84423e85"
        "4240854141864142864043874044873f45873f47883e48883e49893d4a893d4b893d4c893c4d8a3c4e8a3b508a3b518a"
        "3a528b3a538b39548b39558b38568b38578c37588c37598c365a8c365b8c355c8c355d8c345e8d345f8d33608d33618d"
        "32628d32638d31648d31658d31668d30678d30688d2f698d2f6a8d2e6b8e2e6c8e2e6d8e2d6e8e2d6f8e2c708e2c718e"
        "2c728e2b738e2b748e2a758e2a768e2a778e29788e29798e287a8e287a8e287b8e277c8e277d8e277e8e267f8e26808e"
        "26818e25828e25838d24848d24858d24868d23878d23888d23898d22898d228a8d228b8d218c8d218d8c218e8c208f8c"
        "20908c20918c1f928c1f938b1f948b1f958b1f968b1e978a1e988a1e998a1e998a1e9a891e9b891e9c891e9d881e9e88"
        "1e9f881ea0871fa1871fa2861fa38620a48520a58521a68521a78422a78423a88323a98224aa8225ab8126ac8127ad80"
        "28ae7f29af7f2ab07e2bb17d2cb17d2eb27c2fb37b30b47a32b57a33b67935b77836b87738b97639b9763bba753dbb74"
        "3ebc7340bd7242be7144be7045bf6f47c06e49c16d4bc26c4dc26b4fc36951c46853c56755c66657c66559c7645bc862"
        "5ec96160c96062ca5f64cb5d67cc5c69cc5b6bcd596dce5870ce5672cf5574d05477d05279d1517cd24f7ed24e81d34c"
        "83d34b86d44988d5478bd5468dd64490d64392d74195d73f97d83e9ad83c9dd93a9fd938a2da37a5da35a7db33aadb32"
        "addc30afdc2eb2dd2cb5dd2bb7dd29bade27bdde26bfdf24c2df22c5df21c7e01fcae01ecde01dcfe11cd2e11bd4e11a"
        "d7e219dae218dce218dfe318e1e318e4e318e7e419e9e419ece41aeee51bf1e51cf3e51ef6e61ff8e621fae622fde724"
    ),
    dtype=np.uint8,
).reshape(256, 3)


def _variant_name(variant: str) -> str:
    variant = str(variant).lower()
    if variant == "uknow_beta_nll":
        return "uknow"
    if variant in ("legacy", "confidence"):
        return "cdiff"
    if variant not in ("uknow", "cdiff"):
        raise ValueError("variant must be 'uknow' or 'cdiff'")
    return variant


def uncertainty_scalar_maps(
    values: Tensor, *, variant: str, beta: float = 0.5
) -> dict[str, Tensor]:
    """Return detached CPU FP32 HW maps without normalization or clipping.

    ``values`` is one positive CHW head output: RGB variance for U-Know, or
    one-channel confidence for C-Diff.  Channel averaging happens *after* the
    power transformation, matching the per-channel beta-NLL gradient weights.
    Raw per-channel values should also be stored by callers for numeric analysis.
    """
    variant = _variant_name(variant)
    if not isinstance(values, Tensor) or not values.is_floating_point():
        raise TypeError("values must be a floating-point tensor")
    channels = 3 if variant == "uknow" else 1
    if values.ndim != 3 or values.shape[0] != channels or min(values.shape) < 1:
        raise ValueError(f"{variant} values must have nonempty {channels}HW shape")
    q = values.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(q).all() or not (q > 0).all():
        raise ValueError("values must be finite and positive in FP32")
    if (
        isinstance(beta, bool)
        or not isinstance(beta, Real)
        or not math.isfinite(float(beta))
        or beta < 0
    ):
        raise ValueError("beta must be a finite nonnegative real number")
    if variant == "cdiff":
        return {"confidence": q.mean(dim=0)}
    confidence = q.pow(float(beta) - 1).mean(dim=0)
    if not torch.isfinite(confidence).all():
        raise ValueError("confidence multiplier is not finite in FP32")
    return {"confidence": confidence, "variance": q.mean(dim=0)}


def _positive_display_scale(values: Tensor) -> np.ndarray:
    """Map [0, infinity) to [0, 1], preserving cross-image comparability."""
    # Float64 prevents overflow in 1 + z for extreme finite FP32 head outputs.
    array = values.detach().cpu().numpy().astype(np.float64)
    return array / (1.0 + array)


def _minmax_display_scale(values: Tensor) -> np.ndarray:
    """Normalize one scalar HW map for display only; constant maps become zero."""
    array = values.detach().cpu().numpy().astype(np.float64)
    minimum, maximum = array.min(), array.max()
    if maximum == minimum:
        return np.zeros_like(array)
    return (array - minimum) / (maximum - minimum)


def _heatmap_image(display_values: np.ndarray) -> Image.Image:
    indices = np.minimum((display_values * 256).astype(np.int64), 255)
    colors = _VIRIDIS_RGB[indices]
    return Image.fromarray(colors, mode="RGB")


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _rgb_image(value: Tensor, name: str) -> Image.Image:
    if not isinstance(value, Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if value.ndim != 3 or value.shape[0] != 3 or min(value.shape) < 1:
        raise ValueError(f"{name} must have nonempty 3HW shape")
    rgb = value.detach().to(device="cpu", dtype=torch.float32)
    if not torch.isfinite(rgb).all():
        raise ValueError(f"{name} must contain finite values")
    array = ((rgb * 0.5 + 0.5).clamp(0, 1) * 255).round().byte()
    return Image.fromarray(array.permute(1, 2, 0).numpy(), mode="RGB")


def _draw_colorbar(
    canvas: Image.Image,
    draw: ImageDraw.ImageDraw,
    left: int,
    top: int,
    width: int,
    *,
    raw_range: tuple[float, float] | None = None,
) -> None:
    bar_left, bar_width = left + 12, width - 24
    gradient = np.linspace(0, 1, bar_width, dtype=np.float64)[None, :]
    ticks = ((0.0, "0"), (0.5, "1"), (0.75, "3"), (1.0, "inf"))
    if raw_range is not None:
        minimum, maximum = raw_range
        if maximum == minimum:
            gradient = np.zeros_like(gradient)
            ticks = ((0.0, f"{minimum:.4g}"),)
        else:
            ticks = tuple(
                (fraction, f"{minimum + fraction * (maximum - minimum):.4g}")
                for fraction in (0.0, 0.5, 1.0)
            )
    bar = _heatmap_image(np.repeat(gradient, 10, axis=0))
    canvas.paste(bar, (bar_left, top))
    font = _font(12)
    for fraction, label in ticks:
        x = bar_left + round(fraction * (bar_width - 1))
        draw.line((x, top + 10, x, top + 13), fill="black")
        bounds = draw.textbbox((0, 0), label, font=font)
        text_width = bounds[2] - bounds[0]
        text_x = min(max(x - text_width // 2, bar_left), bar_left + bar_width - text_width)
        draw.text((text_x, top + 15), label, fill="black", font=font)


def render_uncertainty_panel(
    sar: Tensor,
    gt: Tensor,
    generated: Tensor,
    values: Tensor,
    *,
    variant: str,
    timestep: float,
    effective_guidance_scale: float,
    beta: float = 0.5,
    normalization: str = "fixed",
) -> Tensor:
    """Render one SAR/GT/generated/confidence[/variance] validation panel.

    Images are CHW RGB in [-1, 1].  Returned tensor is CPU CHW float32 in [0, 1]
    with PIL annotations.  ``fixed`` uses comparable z/(1+z) display compression.
    ``minmax`` rescales each scalar map separately using its own image extrema,
    after channel reduction. Constant maps become zero. Min-max colors reveal
    spatial patterns but cannot compare absolute values across images. Neither
    mode changes input values or the raw scalar maps.
    ``timestep`` and ``effective_guidance_scale`` describe the last denoiser
    evaluation used by the sampler, including a possible inactive CFG interval.
    """
    variant = _variant_name(variant)
    if normalization not in ("fixed", "minmax"):
        raise ValueError("normalization must be 'fixed' or 'minmax'")
    for name, value in (
        ("timestep", timestep),
        ("effective_guidance_scale", effective_guidance_scale),
    ):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite real number")
    maps = uncertainty_scalar_maps(values, variant=variant, beta=beta)
    images = [
        _rgb_image(sar, "sar"),
        _rgb_image(gt, "gt"),
        _rgb_image(generated, "generated"),
    ]
    native_size = images[0].size
    if any(image.size != native_size for image in images[1:]):
        raise ValueError("sar, gt, and generated must have matching image dimensions")
    if tuple(maps["confidence"].shape) != (native_size[1], native_size[0]):
        raise ValueError("uncertainty maps must match the image dimensions")
    names = ["SAR", "GT EO", "Generated EO", "Confidence"]
    display_scale = _positive_display_scale if normalization == "fixed" else _minmax_display_scale
    images.append(_heatmap_image(display_scale(maps["confidence"])))
    if variant == "uknow":
        names.append("Variance")
        images.append(_heatmap_image(display_scale(maps["variance"])))

    cell_width = max(native_size[0], 256)
    image_height = max(1, round(native_size[1] * cell_width / native_size[0]))
    header_height, title_height, footer_height = 64, 32, 112
    image_top = header_height + title_height
    footer_top = image_top + image_height
    canvas = Image.new("RGB", (cell_width * len(images), footer_top + footer_height), "white")
    draw = ImageDraw.Draw(canvas)
    body_font, title_font = _font(14), _font(18)
    draw.text(
        (8, 8),
        f"Conditional head at last denoiser evaluation: t={float(timestep):.6f}",
        fill="black",
        font=title_font,
    )
    draw.text(
        (8, 35),
        f"Final-step CFG={float(effective_guidance_scale):.4g}. "
        "Head: conditional branch only, without CFG mixing.",
        fill="black",
        font=body_font,
    )
    for index, (name, image) in enumerate(zip(names, images)):
        left = index * cell_width
        draw.text((left + 8, header_height + 6), name, fill="black", font=title_font)
        if image.size != (cell_width, image_height):
            # Keep a head pixel's color unchanged when small diagnostics are enlarged.
            image = image.resize((cell_width, image_height), resample=Image.Resampling.NEAREST)
        canvas.paste(image, (left, image_top))
        if index < 3:
            continue
        if name == "Confidence":
            definition = f"mean(q^(beta-1)), beta={float(beta):g}" if variant == "uknow" else "Predicted confidence c"
            direction = "Higher = stronger direct loss weight" if variant == "uknow" else "Higher = more predicted confidence"
        else:
            definition = "mean(q) over RGB channels"
            direction = "Higher = more predicted uncertainty"
        small_font = _font(12)
        draw.text((left + 8, footer_top + 6), definition, fill="black", font=small_font)
        draw.text((left + 8, footer_top + 24), direction, fill="black", font=small_font)
        raw_range = None
        if normalization == "minmax":
            scalar_map = maps[name.lower()]
            raw_range = (float(scalar_map.min()), float(scalar_map.max()))
        _draw_colorbar(canvas, draw, left, footer_top + 48, cell_width, raw_range=raw_range)
    scale_description = (
        "Fixed color scale: z/(1+z); ticks show raw values. Confidence is not a calibrated probability."
        if normalization == "fixed"
        else "Per-image min-max, separately per map: pattern only; colors are not comparable across images. Ticks: raw values."
    )
    draw.text(
        (8, footer_top + 92),
        scale_description,
        fill="black",
        font=body_font,
    )
    array = np.array(canvas, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(255)


__all__ = ["uncertainty_scalar_maps", "render_uncertainty_panel"]
