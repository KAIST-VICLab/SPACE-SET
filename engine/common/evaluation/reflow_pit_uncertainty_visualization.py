"""CPU-only displays of the PiT RGB-shared velocity variance.

Color normalization is diagnostic only: saved numeric maps retain their raw
values. These are conditional denoiser predictions at a reported sampling time,
not calibrated uncertainty of the final CFG-generated EO image.
"""
from __future__ import annotations

import json
import math
from numbers import Real
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch import Tensor

from reflow_uncertainty_visualization import _font, _heatmap_image, _rgb_image


FIXED_LOG10_RANGE = (-6.0, 1.0)
DISPLAY_PERCENTILES = (2.0, 98.0)
MIN_LOG10_SPAN = 1e-5


def _variance_map(values: Tensor) -> Tensor:
    if not isinstance(values, Tensor) or not values.is_floating_point():
        raise TypeError("PiT variance must be a floating-point tensor")
    if values.ndim != 3 or values.shape[0] != 1 or min(values.shape) < 1:
        raise ValueError("PiT variance must have nonempty [1,H,W] shape")
    q = values.detach().to(device="cpu", dtype=torch.float32)[0]
    if not torch.isfinite(q).all() or not (q > 0).all():
        raise ValueError("PiT variance must be finite and positive")
    return q


def normalize_pit_uncertainty_map(values: Tensor, *, normalization="normalized"):
    """Return an HW display array and its exact scale metadata.

    ``fixed`` maps log10(q) from [-6,1] to [0,1] for cross-image comparison.
    ``normalized`` maps each image's 2nd..98th percentiles of log10(q) to
    [0,1]. A constant or numerically near-constant robust range displays one
    neutral color, avoiding amplification of floating-point noise.
    """
    if normalization not in ("fixed", "normalized"):
        raise ValueError("normalization must be 'fixed' or 'normalized'")
    q = _variance_map(values).numpy().astype(np.float64)
    log_q = np.log10(q)
    if normalization == "fixed":
        lo, hi = FIXED_LOG10_RANGE
        degenerate = False
    else:
        lo, hi = (float(x) for x in np.percentile(log_q, DISPLAY_PERCENTILES))
        degenerate = hi - lo <= MIN_LOG10_SPAN
    scaled = (np.full_like(log_q, 0.5) if degenerate
              else np.clip((log_q - lo) / (hi - lo), 0.0, 1.0))
    metadata = {
        "normalization": normalization,
        "transform": "log10(q_v)",
        "log10_range": [float(lo), float(hi)],
        "raw_q_v_range": [float(10.0 ** lo), float(10.0 ** hi)],
        "percentiles": list(DISPLAY_PERCENTILES) if normalization == "normalized" else None,
        "near_constant": bool(degenerate),
        "near_constant_log10_span_threshold": MIN_LOG10_SPAN,
        "near_constant_display_value": 0.5,
        "clipped_below_fraction": float(np.mean(log_q < lo)),
        "clipped_above_fraction": float(np.mean(log_q > hi)),
        "raw_min": float(q.min()), "raw_max": float(q.max()),
        "raw_mean": float(q.mean()),
    }
    return scaled, metadata


def _finite_scalar(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _draw_log_colorbar(canvas, draw, left, top, width, scale):
    bar_left, bar_width = left + 12, width - 24
    if scale["near_constant"]:
        gradient = np.full((12, bar_width), 0.5)
        ticks = [(0.5, scale["raw_mean"])]
    else:
        gradient = np.repeat(np.linspace(0.0, 1.0, bar_width)[None], 12, axis=0)
        lo, hi = scale["log10_range"]
        fractions = (0.0, 2 / 7, 4 / 7, 6 / 7, 1.0) if scale["normalization"] == "fixed" else (0.0, 0.5, 1.0)
        ticks = [(f, 10 ** (lo + f * (hi - lo))) for f in fractions]
    canvas.paste(_heatmap_image(gradient), (bar_left, top))
    font = _font(11)
    for fraction, value in ticks:
        label = f"{value:.3g}"
        x = bar_left + round(fraction * (bar_width - 1))
        draw.line((x, top + 12, x, top + 15), fill="#334155")
        box = draw.textbbox((0, 0), label, font=font)
        text_width = box[2] - box[0]
        text_x = min(max(x - text_width // 2, bar_left), bar_left + bar_width - text_width)
        draw.text((text_x, top + 18), label, fill="#334155", font=font)


def render_pit_uncertainty_panel(sar, gt, generated, values, *, timestep,
                                 effective_guidance_scale, normalization="normalized") -> Tensor:
    """Render SAR | GT EO | Generated EO | Uncertainty, as CPU CHW [0,1]."""
    timestep = _finite_scalar(timestep, "timestep")
    if not 0 <= timestep <= 1:
        raise ValueError("timestep must be in [0,1]")
    guidance = _finite_scalar(effective_guidance_scale, "effective_guidance_scale")
    display, scale = normalize_pit_uncertainty_map(values, normalization=normalization)
    images = [_rgb_image(sar, "sar"), _rgb_image(gt, "gt"), _rgb_image(generated, "generated")]
    native_size = images[0].size
    if any(im.size != native_size for im in images[1:]) or display.shape != (native_size[1], native_size[0]):
        raise ValueError("SAR, GT, generated EO and variance must have matching spatial dimensions")
    images.append(_heatmap_image(display))
    cell_width = max(256, native_size[0])
    image_height = max(1, round(native_size[1] * cell_width / native_size[0]))
    image_top, footer_height = 100, 134
    footer_top = image_top + image_height
    canvas = Image.new("RGB", (cell_width * 4, footer_top + footer_height), "white")
    draw = ImageDraw.Draw(canvas)
    mode = "Fixed log scale" if normalization == "fixed" else "Per-image robust normalization"
    draw.text((12, 8), f"PiT uncertainty  |  {mode}", font=_font(20), fill="#0f172a")
    draw.text((12, 38), f"Conditional denoiser: t={timestep:.6f}; sampling CFG={guidance:g}. Variance is not CFG-combined.",
              font=_font(14), fill="#475569")
    titles = ("SAR", "GT EO", "Generated EO", "Uncertainty (q_v)")
    for index, (title, image) in enumerate(zip(titles, images)):
        left = index * cell_width
        draw.text((left + 10, 74), title, font=_font(16), fill="#0f172a")
        if image.size != (cell_width, image_height):
            image = image.resize((cell_width, image_height), Image.Resampling.NEAREST)
        canvas.paste(image, (left, image_top))
    map_left = 3 * cell_width
    draw.text((map_left + 12, footer_top + 8), "Purple: lower  /  Yellow: higher", font=_font(12), fill="#334155")
    _draw_log_colorbar(canvas, draw, map_left, footer_top + 30, cell_width, scale)
    draw.text((12, footer_top + 10), f"Raw q_v: min={scale['raw_min']:.4g}   mean={scale['raw_mean']:.4g}   max={scale['raw_max']:.4g}",
              font=_font(14), fill="#334155")
    if normalization == "fixed":
        explanation = "Fixed log10(q_v) range [-6, 1]: colors are comparable across images and checkpoints."
    else:
        explanation = "2nd-98th percentile of log10(q_v), per image: spatial pattern only; compare raw values across images."
    draw.text((12, footer_top + 82), explanation, font=_font(13), fill="#334155")
    note = ("Near-constant robust range: uniform neutral color. " if scale["near_constant"] else "")
    draw.text((12, footer_top + 106), note + "Colorbar ticks are raw variance. This is not a misalignment probability or final-EO confidence.",
              font=_font(12), fill="#64748b")
    array = np.array(canvas, dtype=np.uint8, copy=True)
    return torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(255)


def save_pit_uncertainty_batch(directory, sar, generated, gt, record, *,
                               global_batch_index, global_step, configured_guidance_scale):
    """Save step-specific panels, lossless numeric maps and interpretation metadata.

    The ``minmax`` return key is an existing training-hook compatibility name;
    its contents use robust log-percentile normalization, not min/max scaling.
    """
    if record is None:
        raise RuntimeError("Sampling did not record conditional PiT variance")
    values = record["values"]
    if (not isinstance(values, Tensor) or values.ndim != 4 or values.shape[1] != 1
            or min(values.shape) < 1):
        raise ValueError("Recorded PiT variance must have nonempty [B,1,H,W] shape")
    if not (len(sar) == len(generated) == len(gt) == len(values)):
        raise ValueError("Variance batch size must match validation images")
    timestep = _finite_scalar(record["timestep"], "timestep")
    if not 0 <= timestep <= 1:
        raise ValueError("timestep must be in [0,1]")
    guidance = _finite_scalar(record["effective_guidance_scale"], "effective_guidance_scale")
    configured_guidance = _finite_scalar(configured_guidance_scale, "configured_guidance_scale")
    destination = Path(directory) / f"step-{int(global_step):06d}"
    destination.mkdir(parents=True, exist_ok=True)
    panels = {"fixed": [], "minmax": []}
    for index in range(len(values)):
        q_v = _variance_map(values[index])
        suffix = "" if len(values) == 1 else f"_{index:03}"
        name = f"{int(global_batch_index):04d}{suffix}"
        scales = {}
        for mode, key in (("fixed", "fixed"), ("normalized", "minmax")):
            panel = render_pit_uncertainty_panel(
                sar[index], gt[index], generated[index], values[index], timestep=timestep,
                effective_guidance_scale=guidance, normalization=mode,
            )
            pixels = panel.permute(1, 2, 0).mul(255).round().byte().numpy()
            Image.fromarray(pixels).save(destination / f"{name}_{mode}.png")
            scales[mode] = normalize_pit_uncertainty_map(values[index], normalization=mode)[1]
            panels[key].append(panel)
        denominator = max(1.0 - timestep, 0.05)
        q_x0 = q_v * denominator ** 2
        np.savez_compressed(destination / f"{name}.npz", q_v=q_v.numpy(), q_x0=q_x0.numpy())
        metadata = {
            "variant": "pit_velocity_cdiff_rf_v1", "global_step": int(global_step),
            "global_batch_index": int(global_batch_index), "sample_in_batch": index,
            "sampling_step_index": int(record["step_index"]), "timestep": timestep,
            "configured_guidance_scale": configured_guidance,
            "effective_guidance_scale": guidance,
            "head_branch": "conditional_only_no_cfg_combination",
            "state": "last_actual_committed_denoiser_evaluation",
            "head_values": "RGB-shared pixel velocity variance; one value per spatial pixel",
            "q_x0": "max(1-t,0.05)^2 * q_v; denoiser prediction units, not final sample uncertainty",
            "velocity_denominator": denominator,
            "normalization_changes_numeric_maps": False,
            "display_scales": scales,
            "interpretation": "Higher q_v means greater predicted conditional residual variance; not a misalignment probability.",
        }
        (destination / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return {key: torch.stack(items) for key, items in panels.items()}


__all__ = ["normalize_pit_uncertainty_map", "render_pit_uncertainty_panel", "save_pit_uncertainty_batch"]
