"""Pure schedule for three equal-length, teacher-free SAR adaptation stages.

Global steps count completed optimizer updates.  The first update after loading
Stage 3 at 60,000 therefore uses stage 1; the first update after completing
70,000 uses stage 2 for the default 10,000-update stage length.
"""

from __future__ import annotations

import math
from numbers import Integral, Real
from typing import Any


SOURCE_GLOBAL_STEP = 60_000
DEFAULT_STAGE_STEPS = 10_000


def _integer(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def _finite_real(value: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        requirement = "finite and positive" if positive else "finite"
        raise ValueError(f"{name} must be {requirement}")
    return value


def progressive_stage(global_step: int, stage_steps: int = DEFAULT_STAGE_STEPS) -> int:
    """Return 1/2/3 for the next update after ``global_step`` completed updates."""
    global_step = _integer(global_step, "global_step", minimum=SOURCE_GLOBAL_STEP)
    stage_steps = _integer(stage_steps, "stage_steps", minimum=1)
    return min(1 + (global_step - SOURCE_GLOBAL_STEP) // stage_steps, 3)


def progressive_sampling(global_step: int, stage_steps: int = DEFAULT_STAGE_STEPS) -> str:
    """Use logit-normal for FM/REPA, then Uniform for perceptual and GAN stages."""
    return "logit_normal" if progressive_stage(global_step, stage_steps) == 1 else "uniform"


def progressive_schedule(args: Any) -> dict[str, Any] | None:
    """Describe enabled progression without mutating configuration or runtime.

    Optional CLI attributes use the native 60K→90K defaults.  Metadata includes
    warmup settings so a native resume can reject a changed objective schedule.
    The warmup values are recorded, not restarted by this helper.
    """
    enabled = getattr(args, "sar_nokd_progressive", False)
    if not enabled:
        return None
    if type(enabled) is not bool:
        raise ValueError("sar_nokd_progressive must be a boolean")
    steps = _integer(
        getattr(args, "sar_nokd_stage_steps", DEFAULT_STAGE_STEPS),
        "sar_nokd_stage_steps", minimum=1,
    )
    mean = _finite_real(getattr(args, "logit_normal_mean", -0.8), "logit_normal_mean")
    std = _finite_real(
        getattr(args, "logit_normal_std", 0.8), "logit_normal_std", positive=True,
    )
    perceptual_warmup = _integer(
        getattr(args, "pixelgen_warmup_steps", 0), "pixelgen_warmup_steps", minimum=0,
    )
    gan_warmup = _integer(
        getattr(args, "patchgan_warmup_steps", 0), "patchgan_warmup_steps", minimum=0,
    )
    return {
        "format_version": 1,
        "source_global_step": SOURCE_GLOBAL_STEP,
        "stage_steps": steps,
        "stage1_end": SOURCE_GLOBAL_STEP + steps,
        "stage2_end": SOURCE_GLOBAL_STEP + 2 * steps,
        "end_step": SOURCE_GLOBAL_STEP + 3 * steps,
        "stage1_sampling": "logit_normal",
        "stage2_sampling": "uniform",
        "stage3_sampling": "uniform",
        "logit_normal_mean": mean,
        "logit_normal_std": std,
        "pixelgen_start_step": SOURCE_GLOBAL_STEP + steps,
        "patchgan_start_step": SOURCE_GLOBAL_STEP + 2 * steps,
        "pixelgen_warmup_steps": perceptual_warmup,
        "patchgan_warmup_steps": gan_warmup,
    }


__all__ = [
    "DEFAULT_STAGE_STEPS", "SOURCE_GLOBAL_STEP", "progressive_schedule",
    "progressive_stage", "progressive_sampling",
]
