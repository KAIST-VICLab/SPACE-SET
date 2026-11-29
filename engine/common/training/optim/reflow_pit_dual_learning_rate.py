"""Optimizer learning rates for gentle adaptation of the two input branches."""
from __future__ import annotations

import math


DUAL_LR_GROUP_NAMES = (
    "sar_pixel_bottleneck", "sar_transformer_branch",
    "eo_pixel_bottleneck", "eo_transformer_branch",
)


def validate_dual_learning_rate_scale(scale):
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or not 0 < scale <= 1):
        raise ValueError("Dual learning-rate scale must be finite and in (0, 1]")
    return float(scale)


def generator_group_base_lrs(group_names, learning_rate=5e-5, dual_learning_rate_scale=1.):
    """Scale only SAR/EO adapters and towers, retaining their optimizer roles."""
    scale = validate_dual_learning_rate_scale(dual_learning_rate_scale)
    if (isinstance(learning_rate, bool) or not math.isfinite(learning_rate)
            or learning_rate <= 0):
        raise ValueError("Generator learning rate must be finite and positive")
    names = list(group_names)
    if len(names) != len(set(names)):
        raise ValueError("Generator optimizer group names must be unique")
    if scale != 1. and not set(DUAL_LR_GROUP_NAMES).issubset(names):
        raise ValueError("Reduced dual LR requires both SAR/EO adapters and towers")
    return [float(learning_rate) * (scale if name in DUAL_LR_GROUP_NAMES else 1.)
            for name in names]
