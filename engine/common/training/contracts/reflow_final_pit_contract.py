"""Immutable contracts for fresh, pretrained-backbone PiT head ablations."""
from __future__ import annotations

import copy
import math
from reflow_final_schedule import CONTRACT_VERSION, BOUNDARIES, STAGE_NAMES, ONE_STEP_LOSS_WEIGHTS

PIT_PROFILE = "pit_sar_conditional_dino_gan_cosine_v1"
PIT_GAN_COSINE = {"version": 1, "min_ratio": .1,
                  "windows": {"eo": [40000, 60000], "sar": [80000, 90000], "full": [90000, 150000]}}
PIT_DEFAULTS = dict(pixel_hidden_size=16, depth=4, num_heads=16, attn_hidden_size=1024,
                    post_modulation=True, use_pixel_abs_pos=True, gradient_checkpointing=True)


def pit_config_from_args(args):
    result = {key: getattr(args, "pit_" + key, value) for key, value in PIT_DEFAULTS.items()}
    for key in ("pixel_hidden_size", "depth", "num_heads", "attn_hidden_size"):
        if type(result[key]) is not int or result[key] <= 0:
            raise ValueError(f"pit_{key} must be a positive integer")
    for key in ("post_modulation", "use_pixel_abs_pos", "gradient_checkpointing"):
        if type(result[key]) is not bool:
            raise ValueError(f"pit_{key} must be a boolean")
    if result["attn_hidden_size"] % result["num_heads"] or result["attn_hidden_size"] // result["num_heads"] % 4:
        raise ValueError("PiT attention width must divide heads, and head width must be divisible by 4")
    if result["use_pixel_abs_pos"] and result["pixel_hidden_size"] % 4:
        raise ValueError("PiT absolute position requires pixel width divisible by 4")
    return result


def repa_alignment_from_args(args):
    """Identify optional iREPA without changing existing REPA checkpoint contracts."""
    mode = getattr(args, "repa_mode", "repa")
    if mode not in ("repa", "irepa"):
        raise ValueError("repa_mode must be repa or irepa")
    alpha = getattr(args, "irepa_spatial_norm_alpha", .8)
    if (not isinstance(alpha, (int, float)) or isinstance(alpha, bool)
            or not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError("irepa_spatial_norm_alpha must be a finite number in [0, 1]")
    if mode == "repa":
        return None
    return {"version": 1, "mode": "irepa", "projector": "conv3x3",
            "teacher_spatial_norm": "zscore", "spatial_norm_alpha": float(alpha),
            "spatial_norm_eps": 1e-6}


def build_pit_contract(base_contract, args):
    result = copy.deepcopy(base_contract)
    recipe = result.get("recipe", {})
    if (recipe.get("patchgan_loss_weight") != .05 or recipe.get("learning_rate") != 5e-5
            or recipe.get("patchgan_learning_rate") != 5e-5 or recipe.get("cosine_min_ratio") != .1
            or recipe.get("pixel_detailer", False)):
        raise ValueError("PiT ablation preserves GAN .05, G/D peak 5e-5, cosine ratio .1, without a detailer")
    result.update(dino_gan_profile=PIT_PROFILE, cosine_start_step=90000, cosine_end_step=150000,
                  one_step_loss_weights={**ONE_STEP_LOSS_WEIGHTS, "patchgan_loss_weight": .05},
                  gan_cosine=copy.deepcopy(PIT_GAN_COSINE),
                  discriminator_initialization="fresh_baseline_optical_head_sn_retained_zero_sar_columns",
                  pit_head={"version": 1, "source": "PixelDiT/pixdit_core/pixeldit_c2i.py",
                            "initialization": "fresh_head_released_reflow_backbone",
                            **pit_config_from_args(args)})
    alignment = repa_alignment_from_args(args)
    if alignment is not None:
        result["repa_alignment"] = alignment
    return result


def compatible_pit_contract(saved, expected, *, phase, global_step):
    limits = {"eo": (0, 60000), "sar": (60000, 90000), "full": (90000, 150000)}
    return (isinstance(saved, dict) and isinstance(expected, dict)
            and saved.get("dino_gan_profile") == expected.get("dino_gan_profile") == PIT_PROFILE
            and expected.get("version") == CONTRACT_VERSION
            and expected.get("boundaries") == list(BOUNDARIES)
            and expected.get("stages") == list(STAGE_NAMES)
            and expected.get("gan_cosine") == PIT_GAN_COSINE
            and type(global_step) is int and phase in limits
            and limits[phase][0] <= global_step <= limits[phase][1]
            and saved == expected)
