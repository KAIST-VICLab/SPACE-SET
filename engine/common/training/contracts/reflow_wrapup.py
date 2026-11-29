"""Explicit G/D 60K -> G/D/F/C 80K wrapup contract (no torch/CUDA imports)."""
from __future__ import annotations

import json
import math
from pathlib import Path


WRAPUP_KEY = "wrapup_cdiff_fixmod"
WRAPUP_FLAGS = (
    "resume_wrapup_cdiff_fixmod", "resume_add_cdiff", "resume_add_fixmod",
    "resume_extend_training_horizon", "resume_constant_learning_rate",
)
_CONTRACT = {
    "enabled": True, "format_version": 1,
    "start_step": 60000, "end_step": 80000, "additional_steps": 20000,
    "generator_index": 0, "discriminator_index": 1,
    "fixmod_index": 2, "confidence_index": 3,
    "flow_supervision": "raw_x0_velocity_uknow_beta_nll",
    "output_supervision": "joint_fixmod_then_existing_perceptual_and_gan",
    "auxiliary_confidence_weighting": False,
    "state_policy": "restore_G_D_Adam_scheduler_rng_cursor_then_append_F_C",
}


def new_wrapup_contract(checkpoint_path):
    return {**_CONTRACT, "source_checkpoint": str(Path(checkpoint_path).expanduser().resolve())}


def _positive(value):
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value) and value > 0)


def _enabled(metadata, key):
    item = metadata.get(key)
    return isinstance(item, dict) and item.get("enabled") is True


def _files(checkpoint, names):
    for name in names:
        path = checkpoint / name
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Incomplete wrapup checkpoint: missing {name}")


def validate_wrapup_checkpoint(args, checkpoint_path, metadata, *, for_resume=False):
    """Validate only this compound experiment; return True for first addition.

    All legacy single-feature transitions remain controlled by their existing
    validators. Inference needs G + portable F; diagnostic C is optional.
    Full training resumes must include all four models/optimizers.
    """
    marker = metadata.get(WRAPUP_KEY)
    requested = bool(getattr(args, "resume_wrapup_cdiff_fixmod", False))
    configured_combination = (
        bool(getattr(args, "cdiff_loss", False))
        and bool(getattr(args, "fixmod_joint", False))
        and _positive(getattr(args, "patchgan_loss_weight", 0.0))
    )
    if marker is None and not (for_resume and (requested or configured_combination)):
        return False
    checkpoint = Path(checkpoint_path).expanduser()
    if marker is not None:
        if not isinstance(marker, dict) or set(marker) != set(_CONTRACT) | {"source_checkpoint"}:
            raise ValueError("Unsupported wrapup C-Diff/FixMod stage contract")
        for key, value in _CONTRACT.items():
            if type(marker.get(key)) is not type(value) or marker[key] != value:
                raise ValueError(f"Unsupported wrapup contract {key}: {marker.get(key)!r}")
        if not isinstance(marker["source_checkpoint"], str) or not marker["source_checkpoint"]:
            raise ValueError("Wrapup must record its original source checkpoint")
        c, f = metadata.get("cdiff", {}), metadata.get("fixmod_joint", {})
        if not (_enabled(metadata, "cdiff") and _enabled(metadata, "fixmod_joint")
                and c.get("variant") == "uknow_beta_nll"
                and c.get("head") == "frozen_rgb_projection_time_conv"
                and c.get("model_index") == c.get("optimizer_index") == 3
                and f.get("model_index") == f.get("optimizer_index") == 2
                and f.get("format_version") == 2 and f.get("architecture") == "residual_unet"
                and _positive(metadata.get("patchgan_loss_weight"))
                and metadata.get("patchgan_discriminator_type") == "sar_conditional"):
            raise ValueError("Wrapup checkpoint must contain G0 / SAR-D1 / FixMod2 / Conv-confidence3")
        if not for_resume:
            return False
    if not for_resume:
        return False
    if getattr(args, "phase", None) != "train" or not getattr(args, "resume_from_checkpoint", None):
        raise ValueError("Wrapup requires a full train-phase checkpoint resume")
    if not configured_combination:
        raise ValueError("Wrapup resume must retain C-Diff, joint FixMod and SAR PatchGAN")
    if getattr(args, "fixmod_architecture", "residual_cnn") != "residual_unet":
        raise ValueError("This wrapup requires the requested residual U-Net postprocessor")
    if (getattr(args, "cdiff_variant", None) != "uknow_beta_nll"
            or getattr(args, "cdiff_head", None) != "frozen_rgb_conv"
            or getattr(args, "cdiff_context", None) != "final_rgb_preprojection"
            or getattr(args, "cdiff_detach_context", True)
            or not getattr(args, "cdiff_detach_multiplier", False)):
        raise ValueError("Wrapup requires the existing U-Know Conv variance recipe")
    if (getattr(args, "patch_size", None) != 16 or metadata.get("patch_size") != 16
            or getattr(args, "flow_timestep_sampling", None) != "uniform"
            or metadata.get("flow_timestep_sampling") != "uniform"
            or not getattr(args, "freeze_sar_branch", False)
            or not metadata.get("freeze_sar_branch", False)):
        raise ValueError("Wrapup preserves frozen SAR and P16 Uniform-t training")
    if (getattr(args, "lr_scheduler", None) != "constant"
            or getattr(args, "num_warmup", None) != 0
            or getattr(args, "mixed_precision", "no") not in ("bf16", "no")):
        raise ValueError("Wrapup requires constant LR without warmup, with bf16 or no AMP")
    if getattr(args, "num_iter", None) != 80000 or (getattr(args, "lr_scheduler_num_steps", None) or 80000) != 80000:
        raise ValueError("This wrapup ends at 80000 (+20000 from source60000)")
    if getattr(args, "patchgan_discriminator_type", None) != "sar_conditional":
        raise ValueError("Wrapup retains the SAR-conditioned discriminator")
    for name in ("use_ema", "eo_patch_adaptation", "fixmod_wavelet_color_fix",
                 "resume_replace_cdiff_head", "resume_add_patchgan", "resume_disable_patchgan",
                 "resume_add_pixelgen", "resume_add_mfs", "resume_add_peak", "resume_add_seam",
                 "resume_one_step_finetuning", "resume_override_learning_rates",
                 "resume_cosine_learning_rate", "resume_override_timestep_sampling",
                 "resume_override_perceptual_weighting"):
        if getattr(args, name, False):
            raise ValueError(f"Wrapup cannot also enable {name}")
    if (metadata.get("ema_enabled") or metadata.get("eo_patch_adaptation")
            or getattr(args, "fixmod_checkpoint", None)
            or getattr(args, "resume_source_num_processes", None) is not None
            or getattr(args, "resume_source_gradient_accumulation_steps", None) is not None):
        raise ValueError("Wrapup cannot change EMA, patch topology, batch topology or external FixMod")
    for key in ("mfs_loss_weight", "peak_loss_weight", "seam_loss_weight", "dists_loss_weight"):
        if metadata.get(key, 0) != 0 or getattr(args, key, 0) != 0:
            raise ValueError(f"Wrapup cannot add or remove {key}")
    _files(checkpoint, (
        "model.safetensors", "optimizer.bin", "model_1.safetensors", "optimizer_1.bin",
        "custom_checkpoint_0.pkl", "random_states_0.pkl", "training_state.json",
        "reflow_pixel_model_config.json",
    ))
    state = json.loads((checkpoint / "training_state.json").read_text())
    step = state.get("global_step")
    if type(step) is not int:
        raise ValueError("Wrapup checkpoint needs an integer global step")
    recipe = metadata.get("training_recipe", {})
    if (recipe.get("lr_scheduler") != "constant" or recipe.get("num_warmup") != 0
            or recipe.get("learning_rate") != getattr(args, "learning_rate", None)):
        raise ValueError("Wrapup preserves the source constant learning rate and Adam recipe")
    # Also checked by the complete model validator. Keep CPU preflight useful.
    for key in ("patchgan_loss_weight", "patchgan_learning_rate", "patchgan_clean_t_min",
                "repa_loss_weight", "pixelgen_lpips_weight", "pixelgen_dino_weight"):
        if key in metadata and metadata[key] != getattr(args, key, metadata[key]):
            raise ValueError(f"Wrapup must preserve {key}")
    if marker is not None:
        if any(getattr(args, flag, False) for flag in WRAPUP_FLAGS):
            raise ValueError("Existing wrapup checkpoints must resume with all first-stage transition flags disabled")
        if not 60000 <= step <= 80000 or recipe.get("num_iter") != 80000:
            raise ValueError("Saved wrapup progress or training horizon is invalid")
        _files(checkpoint, ("model_2.safetensors", "optimizer_2.bin", "model_3.safetensors",
                            "optimizer_3.bin", "fixmod.safetensors", "fixmod_config.json"))
        return False
    if not all(getattr(args, flag, False) for flag in WRAPUP_FLAGS):
        raise ValueError("Adding both heads requires explicit --resume-wrapup-cdiff-fixmod and its four transition flags")
    if step != 60000 or recipe.get("num_iter") != 60000:
        raise ValueError("The initial wrapup source must be the completed GAN60000 checkpoint")
    if (metadata.get("cdiff") is not None or metadata.get("fixmod_joint") is not None
            or not _positive(metadata.get("patchgan_loss_weight"))
            or metadata.get("patchgan_discriminator_type") != "sar_conditional"):
        raise ValueError("Initial wrapup must start from an existing SAR-GAN checkpoint without either new head")
    return True
