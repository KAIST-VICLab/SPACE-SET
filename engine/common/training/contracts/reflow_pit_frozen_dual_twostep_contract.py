"""Original SAR90k CFG-distillation objective at iid t in {0, .5}."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import reflow_pit_frozen_dual_cfgdistill90k_contract as original

MARKER = "pit_frozen_dual_cfgdistill90k_twostep"
SOURCE_STEP, END_STEP = original.SOURCE_STEP, original.END_STEP
SOURCE_CHECKPOINT = original.SOURCE_CHECKPOINT
DEFAULT_TEACHER_CHECKPOINT = SOURCE_CHECKPOINT
DEFAULT_OUTPUT_ROOT = original.DEFAULT_OUTPUT_ROOT.parent / (
    "sar2opt_final_curriculum_pit_frozen_dual_lpips_dino_cfgdistill_norm_t0_t05_from90000_to120000"
)
SOURCE_FILES = original.SOURCE_FILES
DINO_LAYERS = original.DINO_LAYERS
SAMPLING = original.SAMPLING
LOSS_NORMALIZATION = original.LOSS_NORMALIZATION
RECIPE_FIELDS = original.RECIPE_FIELDS
SOURCE_PRESERVED_FIELDS = original.SOURCE_PRESERVED_FIELDS
TIMESTEP_SAMPLING = {
    "type": "iid_per_sample_discrete", "values": [0., .5], "probabilities": [.5, .5],
    "path": "x_t=(1-t)*original_noise+t*GT_EO", "student_rollout_during_training": False,
}
SEMANTICS = {
    **copy.deepcopy(original.SEMANTICS),
    "training_timestep": [0., .5], "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
    "student_num_inference_steps": 2,
    "sampling_input": "same_augmented_sar_and_original_noise_before_GT_bridge_mixing",
    "flow_matching_weight": 1., "flow_matching_target": "native_velocity_MSE_without_endpoint_rescaling",
    "teacher_losses_timestep_weighting": "none_original_batch_mean",
    "GT_perceptual_timestep_weighting": "original_VAPA_retained",
}
validate_source_checkpoint = original.validate_source_checkpoint
source_fingerprints = original.source_fingerprints
check_full_state = original.check_full_state


def validate_args(args):
    if args.force_zero_t_ratio != .5 or args.flow_timestep_sampling != "uniform":
        raise ValueError("Two-step training uses its dedicated iid t={0,.5} sampler with probability.5 each")
    if args.num_inference_steps != 2:
        raise ValueError("Every native validation must use two Euler steps")
    if getattr(args, "flow_matching_loss_weight", 1.) != 1.:
        raise ValueError("Keep the original native velocity FM coefficient at1; do not rescale by timestep")
    weights = ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight",
               "repa_loss_weight", "pixelgen_lpips_weight", "pixelgen_dino_weight",
               "relation_loss_weight", "patchgan_loss_weight")
    if any(getattr(args, key) != .5 for key in weights):
        raise ValueError("Preserve every original GT, teacher and GAN coefficient at.5")
    baseline = copy.copy(args)
    baseline.force_zero_t_ratio, baseline.num_inference_steps = 1., 1
    original.validate_args(baseline)
    return baseline


def make_contract(args, *, num_processes=2):
    baseline = validate_args(args)
    # Reuse the original source/data/optimizer checks. Only the two explicitly
    # requested sampling fields differ; source and teacher fingerprints remain.
    marker = original.make_contract(baseline, num_processes=num_processes)
    marker.update(copy.deepcopy(SEMANTICS))
    marker["recipe"] = {key: copy.deepcopy(getattr(args, key)) for key in RECIPE_FIELDS}
    return marker


def validate_native_metadata(metadata, expected=None):
    """Standalone inference validation, without reading ancestor Adam state."""
    marker = metadata.get(MARKER)
    if not isinstance(marker, dict) or expected is not None and marker != expected:
        raise ValueError("Missing or incompatible native two-step CFG-distillation contract")
    if any(marker.get(key) != value for key, value in SEMANTICS.items()):
        raise ValueError("Two-step checkpoint objective or timestep semantics differ")
    recipe = marker.get("recipe", {})
    required = {
        "force_zero_t_ratio": .5, "flow_timestep_sampling": "uniform",
        "num_inference_steps": 2, "inference_sampler": "euler", "guidance_scale": 1.,
        "condition_drop_prob": 0., "gamma": 1., "flow_time_convention": "unscaled",
        "flow_timestep_eps": .05, "teacher_l1_weight": .5, "teacher_lpips_weight": .5,
        "teacher_dino_weight": .5, "repa_loss_weight": .5, "pixelgen_lpips_weight": .5,
        "pixelgen_dino_weight": .5, "relation_loss_weight": .5, "patchgan_loss_weight": .5,
        "learning_rate": 5e-5, "patchgan_learning_rate": 5e-5, "lr_scheduler": "cosine",
        "lr_scheduler_num_steps": END_STEP, "num_warmup": 0, "cosine_min_ratio": .1,
    }
    if any(recipe.get(key) != value for key, value in required.items()):
        raise ValueError("Two-step checkpoint recipe differs from the preserved original objective")
    if (original.MARKER in metadata or metadata.get("architecture") != "PiTFrozenDualSAR90KModel"
            or metadata.get("freeze_sar_branch") is not True or metadata.get("freeze_eo_branch") is not True
            or metadata.get("training_timestep_sampling") != TIMESTEP_SAMPLING
            or metadata.get("force_zero_t_ratio") != .5 or metadata.get("num_inference_steps") != 2
            or metadata.get("inference_sampler") != "euler" or metadata.get("guidance_scale") != 1.
            or metadata.get("flow_matching_loss_weight") != 1.
            or metadata.get("teacher_initial_noise_source") != "original_noise_before_GT_bridge_mixing"
            or metadata.get("teacher_checkpoint") != marker.get("teacher_checkpoint")
            or any(metadata.get(key) != .5 for key in
                   ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight"))):
        raise ValueError("Two-step model metadata contains a foreign teacher, sampler or frozen policy")
    return marker


def validate_native_checkpoint(path, expected):
    path = Path(path).expanduser().resolve()
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    validate_native_metadata(metadata, expected)
    if type(state.get("global_step")) is not int or not SOURCE_STEP <= state["global_step"] <= END_STEP:
        raise ValueError("Native two-step checkpoint must be inside the90000->120000 window")
    return metadata, state


def ensure_separate_output(root, *, resume=False):
    root = original.ensure_separate_output(root, resume=resume)
    resolved, protected = root.resolve(), original.DEFAULT_OUTPUT_ROOT.resolve()
    if resolved == protected or protected in resolved.parents or resolved in protected.parents:
        raise ValueError("Use a separate output directory outside the original one-step run")
    return root
