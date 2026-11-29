"""Native contract for connected, differentiable Euler2 SAR90k distillation."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import reflow_pit_frozen_dual_cfgdistill90k_contract as original
import reflow_pit_frozen_dual_twostep_contract as independent

MARKER = "pit_frozen_dual_cfgdistill90k_unroll2"
SOURCE_STEP, END_STEP = original.SOURCE_STEP, original.END_STEP
SOURCE_CHECKPOINT = original.SOURCE_CHECKPOINT
DEFAULT_TEACHER_CHECKPOINT = SOURCE_CHECKPOINT
DEFAULT_OUTPUT_ROOT = original.DEFAULT_OUTPUT_ROOT.parent / (
    "sar2opt_final_curriculum_pit_frozen_dual_lpips_dino_cfgdistill_norm_unroll2_from90000_to120000"
)
SOURCE_FILES = original.SOURCE_FILES
DINO_LAYERS = original.DINO_LAYERS
SAMPLING = original.SAMPLING
LOSS_NORMALIZATION = original.LOSS_NORMALIZATION
RECIPE_FIELDS = original.RECIPE_FIELDS
SOURCE_PRESERVED_FIELDS = original.SOURCE_PRESERVED_FIELDS
TIMESTEP_SAMPLING = {
    "type": "connected_euler_rollout", "values": [0., .5],
    "path": "a=f(noise,0,SAR);h=0.5*noise+0.5*a;b=f(h,0.5,SAR)",
    "student_rollout_during_training": True, "intermediate_state_detached": False,
    "shared_parameters": True, "all_samples_use_both_calls": True,
}
SEMANTICS = {
    **copy.deepcopy(original.SEMANTICS),
    "training_timestep": [0., .5], "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
    "student_num_inference_steps": 2,
    "sampling_input": "same_augmented_sar_and_original_noise_before_student_rollout",
    "flow_matching_weight": 1.,
    "flow_matching_target": "0.5*(MSE(first,GT)+4*MSE(final,GT))",
    "teacher_l1": "0.5*(MAE(first,teacher)+MAE(final,teacher))_before_coefficient",
    "teacher_perceptual_scope": "final_endpoint_only",
    "teacher_losses_timestep_weighting": "none",
    "GT_perceptual_scope": "final_endpoint_only",
    "GT_perceptual_timestep_weighting": "original_VAPA_at_t0.5_equals2",
    "repa_reduction": "mean_over_both_calls_before_coefficient",
    "relation_reduction": "once_per_batch",
    "gan_scope": "final_endpoint_only_for_G_and_D",
    "gan_clean_selection_probability": 1.,
    "intermediate_state_detached": False,
}
validate_source_checkpoint = original.validate_source_checkpoint
source_fingerprints = original.source_fingerprints
check_full_state = original.check_full_state


def validate_args(args):
    required = {
        "force_zero_t_ratio": 0., "flow_timestep_sampling": "uniform",
        "num_inference_steps": 2, "pixelgen_t_min": .5, "patchgan_clean_t_min": .5,
    }
    for key, expected in required.items():
        if getattr(args, key) != expected:
            raise ValueError(f"Connected Euler2 training requires {key}={expected!r}")
    if getattr(args, "flow_matching_loss_weight", 1.) != 1.:
        raise ValueError("Preserve FM coefficient1 on the mean of both endpoint-derived velocity errors")
    weights = ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight",
               "repa_loss_weight", "pixelgen_lpips_weight", "pixelgen_dino_weight",
               "relation_loss_weight", "patchgan_loss_weight")
    if any(getattr(args, key) != .5 for key in weights):
        raise ValueError("Preserve all original teacher, GT auxiliary and GAN coefficients at.5")
    baseline = copy.copy(args)
    baseline.force_zero_t_ratio, baseline.num_inference_steps = 1., 1
    baseline.pixelgen_t_min = baseline.patchgan_clean_t_min = 0.
    original.validate_args(baseline)
    return baseline


def make_contract(args, *, num_processes=2):
    baseline = validate_args(args)
    marker = original.make_contract(baseline, num_processes=num_processes)
    marker.update(copy.deepcopy(SEMANTICS))
    marker["recipe"] = {key: copy.deepcopy(getattr(args, key)) for key in RECIPE_FIELDS}
    return marker


def validate_native_metadata(metadata, expected=None):
    """Validate exported model metadata without requiring ancestor checkpoint files."""
    marker = metadata.get(MARKER)
    if not isinstance(marker, dict) or expected is not None and marker != expected:
        raise ValueError("Missing or incompatible native unrolled Euler2 distillation contract")
    if any(marker.get(key) != value for key, value in SEMANTICS.items()):
        raise ValueError("Unrolled checkpoint objective or gradient semantics differ")
    recipe = marker.get("recipe", {})
    required = {
        "force_zero_t_ratio": 0., "flow_timestep_sampling": "uniform",
        "num_inference_steps": 2, "inference_sampler": "euler", "guidance_scale": 1.,
        "pixelgen_t_min": .5, "patchgan_clean_t_min": .5,
        "pixelgen_time_gamma": 1., "repa_timestep_weighting": "none", "repa_time_gamma": 0.,
        "condition_drop_prob": 0., "gamma": 1., "flow_time_convention": "unscaled",
        "flow_timestep_eps": .05, "teacher_l1_weight": .5, "teacher_lpips_weight": .5,
        "teacher_dino_weight": .5, "repa_loss_weight": .5, "pixelgen_lpips_weight": .5,
        "pixelgen_dino_weight": .5, "relation_loss_weight": .5, "patchgan_loss_weight": .5,
        "learning_rate": 5e-5, "patchgan_learning_rate": 5e-5, "lr_scheduler": "cosine",
        "lr_scheduler_num_steps": END_STEP, "num_warmup": 0, "cosine_min_ratio": .1,
    }
    if any(recipe.get(key) != value for key, value in required.items()):
        raise ValueError("Unrolled checkpoint recipe differs from the connected Euler2 objective")
    if (original.MARKER in metadata or independent.MARKER in metadata
            or metadata.get("architecture") != "PiTFrozenDualSAR90KModel"
            or metadata.get("freeze_sar_branch") is not True or metadata.get("freeze_eo_branch") is not True
            or metadata.get("training_timestep_sampling") != TIMESTEP_SAMPLING
            or metadata.get("force_zero_t_ratio") != 0. or metadata.get("num_inference_steps") != 2
            or metadata.get("inference_sampler") != "euler" or metadata.get("guidance_scale") != 1.
            or metadata.get("flow_matching_loss_weight") != 1.
            or metadata.get("teacher_initial_noise_source") != "original_noise_before_student_rollout"
            or metadata.get("teacher_checkpoint") != marker.get("teacher_checkpoint")
            or any(metadata.get(key) != .5 for key in
                   ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight"))):
        raise ValueError("Unrolled model metadata contains a foreign teacher, sampler or frozen policy")
    return marker


def validate_native_checkpoint(path, expected):
    path = Path(path).expanduser().resolve()
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    validate_native_metadata(metadata, expected)
    if type(state.get("global_step")) is not int or not SOURCE_STEP <= state["global_step"] <= END_STEP:
        raise ValueError("Native unrolled checkpoint must be inside the90000->120000 window")
    return metadata, state


def ensure_separate_output(root, *, resume=False):
    root = independent.ensure_separate_output(root, resume=resume)
    resolved, protected = root.resolve(), independent.DEFAULT_OUTPUT_ROOT.resolve()
    if resolved == protected or protected in resolved.parents or resolved in protected.parents:
        raise ValueError("Use a separate output directory outside the independent-timestep run")
    return root
