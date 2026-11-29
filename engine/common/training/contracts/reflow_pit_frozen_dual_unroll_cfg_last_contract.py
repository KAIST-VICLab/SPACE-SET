"""Connected Euler2 objective with conditional first step and last-step CFG support."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import reflow_pit_frozen_dual_cfgdistill90k_contract as original
import reflow_pit_frozen_dual_twostep_contract as independent
import reflow_pit_frozen_dual_unroll_contract as unroll
from reflow_pit_dual_learning_rate import (
    DUAL_LR_GROUP_NAMES, generator_group_base_lrs, validate_dual_learning_rate_scale,
)

MARKER = "pit_frozen_dual_cfgdistill90k_unroll2_cfg_last"
SOURCE_STEP, END_STEP = original.SOURCE_STEP, original.END_STEP
EXTENSION_KEY = "training_extension"
STABILITY_KEY = "pixrestore_stability"
TEACHER_SUPERVISION_KEY = "teacher_supervision"
TEACHER_GAN_UNCONDITIONAL_KEY = "teacher_gan_unconditional"
GT_TEACHER_GAN_UNCONDITIONAL_KEY = "gt_teacher_gan_unconditional"
TRAIN_DUAL_BRANCHES_KEY = "train_dual_branches"
TRAIN_REPA_PROJECTOR_KEY = "train_repa_projector"
DUAL_LEARNING_RATE_KEY = "dual_learning_rate"
NO_RELATION_LOSS_KEY = "no_relation_loss"
NO_RELATION_LOSS_POLICY = {"version": 1, "weight": 0., "computed": False, "parameter_gradient": False}
NO_RELATION_LOSS_SEMANTICS = {
    "relation": "disabled_not_computed", "relation_reduction": "disabled_not_computed",
    "relation_parameter_gradient": False,
}
TRAIN_DUAL_PREFIXES = ["transformer.blocks.", "transformer.time_in.", "pixel_pit.",
                       "opt_patch_embed.", "sar_patch_embed.", "transformer.double_stream."]
TRAIN_DUAL_OPTIMIZER_GROUPS = ["sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone",
                             "output_and_time", "native_repa_projector", "eo_pixel_bottleneck",
                             "eo_transformer_branch"]


def dual_learning_rate_policy(scale):
    """Bind reduced adapter/tower rates without changing the model or Adam roles."""
    scale = validate_dual_learning_rate_scale(scale)
    return {
        "version": 1, "scale": scale,
        "scaled_optimizer_groups": list(DUAL_LR_GROUP_NAMES),
        "optimizer_group_names": list(TRAIN_DUAL_OPTIMIZER_GROUPS),
        "optimizer_group_scales": [scale if name in DUAL_LR_GROUP_NAMES else 1.
                                   for name in TRAIN_DUAL_OPTIMIZER_GROUPS],
        "base_learning_rate": 5e-5, "scheduler": "constant",
        "optimizer_state_policy": "preserve_source_and_native_Adam",
    }


TRAIN_REPA_PREFIXES = [*TRAIN_DUAL_PREFIXES, "repa_projector."]
TRAIN_REPA_PROJECTOR_POLICY = {
    "version": 1, "trainable": True, "parameter_prefix": "repa_projector.",
    "optimizer_group": "native_repa_projector", "optimizer_group_count": 7,
    "optimizer_state_policy": "preserve_source_and_native_Adam",
}
TRAIN_REPA_BACKBONE_POLICY = {
    "version": 1, "trainable": True, "optimizer_group": "native_repa_projector",
    "preserve_optimizer_state": True,
}
TRAIN_DUAL_BRANCHES_POLICY = {
    "version": 1,
    "trainable_parameter_prefixes": TRAIN_DUAL_PREFIXES,
    "optimizer_groups": TRAIN_DUAL_OPTIMIZER_GROUPS,
    "source_optimizer_migration": "preserve_five_source_groups_append_two_fresh_EO_groups",
    "relation_parameter_gradient": True,
    "relation_gradient_direction": "SAR_adapter_only_EO_target_detached",
    "repa_projector_trainable": False,
    "teacher_frozen": True,
}
TRAIN_DUAL_BRANCHES_SEMANTICS = {
    "trainable_generator_modules": ["transformer.blocks", "transformer.time_in", "pixel_pit",
                                    "opt_patch_embed", "sar_patch_embed", "transformer.double_stream"],
    "frozen_generator_modules": ["repa_projector", "transformer.final_layer"],
    "relation": "trainable_SAR_adapter_vs_detached_current_EO_adapter_clean_GT_cosine_Gram_offdiagonal_MSE",
    "relation_parameter_gradient": True,
    "generator_optimizer": "preserve_source_five_Adam_groups_append_fresh_EO_adapter_and_tower_groups_native_seven_groups",
    "state_policy": "preserve_source_G_Adam_rank_RNG_append_fresh_EO_Adam_groups_reset_initial_loader_cursor_fresh_unconditional_D_and_Adam_constant_LR_from_SAR90000",
}
TRAIN_REPA_PROJECTOR_SEMANTICS = {
    "trainable_generator_modules": [*TRAIN_DUAL_BRANCHES_SEMANTICS["trainable_generator_modules"], "repa_projector"],
    "frozen_generator_modules": ["transformer.final_layer"],
}
UNROLL_INHERITED_GRADIENT_KEY = "unroll_inherited_gradient"
UNROLL_INHERITED_GRADIENT_POLICY = {
    "version": 1,
    "scope": "all_second_call_losses",
    "scale": .1,
    "forward_midpoint": "unchanged",
    "first_call_direct_losses": "unchanged",
    "second_call_direct_parameter_gradients": "unchanged",
}
REMOVED_LOSS_WEIGHTS = ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight", "relation_loss_weight")
TEACHER_SUPERVISION_POLICY = {
    "version": 1,
    "fm_target": "detached_clamped_same_SAR_same_noise_teacher_endpoint",
    "perceptual_target": "same_teacher_endpoint",
    "perceptual_effective_weights": {"lpips": 1., "dino": 1.},
    "separate_teacher_auxiliary_enabled": False,
    "relation_enabled": False,
    "repa_target": "GT_EO",
    "gan_real_target": "GT_EO",
}
STABILITY_POLICY = {
    "version": 1,
    "discriminator_loss_weight": .6,
    "discriminator_weight_decay": .01,
    "generator_ema_decay": .9999,
    "validation_weights": "ema",
}
TEACHER_GAN_UNCONDITIONAL_POLICY = {
    "version": 1,
    "gan_real_target": "detached_teacher_endpoint",
    "discriminator_type": "unconditional_dino_multilayer",
    "discriminator_initialization": "fresh_at_source90000",
    "discriminator_optimizer_initialization": "fresh_at_source90000",
    "discriminator_loss_weight": .6,
    "discriminator_weight_decay": .01,
    "generator_ema_decay": .999,
    "validation_weights": "ema",
}
TEACHER_GAN_UNCONDITIONAL_SEMANTICS = {
    "state_policy": "preserve_source_G_Adam_rank_RNG_reset_initial_loader_cursor_fresh_unconditional_D_and_Adam_constant_LR_from_SAR90000",
    "discriminator_optimizer": "fresh_unconditional_DINO_heads_and_Adam_at_source90000_native_exact_resume",
    "second_step_dropout_scope": "student_second_call_only_teacher_keep_original_SAR_discriminator_unconditional",
}
GT_TEACHER_GAN_UNCONDITIONAL_POLICY = {
    "version": 1,
    "fm_target": "GT_EO",
    "perceptual_target": "GT_EO",
    "separate_teacher_auxiliary_enabled": True,
    "teacher_l1_final_scale": 4.,
    "relation_enabled": True,
    "repa_target": "GT_EO",
    "gan_real_target": "GT_EO",
    "discriminator_type": "unconditional_dino_multilayer",
    "discriminator_initialization": "fresh_at_source90000",
    "discriminator_optimizer_initialization": "fresh_at_source90000",
    "discriminator_loss_weight": .6,
    "discriminator_weight_decay": .01,
    "generator_ema_decay": .999,
    "validation_weights": "ema",
}
GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS = {
    **copy.deepcopy(TEACHER_GAN_UNCONDITIONAL_SEMANTICS),
    "teacher_l1": "0.25*(L1(first,teacher)+4*L1(final,teacher))",
}
TRAINING_EXTENSION = {
    "version": 1, "start_step": 120000, "end_step": 150000,
    "scheduler_end_step": 120000,
    "state_policy": "preserve_full_native_state_and_existing_logs",
}
SOURCE_CHECKPOINT = original.SOURCE_CHECKPOINT
DEFAULT_TEACHER_CHECKPOINT = SOURCE_CHECKPOINT
DEFAULT_OUTPUT_ROOT = original.DEFAULT_OUTPUT_ROOT.parent / (
    "sar2opt_final_curriculum_pit_frozen_dual_lpips_dino_cfgdistill_norm_unroll2_cfg_last_from90000_to120000"
)
SOURCE_FILES = original.SOURCE_FILES
DINO_LAYERS = original.DINO_LAYERS
SAMPLING = original.SAMPLING
LOSS_NORMALIZATION = original.LOSS_NORMALIZATION
RAW_LOSS_NORMALIZATION = {
    "type": "none", "enabled": False, "formula": "S+0.6*GAN",
    "input": "all_weighted_non_gan_losses_including_teacher_after_timestep_vapa",
    "denominator": 1., "gradient_scale": 1.,
    "gan_normalized": False, "per_term_normalization": False,
}
SOURCE_PRESERVED_FIELDS = original.SOURCE_PRESERVED_FIELDS
RECIPE_FIELDS = unroll.RECIPE_FIELDS + (
    "second_step_condition_drop_prob", "eval_update_interval",
    "guidance_interval_min", "guidance_interval_max", "pit_gradient_checkpointing",
)
SOURCE_TOPOLOGY = (2, 8, 1)
RUNTIME_TOPOLOGY = (2, 4, 2)
TIMESTEP_SAMPLING = {
    **copy.deepcopy(unroll.TIMESTEP_SAMPLING),
    "path": "a=f(noise,0,SAR);h=0.5*noise+0.5*a;b=f(h,0.5,drop_second(SAR))",
    "first_step_condition_drop_prob": 0., "second_step_condition_drop_prob": .1,
}
VALIDATION_SAMPLING = {
    "num_inference_steps": 2, "inference_sampler": "euler", "guidance_scale": 2.5,
    "guidance_interval_min": .25, "guidance_interval_max": .75,
    "guided_step_times": [.5], "network_evaluations": 3,
    "paired_cfg1_baseline": "same_noise_and_midpoint_reuse_second_conditional_endpoint",
    "eval_update_interval": 180, "split": "original_full_test_split",
}
SEMANTICS = {
    **copy.deepcopy(unroll.SEMANTICS),
    "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
    "first_step_condition_drop_prob": 0., "second_step_condition_drop_prob": .1,
    "second_step_dropout_scope": "student_second_call_only_teacher_and_GAN_condition_keep_original_SAR",
    "validation_sampling": copy.deepcopy(VALIDATION_SAMPLING),
    "gradient_checkpointing": False, "pixelgen_feature_checkpointing": True,
    "pit_gradient_checkpointing": True,
    "state_policy": "preserve_G_D_Adam_rank_RNG_reset_initial_loader_cursor_constant_LR_from_SAR90000",
    "schedule": {"type": "constant", "start_step": SOURCE_STEP, "end_step": END_STEP,
                 "base_lr": 5e-5, "discriminator_base_lr": 5e-5, "min_ratio": 1., "warmup_steps": 0},
    "source_topology": list(SOURCE_TOPOLOGY), "runtime_topology": list(RUNTIME_TOPOLOGY),
    "initial_loader_cursor_policy": "reset_at_source90000_for_changed_batch_grouping",
    "native_loader_cursor_policy": "preserve_exact_runtime_topology_and_saved_cursor",
}
TEACHER_SUPERVISION_SEMANTICS = {
    "flow_matching_target": "0.5*(MSE(first,teacher)+4*MSE(final,teacher))",
    "teacher_l1": "disabled",
    "teacher_lpips": "disabled_separate_auxiliary_primary_perceptual_targets_teacher",
    "teacher_dino": "disabled_separate_auxiliary_primary_perceptual_targets_teacher",
    "teacher_perceptual_scope": "primary_final_endpoint_perceptual_only",
    "teacher_losses_timestep_weighting": "primary_perceptual_original_VAPA_at_t0.5_equals2",
    "teacher_losses_inside_non_gan_sum": False,
    "GT_perceptual_scope": "disabled_primary_perceptual_targets_teacher",
    "GT_perceptual_timestep_weighting": "not_applicable",
    "relation": "disabled_not_computed",
    "relation_reduction": "disabled_not_computed",
}
validate_source_checkpoint = original.validate_source_checkpoint
source_fingerprints = original.source_fingerprints
check_full_state = original.check_full_state


def validation_sampling(scale):
    if scale not in (1.5, 2.5):
        raise ValueError("Last-step validation CFG must be 1.5 or 2.5")
    return {**copy.deepcopy(VALIDATION_SAMPLING), "guidance_scale": scale}


def validation_transition_marker(marker, scale):
    """Change only evaluation guidance; every training/provenance field stays exact."""
    result = copy.deepcopy(marker)
    result["validation_sampling"] = validation_sampling(scale)
    result["recipe"]["guidance_scale"] = scale
    return result


def stability_transition_marker(marker):
    """Opt in to D regularization/EMA without changing the saved training clock."""
    if (not isinstance(marker, dict) or STABILITY_KEY in marker
            or marker.get("loss_normalization") != RAW_LOSS_NORMALIZATION
            or marker.get("recipe", {}).get("guidance_scale") != 1.5
            or marker.get("recipe", {}).get("patchgan_loss_weight") != .6
            or marker.get("recipe", {}).get("use_ema") is not False
            or marker.get("recipe", {}).get("patchgan_weight_decay") != 0.):
        raise ValueError("Stability transition requires a raw-S/GAN0.6/CFG1.5 native run without EMA or D decay")
    result = copy.deepcopy(marker)
    result[STABILITY_KEY] = copy.deepcopy(STABILITY_POLICY)
    result["recipe"].update(use_ema=True, patchgan_weight_decay=.01,
                            ema_decay=.9999, eval_weights="ema")
    return result


def teacher_supervision_transition_marker(marker):
    """Replace paired image targets and remove auxiliary teacher/REL losses."""
    if (not isinstance(marker, dict) or TEACHER_SUPERVISION_KEY in marker
            or marker.get("loss_normalization") != RAW_LOSS_NORMALIZATION
            or marker.get("recipe", {}).get("guidance_scale") != 1.5
            or any(marker.get("recipe", {}).get(key) != .5 for key in REMOVED_LOSS_WEIGHTS)):
        raise ValueError("Teacher supervision requires the raw-S/CFG1.5 objective with its original auxiliary weights")
    result = copy.deepcopy(marker)
    result[TEACHER_SUPERVISION_KEY] = copy.deepcopy(TEACHER_SUPERVISION_POLICY)
    result.update(copy.deepcopy(TEACHER_SUPERVISION_SEMANTICS))
    result["recipe"].update({key: 0. for key in REMOVED_LOSS_WEIGHTS})
    return result


def training_end_step(marker):
    """Separate the explicit stopping extension from the unchanged LR clock."""
    if not isinstance(marker, dict):
        raise ValueError("Training contract must be a dictionary")
    if EXTENSION_KEY not in marker:
        return END_STEP
    extension = marker[EXTENSION_KEY]
    if (not isinstance(extension, dict) or extension != TRAINING_EXTENSION
            or any(type(extension.get(key)) is not type(value)
                   for key, value in TRAINING_EXTENSION.items())):
        raise ValueError("Only the explicit native 120000->150000 training extension is supported")
    return TRAINING_EXTENSION["end_step"]


def validate_args(args):
    validation_sampling(args.guidance_scale)
    teacher = getattr(args, "teacher_supervision", False)
    teacher_transition = getattr(args, "allow_teacher_supervision_change", False)
    if type(teacher) is not bool or type(teacher_transition) is not bool:
        raise ValueError("Teacher supervision and transition flags must be boolean")
    if teacher_transition and (not teacher or getattr(args, "allow_stability_change", False)
                               or getattr(args, "allow_validation_guidance_change", False)):
        raise ValueError("Change only the teacher supervision objective in this explicit transition")
    if teacher and (getattr(args, "non_gan_normalization", True) or args.guidance_scale != 1.5
                    or any(getattr(args, key, None) != 0. for key in REMOVED_LOSS_WEIGHTS)):
        raise ValueError("Teacher supervision requires raw S/CFG1.5, no separate teacher auxiliary losses and no REL")
    stability = getattr(args, "pixrestore_stability", False)
    transition = getattr(args, "allow_stability_change", False)
    if type(stability) is not bool or type(transition) is not bool:
        raise ValueError("Stability policy and transition flags must be boolean")
    if transition and (not stability or getattr(args, "allow_validation_guidance_change", False)):
        raise ValueError("Stability transition cannot change validation guidance or disable its target policy")
    normalized = getattr(args, "non_gan_normalization", True)
    if type(normalized) is not bool:
        raise ValueError("non_gan_normalization must be boolean")
    if stability and (normalized or args.guidance_scale != 1.5
                      or getattr(args, "ema_decay", None) != .9999
                      or getattr(args, "eval_weights", None) != "ema"
                      or getattr(args, "patchgan_weight_decay", None) != .01):
        raise ValueError("Stability requires raw S/GAN0.6, CFG1.5, D decay0.01 and EMA0.9999 validation")
    extension = getattr(args, "extend_to_step", None)
    teacher_gan = getattr(args, "teacher_gan_unconditional", False)
    if type(teacher_gan) is not bool:
        raise ValueError("teacher_gan_unconditional must be boolean")
    gt_teacher_gan = getattr(args, "gt_teacher_gan_unconditional", False)
    if type(gt_teacher_gan) is not bool:
        raise ValueError("gt_teacher_gan_unconditional must be boolean")
    train_dual = getattr(args, "train_dual_branches", False)
    if type(train_dual) is not bool or train_dual and not gt_teacher_gan:
        raise ValueError("Training both dual branches requires the explicit GT/teacher unconditional-GAN experiment")
    dual_lr_scale = validate_dual_learning_rate_scale(getattr(args, "dual_learning_rate_scale", 1.))
    if dual_lr_scale != 1. and not train_dual:
        raise ValueError("Reduced dual learning rates require trainable SAR/EO adapters and dual towers")
    train_repa = getattr(args, "train_repa_projector", False)
    if (type(train_repa) is not bool or train_repa and (
            not gt_teacher_gan or not train_dual or getattr(args, "relation_loss_weight", None) != 0.)):
        raise ValueError("Training the REPA projector requires the dual-train GT/teacher no-REL experiment")
    teacher_l1_final_scale = getattr(args, "teacher_l1_final_scale", 1.)
    if (type(teacher_l1_final_scale) not in (int, float)
            or teacher_l1_final_scale != (4. if gt_teacher_gan else 1.)):
        raise ValueError("Final teacher L1 scale must be4 for GT/teacher unconditional GAN, otherwise1")
    inherited_scale = getattr(args, "unroll_inherited_grad_scale", 1.)
    if (type(inherited_scale) not in (int, float) or inherited_scale not in (.1, 1.)
            or inherited_scale != 1. and not (teacher_gan or gt_teacher_gan)):
        raise ValueError("Inherited gradient scale must be1, or0.1 for an unconditional GAN experiment")
    if teacher_gan:
        if (not teacher or stability or transition or teacher_transition or extension is not None
                or getattr(args, "allow_validation_guidance_change", False)):
            raise ValueError("Unconditional teacher GAN starts only from SAR90000 or resumes its exact native state")
        if (normalized or args.guidance_scale != 1.5 or args.num_iter != END_STEP
                or getattr(args, "ema_decay", None) != .999
                or getattr(args, "eval_weights", None) != "ema"
                or getattr(args, "patchgan_weight_decay", None) != .01
                or getattr(args, "weight_decay", None) != .01
                or getattr(args, "init_weights", "raw") != "raw"):
            raise ValueError("Unconditional teacher GAN requires raw S/GAN0.6, G/D decay0.01 and EMA0.999 validation")
    if gt_teacher_gan:
        if (teacher or teacher_gan or stability or transition or teacher_transition
                or extension is not None or getattr(args, "allow_validation_guidance_change", False)):
            raise ValueError("GT/teacher unconditional GAN starts only from SAR90000 or resumes its exact native state")
        if (normalized or args.guidance_scale != 1.5 or args.num_iter != END_STEP
                or inherited_scale != .1
                or any(getattr(args, key, None) != .5 for key in REMOVED_LOSS_WEIGHTS[:-1])
                or type(getattr(args, "relation_loss_weight", None)) not in (int, float)
                or args.relation_loss_weight not in (0., .5)
                or getattr(args, "ema_decay", None) != .999
                or getattr(args, "eval_weights", None) != "ema"
                or getattr(args, "patchgan_weight_decay", None) != .01
                or getattr(args, "weight_decay", None) != .01
                or getattr(args, "init_weights", "raw") != "raw"):
            raise ValueError("GT/teacher unconditional GAN requires original auxiliary weights, final L1x4, inherited gradient0.1, G/D decay0.01 and EMA0.999")
    if extension is not None:
        if type(extension) is not int or extension != TRAINING_EXTENSION["end_step"]:
            raise ValueError("The native training extension must end at150000")
        if (normalized or args.guidance_scale != 1.5
                or getattr(args, "allow_validation_guidance_change", False)
                or args.num_iter != extension):
            raise ValueError("Extension requires raw S/GAN0.6, unchanged CFG1.5 and num_iter150000")
    required = {
        "patchgan_loss_weight": .5 if normalized else .6,
        "final_num_processes": 2, "batch_size": 4, "gradient_accumulation_steps": 2,
        "condition_drop_prob": 0., "second_step_condition_drop_prob": .1,
        "guidance_scale": args.guidance_scale, "guidance_interval_min": .25, "guidance_interval_max": .75,
        "eval_update_interval": 180, "gradient_checkpointing": False,
        "pit_gradient_checkpointing": True,
        "pixelgen_feature_checkpointing": True, "use_ema": stability or teacher_gan or gt_teacher_gan,
        "lr_scheduler": "constant", "cosine_min_ratio": 1.,
        "learning_rate": 5e-5, "patchgan_learning_rate": 5e-5, "num_warmup": 0,
    }
    for key, expected in required.items():
        if getattr(args, key, None) != expected:
            raise ValueError(f"Last-step CFG continuation requires {key}={expected!r}")
    baseline = copy.copy(args)
    baseline.train_dual_branches = False
    baseline.train_repa_projector = False
    baseline.dual_learning_rate_scale = 1.
    if gt_teacher_gan and args.relation_loss_weight == 0.:
        baseline.relation_loss_weight = .5
    if teacher:
        for key in REMOVED_LOSS_WEIGHTS:
            setattr(baseline, key, .5)
    if stability or teacher_gan or gt_teacher_gan:
        baseline.use_ema = False
        baseline.patchgan_weight_decay = 0.
        baseline.pixrestore_stability = baseline.allow_stability_change = False
        baseline.teacher_gan_unconditional = False
        baseline.gt_teacher_gan_unconditional = False
        baseline.teacher_l1_final_scale = 1.
    if extension is not None:
        baseline.num_iter = END_STEP
    baseline.guidance_scale = 1.
    # The existing contract validates the otherwise identical S and GAN setup.
    # Keep the actual GAN coefficient in the exported recipe below.
    baseline.patchgan_loss_weight = .5
    # Reuse old supervised-objective checks on a copy; the actual run binds a
    # constant G/D rate. Legacy scheduler serialization remains compatible.
    baseline.lr_scheduler, baseline.cosine_min_ratio = "cosine", .1
    unroll.validate_args(baseline)
    return baseline


def make_contract(args, *, num_processes=2):
    if num_processes != 2:
        raise ValueError("Last-step CFG continuation requires exactly two processes")
    baseline = validate_args(args)
    marker = unroll.make_contract(baseline, num_processes=num_processes)
    marker.update(copy.deepcopy(SEMANTICS))
    if not getattr(args, "non_gan_normalization", True):
        marker["loss_normalization"] = copy.deepcopy(RAW_LOSS_NORMALIZATION)
    marker["validation_sampling"] = validation_sampling(args.guidance_scale)
    marker["recipe"] = {key: copy.deepcopy(getattr(args, key)) for key in RECIPE_FIELDS}
    if getattr(args, "extend_to_step", None) is not None:
        marker[EXTENSION_KEY] = copy.deepcopy(TRAINING_EXTENSION)
    if getattr(args, "pixrestore_stability", False):
        marker[STABILITY_KEY] = copy.deepcopy(STABILITY_POLICY)
        marker["recipe"].update(ema_decay=.9999, eval_weights="ema")
    if getattr(args, "teacher_supervision", False):
        marker[TEACHER_SUPERVISION_KEY] = copy.deepcopy(TEACHER_SUPERVISION_POLICY)
        marker.update(copy.deepcopy(TEACHER_SUPERVISION_SEMANTICS))
    if getattr(args, "teacher_gan_unconditional", False):
        marker[TEACHER_GAN_UNCONDITIONAL_KEY] = copy.deepcopy(TEACHER_GAN_UNCONDITIONAL_POLICY)
        marker.update(copy.deepcopy(TEACHER_GAN_UNCONDITIONAL_SEMANTICS))
        marker[TEACHER_SUPERVISION_KEY]["gan_real_target"] = "detached_teacher_endpoint"
        marker["recipe"].update(teacher_gan_unconditional=True, ema_decay=.999, eval_weights="ema")
    if getattr(args, "gt_teacher_gan_unconditional", False):
        marker[GT_TEACHER_GAN_UNCONDITIONAL_KEY] = copy.deepcopy(GT_TEACHER_GAN_UNCONDITIONAL_POLICY)
        marker.update(copy.deepcopy(GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS))
        marker["recipe"].update(gt_teacher_gan_unconditional=True, teacher_l1_final_scale=4.,
                                ema_decay=.999, eval_weights="ema")
    if getattr(args, "unroll_inherited_grad_scale", 1.) != 1.:
        marker[UNROLL_INHERITED_GRADIENT_KEY] = copy.deepcopy(UNROLL_INHERITED_GRADIENT_POLICY)
        marker["recipe"]["unroll_inherited_grad_scale"] = .1
    if getattr(args, "train_dual_branches", False):
        marker[TRAIN_DUAL_BRANCHES_KEY] = copy.deepcopy(TRAIN_DUAL_BRANCHES_POLICY)
        marker.update(copy.deepcopy(TRAIN_DUAL_BRANCHES_SEMANTICS))
        marker["recipe"]["train_dual_branches"] = True
    if getattr(args, "gt_teacher_gan_unconditional", False) and args.relation_loss_weight == 0.:
        marker[NO_RELATION_LOSS_KEY] = copy.deepcopy(NO_RELATION_LOSS_POLICY)
        marker.update(copy.deepcopy(NO_RELATION_LOSS_SEMANTICS))
        marker[GT_TEACHER_GAN_UNCONDITIONAL_KEY]["relation_enabled"] = False
        if TRAIN_DUAL_BRANCHES_KEY in marker:
            marker[TRAIN_DUAL_BRANCHES_KEY].update(
                relation_parameter_gradient=False, relation_gradient_direction="disabled_not_computed")
    if getattr(args, "train_repa_projector", False):
        marker[TRAIN_REPA_PROJECTOR_KEY] = copy.deepcopy(TRAIN_REPA_PROJECTOR_POLICY)
        marker.update(copy.deepcopy(TRAIN_REPA_PROJECTOR_SEMANTICS))
        marker["recipe"]["train_repa_projector"] = True
        marker[TRAIN_DUAL_BRANCHES_KEY].update(trainable_parameter_prefixes=copy.deepcopy(TRAIN_REPA_PREFIXES),
                                              repa_projector_trainable=True)
    dual_lr_scale = getattr(args, "dual_learning_rate_scale", 1.)
    if dual_lr_scale != 1.:
        marker[DUAL_LEARNING_RATE_KEY] = dual_learning_rate_policy(dual_lr_scale)
        marker["recipe"]["dual_learning_rate_scale"] = float(dual_lr_scale)
    return marker


def _without_inherited_gradient_policy(metadata):
    """Validate the gradient-only change without altering legacy checkpoint contracts."""
    marker = metadata[MARKER]
    policy = marker.get(UNROLL_INHERITED_GRADIENT_KEY)
    if (not any(key in marker for key in (TEACHER_GAN_UNCONDITIONAL_KEY, GT_TEACHER_GAN_UNCONDITIONAL_KEY))
            or not isinstance(policy, dict)
            or policy != UNROLL_INHERITED_GRADIENT_POLICY
            or any(type(policy.get(key)) is not type(value)
                   for key, value in UNROLL_INHERITED_GRADIENT_POLICY.items())):
        raise ValueError("Unknown inherited-gradient policy; all second-call losses must use scale0.1")
    for record in (metadata, marker.get("recipe"), metadata.get("training_recipe")):
        if (not isinstance(record, dict)
                or type(record.get("unroll_inherited_grad_scale")) not in (int, float)
                or record.get("unroll_inherited_grad_scale") != .1):
            raise ValueError("Inherited-gradient metadata and both recipes must agree on scale0.1")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(UNROLL_INHERITED_GRADIENT_KEY)
    for record in (canonical, canonical[MARKER]["recipe"], canonical["training_recipe"]):
        record.pop("unroll_inherited_grad_scale")
    return canonical


def _without_teacher_gan_unconditional(metadata):
    """Validate the fresh unconditional-D policy before reusing legacy target checks."""
    marker = metadata[MARKER]
    policy = marker.get(TEACHER_GAN_UNCONDITIONAL_KEY)
    if (not isinstance(policy, dict) or policy != TEACHER_GAN_UNCONDITIONAL_POLICY
            or any(type(policy.get(key)) is not type(value)
                   for key, value in TEACHER_GAN_UNCONDITIONAL_POLICY.items())
            or any(key in marker for key in (STABILITY_KEY, EXTENSION_KEY))
            or any(marker.get(key) != value for key, value in TEACHER_GAN_UNCONDITIONAL_SEMANTICS.items())):
        raise ValueError("Unknown unconditional teacher-GAN policy or conflicting state transition")
    expected_teacher_policy = {**TEACHER_SUPERVISION_POLICY, "gan_real_target": "detached_teacher_endpoint"}
    if marker.get(TEACHER_SUPERVISION_KEY) != expected_teacher_policy:
        raise ValueError("Unconditional teacher GAN requires teacher FM/perceptual/GAN targets and GT REPA")
    required = {"teacher_gan_unconditional": True, "use_ema": True,
                "patchgan_loss_weight": .6, "patchgan_weight_decay": .01, "weight_decay": .01,
                "ema_decay": .999, "eval_weights": "ema", "guidance_scale": 1.5}
    for recipe in (marker.get("recipe"), metadata.get("training_recipe")):
        if (not isinstance(recipe, dict) or any(recipe.get(key) != value for key, value in required.items())
                or recipe.get("teacher_gan_unconditional") is not True or recipe.get("use_ema") is not True):
            raise ValueError("Unconditional teacher-GAN recipes disagree on the objective, D decay or EMA")
    expected = {
        "teacher_gan_unconditional": True,
        "patchgan_real_source": "teacher_endpoint",
        "patchgan_discriminator_type": "dino_multilayer",
        "patchgan_discriminator_input": "optical_rgb_only_no_sar_condition",
        "pixrestore_discriminator_loss_weight": .6,
        "patchgan_weight_decay": .01,
        "ema_enabled": True, "ema_decay": .999, "ema_dtype": "float32",
        "ema_update_unit": "successful_optimizer_step", "ema_validation_weights": "ema",
        "weights_variant": "raw",
    }
    if (any(metadata.get(key) != value for key, value in expected.items())
            or metadata.get("teacher_gan_unconditional") is not True or metadata.get("ema_enabled") is not True
            or any(type(metadata.get(key)) is not int or metadata[key] < 0
                   for key in ("ema_start_step", "ema_num_updates"))):
        raise ValueError("Unconditional teacher-GAN metadata requires teacher real, fresh unconditional D and EMA0.999")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(TEACHER_GAN_UNCONDITIONAL_KEY)
    canonical[MARKER].update({key: copy.deepcopy(SEMANTICS[key])
                             for key in TEACHER_GAN_UNCONDITIONAL_SEMANTICS})
    canonical[MARKER][TEACHER_SUPERVISION_KEY] = copy.deepcopy(TEACHER_SUPERVISION_POLICY)
    for recipe in (canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.update(use_ema=False, patchgan_weight_decay=0.)
        for key in ("teacher_gan_unconditional", "ema_decay", "eval_weights"):
            recipe.pop(key, None)
    for key in tuple(canonical):
        if key.startswith("ema_"):
            canonical.pop(key)
    canonical.pop("teacher_gan_unconditional")
    canonical.update(patchgan_weight_decay=0., pixrestore_discriminator_loss_weight=1.,
                     patchgan_real_source="clean_eo")
    return canonical


def _without_gt_teacher_gan_unconditional(metadata):
    """Validate GT plus teacher auxiliaries, then check unchanged legacy invariants."""
    marker = metadata[MARKER]
    policy = marker.get(GT_TEACHER_GAN_UNCONDITIONAL_KEY)
    if (not isinstance(policy, dict) or policy != GT_TEACHER_GAN_UNCONDITIONAL_POLICY
            or any(type(policy.get(key)) is not type(value)
                   for key, value in GT_TEACHER_GAN_UNCONDITIONAL_POLICY.items())
            or any(key in marker for key in (
                STABILITY_KEY, EXTENSION_KEY, TEACHER_SUPERVISION_KEY, TEACHER_GAN_UNCONDITIONAL_KEY))
            or any(marker.get(key) != value for key, value in GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS.items())):
        raise ValueError("Unknown GT/teacher unconditional-GAN policy or conflicting objective")
    if UNROLL_INHERITED_GRADIENT_KEY not in marker:
        raise ValueError("GT/teacher unconditional GAN requires inherited-gradient scale0.1 policy")
    canonical = _without_inherited_gradient_policy(metadata)
    required = {
        "gt_teacher_gan_unconditional": True, "teacher_l1_final_scale": 4.,
        "use_ema": True, "patchgan_loss_weight": .6, "patchgan_weight_decay": .01,
        "weight_decay": .01, "ema_decay": .999, "eval_weights": "ema", "guidance_scale": 1.5,
        **{key: .5 for key in REMOVED_LOSS_WEIGHTS},
    }
    for recipe in (marker.get("recipe"), metadata.get("training_recipe")):
        if (not isinstance(recipe, dict) or any(recipe.get(key) != value for key, value in required.items())
                or recipe.get("gt_teacher_gan_unconditional") is not True or recipe.get("use_ema") is not True
                or recipe.get("teacher_supervision", False) is not False
                or recipe.get("teacher_gan_unconditional", False) is not False
                or type(recipe.get("teacher_l1_final_scale")) not in (int, float)):
            raise ValueError("GT/teacher unconditional-GAN recipes disagree on GT targets, auxiliary weights, final L1x4 or EMA")
    expected = {
        "gt_teacher_gan_unconditional": True, "teacher_l1_final_scale": 4.,
        "teacher_supervision": False, "teacher_gan_unconditional": False,
        "relation_enabled": True, "separate_teacher_auxiliary_enabled": True,
        "supervision_target": "paired_GT_EO", "pixelgen_target": "paired_GT_EO",
        "repa_target": "paired_GT_EO",
        "flow_matching_target": "0.5*(MSE(first,GT)+4*MSE(final,GT))",
        "teacher_l1": GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS["teacher_l1"],
        "teacher_auxiliary_loss_enabled": True, "teacher_dino_in_non_gan_sum": True,
        "patchgan_real_source": "clean_eo", "patchgan_discriminator_type": "dino_multilayer",
        "patchgan_discriminator_input": "optical_rgb_only_no_sar_condition",
        "pixrestore_discriminator_loss_weight": .6, "patchgan_weight_decay": .01,
        "ema_enabled": True, "ema_decay": .999, "ema_dtype": "float32",
        "ema_update_unit": "successful_optimizer_step", "ema_validation_weights": "ema",
        "weights_variant": "raw", **{key: .5 for key in REMOVED_LOSS_WEIGHTS},
    }
    if (any(metadata.get(key) != value for key, value in expected.items())
            or any(type(metadata.get(key)) is not bool for key in (
                "gt_teacher_gan_unconditional", "teacher_supervision", "teacher_gan_unconditional",
                "relation_enabled", "separate_teacher_auxiliary_enabled", "ema_enabled"))
            or type(metadata.get("teacher_l1_final_scale")) not in (int, float)
            or any(type(metadata.get(key)) is not int or metadata[key] < 0
                   for key in ("ema_start_step", "ema_num_updates"))):
        raise ValueError("GT/teacher unconditional-GAN metadata requires GT targets, teacher auxiliaries, fresh unconditional D and EMA0.999")
    canonical[MARKER].pop(GT_TEACHER_GAN_UNCONDITIONAL_KEY)
    canonical[MARKER].update({key: copy.deepcopy(SEMANTICS[key])
                             for key in GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS})
    for recipe in (canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.update(use_ema=False, patchgan_weight_decay=0.)
        for key in ("gt_teacher_gan_unconditional", "teacher_l1_final_scale", "ema_decay", "eval_weights"):
            recipe.pop(key, None)
    for key in tuple(canonical):
        if key.startswith("ema_"):
            canonical.pop(key)
    canonical.pop("gt_teacher_gan_unconditional")
    canonical.pop("teacher_l1_final_scale")
    canonical.update(patchgan_weight_decay=0., pixrestore_discriminator_loss_weight=1.,
                     patchgan_discriminator_type="sar_conditional_dino_multilayer")
    return canonical


def _without_train_dual_branches(metadata):
    """Validate trainability and optimizer topology before reusing frozen-recipe checks."""
    marker = metadata[MARKER]
    policy = marker.get(TRAIN_DUAL_BRANCHES_KEY)
    if (GT_TEACHER_GAN_UNCONDITIONAL_KEY not in marker
            or not isinstance(policy, dict) or policy != TRAIN_DUAL_BRANCHES_POLICY
            or any(type(policy.get(key)) is not type(value)
                   for key, value in TRAIN_DUAL_BRANCHES_POLICY.items())
            or any(marker.get(key) != value for key, value in TRAIN_DUAL_BRANCHES_SEMANTICS.items())):
        raise ValueError("Unknown dual-branch trainability or generator optimizer migration policy")
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if not isinstance(record, dict) or record.get("train_dual_branches") is not True:
            raise ValueError("Dual-branch trainability must agree in model metadata and both recipes")
    if (metadata.get("freeze_eo_branch") is not False or metadata.get("freeze_sar_branch") is not False
            or metadata.get("relation_loss_parameter_gradient") is not True
            or metadata.get("generator_trainable_parameter_prefixes") != TRAIN_DUAL_PREFIXES
            or metadata.get("generator_optimizer_group_names") != TRAIN_DUAL_OPTIMIZER_GROUPS):
        raise ValueError("Dual-branch metadata requires both trainable adapters/towers and seven generator groups")
    backbone = metadata.get("reflow_backbone_config", {})
    expected_backbone_policy = {
        "version": 1, "trainable_parameter_prefixes": TRAIN_DUAL_PREFIXES,
        "optimizer_groups": TRAIN_DUAL_OPTIMIZER_GROUPS,
        "frozen_operations_keep_input_gradients": True,
    }
    if (not isinstance(backbone, dict)
            or backbone.get("dual_branch_trainability") != expected_backbone_policy
            or "frozen_dual_policy" in backbone
            or backbone.get("train_repa_projector") is not False
            or any(backbone.get(key) is not True for key in (
                "train_eo_adapter", "train_eo_dual_towers", "train_sar_adapter", "train_sar_dual_towers"))
            or any(backbone.get(key) is not False for key in (
                "freeze_eo", "freeze_eo_dual_towers", "freeze_sar_dual_towers"))):
        raise ValueError("Backbone metadata must describe trainable dual adapters/towers and a frozen REPA projector")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(TRAIN_DUAL_BRANCHES_KEY)
    original_semantics = {**SEMANTICS, **GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS}
    canonical[MARKER].update({key: copy.deepcopy(original_semantics[key])
                             for key in TRAIN_DUAL_BRANCHES_SEMANTICS})
    for record in (canonical, canonical[MARKER]["recipe"], canonical["training_recipe"]):
        record.pop("train_dual_branches")
    canonical.update(freeze_eo_branch=True, freeze_sar_branch=True,
                     relation_loss_parameter_gradient=False)
    canonical.pop("generator_trainable_parameter_prefixes")
    canonical.pop("generator_optimizer_group_names")
    canonical["reflow_backbone_config"].pop("dual_branch_trainability")
    return canonical


def _without_relation_loss(metadata):
    """Validate complete REL removal without weakening older REL-enabled checkpoints."""
    marker = metadata[MARKER]
    policy = marker.get(NO_RELATION_LOSS_KEY)
    expected_gt = {**GT_TEACHER_GAN_UNCONDITIONAL_POLICY, "relation_enabled": False}
    if (not isinstance(policy, dict) or policy != NO_RELATION_LOSS_POLICY
            or any(type(policy.get(key)) is not type(value) for key, value in NO_RELATION_LOSS_POLICY.items())
            or marker.get(GT_TEACHER_GAN_UNCONDITIONAL_KEY) != expected_gt
            or any(marker.get(key) != value for key, value in NO_RELATION_LOSS_SEMANTICS.items())):
        raise ValueError("No-REL policy must disable REL computation and preserve GT/teacher supervision")
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if (not isinstance(record, dict) or type(record.get("relation_loss_weight")) not in (int, float)
                or record.get("relation_loss_weight") != 0.):
            raise ValueError("No-REL checkpoint and both recipes must retain zero relation weight")
    if (metadata.get("no_relation_loss") is not True
            or any(metadata.get(key) is not False for key in (
                "relation_enabled", "relation_computed", "relation_loss_parameter_gradient"))):
        raise ValueError("No-REL metadata must omit relation computation and parameter gradients")
    train_dual = TRAIN_DUAL_BRANCHES_KEY in marker
    if train_dual and marker[TRAIN_DUAL_BRANCHES_KEY] != {
        **TRAIN_DUAL_BRANCHES_POLICY, "relation_parameter_gradient": False,
        "relation_gradient_direction": "disabled_not_computed",
    }:
        raise ValueError("Trainable dual branches must not re-enable the removed REL objective")
    canonical = copy.deepcopy(metadata)
    canonical.pop("no_relation_loss")
    canonical[MARKER].pop(NO_RELATION_LOSS_KEY)
    canonical[MARKER][GT_TEACHER_GAN_UNCONDITIONAL_KEY] = copy.deepcopy(GT_TEACHER_GAN_UNCONDITIONAL_POLICY)
    old_semantics = {**SEMANTICS, **GT_TEACHER_GAN_UNCONDITIONAL_SEMANTICS}
    if train_dual:
        canonical[MARKER][TRAIN_DUAL_BRANCHES_KEY] = copy.deepcopy(TRAIN_DUAL_BRANCHES_POLICY)
        old_semantics.update(TRAIN_DUAL_BRANCHES_SEMANTICS)
    canonical[MARKER].update({key: copy.deepcopy(old_semantics[key]) for key in NO_RELATION_LOSS_SEMANTICS})
    for record in (canonical, canonical[MARKER]["recipe"], canonical["training_recipe"]):
        record["relation_loss_weight"] = .5
    canonical.update(relation_enabled=True, relation_computed=True,
                     relation_loss_parameter_gradient=train_dual)
    return canonical


def _without_dual_learning_rate(metadata):
    """Validate rate provenance before applying unchanged legacy objective checks."""
    marker = metadata[MARKER]
    policy = marker.get(DUAL_LEARNING_RATE_KEY)
    if not isinstance(policy, dict):
        raise ValueError("Reduced dual learning rates require their explicit optimizer policy")
    scale = validate_dual_learning_rate_scale(policy.get("scale"))
    if (scale == 1. or policy != dual_learning_rate_policy(scale)
            or TRAIN_DUAL_BRANCHES_KEY not in marker):
        raise ValueError("Unknown dual learning-rate profile or frozen dual branches")
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if (not isinstance(record, dict)
                or validate_dual_learning_rate_scale(record.get("dual_learning_rate_scale")) != scale):
            raise ValueError("Dual learning-rate scale must agree in metadata and both recipes")
    expected_rates = generator_group_base_lrs(
        TRAIN_DUAL_OPTIMIZER_GROUPS, learning_rate=5e-5, dual_learning_rate_scale=scale)
    if (metadata.get("generator_optimizer_group_names") != TRAIN_DUAL_OPTIMIZER_GROUPS
            or metadata.get("generator_optimizer_group_learning_rates") != expected_rates):
        raise ValueError("Generator optimizer learning rates must match the explicit dual profile")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(DUAL_LEARNING_RATE_KEY)
    canonical.pop("dual_learning_rate_scale")
    canonical.pop("generator_optimizer_group_learning_rates")
    for recipe in (canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.pop("dual_learning_rate_scale")
    return canonical


def _without_train_repa_projector(metadata):
    """Validate projector training while preserving the existing seven-group Adam state."""
    marker = metadata[MARKER]
    policy = marker.get(TRAIN_REPA_PROJECTOR_KEY)
    expected_dual = {
        **TRAIN_DUAL_BRANCHES_POLICY, "relation_parameter_gradient": False,
        "relation_gradient_direction": "disabled_not_computed", "repa_projector_trainable": True,
        "trainable_parameter_prefixes": TRAIN_REPA_PREFIXES,
    }
    if (not isinstance(policy, dict) or policy != TRAIN_REPA_PROJECTOR_POLICY
            or any(type(policy.get(key)) is not type(value)
                   for key, value in TRAIN_REPA_PROJECTOR_POLICY.items())
            or NO_RELATION_LOSS_KEY not in marker
            or marker.get(TRAIN_DUAL_BRANCHES_KEY) != expected_dual
            or any(marker.get(key) != value for key, value in TRAIN_REPA_PROJECTOR_SEMANTICS.items())):
        raise ValueError("Trainable REPA projector requires the explicit dual/no-REL policy and preserved seven-group Adam state")
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if not isinstance(record, dict) or record.get("train_repa_projector") is not True:
            raise ValueError("REPA projector trainability must agree in model metadata and both recipes")
    backbone = metadata.get("reflow_backbone_config", {})
    if (metadata.get("generator_trainable_parameter_prefixes") != TRAIN_REPA_PREFIXES
            or metadata.get("generator_optimizer_group_names") != TRAIN_DUAL_OPTIMIZER_GROUPS
            or not isinstance(backbone, dict) or backbone.get("train_repa_projector") is not True
            or backbone.get("repa_projector_trainability") != TRAIN_REPA_BACKBONE_POLICY
            or backbone.get("dual_branch_trainability", {}).get("trainable_parameter_prefixes") != TRAIN_REPA_PREFIXES
            or "repa_projector" not in backbone.get("trainable_components", [])
            or "repa_projector" in backbone.get("frozen_components", [])):
        raise ValueError("Backbone metadata must train the REPA projector in its existing optimizer group")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(TRAIN_REPA_PROJECTOR_KEY)
    canonical[MARKER][TRAIN_DUAL_BRANCHES_KEY].update(
        trainable_parameter_prefixes=copy.deepcopy(TRAIN_DUAL_PREFIXES), repa_projector_trainable=False)
    canonical[MARKER].update({key: copy.deepcopy(TRAIN_DUAL_BRANCHES_SEMANTICS[key])
                             for key in TRAIN_REPA_PROJECTOR_SEMANTICS})
    canonical["train_repa_projector"] = False
    canonical["generator_trainable_parameter_prefixes"] = copy.deepcopy(TRAIN_DUAL_PREFIXES)
    for recipe in (canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.pop("train_repa_projector")
    backbone = canonical["reflow_backbone_config"]
    backbone.pop("repa_projector_trainability")
    backbone["train_repa_projector"] = False
    backbone["dual_branch_trainability"]["trainable_parameter_prefixes"] = copy.deepcopy(TRAIN_DUAL_PREFIXES)
    backbone["trainable_components"] = [name for name in backbone["trainable_components"] if name != "repa_projector"]
    backbone["frozen_components"] = ["repa_projector", *backbone.get("frozen_components", [])]
    return canonical


def _without_teacher_supervision(metadata):
    """Validate changed targets explicitly, then validate inherited invariants on a copy."""
    marker = metadata[MARKER]
    if (marker.get(TEACHER_SUPERVISION_KEY) != TEACHER_SUPERVISION_POLICY
            or any(marker.get(key) != value for key, value in TEACHER_SUPERVISION_SEMANTICS.items())
            or metadata.get("teacher_supervision") is not True
            or metadata.get("supervision_target") != "frozen_teacher_endpoint"
            or metadata.get("relation_enabled") is not False
            or metadata.get("separate_teacher_auxiliary_enabled") is not False):
        raise ValueError("Teacher supervision checkpoint has inconsistent targets or removed-loss metadata")
    for recipe in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if any(recipe.get(key) != 0. for key in REMOVED_LOSS_WEIGHTS):
            raise ValueError("Teacher supervision checkpoints must keep all separate teacher/REL weights zero")
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(TEACHER_SUPERVISION_KEY)
    canonical[MARKER].update({key: copy.deepcopy(SEMANTICS[key]) for key in TEACHER_SUPERVISION_SEMANTICS})
    for recipe in (canonical, canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.update({key: .5 for key in REMOVED_LOSS_WEIGHTS})
    return canonical


def _validate_stability_metadata(metadata, marker):
    policy = marker.get(STABILITY_KEY)
    if (not isinstance(policy, dict) or policy != STABILITY_POLICY
            or any(type(policy.get(key)) is not type(value) for key, value in STABILITY_POLICY.items())):
        raise ValueError("Unknown PixRestore stability policy")
    required = {"use_ema": True, "patchgan_weight_decay": .01,
                "ema_decay": .9999, "eval_weights": "ema"}
    for recipe in (marker.get("recipe"), metadata.get("training_recipe")):
        if (not isinstance(recipe, dict)
                or any(recipe.get(key) != value for key, value in required.items())
                or recipe.get("use_ema") is not True):
            raise ValueError("Stability checkpoint recipes disagree on D decay or generator EMA")
    expected = {
        "ema_enabled": True, "ema_decay": .9999, "ema_dtype": "float32",
        "ema_update_unit": "successful_optimizer_step", "ema_validation_weights": "ema",
        "weights_variant": "raw", "patchgan_weight_decay": .01,
        "pixrestore_discriminator_loss_weight": .6,
    }
    if (any(metadata.get(key) != value for key, value in expected.items())
            or metadata.get("ema_enabled") is not True
            or any(type(metadata.get(key)) is not int or metadata[key] < 0
                   for key in ("ema_start_step", "ema_num_updates"))):
        raise ValueError("Stability checkpoint must preserve raw training weights with valid generator EMA metadata")
    if (marker.get("loss_normalization") != RAW_LOSS_NORMALIZATION
            or marker["recipe"].get("guidance_scale") != 1.5):
        raise ValueError("Stability preserves the raw supervised objective and CFG1.5")


def _without_stability(metadata):
    """Canonical validation copy; never rewrite the actual saved contract."""
    canonical = copy.deepcopy(metadata)
    canonical[MARKER].pop(STABILITY_KEY)
    for recipe in (canonical[MARKER]["recipe"], canonical["training_recipe"]):
        recipe.update(use_ema=False, patchgan_weight_decay=0.)
        recipe.pop("ema_decay", None)
        recipe.pop("eval_weights", None)
    for key in tuple(canonical):
        if key.startswith("ema_"):
            canonical.pop(key)
    canonical["patchgan_weight_decay"] = 0.
    canonical["pixrestore_discriminator_loss_weight"] = 1.
    return canonical


def validate_native_metadata(metadata, expected=None):
    """Validate native provenance while reusing the original objective checks on copies."""
    marker = metadata.get(MARKER)
    if not isinstance(marker, dict) or expected is not None and marker != expected:
        raise ValueError("Missing or incompatible last-step CFG source or objective contract")
    if DUAL_LEARNING_RATE_KEY in marker:
        validate_native_metadata(_without_dual_learning_rate(metadata))
        return marker
    if (any(isinstance(record, dict) and record.get("dual_learning_rate_scale", 1.) != 1.
            for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})))
            or "generator_optimizer_group_learning_rates" in metadata):
        raise ValueError("Reduced dual learning rates require their explicit checkpoint policy")
    if TRAIN_REPA_PROJECTOR_KEY in marker:
        validate_native_metadata(_without_train_repa_projector(metadata))
        return marker
    if (any(isinstance(record, dict) and record.get("train_repa_projector", False)
            for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})))
            or "repa_projector_trainability" in metadata.get("reflow_backbone_config", {})):
        raise ValueError("Training the REPA projector requires its explicit checkpoint policy")
    if NO_RELATION_LOSS_KEY in marker:
        validate_native_metadata(_without_relation_loss(metadata))
        return marker
    if metadata.get("no_relation_loss", False):
        raise ValueError("Removing REL requires its explicit no-REL checkpoint policy")
    if TRAIN_DUAL_BRANCHES_KEY in marker:
        validate_native_metadata(_without_train_dual_branches(metadata))
        return marker
    if (any(isinstance(record, dict) and record.get("train_dual_branches", False)
            for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})))
            or "dual_branch_trainability" in metadata.get("reflow_backbone_config", {})):
        raise ValueError("Trainable dual branches require their explicit checkpoint policy")
    if GT_TEACHER_GAN_UNCONDITIONAL_KEY in marker:
        validate_native_metadata(_without_gt_teacher_gan_unconditional(metadata))
        return marker
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if isinstance(record, dict) and (record.get("gt_teacher_gan_unconditional", False)
                                        or record.get("teacher_l1_final_scale", 1.) != 1.):
            raise ValueError("GT/teacher GAN or changed final teacher L1 scale requires its explicit checkpoint policy")
    if UNROLL_INHERITED_GRADIENT_KEY in marker:
        validate_native_metadata(_without_inherited_gradient_policy(metadata))
        return marker
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if isinstance(record, dict) and record.get("unroll_inherited_grad_scale", 1.) != 1.:
            raise ValueError("A changed inherited-gradient scale requires its explicit checkpoint policy")
    if TEACHER_GAN_UNCONDITIONAL_KEY in marker:
        validate_native_metadata(_without_teacher_gan_unconditional(metadata))
        return marker
    if TEACHER_SUPERVISION_KEY in marker:
        validate_native_metadata(_without_teacher_supervision(metadata))
        return marker
    if STABILITY_KEY in marker:
        _validate_stability_metadata(metadata, marker)
        validate_native_metadata(_without_stability(metadata))
        return marker
    end_step = training_end_step(marker)
    extended = EXTENSION_KEY in marker
    scale = marker.get("recipe", {}).get("guidance_scale")
    normalization = marker.get("loss_normalization")
    if normalization not in (LOSS_NORMALIZATION, RAW_LOSS_NORMALIZATION):
        raise ValueError("Unknown non-GAN normalization policy")
    normalized = normalization == LOSS_NORMALIZATION
    if extended and (normalized or scale != 1.5):
        raise ValueError("The training extension preserves raw S/GAN0.6 and validation CFG1.5")
    for key, value in (("end_step", end_step), ("remaining_updates", end_step - SOURCE_STEP)):
        if (extended or key in metadata) and metadata.get(key) != value:
            raise ValueError(f"Checkpoint {key} differs from its explicit training horizon")
    training_recipe = metadata.get("training_recipe", {})
    if not isinstance(training_recipe, dict):
        raise ValueError("Checkpoint training recipe must be a dictionary")
    if (extended or "num_iter" in training_recipe) and training_recipe.get("num_iter") != end_step:
        raise ValueError("Checkpoint training recipe num_iter differs from its stopping horizon")
    semantics = {**SEMANTICS, "validation_sampling": validation_sampling(scale),
                 "loss_normalization": normalization}
    if any(marker.get(key) != value for key, value in semantics.items()):
        raise ValueError("Last-step CFG checkpoint objective or state semantics differ")
    if marker.get("num_processes") != 2:
        raise ValueError("Last-step CFG checkpoint requires two processes")
    required = {
        "patchgan_loss_weight": .5 if normalized else .6,
        "batch_size": 4, "gradient_accumulation_steps": 2,
        "second_step_condition_drop_prob": .1, "eval_update_interval": 180,
        "guidance_scale": scale, "guidance_interval_min": .25, "guidance_interval_max": .75,
        "gradient_checkpointing": False, "pixelgen_feature_checkpointing": True, "use_ema": False,
        "pit_gradient_checkpointing": True,
        "lr_scheduler": "constant", "cosine_min_ratio": 1.,
        "learning_rate": 5e-5, "patchgan_learning_rate": 5e-5, "num_warmup": 0,
    }
    if any(marker.get("recipe", {}).get(key) != value for key, value in required.items()):
        raise ValueError("Last-step CFG checkpoint recipe or runtime topology differs")
    for record in (metadata, marker.get("recipe", {}), metadata.get("training_recipe", {})):
        if "non_gan_normalization" in record and record["non_gan_normalization"] is not normalized:
            raise ValueError("Conflicting non-GAN normalization flags in checkpoint metadata")
    if normalized and "loss_normalization" in metadata and metadata["loss_normalization"] != {
        "formula": "S/stopgrad(sqrt(S+0.01))+0.5*GAN", "power": .5, "eps": .01,
    }:
        raise ValueError("Normalized non-GAN checkpoint has conflicting top-level loss metadata")
    if not normalized and (metadata.get("loss_normalization") != RAW_LOSS_NORMALIZATION
                           or metadata.get("patchgan_loss_weight") != .6
                           or metadata.get("non_gan_normalization") is not False):
        raise ValueError("Raw non-GAN metadata must declare disabled normalization and GAN0.6")
    if (any(key in metadata for key in (original.MARKER, independent.MARKER, unroll.MARKER))
            or metadata.get("training_timestep_sampling") != TIMESTEP_SAMPLING
            or any(metadata.get(key) != required[key] for key in (
                "second_step_condition_drop_prob", "eval_update_interval", "guidance_scale",
                "guidance_interval_min", "guidance_interval_max", "pit_gradient_checkpointing",
                "pixelgen_feature_checkpointing"))):
        raise ValueError("Last-step CFG model metadata contains a foreign sampler, dropout or experiment marker")
    canonical = copy.deepcopy(metadata)
    canonical_marker = canonical.pop(MARKER)
    canonical_marker.pop(EXTENSION_KEY, None)
    canonical_marker.update(copy.deepcopy(unroll.SEMANTICS))
    canonical_marker["recipe"]["guidance_scale"] = 1.
    canonical_marker["recipe"]["patchgan_loss_weight"] = .5
    canonical_marker["recipe"].update(lr_scheduler="cosine", cosine_min_ratio=.1)
    canonical[unroll.MARKER] = canonical_marker
    canonical["guidance_scale"] = 1.
    canonical["training_timestep_sampling"] = copy.deepcopy(unroll.TIMESTEP_SAMPLING)
    unroll.validate_native_metadata(canonical)
    return marker


def validate_stability_ema_files(path, metadata, state, *, expected_decay=.9999):
    """Read only EMA headers and history before admitting a native resume."""
    from safetensors import safe_open

    path = Path(path)
    if not all((path / name).is_file() for name in ("ema.safetensors", "ema_state.json")):
        raise ValueError("Stability resume requires both EMA weights and EMA history")
    ema = json.loads((path / "ema_state.json").read_text())
    if (not isinstance(ema, dict) or type(ema.get("version")) is not int or ema["version"] != 1
            or ema.get("decay") != expected_decay):
        raise ValueError("Unsupported stability EMA state or decay")
    for name in ("start_step", "num_updates"):
        if (type(ema.get(name)) is not int or ema[name] < 0
                or metadata.get("ema_" + name) != ema[name]):
            raise ValueError("EMA history disagrees with checkpoint metadata")
    step = state.get("global_step")
    if (type(step) is not int or ema["start_step"] > step
            or ema["num_updates"] > step - ema["start_step"]):
        raise ValueError("EMA history exceeds the restored training clock")
    parameters, buffers = ema.get("parameter_names"), ema.get("buffer_names")
    for names in (parameters, buffers):
        if (not isinstance(names, list) or any(not isinstance(name, str) for name in names)
                or names != sorted(set(names))):
            raise ValueError("Invalid EMA parameter/buffer name manifest")
    if set(parameters) & set(buffers):
        raise ValueError("EMA parameter and buffer manifests overlap")
    with safe_open(str(path / "model.safetensors"), framework="pt", device="cpu") as raw, \
            safe_open(str(path / "ema.safetensors"), framework="pt", device="cpu") as averaged:
        if set(raw.keys()) != set(averaged.keys()) or set(averaged.keys()) != set(parameters + buffers):
            raise ValueError("EMA tensor names differ from raw generator weights or its manifest")
        for name in raw.keys():
            raw_slice, ema_slice = raw.get_slice(name), averaged.get_slice(name)
            if raw_slice.get_shape() != ema_slice.get_shape():
                raise ValueError(f"EMA tensor shape differs from raw generator: {name}")
            expected_dtype = "F32" if name in parameters else raw_slice.get_dtype()
            if ema_slice.get_dtype() != expected_dtype:
                raise ValueError(f"EMA tensor dtype differs from generator policy: {name}")
    return ema


def validate_native_checkpoint(path, expected, *, allow_validation_guidance_change=False,
                               allow_training_extension=False, allow_stability_change=False,
                               allow_teacher_supervision_change=False):
    path = Path(path).expanduser().resolve()
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    step = state.get("global_step")
    if any(key in metadata.get(MARKER, {}) or key in expected
           for key in (TEACHER_GAN_UNCONDITIONAL_KEY, GT_TEACHER_GAN_UNCONDITIONAL_KEY)):
        if any((allow_validation_guidance_change, allow_training_extension,
                allow_stability_change, allow_teacher_supervision_change)):
            raise ValueError("Unconditional teacher GAN accepts only exact native resume, without forks or extensions")
    if sum(bool(flag) for flag in (allow_validation_guidance_change, allow_training_extension,
                                  allow_stability_change, allow_teacher_supervision_change)) > 1:
        raise ValueError("Training extension, validation guidance and stability transitions cannot be combined")
    if allow_teacher_supervision_change:
        saved = validate_native_metadata(metadata)
        if teacher_supervision_transition_marker(saved) != expected:
            raise ValueError("Only the explicit paired-teacher-target/no-auxiliary/no-REL change is allowed")
    elif allow_stability_change:
        saved = validate_native_metadata(metadata)
        if (metadata.get("ema_enabled", False) or metadata.get("weights_variant", "raw") != "raw"
                or any((path / name).exists() for name in ("ema.safetensors", "ema_state.json"))
                or stability_transition_marker(saved) != expected):
            raise ValueError("Only an exact raw-native to stability transition is allowed")
    elif allow_validation_guidance_change:
        saved = validate_native_metadata(metadata)
        if (EXTENSION_KEY in saved or EXTENSION_KEY in expected
                or saved["recipe"]["guidance_scale"] != 2.5 or expected["recipe"]["guidance_scale"] != 1.5
                or validation_transition_marker(saved, 1.5) != expected):
            raise ValueError("Only an explicit validation-only CFG2.5 -> CFG1.5 transition is allowed")
    elif allow_training_extension:
        saved = validate_native_metadata(metadata)
        if EXTENSION_KEY not in expected:
            raise ValueError("An explicit training extension requires its target contract")
        training_end_step(expected)
        if (expected.get("loss_normalization") != RAW_LOSS_NORMALIZATION
                or expected.get("recipe", {}).get("guidance_scale") != 1.5):
            raise ValueError("Training extension preserves raw S/GAN0.6 and validation CFG1.5")
        if saved != expected and (
                EXTENSION_KEY in saved or type(step) is not int or step != END_STEP
                or {**saved, EXTENSION_KEY: copy.deepcopy(TRAINING_EXTENSION)} != expected):
            raise ValueError("Only a complete native120000 checkpoint may enter the unchanged150000 extension")
    else:
        saved = validate_native_metadata(metadata, expected)
    end_step = training_end_step(saved)
    start_step = END_STEP if EXTENSION_KEY in saved else SOURCE_STEP
    if type(step) is not int or not start_step <= step <= end_step:
        raise ValueError(f"Native last-step CFG checkpoint must be within {start_step}->{end_step}")
    topology = tuple(state.get(key) for key in ("num_processes", "batch_size", "gradient_accumulation_steps"))
    if topology != RUNTIME_TOPOLOGY:
        raise ValueError("Native last-step CFG resume requires exact topology: two GPUs x batch4 x accumulation2")
    if any(key in saved for key in (STABILITY_KEY, TEACHER_GAN_UNCONDITIONAL_KEY,
                                    GT_TEACHER_GAN_UNCONDITIONAL_KEY)):
        validate_stability_ema_files(path, metadata, state,
                                     expected_decay=.9999 if STABILITY_KEY in saved else .999)
    if TRAIN_DUAL_BRANCHES_KEY in saved:
        import torch
        optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True, mmap=True)
        groups = optimizer.get("param_groups", [])
        expected_rates = generator_group_base_lrs(
            TRAIN_DUAL_OPTIMIZER_GROUPS, learning_rate=5e-5,
            dual_learning_rate_scale=saved.get("recipe", {}).get("dual_learning_rate_scale", 1.))
        if (not isinstance(groups, list) or [group.get("name") for group in groups] != TRAIN_DUAL_OPTIMIZER_GROUPS
                or any(not isinstance(group.get("lr"), (int, float))
                       or not math.isclose(group["lr"], rate, rel_tol=1e-10)
                       or group.get("weight_decay") != .01
                       for group, rate in zip(groups, expected_rates))):
            raise ValueError("Native dual-branch resume requires seven generator Adam groups with their saved LR profile and WD0.01")
        del optimizer
    return metadata, state


def ensure_separate_output(root, *, resume=False):
    root = unroll.ensure_separate_output(root, resume=resume)
    resolved, protected = root.resolve(), unroll.DEFAULT_OUTPUT_ROOT.resolve()
    if resolved == protected or protected in resolved.parents or resolved in protected.parents:
        raise ValueError("Use a separate output directory outside the original connected-unroll run")
    return root
