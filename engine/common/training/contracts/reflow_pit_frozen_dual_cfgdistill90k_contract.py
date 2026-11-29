"""Exact SAR-dual-KD90000 provenance and the following30000-update objective."""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

MARKER = "pit_frozen_dual_cfgdistill90k"
SOURCE_STEP, END_STEP = 90000, 120000
SOURCE_CHECKPOINT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_sar_dual_kd_from60k"
    "/sar/milestones/checkpoint-90000"
)
DEFAULT_TEACHER_CHECKPOINT = SOURCE_CHECKPOINT
DEFAULT_OUTPUT_ROOT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_frozen_dual_lpips_dino_cfgdistill_norm_from90000_to120000"
)
SOURCE_FILES = ("model.safetensors", "reflow_pixel_model_config.json", "training_state.json")
DINO_LAYERS = (2, 5, 9, 13, 17, 21)
SAMPLING = {
    "num_inference_steps": 4, "gamma": 1.0, "timestep_eps": .05,
    "guidance_scale": 2.5, "guidance_interval_min": .25, "guidance_interval_max": .5,
    "sway_sampling_coef": 0.0, "flow_time_convention": "unscaled",
}
LOSS_NORMALIZATION = {
    "type": "pixrestore_detached_non_gan_sum", "power": .5, "eps": .01,
    "input": "all_weighted_non_gan_losses_including_teacher_after_timestep_vapa",
    "denominator": "stop_gradient((S+eps)**power)", "gan_normalized": False,
    "scope": "rank_local_microbatch_scalar", "per_term_normalization": False,
}
SEMANTICS = {
    "version": 1, "source_step": SOURCE_STEP, "end_step": END_STEP,
    "remaining_updates": END_STEP - SOURCE_STEP,
    "source_architecture": "PiTSARModel", "source_phase": "sar", "source_stage": "sar_stage3",
    "source_sar_dual_kd_continued": False,
    "student_architecture": "PiTFrozenDualSAR90KModel", "training_timestep": 0.0,
    "student_guidance_scale": 1.0, "teacher_frozen": True, "teacher_checkpointed": False,
    "sampling_input": "same_augmented_sar_and_student_t0_noise", "teacher_sampling": SAMPLING,
    "teacher_target": "detached_clamped_endpoint_minus1_plus1",
    "teacher_l1": "raw_student_vs_detached_clamped_teacher_rgb_mean_absolute_error",
    "teacher_lpips": "same_frozen_GT_LPIPS_network_native_resolution_student_gradient_only",
    "teacher_dino": "same_frozen_GT_DINO_mean_layer_patch_batch_cosine_distance",
    "teacher_dino_layers": list(DINO_LAYERS), "teacher_dino_layer_indexing": "one_based",
    "teacher_dino_preprocessing": "native_resolution_rgb_to_0_1_imagenet_normalize_no_extra_clamp",
    "teacher_dino_feature_normalization": "shared_final_layernorm_exclude_cls_and_registers",
    "teacher_losses_inside_non_gan_sum": True, "loss_normalization": LOSS_NORMALIZATION,
    "trainable_generator_modules": ["transformer.blocks", "transformer.time_in", "pixel_pit"],
    "frozen_generator_modules": ["sar_patch_embed", "opt_patch_embed", "transformer.double_stream", "repa_projector"],
    "relation": "frozen_adapter_clean_GT_EO_vs_SAR_cosine_Gram_offdiagonal_MSE_retained_in_S",
    "relation_parameter_gradient": False,
    "generator_optimizer": "preserve_source_five_Adam_groups_frozen_parameters_grad_none",
    "discriminator_optimizer": "preserve_source_conditional_DINO_heads_and_Adam",
    "state_policy": "preserve_G_D_Adam_rank_RNG_loader_cursor_restart_cosine_at_SAR90000",
    "schedule": {"start_step": SOURCE_STEP, "end_step": END_STEP, "base_lr": 5e-5,
                 "min_ratio": .1, "warmup_steps": 0},
}
RECIPE_FIELDS = (
    "seed", "batch_size", "gradient_accumulation_steps", "mixed_precision",
    "learning_rate", "backbone_lr_scale", "weight_decay", "max_grad_norm",
    "lr_scheduler", "lr_scheduler_num_steps", "num_warmup", "cosine_min_ratio",
    "gamma", "flow_time_convention", "flow_timestep_eps", "flow_timestep_sampling",
    "force_zero_t_ratio", "condition_drop_prob", "repa_loss_weight", "repa_block", "repa_dim",
    "repa_model_name_or_path", "repa_revision", "repa_input_size", "repa_microbatch_size",
    "repa_teacher_dtype", "repa_timestep_weighting", "repa_time_gamma",
    "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_t_min", "pixelgen_start_step",
    "pixelgen_warmup_steps", "pixelgen_time_gamma", "perceptual_time_eps",
    "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "pixelgen_microbatch_size",
    "pixelgen_feature_checkpointing", "dino_layers", "dino_hidden_dim", "dino_feature_dim",
    "relation_loss_weight", "dists_loss_weight", "patchgan_loss_weight", "patchgan_discriminator_type",
    "patchgan_start_step", "patchgan_clean_t_min", "patchgan_warmup_steps", "patchgan_learning_rate",
    "patchgan_weight_decay", "patchgan_max_grad_norm", "patchgan_microbatch_size",
    "teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight", "teacher_microbatch_size",
    "gradient_checkpointing", "train_feeder", "train_feeder_args", "test_feeder", "test_feeder_args",
    "num_inference_steps", "inference_sampler", "guidance_scale", "sway_sampling_coef", "use_ema",
)
SOURCE_PRESERVED_FIELDS = (
    "seed", "train_feeder", "train_feeder_args", "test_feeder", "test_feeder_args",
    "weight_decay", "max_grad_norm", "patchgan_weight_decay", "patchgan_max_grad_norm",
    "mixed_precision", "repa_block", "repa_dim", "repa_model_name_or_path", "repa_revision",
    "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "dino_layers",
)


def _identity(path):
    stat = Path(path).stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@lru_cache(maxsize=32)
def _digest(path, identity):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if _identity(path) != identity:
        raise ValueError(f"Source changed while hashing: {path}")
    return digest.hexdigest()


def validate_source_checkpoint(path):
    path = Path(path).expanduser().resolve()
    if path != SOURCE_CHECKPOINT.resolve():
        raise ValueError(f"Use the requested SAR-dual-KD90000 checkpoint: {SOURCE_CHECKPOINT}")
    metadata = json.loads((path / SOURCE_FILES[1]).read_text())
    state = json.loads((path / SOURCE_FILES[2]).read_text())
    if (metadata.get("architecture") != "PiTSARModel" or metadata.get("final_phase") != "sar"
            or metadata.get("output_head") != "pit" or metadata.get("prediction_type") != "x0"
            or type(state.get("global_step")) is not int or state["global_step"] != SOURCE_STEP
            or state.get("final_completed_stage") != "sar_stage3"
            or metadata.get("freeze_eo_branch") is not True or metadata.get("freeze_sar_branch", False) is not False
            or metadata.get("sar_dual_kd", {}).get("enabled") is not True):
        raise ValueError("Source must be the completed SAR-dual-KD PiTSARModel SAR90000 milestone")
    if metadata.get("flow_time_convention", "unscaled") != "unscaled":
        raise ValueError("Source requires unscaled flow time")
    if metadata.get("final_curriculum", {}).get("recipe", {}).get("gamma", 1.) != 1.:
        raise ValueError("Source requires gamma1 noise")
    return metadata, state


def source_fingerprints(path):
    path = Path(path).expanduser().resolve()
    validate_source_checkpoint(path)
    from safetensors import safe_open
    with safe_open(str(path / SOURCE_FILES[0]), framework="pt", device="cpu") as tensors:
        if not tensors.keys():
            raise ValueError("Source generator is empty")
    return {name: _digest(str(path / name), _identity(path / name)) for name in SOURCE_FILES}


def validate_args(args):
    if Path(args.source_checkpoint).expanduser().resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError("This experiment starts from the requested SAR-dual-KD90000 source")
    if Path(args.teacher_checkpoint).expanduser().resolve() != SOURCE_CHECKPOINT.resolve():
        raise ValueError("The frozen CFG teacher must be the same requested SAR-dual-KD90000 source")
    required = {
        "num_iter": END_STEP, "lr_scheduler_num_steps": END_STEP, "learning_rate": 5e-5,
        "patchgan_learning_rate": 5e-5, "backbone_lr_scale": 1., "lr_scheduler": "cosine",
        "num_warmup": 0, "cosine_min_ratio": .1, "prediction_type": "x0",
        "gamma": 1., "flow_time_convention": "unscaled", "flow_timestep_eps": .05,
        "force_zero_t_ratio": 1., "condition_drop_prob": 0., "repa_loss_weight": .5,
        "repa_time_gamma": 0., "repa_timestep_weighting": "none",
        "pixelgen_lpips_weight": .5, "pixelgen_dino_weight": .5, "relation_loss_weight": .5,
        "dists_loss_weight": 0., "patchgan_loss_weight": .5, "patchgan_discriminator_type": "dino_multilayer",
        "pixelgen_t_min": 0., "pixelgen_start_step": 0, "pixelgen_warmup_steps": 0,
        "pixelgen_time_gamma": 1., "perceptual_time_eps": .05,
        "patchgan_start_step": 0, "patchgan_clean_t_min": 0., "patchgan_warmup_steps": 0,
        "num_inference_steps": 1, "inference_sampler": "euler", "guidance_scale": 1.,
        "sway_sampling_coef": 0., "use_ema": False, "resume_override_learning_rates": False,
    }
    for key, expected in required.items():
        if getattr(args, key) != expected:
            raise ValueError(f"SAR90000 continuation requires {key}={expected!r}")
    if args.init_from_pixel_checkpoint or not args.resume_from_checkpoint:
        raise ValueError("Restore the full source/native state with --resume-from-checkpoint")
    if tuple(args.dino_layers) != DINO_LAYERS:
        raise ValueError("Preserve DINO layers [2,5,9,13,17,21]")
    for key in ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight"):
        value = getattr(args, key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if args.teacher_l1_weight + args.teacher_lpips_weight + args.teacher_dino_weight <= 0:
        raise ValueError("Enable teacher endpoint supervision")
    if type(args.teacher_microbatch_size) is not int or args.teacher_microbatch_size < 1:
        raise ValueError("teacher_microbatch_size must be positive")


def make_contract(args, *, num_processes=2):
    validate_args(args)
    if type(num_processes) is not int or num_processes < 1:
        raise ValueError("num_processes must be a positive integer")
    metadata, _ = validate_source_checkpoint(args.source_checkpoint)
    source_recipe = metadata.get("final_curriculum", {}).get("recipe", {})
    for key in SOURCE_PRESERVED_FIELDS:
        if key in source_recipe and source_recipe[key] != getattr(args, key):
            raise ValueError(f"Preserve the source data/optimizer/feature recipe: {key}")
    fingerprints = source_fingerprints(args.source_checkpoint)
    return {
        **copy.deepcopy(SEMANTICS), "source_checkpoint": str(Path(args.source_checkpoint).expanduser().resolve()),
        "teacher_checkpoint": str(Path(args.teacher_checkpoint).expanduser().resolve()),
        "source_files": fingerprints, "teacher_files": copy.deepcopy(fingerprints),
        "num_processes": num_processes,
        "recipe": {key: copy.deepcopy(getattr(args, key)) for key in RECIPE_FIELDS},
    }


def ensure_separate_output(root, *, resume=False):
    root = Path(root).expanduser().absolute()
    protected = SOURCE_CHECKPOINT.resolve().parents[2]
    resolved = root.resolve()
    if resolved == protected or protected in resolved.parents or resolved in protected.parents:
        raise ValueError("Use a separate output directory outside the source/teacher run")
    if root.is_symlink() or root.exists() and not root.is_dir():
        raise ValueError("Output must be an ordinary directory")
    if not resume and root.exists() and any(p.name != ".launch.lock" for p in root.iterdir()):
        raise ValueError(f"Existing results in {root}; use --resume latest or another --work-dir")
    return root


def validate_native_checkpoint(path, expected):
    path = Path(path).expanduser().resolve()
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    if (metadata.get("architecture") != "PiTFrozenDualSAR90KModel"
            or metadata.get(MARKER) != expected or metadata.get("freeze_eo_branch") is not True
            or metadata.get("freeze_sar_branch") is not True):
        raise ValueError("Native checkpoint differs in architecture, frozen policy, source or objective")
    step = state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step <= END_STEP:
        raise ValueError("Native checkpoint must be within SAR90000->120000")
    return metadata, state


def check_full_state(path, *, num_processes=2):
    path = Path(path)
    names = ["model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
             "custom_checkpoint_0.pkl", "reflow_pixel_model_config.json", "training_state.json",
             *(f"random_states_{rank}.pkl" for rank in range(num_processes))]
    for name in names:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Incomplete training checkpoint: missing {name}")
    from reflow_eo_relation_resume import _check_containers
    _check_containers(path)
