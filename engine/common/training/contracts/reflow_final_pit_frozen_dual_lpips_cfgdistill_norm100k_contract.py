"""Original FULL100k continuation: frozen dual inputs, LPIPS and normalized CFG KD."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from reflow_final_pit_birel_dists_from115k_contract import _same, validate_source_contract as _validate_original
from reflow_final_pit_dists_frozen_dual100k_contract import SOURCE_CHECKPOINT, SOURCE_STEP, END_STEP, TRAINABLE, FROZEN
from reflow_final_pit_teacher_distill_contract import TEACHER_FILES, _digest, _identity

MARKER = "pit_frozen_dual_lpips_cfgdistill_norm100k"
DEFAULT_OUTPUT_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_frozen_dual_lpips_cfgdistill_norm_from100000")
DEFAULT_DINO_OUTPUT_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_frozen_dual_lpips_dino_cfgdistill_norm_from100000")
DEFAULT_TEACHER_CHECKPOINT = SOURCE_CHECKPOINT
SAR_TEACHER_CHECKPOINT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_eo_relation_from60k/sar/milestones/checkpoint-90000")
DEFAULT_L1_WEIGHT = .5
DEFAULT_LPIPS_WEIGHT = .5
DEFAULT_DINO_WEIGHT = 0.0
TEACHER_DINO_LAYERS = (2, 5, 9, 13, 17, 21)
DEFAULT_TEACHER_MICROBATCH_SIZE = 1
NORM_POWER, NORM_EPS = .5, .01
OVERRIDES = {"condition_drop_prob": 0.0, "pixelgen_lpips_weight": .5, "dists_loss_weight": 0.0}
SAMPLING = {
    "num_inference_steps": 4, "gamma": 1.0, "timestep_eps": .05,
    "guidance_scale": 2.5, "guidance_interval_min": .25, "guidance_interval_max": .5,
    "sway_sampling_coef": 0.0, "flow_time_convention": "unscaled",
}
LOSS_NORMALIZATION = {
    "type": "pixrestore_detached_non_gan_sum", "power": NORM_POWER, "eps": NORM_EPS,
    "input": "all_weighted_non_gan_losses_including_teacher_after_timestep_vapa",
    "denominator": "stop_gradient((S+eps)**power)", "gan_normalized": False,
    "scope": "rank_local_microbatch_scalar", "per_term_normalization": False,
}
ACTIVE_TRAINABILITY = {
    "trainable": TRAINABLE, "frozen": FROZEN,
    "repa_projector_trainable": False, "full_generator_finetuning": False,
}
SEMANTICS = {
    "version": 1, "source_step": SOURCE_STEP, "end_step": END_STEP,
    **OVERRIDES, "training_timestep": 0.0, "student_guidance_scale": 1.0,
    "student_endpoint": "actual_output_x0_at_t0_cfg1",
    "teacher_frozen": True, "teacher_checkpointed": False,
    "sampling_input": "same_augmented_sar_and_student_t0_noise",
    "l1": "raw_student_vs_detached_clamped_teacher_minus1_plus1",
    "lpips": "native_gt_lpips_network_and_preprocessing_student_gradient_only",
    "lpips_resolution": "native_training_crop_no_resize", "target_clamp": [-1.0, 1.0],
    "sampling": SAMPLING, "loss_normalization": LOSS_NORMALIZATION,
    "trainable_generator_modules": TRAINABLE, "frozen_generator_modules": FROZEN,
    "relation_loss": "retained_in_non_gan_sum_without_parameter_gradient",
    "gan": "unchanged_G_coefficient_0.5_D_coefficient_1",
    "state_policy": "preserve_G_D_seven_Adam_groups_cosine_rank_rng_loader_cursor",
}
# Version1 is already saved by the LPIPS-only experiment. This extension is
# present only when teacher DINO is enabled; zero preserves the exact v1 dict.
DINO_SEMANTICS = {
    "version": 2,
    "dino": "native_gt_multilayer_DINO_network_and_preprocessing_student_gradient_only",
    "dino_layers": list(TEACHER_DINO_LAYERS),
    "dino_layer_indexing": "one_based_transformer_block_outputs",
    "dino_feature_normalization": "shared_teacher_final_layernorm_per_selected_block",
    "dino_special_tokens": "exclude_cls_and_registers",
    "dino_distance": "one_minus_cosine_similarity_channels_eps1e-8",
    "dino_reduction": "mean_selected_layers_and_spatial_tokens_then_batch_mean",
    "dino_preprocessing": "raw_minus1_plus1_to_0_1_then_imagenet_normalization_no_extra_clamp",
    "dino_resolution": "native_training_crop_no_resize",
    "dino_target": "detached_clamped_CFG_teacher_endpoint",
    "dino_inside_non_gan_sum": True,
}
_OPTIONS = (
    ("teacher_checkpoint", "teacher_checkpoint", str(DEFAULT_TEACHER_CHECKPOINT)),
    ("teacher_l1_weight", "l1_weight", DEFAULT_L1_WEIGHT),
    ("teacher_lpips_weight", "lpips_weight", DEFAULT_LPIPS_WEIGHT),
    ("teacher_dino_weight", "dino_weight", DEFAULT_DINO_WEIGHT),
    ("teacher_microbatch_size", "microbatch_size", DEFAULT_TEACHER_MICROBATCH_SIZE),
)


def resolve_teacher_options(args, metadata):
    saved = metadata.get("final_curriculum", {}).get(MARKER)
    if saved is not None and not isinstance(saved, dict):
        raise ValueError("Invalid LPIPS CFG distillation marker")
    for attribute, key, default in _OPTIONS:
        if getattr(args, attribute, None) is None:
            setattr(args, attribute, saved.get(key, default) if saved is not None else default)
    return args


def validate_teacher_args(args):
    for key in ("teacher_l1_weight", "teacher_lpips_weight", "teacher_dino_weight"):
        value = getattr(args, key, DEFAULT_DINO_WEIGHT if key == "teacher_dino_weight" else None)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    dino_weight = getattr(args, "teacher_dino_weight", DEFAULT_DINO_WEIGHT)
    if args.teacher_l1_weight + args.teacher_lpips_weight + dino_weight <= 0:
        raise ValueError("Enable at least one teacher endpoint loss")
    if dino_weight > 0:
        layers = getattr(args, "dino_layers", None)
        if not isinstance(layers, (list, tuple)) or tuple(layers) != TEACHER_DINO_LAYERS:
            raise ValueError("Teacher DINO must use the original GT DINO layers [2,5,9,13,17,21]")
    if type(args.teacher_microbatch_size) is not int or args.teacher_microbatch_size < 1:
        raise ValueError("teacher_microbatch_size must be a positive integer")
    return _teacher_identity(args.teacher_checkpoint)


def _teacher_identity(checkpoint):
    path = Path(checkpoint).expanduser().resolve()
    if path == SOURCE_CHECKPOINT.resolve():
        return "PiTFullModel", "full", 100000
    if path == SAR_TEACHER_CHECKPOINT.resolve():
        return "PiTSARModel", "sar", 90000
    raise ValueError("Use the original FULL100000 or EO-relation SAR90000 milestone teacher")


def teacher_fingerprints(checkpoint):
    """Read-only metadata/asset audit; never allocate teacher weights or touch CUDA."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    architecture, phase, step = _teacher_identity(checkpoint)
    metadata = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
    state = json.loads((checkpoint / "training_state.json").read_text())
    if (metadata.get("architecture") != architecture or metadata.get("final_phase") != phase
            or metadata.get("output_head") != "pit" or metadata.get("prediction_type") != "x0"
            or type(state.get("global_step")) is not int or state["global_step"] != step
            or metadata.get("weights_variant", "raw") != "raw"):
        raise ValueError("Teacher must be the selected raw PiT milestone")
    recipe = metadata.get("final_curriculum", {}).get("recipe", {})
    for key, value in {"inference_sampler": "euler", "flow_time_convention": "unscaled",
                       "gamma": 1.0, "flow_timestep_eps": .05, "sway_sampling_coef": 0.0}.items():
        if recipe.get(key) != value:
            raise ValueError(f"Teacher recipe differs: {key} must be {value!r}")
    return {name: _digest(str(checkpoint / name), _identity(checkpoint / name)) for name in TEACHER_FILES}


def make_marker(args, source_checkpoint, source_state):
    architecture, phase, teacher_step = validate_teacher_args(args)
    if type(source_state.get("global_step")) is not int or source_state["global_step"] != SOURCE_STEP:
        raise ValueError("This experiment starts at original FULL100000")
    marker = {**copy.deepcopy(SEMANTICS),
            "source_checkpoint": str(Path(source_checkpoint).expanduser().resolve()),
            "teacher_checkpoint": str(Path(args.teacher_checkpoint).expanduser().resolve()),
            "teacher_architecture": architecture, "teacher_phase": phase, "teacher_global_step": teacher_step,
            "l1_weight": float(args.teacher_l1_weight), "lpips_weight": float(args.teacher_lpips_weight),
            "microbatch_size": args.teacher_microbatch_size,
            "teacher_files": teacher_fingerprints(args.teacher_checkpoint)}
    dino_weight = float(getattr(args, "teacher_dino_weight", DEFAULT_DINO_WEIGHT))
    if dino_weight > 0:
        marker.update(copy.deepcopy(DINO_SEMANTICS), dino_weight=dino_weight)
    return marker


def validate_marker(marker):
    if not isinstance(marker, dict):
        raise ValueError("Missing frozen-dual LPIPS CFG distillation marker")
    semantics = copy.deepcopy(SEMANTICS)
    if marker.get("version") == 2:
        semantics.update(copy.deepcopy(DINO_SEMANTICS))
    elif marker.get("version") != 1:
        raise ValueError("Unsupported LPIPS CFG distillation marker version")
    for key, value in semantics.items():
        if not _same(marker.get(key), value):
            raise ValueError(f"Frozen-dual LPIPS objective differs: {key}")
    for key in ("source_checkpoint", "teacher_checkpoint"):
        if not isinstance(marker.get(key), str) or not Path(marker[key]).is_absolute():
            raise ValueError(f"Invalid {key}")
    expected = _teacher_identity(marker["teacher_checkpoint"])
    actual = tuple(marker.get(key) for key in ("teacher_architecture", "teacher_phase", "teacher_global_step"))
    if not _same(list(actual), list(expected)):
        raise ValueError("Teacher identity differs")
    weight_keys = ("l1_weight", "lpips_weight", "dino_weight") if marker["version"] == 2 else ("l1_weight", "lpips_weight")
    for key in weight_keys:
        value = marker.get(key)
        if type(value) is not float or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid teacher {key}")
    if marker["version"] == 2 and marker["dino_weight"] <= 0:
        raise ValueError("Version2 requires positive teacher DINO weight")
    if sum(marker[key] for key in weight_keys) <= 0:
        raise ValueError("Teacher supervision must be enabled")
    if type(marker.get("microbatch_size")) is not int or marker["microbatch_size"] < 1:
        raise ValueError("Invalid teacher microbatch size")
    files = marker.get("teacher_files")
    if (not isinstance(files, dict) or set(files) != set(TEACHER_FILES)
            or any(not isinstance(v, str) or len(v) != 64 or any(c not in "0123456789abcdef" for c in v)
                   for v in files.values())):
        raise ValueError("Invalid teacher SHA256 fingerprints")
    extra = {"source_checkpoint", "teacher_checkpoint", "teacher_architecture", "teacher_phase",
             "teacher_global_step", "l1_weight", "lpips_weight", "microbatch_size", "teacher_files"}
    if marker["version"] == 2:
        extra.add("dino_weight")
    if set(marker) != set(semantics) | extra:
        raise ValueError("Unknown or missing LPIPS distillation fields")
    return marker


def validate_source_contract(source):
    _validate_original(source)
    if any(key in source for key in (MARKER, "active_generator_trainability", "loss_normalization")):
        raise ValueError("Initial source must be the original FULL100000 experiment")
    return source


def with_experiment_contract(source, marker):
    validate_source_contract(source)
    validate_marker(marker)
    result = copy.deepcopy(source)
    result["recipe"]["condition_drop_prob"] = 0.0
    result["one_step_loss_weights"]["dists_loss_weight"] = 0.0
    result[MARKER] = copy.deepcopy(marker)
    result["active_generator_trainability"] = copy.deepcopy(ACTIVE_TRAINABILITY)
    result["loss_normalization"] = copy.deepcopy(LOSS_NORMALIZATION)
    return result


def source_contract_from_experiment(contract):
    if not isinstance(contract, dict):
        raise ValueError("Missing experiment contract")
    marker = validate_marker(contract.get(MARKER))
    source = copy.deepcopy(contract)
    for key in (MARKER, "active_generator_trainability", "loss_normalization"):
        source.pop(key, None)
    source["recipe"]["condition_drop_prob"] = .1
    source["one_step_loss_weights"].pop("dists_loss_weight", None)
    validate_source_contract(source)
    if not _same(with_experiment_contract(source, marker), contract):
        raise ValueError("Native LPIPS, normalization or trainability contract differs")
    return source


def validate_native_contract(contract):
    source_contract_from_experiment(contract)
    return contract


def compatible_experiment_contract(saved, expected, *, phase, global_step):
    try:
        source = source_contract_from_experiment(expected)
        if phase != "full" or type(global_step) is not int or not SOURCE_STEP <= global_step <= END_STEP:
            return False
        if isinstance(saved, dict) and MARKER in saved:
            validate_native_contract(saved)
            return _same(saved, expected)
        validate_source_contract(saved)
        return global_step == SOURCE_STEP and _same(saved, source)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
