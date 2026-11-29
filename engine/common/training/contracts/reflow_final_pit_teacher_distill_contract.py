"""Explicit frozen-dual continuation with matched PiT teacher endpoints."""
from __future__ import annotations

import copy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

from reflow_final_pit_birel_dists_from115k_contract import _same
from reflow_final_pit_dists_frozen_dual100k_contract import (
    DEFAULT_OUTPUT_ROOT as SOURCE_RUN_ROOT,
    END_STEP, SOURCE_STEP,
    compatible_frozen_dual_contract, validate_native_contract,
)

MARKER = "pit_teacher_endpoint_distill"
DEFAULT_OUTPUT_ROOT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_frozen_dual_teacher4cfg_l1_dists"
)
DEFAULT_TEACHER_CHECKPOINT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_eo_relation_from60k"
    "/sar/milestones/checkpoint-90000"
)
DEFAULT_L1_WEIGHT = .1
DEFAULT_DISTS_WEIGHT = .5
DEFAULT_TEACHER_MICROBATCH_SIZE = 1
SAMPLING = {
    "num_inference_steps": 4, "gamma": 1.0, "timestep_eps": .05,
    "guidance_scale": 2.5, "guidance_interval_min": .1, "guidance_interval_max": .7,
    "sway_sampling_coef": 0.0, "flow_time_convention": "unscaled",
}
SEMANTICS = {
    "version": 1, "end_step": END_STEP, "teacher_global_step": 90000,
    "dists_image_size": 512, "sampler": "euler",
    "sampling_input": "same_augmented_sar_and_student_t0_noise",
    "student_endpoint": "actual_output_x0_at_t0_cfg1",
    "l1": "mean_absolute_error_raw_student_vs_detached_clamped_teacher_rgb_minus1_plus1",
    "dists": "shared_frozen_gt_dists_network_clamped_rgb_0_1_require_grad_true",
    "teacher_frozen": True, "teacher_training_only": True,
    "teacher_checkpointed": False, "teacher_dtype": "float32", "autocast": "bf16",
    "target_detached": True, "target_clamp": [-1.0, 1.0],
    "new_warmup_steps": 0,
    "state_policy": "preserve_G_D_Adam_cosine_rank_rng_loader_cursor",
}
TEACHER_FILES = ("model.safetensors", "reflow_pixel_model_config.json", "training_state.json")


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
        raise ValueError(f"Teacher artifact changed while being read: {path}")
    return digest.hexdigest()


def validate_teacher_args(args):
    for key in ("teacher_l1_weight", "teacher_dists_weight"):
        value = getattr(args, key, None)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if args.teacher_l1_weight + args.teacher_dists_weight <= 0:
        raise ValueError("Enable at least one teacher endpoint loss")
    if type(args.teacher_microbatch_size) is not int or args.teacher_microbatch_size < 1:
        raise ValueError("teacher_microbatch_size must be a positive integer")
    if Path(args.teacher_checkpoint).expanduser().resolve() != DEFAULT_TEACHER_CHECKPOINT.resolve():
        raise ValueError(f"This experiment uses the verified PiT SAR90k teacher: {DEFAULT_TEACHER_CHECKPOINT}")


def teacher_fingerprints(checkpoint):
    """Audit the actual PiT SAR90k generator and selected production sampler."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    metadata = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
    state = json.loads((checkpoint / "training_state.json").read_text())
    if (metadata.get("architecture") != "PiTSARModel" or metadata.get("output_head") != "pit"
            or metadata.get("final_phase") != "sar" or state.get("global_step") != 90000):
        raise ValueError("Teacher must be the original PiTSARModel SAR90000 checkpoint")
    required = {"inference_sampler": "euler", "num_inference_steps": 4,
                "guidance_scale": 2.5, "flow_time_convention": "unscaled",
                "sampling": "euler_with_terminal_x0",
                "sampling_time_grid": "linspace_0_1_num_steps_plus_one"}
    for key, value in required.items():
        if metadata.get(key) != value:
            raise ValueError(f"Teacher sampling metadata differs: {key} must be {value!r}")
    recipe = metadata.get("final_curriculum", {}).get("recipe", {})
    for key, value in {"gamma": 1.0, "flow_timestep_eps": .05,
                       "guidance_interval_min": .1, "guidance_interval_max": .7,
                       "sway_sampling_coef": 0.0}.items():
        if recipe.get(key) != value:
            raise ValueError(f"Teacher sampling recipe differs: {key} must be {value!r}")
    return {name: _digest(str(checkpoint / name), _identity(checkpoint / name))
            for name in TEACHER_FILES}


def make_teacher_distill_marker(args, source_path, source_state):
    validate_teacher_args(args)
    step = source_state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step < END_STEP:
        raise ValueError("Start teacher distillation from a frozen-dual checkpoint before150000")
    return {
        **copy.deepcopy(SEMANTICS),
        "source_checkpoint": str(Path(source_path).expanduser().resolve()),
        "source_step": step,
        "teacher_checkpoint": str(Path(args.teacher_checkpoint).expanduser().resolve()),
        "l1_weight": float(args.teacher_l1_weight),
        "dists_weight": float(args.teacher_dists_weight),
        "microbatch_size": args.teacher_microbatch_size,
        "sampling": copy.deepcopy(SAMPLING),
        "teacher_files": teacher_fingerprints(args.teacher_checkpoint),
    }


def validate_marker(marker):
    if not isinstance(marker, dict):
        raise ValueError("Missing teacher endpoint distillation provenance")
    for key, value in SEMANTICS.items():
        if not _same(marker.get(key), value):
            raise ValueError(f"Teacher endpoint objective differs: {key}")
    if not _same(marker.get("sampling"), SAMPLING):
        raise ValueError("Teacher sampling differs from verified Euler4/CFG2.5")
    step = marker.get("source_step")
    if type(step) is not int or not SOURCE_STEP <= step < END_STEP:
        raise ValueError("Invalid teacher distillation source step")
    for key in ("source_checkpoint", "teacher_checkpoint"):
        if not isinstance(marker.get(key), str) or not Path(marker[key]).is_absolute():
            raise ValueError(f"Invalid {key} provenance")
    if Path(marker["teacher_checkpoint"]).resolve() != DEFAULT_TEACHER_CHECKPOINT.resolve():
        raise ValueError("Unexpected teacher checkpoint")
    for key in ("l1_weight", "dists_weight"):
        value = marker.get(key)
        if type(value) is not float or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid teacher {key}")
    if marker["l1_weight"] + marker["dists_weight"] <= 0:
        raise ValueError("Teacher supervision must be enabled")
    if type(marker.get("microbatch_size")) is not int or marker["microbatch_size"] < 1:
        raise ValueError("Invalid teacher microbatch size")
    files = marker.get("teacher_files")
    if not isinstance(files, dict) or set(files) != set(TEACHER_FILES):
        raise ValueError("Incomplete teacher artifact fingerprints")
    if any(not isinstance(value, str) or len(value) != 64
           or any(character not in "0123456789abcdef" for character in value)
           for value in files.values()):
        raise ValueError("Invalid teacher SHA256 fingerprint")
    expected_keys = set(SEMANTICS) | {
        "source_checkpoint", "source_step", "teacher_checkpoint", "l1_weight",
        "dists_weight", "microbatch_size", "sampling", "teacher_files",
    }
    if set(marker) != expected_keys:
        raise ValueError("Unknown or missing teacher distillation fields")
    return marker


def with_teacher_distill_contract(base_contract, marker):
    validate_native_contract(base_contract)
    validate_marker(marker)
    if MARKER in base_contract:
        raise ValueError("Do not add a second teacher distillation transition")
    return {**copy.deepcopy(base_contract), MARKER: copy.deepcopy(marker)}


def base_contract_from_teacher(contract):
    if not isinstance(contract, dict):
        raise ValueError("Missing teacher distillation contract")
    validate_marker(contract.get(MARKER))
    base = copy.deepcopy(contract)
    base.pop(MARKER)
    validate_native_contract(base)
    return base


def compatible_teacher_distill_contract(saved, expected, *, phase, global_step):
    try:
        base_expected = base_contract_from_teacher(expected)
        start = expected[MARKER]["source_step"]
        if phase != "full" or type(global_step) is not int or not start <= global_step <= END_STEP:
            return False
        if isinstance(saved, dict) and MARKER in saved:
            base_contract_from_teacher(saved)
            return _same(saved, expected)
        return global_step == start and compatible_frozen_dual_contract(
            saved, base_expected, phase=phase, global_step=global_step)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
