"""Explicit LPIPS -> DISTS continuation of the original full115000 run."""
from __future__ import annotations

import copy
from pathlib import Path

from reflow_final_pit_birel_gan05_from90k_contract import compatible_birel90_contract

MARKER = "pit_birel_dists_from115k"
NODROP_MARKER = "pit_dists_condition_dropout_disabled"
SOURCE_STEP = 115000
END_STEP = 150000
SOURCE_CHECKPOINT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_birel_gan05_from90000"
    "/full/checkpoint-115000"
)
DEFAULT_OUTPUT_ROOT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_birel_gan05_dists_from115000"
)
OVERRIDES = {
    "pixelgen_lpips_weight": 0.0,
    "dists_loss_weight": .5,
    "dists_loss_size": 512,
    "dists_loss_warmup_steps": 0,
    "dists_time_gamma": 0.0,
}
SOURCE_WEIGHTS = {
    "repa_loss_weight": .5, "pixelgen_lpips_weight": .5,
    "pixelgen_dino_weight": .5, "patchgan_loss_weight": .5,
}
CHANGE = {
    "version": 1,
    "source_checkpoint": str(SOURCE_CHECKPOINT),
    "source_step": SOURCE_STEP,
    "end_step": END_STEP,
    "remaining_updates": END_STEP - SOURCE_STEP,
    "from_lpips_weight": .5,
    **OVERRIDES,
    "dists_implementation": "torchmetrics_dists_vgg16",
    "dists_input": "clamped_rgb_0_1",
    "dists_require_grad": True,
    "dists_teacher_frozen": True,
    "dists_microbatch_size": 1,
    "dists_feature_checkpointing": True,
    "training_timestep": 0.0,
    "condition_drop_prob": .1,
    "state_policy": "preserve_G_D_Adam_scheduler_rank_rng_loader_cursor",
}


def _same(left, right):
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


def validate_source_contract(contract):
    """Validate the original AdamW/no-skip/full-EO bidirectional GAN .5 branch."""
    try:
        recipe, research = contract["recipe"], contract["pit_research"]
        valid = (
            MARKER not in contract and "active_schedule" not in contract
            and _same(contract["one_step_loss_weights"], SOURCE_WEIGHTS)
            and recipe["pixelgen_lpips_weight"] == .1
            and recipe["learning_rate"] == recipe["patchgan_learning_rate"] == 5e-5
            and recipe["condition_drop_prob"] == .1
            and research["optimizer"]["name"] == "adamw"
            and research["long_skip"]["enabled"] is False
            and research["sar_eo_relation"]["enabled"] is True
            and research["sar_eo_relation"]["weight"] == .5
            and contract["cosine_start_step"] == 90000
            and contract["cosine_end_step"] == END_STEP
            and compatible_birel90_contract(contract, contract, phase="full", global_step=SOURCE_STEP)
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        valid = False
    if not valid:
        raise ValueError("DISTS continuation requires the original AdamW/no-skip bidirectional GAN .5 recipe")
    return contract


def with_dists_contract(source):
    validate_source_contract(source)
    result = copy.deepcopy(source)
    result["one_step_loss_weights"].update(pixelgen_lpips_weight=0.0, dists_loss_weight=.5)
    result[MARKER] = copy.deepcopy(CHANGE)
    return result


def source_contract_from_dists(contract):
    if not isinstance(contract, dict) or not _same(contract.get(MARKER), CHANGE):
        raise ValueError("Checkpoint differs from the explicit DISTS continuation")
    source = copy.deepcopy(contract)
    source.pop(MARKER)
    source["one_step_loss_weights"] = copy.deepcopy(SOURCE_WEIGHTS)
    validate_source_contract(source)
    if not _same(with_dists_contract(source), contract):
        raise ValueError("Native DISTS loss weights or recipe differ")
    return source


def validate_native_contract(contract):
    if isinstance(contract, dict) and NODROP_MARKER in contract:
        source_dists_from_nodrop(contract)
    else:
        source_contract_from_dists(contract)
    return contract


def with_nodrop_contract(dists_contract, *, checkpoint, global_step):
    """Record when SAR dropout was disabled without rewriting training history."""
    source_contract_from_dists(dists_contract)
    if type(global_step) is not int or not SOURCE_STEP <= global_step < END_STEP:
        raise ValueError("Disable dropout at a complete DISTS training step before150000")
    checkpoint = str(Path(checkpoint).expanduser().resolve())
    result = copy.deepcopy(dists_contract)
    result["recipe"]["condition_drop_prob"] = 0.0
    result[NODROP_MARKER] = {
        "version": 1,
        "source_checkpoint": checkpoint,
        "global_step": global_step,
        "from_condition_drop_prob": .1,
        "to_condition_drop_prob": 0.0,
        "guidance_scale": 1.0,
        "state_policy": "preserve_G_D_Adam_scheduler_rank_rng_loader_cursor",
    }
    return result


def source_dists_from_nodrop(contract):
    if not isinstance(contract, dict) or not isinstance(contract.get(NODROP_MARKER), dict):
        raise ValueError("Missing explicit DISTS dropout transition metadata")
    marker = contract[NODROP_MARKER]
    if (type(marker.get("global_step")) is not int
            or not SOURCE_STEP <= marker["global_step"] < END_STEP
            or not isinstance(marker.get("source_checkpoint"), str)
            or not marker["source_checkpoint"]):
        raise ValueError("Invalid DISTS dropout transition provenance")
    source = copy.deepcopy(contract)
    source.pop(NODROP_MARKER)
    source["recipe"]["condition_drop_prob"] = .1
    source_contract_from_dists(source)
    rebuilt = with_nodrop_contract(source, checkpoint=marker["source_checkpoint"],
                                  global_step=marker["global_step"])
    if not _same(rebuilt, contract):
        raise ValueError("Native no-dropout DISTS contract differs")
    return source


def resolve_continuation_contract(base_dists_contract, saved_contract, *, checkpoint,
                                  global_step, disable_condition_dropout=False):
    """A native no-dropout resume always retains its original transition."""
    if type(disable_condition_dropout) is not bool:
        raise TypeError("disable_condition_dropout must be boolean")
    if isinstance(saved_contract, dict) and NODROP_MARKER in saved_contract:
        source_dists_from_nodrop(saved_contract)
        marker = saved_contract[NODROP_MARKER]
        return with_nodrop_contract(base_dists_contract, checkpoint=marker["source_checkpoint"],
                                   global_step=marker["global_step"])
    if disable_condition_dropout:
        return with_nodrop_contract(base_dists_contract, checkpoint=checkpoint, global_step=global_step)
    return copy.deepcopy(base_dists_contract)


def compatible_dists_contract(saved, expected, *, phase, global_step):
    if phase != "full" or type(global_step) is not int or not SOURCE_STEP <= global_step <= END_STEP:
        return False
    try:
        if isinstance(expected, dict) and NODROP_MARKER in expected:
            source_dists = source_dists_from_nodrop(expected)
            transition = expected[NODROP_MARKER]["global_step"]
            if isinstance(saved, dict) and NODROP_MARKER in saved:
                source_dists_from_nodrop(saved)
                return transition <= global_step and _same(saved, expected)
            return global_step == transition and compatible_dists_contract(
                saved, source_dists, phase=phase, global_step=global_step)
        source = source_contract_from_dists(expected)
        if isinstance(saved, dict) and MARKER in saved:
            validate_native_contract(saved)
            return _same(saved, expected)
        validate_source_contract(saved)
        return global_step == SOURCE_STEP and _same(saved, source)
    except (TypeError, ValueError, KeyError, AttributeError):
        return False
