"""Original100k -> DISTS/dropout0 with only shared blocks/time/PiT trainable."""
from __future__ import annotations

import copy
from pathlib import Path

from reflow_final_pit_birel_dists_from115k_contract import (
    _same, validate_source_contract as _validate_original, OVERRIDES as DISTS_OVERRIDES,
)

MARKER = "pit_dists_frozen_dual_from100k"
SOURCE_STEP = 100000
END_STEP = 150000
SOURCE_CHECKPOINT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_birel_gan05_from90000"
    "/full/milestones/checkpoint-100000"
)
DEFAULT_OUTPUT_ROOT = Path(
    "__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_gan05_dists_nodrop_frozen_dual_from100000"
)
OVERRIDES = {**DISTS_OVERRIDES, "condition_drop_prob": 0.0}
TRAINABLE = ["transformer.blocks", "transformer.time_in", "pixel_pit"]
FROZEN = ["sar_patch_embed", "opt_patch_embed", "transformer.double_stream", "repa_projector"]
CHANGE = {
    "version": 1,
    "source_checkpoint": str(SOURCE_CHECKPOINT),
    "source_step": SOURCE_STEP,
    "end_step": END_STEP,
    "remaining_updates": END_STEP - SOURCE_STEP,
    **OVERRIDES,
    "trainable_generator_modules": TRAINABLE,
    "frozen_generator_modules": FROZEN,
    "legacy_output_head": "frozen_unused",
    "relation_loss": "retained_as_metric_no_parameter_gradient_with_frozen_adapters",
    "repa_projector": "frozen_preserve_input_gradient_to_time_embedding",
    "dists_microbatch_size": 1,
    "dists_feature_checkpointing": True,
    "dists_input": "clamped_rgb_0_1",
    "training_timestep": 0.0,
    "guidance_scale": 1.0,
    "discriminator": "continue_training_original_conditional_DINO_heads",
    "optimizer": "adamw_seven_original_groups_frozen_parameters_reserved_grad_none",
    "state_policy": "restore_original100k_G_D_Adam_cosine_rng_cursor",
}


def validate_source_contract(contract):
    _validate_original(contract)
    if MARKER in contract:
        raise ValueError("Initial frozen-dual source must be original full100000")
    return contract


def with_frozen_dual_contract(source):
    validate_source_contract(source)
    result = copy.deepcopy(source)
    result["recipe"]["condition_drop_prob"] = 0.0
    result["one_step_loss_weights"].update(pixelgen_lpips_weight=0.0, dists_loss_weight=.5)
    result[MARKER] = copy.deepcopy(CHANGE)
    # The original research/90k entries are checkpoint history. This explicit
    # active policy supersedes their former full-generator trainability.
    result["active_generator_trainability"] = {
        "trainable": copy.deepcopy(TRAINABLE), "frozen": copy.deepcopy(FROZEN),
        "repa_projector_trainable": False, "full_generator_finetuning": False,
    }
    return result


def source_contract_from_frozen_dual(contract):
    if not isinstance(contract, dict) or not _same(contract.get(MARKER), CHANGE):
        raise ValueError("Checkpoint differs from the explicit frozen-dual100k experiment")
    source = copy.deepcopy(contract)
    source.pop(MARKER)
    source.pop("active_generator_trainability", None)
    source["recipe"]["condition_drop_prob"] = .1
    source["one_step_loss_weights"].pop("dists_loss_weight", None)
    source["one_step_loss_weights"]["pixelgen_lpips_weight"] = .5
    validate_source_contract(source)
    if not _same(with_frozen_dual_contract(source), contract):
        raise ValueError("Frozen-dual active recipe or loss coefficients differ")
    return source


def validate_native_contract(contract):
    source_contract_from_frozen_dual(contract)
    return contract


def compatible_frozen_dual_contract(saved, expected, *, phase, global_step):
    if phase != "full" or type(global_step) is not int or not SOURCE_STEP <= global_step <= END_STEP:
        return False
    try:
        source = source_contract_from_frozen_dual(expected)
        if isinstance(saved, dict) and MARKER in saved:
            validate_native_contract(saved)
            return _same(saved, expected)
        validate_source_contract(saved)
        return global_step == SOURCE_STEP and _same(saved, source)
    except (ValueError, TypeError, KeyError, AttributeError):
        return False
