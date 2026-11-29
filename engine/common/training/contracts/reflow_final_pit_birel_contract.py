"""One explicit FULL100000 fork from frozen-target to joint-gradient relations."""
from __future__ import annotations

import copy

from reflow_final_pit_research_contract import (
    RESEARCH_KEY, SAR_EO_RELATION_DEFAULTS, compatible_research_contract,
)


BIREL_CHANGE_KEY = "pit_bidirectional_relation_change"
CHANGE = {
    "version": 2,
    "global_step": 100000,
    "end_step": 150000,
    "relation_weight": 0.5,
    "loss_reduction": "single_joint_gradient_gram_mse_no_double_counting",
    "unfreeze": "eo_pixel_adapter_and_dual_towers",
    "eo_dual_towers": "trainable",
    "new_optimizer_groups": ["eo_pixel_bottleneck", "eo_transformer_branch"],
    "new_group_lr_scale": 1.0,
    "new_group_adam_history": "fresh",
    "training_timestep": 0.0,
    "remaining_updates": 50000,
}
_RELATION_UPDATES = {
    "teacher_stop_gradient": False,
    "inputs": "pre_joint_sar_adapter_vs_trainable_clean_gt_eo_adapter",
    "gradient_directions": "sar_and_eo",
    "bidirectional_start_step": CHANGE["global_step"],
}
_JOINT_PREVIOUS = {
    "enabled": False, "freeze_eo": True, "eo_lr_scale": .1,
    "full_phase": "preserve_eo_freeze",
}
_JOINT_UPDATES = {
    "enabled": True, "freeze_eo": False, "eo_lr_scale": 1.0,
    "full_phase": "train_all_executed_eo_and_sar_parameters",
    "train_eo_adapter": True, "train_eo_dual_towers": True,
}


def _valid_source(contract):
    if not isinstance(contract, dict) or BIREL_CHANGE_KEY in contract:
        return False
    research = contract.get(RESEARCH_KEY, {})
    if not isinstance(research, dict):
        return False
    relation = {**SAR_EO_RELATION_DEFAULTS, "enabled": True, "weight": .5}
    joint = research.get("joint_optimization", {})
    return (
        research.get("sar_eo_relation") == relation
        and all(joint.get(key) == value for key, value in _JOINT_PREVIOUS.items())
        and "train_eo_adapter" not in joint and "train_eo_dual_towers" not in joint
        and research.get("optimizer", {}).get("name") == "adamw"
        and research.get("long_skip", {}).get("enabled") is False
        and research.get("sar_repa", {}).get("enabled") is False
        and research.get("repa_decoupling", {}).get("enabled") is False
        and contract.get("mixed_t0_probability") == .1
        and contract.get("recipe", {}).get("condition_drop_prob") == .1
        and contract.get("one_step_loss_weights", {}).get("patchgan_loss_weight") == .05
        and compatible_research_contract(contract, contract, phase="full", global_step=100000)
    )


def with_birel_contract(base):
    """Record the only permitted changes; retain historical timestep/LR/loss recipes."""
    if not _valid_source(base):
        raise ValueError("Bidirectional relation requires the frozen-EO AdamW relation .5 recipe")
    result = copy.deepcopy(base)
    result[BIREL_CHANGE_KEY] = copy.deepcopy(CHANGE)
    result[RESEARCH_KEY]["sar_eo_relation"].update(_RELATION_UPDATES)
    result[RESEARCH_KEY]["joint_optimization"].update(_JOINT_UPDATES)
    return result


def _original_contract(contract):
    if not isinstance(contract, dict) or contract.get(BIREL_CHANGE_KEY) != CHANGE:
        return None
    marker = contract[BIREL_CHANGE_KEY]
    if type(marker.get("version")) is not int or type(marker.get("global_step")) is not int:
        return None
    result = copy.deepcopy(contract)
    result.pop(BIREL_CHANGE_KEY)
    research = result.get(RESEARCH_KEY, {})
    relation = research.get("sar_eo_relation", {})
    joint = research.get("joint_optimization", {})
    if (not isinstance(relation, dict) or not isinstance(joint, dict)
            or any(relation.get(key) != value for key, value in _RELATION_UPDATES.items())
            or any(joint.get(key) != value for key, value in _JOINT_UPDATES.items())):
        return None
    for key in _JOINT_UPDATES:
        if key in _JOINT_PREVIOUS:
            joint[key] = _JOINT_PREVIOUS[key]
        else:
            joint.pop(key)
    for key in _RELATION_UPDATES:
        if key in SAR_EO_RELATION_DEFAULTS:
            relation[key] = SAR_EO_RELATION_DEFAULTS[key]
        else:
            relation.pop(key)
    return result if _valid_source(result) else None


def compatible_birel_contract(saved, expected, *, phase, global_step):
    """Allow the original full100000 once, then only the exact native fork recipe."""
    if (phase != "full" or type(global_step) is not int
            or not 100000 <= global_step <= 150000):
        return False
    previous = _original_contract(expected)
    if previous is None or not isinstance(saved, dict):
        return False
    if BIREL_CHANGE_KEY in saved:
        if _original_contract(saved) is None:
            return False
        return compatible_research_contract(saved, expected, phase=phase, global_step=global_step)
    return (global_step == 100000 and _valid_source(saved)
            and compatible_research_contract(saved, previous, phase=phase, global_step=global_step))


def birel_backbone_config(original):
    """Describe full EO/SAR trainability without changing any model tensors."""
    result = copy.deepcopy(original)
    if ("opt_patch_embed" not in result.get("frozen_components", [])
            or "double_stream[*].eo" not in result.get("frozen_components", [])):
        raise ValueError("Bidirectional fork expects frozen EO adapter and dual towers")
    for name in ("opt_patch_embed", "double_stream[*].eo"):
        result["trainable_components"].append(name)
        result["frozen_components"].remove(name)
    result.update(
        student_trainability="sar_eo_shared_and_output_trainable",
        training_policy="sar_pixel_all_active_trainable_no_kd_v1",
        sar_optimizer_group_policy="sar_pixel_all_active_trainable_no_kd_v1",
        freeze_eo=False,
        freeze_eo_dual_towers=False,
        train_eo_adapter=True,
        train_eo_dual_towers=True,
    )
    return result
