"""Explicit SAR90000 -> full150000 bidirectional relation and GAN .5 recipe."""
from __future__ import annotations

import copy

from reflow_final_pit_birel_contract import BIREL_CHANGE_KEY, with_birel_contract
from reflow_final_pit_research_contract import RESEARCH_KEY, compatible_research_contract


BIREL90_CHANGE_KEY = "pit_bidirectional_gan05_from90k_change"
CHANGE = {
    "version": 1,
    "source_phase": "sar",
    "global_step": 90000,
    "end_step": 150000,
    "remaining_updates": 60000,
    "relation_weight": 0.5,
    "from_gan_weight": 0.05,
    "to_gan_weight": 0.5,
    "discriminator_weight": 1.0,
    "unfreeze": "eo_pixel_adapter_and_dual_towers",
    "new_optimizer_groups": ["eo_pixel_bottleneck", "eo_transformer_branch"],
    "new_group_lr_scale": 1.0,
    "new_group_adam_history": "fresh",
    "mixed_t0_probability": 0.1,
    "fixed_t0_start_step": 100000,
    "scheduler_transition": "sar_endpoint_to_full_cosine_90000_150000",
}


def with_birel90_contract(base_research):
    """Apply full EO/bidirectional/GAN changes while preserving the t curriculum."""
    if (not isinstance(base_research, dict) or BIREL90_CHANGE_KEY in base_research
            or base_research.get("recipe", {}).get("patchgan_loss_weight") != .05):
        raise ValueError("The 90k branch requires the original SAR relation GAN .05 recipe")
    # Reuse the validated full-EO relation transformation, replacing only its
    # 100k origin with this independent SAR90k transition and GAN coefficient.
    result = with_birel_contract(base_research)
    result.pop(BIREL_CHANGE_KEY)
    result[RESEARCH_KEY]["sar_eo_relation"]["bidirectional_start_step"] = 90000
    result["one_step_loss_weights"]["patchgan_loss_weight"] = .5
    result[BIREL90_CHANGE_KEY] = copy.deepcopy(CHANGE)
    return result


def _source_contract(contract):
    if not isinstance(contract, dict) or contract.get(BIREL90_CHANGE_KEY) != CHANGE:
        return None
    marker = contract[BIREL90_CHANGE_KEY]
    if any(type(marker.get(key)) is not type(value) for key, value in CHANGE.items()):
        return None
    result = copy.deepcopy(contract)
    result.pop(BIREL90_CHANGE_KEY)
    research = result.get(RESEARCH_KEY)
    if not isinstance(research, dict):
        return None
    relation, joint = research.get("sar_eo_relation"), research.get("joint_optimization")
    if not isinstance(relation, dict) or not isinstance(joint, dict):
        return None
    relation.update(teacher_stop_gradient=True,
                    inputs="pre_joint_sar_adapter_vs_frozen_clean_gt_eo_adapter")
    relation.pop("gradient_directions", None)
    relation.pop("bidirectional_start_step", None)
    joint.update(enabled=False, freeze_eo=True, eo_lr_scale=.1, full_phase="preserve_eo_freeze")
    joint.pop("train_eo_adapter", None)
    joint.pop("train_eo_dual_towers", None)
    weights = result.get("one_step_loss_weights")
    if not isinstance(weights, dict):
        return None
    weights["patchgan_loss_weight"] = .05
    try:
        reconstructed = with_birel90_contract(result)
    except (ValueError, TypeError, KeyError, AttributeError):
        return None
    return result if reconstructed == contract else None


def compatible_birel90_contract(saved, expected, *, phase, global_step):
    """Allow original SAR90k once, then native FULL90k..150k without recipe changes."""
    if type(global_step) is not int or not isinstance(saved, dict):
        return False
    source = _source_contract(expected)
    if source is None:
        return False
    if BIREL90_CHANGE_KEY in saved:
        return (phase == "full" and 90000 <= global_step <= 150000
                and _source_contract(saved) is not None
                and compatible_research_contract(saved, expected, phase=phase, global_step=global_step))
    return ((phase, global_step) == ("sar", 90000)
            and compatible_research_contract(saved, source, phase=phase, global_step=global_step))
