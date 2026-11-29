"""Opt-in Phase-B EO adaptation at the unchanged generator learning rate."""
from __future__ import annotations

import copy


MARKER = "main_joint_eo"


def joint_eo_config():
    return {
        "enabled": True,
        "variant": "phase_b_joint_eo_constant_lr_v1",
        "phase": "sar",
        "train_eo_adapter": True,
        "train_eo_dual_towers": True,
        "eo_learning_rate_scale": 1.0,
        "generator_learning_rate": 5e-5,
        "teacher_trainable": False,
        "initialization": "baseline_A60000_raw_preserve_named_Adam_state",
    }


def config_from_args(args):
    enabled = getattr(args, MARKER, False)
    if type(enabled) is not bool:
        raise ValueError("main_joint_eo must be a boolean")
    if not enabled:
        return None
    if getattr(args, "final_phase", None) != "sar":
        raise ValueError("--main-joint-eo is supported only in Phase B")
    return joint_eo_config()


def validate_source_policy(metadata, expected, *, transition):
    """Reject changed/partial policy metadata before constructing resume state."""
    from reflow_sar_nokd_model import JOINT_NO_KD_POLICY

    if expected is not None and expected != joint_eo_config():
        raise ValueError("Unknown main joint EO training policy")
    recorded = metadata.get(MARKER)
    curriculum = metadata.get("main150k_curriculum", {}).get(MARKER)
    if transition:
        if metadata.get("final_phase") != "eo" or recorded is not None or curriculum is not None:
            raise ValueError("Joint EO branching requires the original Phase-A checkpoint")
        return
    if recorded != expected or curriculum != expected:
        raise ValueError("Checkpoint main joint EO policy differs; require a native same-policy resume")
    backbone = metadata.get("reflow_backbone_config", {})
    if expected is None:
        if metadata.get("final_phase") == "sar" and backbone.get("train_eo") is True:
            raise ValueError("Joint EO trainability requires its immutable policy marker")
        return
    required = {
        "train_eo": True,
        "eo_learning_rate_scale": 1.0,
        "student_trainability": "sar_eo_shared_and_output_trainable",
        "training_policy": JOINT_NO_KD_POLICY,
        "sar_optimizer_group_policy": JOINT_NO_KD_POLICY,
    }
    if (metadata.get("final_phase") != "sar" or metadata.get("freeze_eo_branch") is not False
            or backbone.get("freeze_eo", False) is not False
            or any(type(backbone.get(key)) is not type(value) or backbone.get(key) != value
                   for key, value in required.items())):
        raise ValueError("Checkpoint main joint EO trainability or learning rate differs")
    trained = backbone.get("trainable_components", [])
    frozen = backbone.get("frozen_components", [])
    if any(name not in trained or name in frozen for name in ("opt_patch_embed", "double_stream[*].eo")):
        raise ValueError("Checkpoint main joint EO components must both be trainable")


def source_contract(contract):
    """A completed baseline A has no future opt-in EO policy recorded."""
    result = copy.deepcopy(contract)
    result.pop(MARKER, None)
    return result
