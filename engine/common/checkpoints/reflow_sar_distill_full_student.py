"""Validated optimizer transitions for full-student finetuning.

Group expansion preserves the original Adam history and hyperparameters while
previously frozen EO/time/output weights receive a fresh fourth group. An
explicit LR rebase changes only learning rates after that restoration. These
helpers do not load files or alter the source checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
import math

import torch


PARTIAL_POLICY = "sar_pixel_sar_towers_shared_only_v1"
FULL_POLICY = "sar_pixel_full_student_v1"
_OLD_NAMES = ("sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone")
_NEW_NAMES = (*_OLD_NAMES, "student_unfrozen")
_DISCRIMINATOR_NAMES = ("patchgan_conv_classifier", "patchgan_conditional_backbone")


def _groups(state, names, label):
    if not isinstance(state, Mapping):
        raise ValueError(f"{label} optimizer must be a mapping")
    groups = state.get("param_groups")
    slots = state.get("state")
    if not isinstance(groups, (list, tuple)) or len(groups) != len(names):
        raise ValueError(f"{label} optimizer must have {len(names)} parameter groups")
    if not isinstance(slots, Mapping):
        raise ValueError(f"{label} optimizer state must be a mapping")
    ids = []
    for group, name in zip(groups, names):
        if not isinstance(group, Mapping) or group.get("name") != name:
            raise ValueError(f"{label} optimizer group names must be {names}")
        parameters = group.get("params")
        if not isinstance(parameters, (list, tuple)) or not parameters:
            raise ValueError(f"{label} group {name} must have parameters")
        if any(type(index) is not int or index < 0 for index in parameters):
            raise ValueError(f"{label} parameter IDs must be nonnegative integers")
        ids.extend(parameters)
    if len(ids) != len(set(ids)):
        raise ValueError(f"{label} optimizer contains duplicate parameter IDs")
    if any(type(index) is not int or index not in ids for index in slots):
        raise ValueError(f"{label} optimizer has unknown state parameter IDs")
    return groups, slots


def _validate_adam_slots(slots, parameter, *, name):
    if not isinstance(slots, Mapping) or not {"step", "exp_avg", "exp_avg_sq"}.issubset(slots):
        raise ValueError(f"Incomplete Adam state for {name}")
    for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if key not in slots:
            continue
        value = slots[key]
        if not isinstance(value, torch.Tensor) or value.shape != parameter.shape:
            raise ValueError(f"Adam {key} shape mismatch for {name}")
        if not value.is_floating_point():
            raise ValueError(f"Adam {key} must be floating point for {name}")
    step = slots["step"]
    if isinstance(step, torch.Tensor):
        if step.numel() != 1:
            raise ValueError(f"Adam step must be scalar for {name}")
        step = step.item()
    if isinstance(step, bool) or not isinstance(step, (int, float)):
        raise ValueError(f"Adam step must be numeric for {name}")
    if not math.isfinite(step) or step < 0 or step != int(step):
        raise ValueError(f"Adam step must be a nonnegative integer for {name}")


def migrate_full_student_optimizer(saved_optimizer, current_optimizer_state, live_param_groups):
    """Expand a partial student's Adam state from three groups to four.

    ``live_param_groups`` must be the new optimizer's groups containing live
    tensors, in the same order as ``current_optimizer_state``. Parameters in
    each retained group keep their original order; only the final group is new.
    Tensor storage is shared read-only with the supplied saved state, avoiding
    an unnecessary copy of several gigabytes of optimizer moments.
    """
    old_groups, old_slots = _groups(saved_optimizer, _OLD_NAMES, "Saved")
    new_groups, new_slots = _groups(current_optimizer_state, _NEW_NAMES, "Current")
    if new_slots:
        raise ValueError("Full-student migration requires a fresh destination optimizer")
    if not isinstance(live_param_groups, (list, tuple)) or len(live_param_groups) != 4:
        raise ValueError("Live full-student optimizer must have four groups")
    live_ids = []
    for serialized, live, name in zip(new_groups, live_param_groups, _NEW_NAMES):
        if not isinstance(live, Mapping) or live.get("name") != name:
            raise ValueError("Live optimizer group names do not match the serialized optimizer")
        parameters = live.get("params")
        if not isinstance(parameters, (list, tuple)) or len(parameters) != len(serialized["params"]):
            raise ValueError(f"Live optimizer parameter count mismatch for {name}")
        if any(not isinstance(parameter, torch.Tensor) for parameter in parameters):
            raise ValueError("Live optimizer parameters must be tensors")
        live_ids.extend(id(parameter) for parameter in parameters)
    if len(live_ids) != len(set(live_ids)):
        raise ValueError("Live optimizer contains duplicated parameters")

    migrated_groups, migrated_slots = [], {}
    for old, new, live, name in zip(old_groups, new_groups, live_param_groups, _OLD_NAMES):
        if len(old["params"]) != len(new["params"]):
            raise ValueError(f"Saved/current parameter count mismatch for {name}")
        if "param_names" in old or "param_names" in new:
            if old.get("param_names") != new.get("param_names"):
                raise ValueError(f"Saved/current parameter names differ in {name}")
        group = deepcopy(dict(old))
        group["params"] = list(new["params"])
        migrated_groups.append(group)
        for old_id, new_id, parameter in zip(old["params"], new["params"], live["params"]):
            if old_id not in old_slots:
                raise ValueError(f"Missing saved Adam state for {name} parameter {old_id}")
            slots = old_slots[old_id]
            _validate_adam_slots(slots, parameter, name=f"{name}/{old_id}")
            migrated_slots[new_id] = dict(slots)
    migrated_groups.append(deepcopy(dict(new_groups[-1])))
    result = dict(current_optimizer_state)
    result.update(state=migrated_slots, param_groups=migrated_groups)
    return result


def expand_full_student_scheduler(saved_scheduler, current_lrs, step):
    """Extend a resumed constant LambdaLR to the fresh fourth Adam group."""
    if not isinstance(saved_scheduler, Mapping):
        raise ValueError("Saved scheduler must be a mapping")
    if type(step) is not int or step < 0:
        raise ValueError("Resume step must be a nonnegative integer")
    if not isinstance(current_lrs, Sequence) or isinstance(current_lrs, (str, bytes)) or len(current_lrs) != 4:
        raise ValueError("Full-student scheduler needs four current learning rates")
    rates = []
    for rate in current_lrs:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
            raise ValueError("Current learning rates must be positive and finite")
        rates.append(float(rate))
    if saved_scheduler.get("last_epoch") != step:
        raise ValueError("Saved scheduler last_epoch does not match the resume step")
    if type(saved_scheduler.get("_step_count")) is not int or saved_scheduler["_step_count"] != step + 1:
        raise ValueError("Saved scheduler step count is incompatible with the resume step")
    for field in ("base_lrs", "_last_lr"):
        values = saved_scheduler.get(field)
        if not isinstance(values, (list, tuple)) or len(values) != 3:
            raise ValueError(f"Saved scheduler {field} must contain three rates")
        if any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
               for value in values) or list(values) != rates[:3]:
            raise ValueError(f"Saved constant scheduler {field} differs from retained optimizer rates")
    lambdas = saved_scheduler.get("lr_lambdas")
    if not isinstance(lambdas, (list, tuple)) or list(lambdas) != [None, None, None]:
        raise ValueError("Saved scheduler must have three stateless constant LR lambdas")
    result = deepcopy(dict(saved_scheduler))
    result["base_lrs"] = [*result["base_lrs"], rates[-1]]
    result["_last_lr"] = [*result["_last_lr"], rates[-1]]
    result["lr_lambdas"] = [*result["lr_lambdas"], None]
    return result


def rebase_full_student_learning_rates(
    optimizer, discriminator_optimizer, scheduler, *,
    generator_lrs: dict[str, float], discriminator_lrs: dict[str, float],
) -> None:
    """Change resumed constant G/D learning rates without resetting training.

    The caller validates the constant scheduler recipe. This helper preserves
    its callable objects and progress, and touches only optimizer ``lr`` /
    ``initial_lr`` and scheduler ``base_lrs`` / ``_last_lr``. Validate everything
    before modifying either optimizer so malformed requests cannot half-apply.
    Both the initial three-to-four-group transition and native full-student
    resume call this after restoring their optimizer and scheduler states.
    """
    updates = []
    for current, requested, names, label in (
        (optimizer, generator_lrs, _NEW_NAMES, "Generator"),
        (discriminator_optimizer, discriminator_lrs, _DISCRIMINATOR_NAMES, "Discriminator"),
    ):
        groups = getattr(current, "param_groups", None)
        if not isinstance(groups, (list, tuple)) or len(groups) != len(names):
            raise ValueError(f"{label} optimizer must have {len(names)} groups")
        if any(not isinstance(group, Mapping) for group in groups):
            raise ValueError(f"{label} optimizer groups must be mappings")
        if [group.get("name") for group in groups] != list(names):
            raise ValueError(f"{label} optimizer group names must be {names}")
        if not isinstance(requested, Mapping) or set(requested) != set(names):
            raise ValueError(f"{label} learning rates must name exactly {names}")
        rates = []
        for name in names:
            value = requested[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value <= 0):
                raise ValueError(f"{label} learning rate for {name} must be positive and finite")
            rates.append(float(value))
        updates.append((groups, rates))
    for field in ("base_lrs", "_last_lr", "lr_lambdas"):
        values = getattr(scheduler, field, None)
        if not isinstance(values, (list, tuple)) or len(values) != len(_NEW_NAMES):
            raise ValueError(f"Full-student scheduler {field} must have four entries")
    if any(not callable(function) for function in scheduler.lr_lambdas):
        raise ValueError("Full-student scheduler must retain four LR callable functions")
    scheduler_optimizer = getattr(scheduler, "optimizer", None)
    scheduler_groups = getattr(scheduler_optimizer, "param_groups", None)
    generator_groups = updates[0][0]
    if (not isinstance(scheduler_groups, (list, tuple)) or len(scheduler_groups) != len(generator_groups)
            or any(saved is not current for saved, current in zip(scheduler_groups, generator_groups))):
        raise ValueError("Scheduler must refer to the supplied generator optimizer groups")
    for groups, rates in updates:
        for group, rate in zip(groups, rates):
            group["lr"] = rate
            group["initial_lr"] = rate
    scheduler.base_lrs = list(updates[0][1])
    scheduler._last_lr = list(updates[0][1])


__all__ = ["PARTIAL_POLICY", "FULL_POLICY", "migrate_full_student_optimizer",
           "expand_full_student_scheduler", "rebase_full_student_learning_rates"]
