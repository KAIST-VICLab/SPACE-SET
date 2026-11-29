"""Exact nine-role Adam handoff for the CNN/C-Diff Phase B -> C transition.

The native Phase B optimizer predates parameter-name annotations. Its explicit
model role order is used to bind those states to names, and every tensor shape
is checked before transfer. Unlike the older five-to-seven-group transition,
the EO stream already has trained moments: no group or parameter starts fresh.
"""
from __future__ import annotations

import copy

import torch

from reflow_main150k_phase_c_train import MainPhaseCConstantLR, SOURCE_STEP


CURRENT_PHASE_B_GROUP_NAMES = (
    "sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone",
    "output_and_time", "native_repa_projector", "sar_pixel_skip",
    "pixel_variance_head", "eo_pixel_bottleneck", "eo_transformer_branch",
)


def current_phase_b_parameter_roles(model):
    """Native source order, including the projector now reserved/frozen in C."""
    roles = [
        ("sar_pixel_bottleneck", list(model.sar_patch_embed.parameters())),
        ("sar_transformer_branch", [p for block in model.transformer.double_stream
                                    for p in block.sar.parameters()]),
        ("shared_backbone", list(model.transformer.blocks.parameters())),
        ("output_and_time", list(model._output_and_time_parameters())),
        ("native_repa_projector", list(model.repa_projector.parameters())),
        ("sar_pixel_skip", list(model.sar_pixel_skip.parameters())),
        ("pixel_variance_head", list(model.pixel_variance_head.parameters())),
        ("eo_pixel_bottleneck", list(model.opt_patch_embed.parameters())),
        ("eo_transformer_branch", [p for block in model.transformer.double_stream
                                   for p in block.eo.parameters()]),
    ]
    identifiers = [id(p) for _, parameters in roles for p in parameters]
    expected = {id(p) for name, p in model.named_parameters()
                if not name.startswith("transformer.final_layer.")}
    if (any(not parameters for _, parameters in roles)
            or len(identifiers) != len(set(identifiers)) or set(identifiers) != expected):
        raise ValueError("Current Phase B roles must cover every non-legacy model parameter exactly once")
    return roles


def _validate_adam_slot(slot, parameter, name):
    if (not isinstance(slot, dict) or set(slot) != {"step", "exp_avg", "exp_avg_sq"}
            or not isinstance(slot["step"], torch.Tensor) or slot["step"].numel() != 1
            or not torch.isfinite(slot["step"]).all() or slot["step"].item() <= 0
            or any(not isinstance(slot[key], torch.Tensor)
                   or tuple(slot[key].shape) != tuple(parameter.shape)
                   or not slot[key].is_floating_point() for key in ("exp_avg", "exp_avg_sq"))):
        raise ValueError(f"Current Phase B Adam has missing or incompatible trained moments for {name}")


def carry_current_phase_b_adam(optimizer, saved, model):
    """Return a loadable named Adam state with all nine source roles retained.

    Call before the target optimizer's first update, then use load_state_dict.
    Source tensors are referenced rather than cloned to avoid another complete
    CPU copy of the large Adam state. Nothing in ``saved`` is mutated.
    """
    if optimizer.state:
        raise ValueError("Phase B handoff requires a fresh target optimizer")
    previous = saved.get("param_groups", [])
    target = optimizer.state_dict()
    current = target["param_groups"]
    if (tuple(g.get("name") for g in previous) != CURRENT_PHASE_B_GROUP_NAMES
            or tuple(g.get("name") for g in current) != CURRENT_PHASE_B_GROUP_NAMES):
        raise ValueError("Phase B/C handoff requires the same native nine optimizer roles")
    source_ids = [pid for group in previous for pid in group.get("params", [])]
    if (any(type(pid) is not int or pid < 0 for pid in source_ids)
            or len(set(source_ids)) != len(source_ids)
            or set(saved.get("state", {})) != set(source_ids)):
        raise ValueError("Current Phase B Adam IDs or complete trained history are invalid")
    named = ["param_names" in group for group in previous]
    if any(named) and not all(named):
        raise ValueError("Source optimizer parameter names must be complete or absent")
    names_by_id = {id(p): name for name, p in model.named_parameters()}
    roles = current_phase_b_parameter_roles(model)
    states = {}
    groups = []
    for old, new, live, (role, parameters) in zip(previous, current, optimizer.param_groups, roles):
        expected_names = [names_by_id[id(p)] for p in parameters]
        expected_by_name = dict(zip(expected_names, parameters))
        old_names = list(old.get("param_names", expected_names))
        new_names = new.get("param_names")
        if (len(old.get("params", [])) != len(parameters)
                or len(old_names) != len(parameters) or len(set(old_names)) != len(old_names)
                or set(old_names) != set(expected_names)
                or new_names is None or len(new_names) != len(parameters)
                or len(set(new_names)) != len(new_names) or set(new_names) != set(expected_names)
                or len(live["params"]) != len(parameters)
                or any(names_by_id.get(id(p)) != name for p, name in zip(live["params"], new_names))):
            raise ValueError(f"Phase B/C named parameter layout differs for {role}")
        if (old.get("algorithms", ["adamw"] * len(parameters)) != ["adamw"] * len(parameters)
                or new.get("algorithms") != ["adamw"] * len(parameters)):
            raise ValueError("Current Phase B handoff preserves AdamW only")
        for key in ("betas", "eps", "amsgrad", "maximize"):
            if old.get(key, False if key == "maximize" else None) != new.get(key):
                raise ValueError(f"Phase B/C Adam hyperparameters differ for {role}: {key}")
        if old.get("amsgrad"):
            raise ValueError("Current Phase B handoff expects ordinary non-AMSGrad AdamW")
        slots = {}
        for name, pid in zip(old_names, old["params"]):
            slot = saved["state"][pid]
            _validate_adam_slot(slot, expected_by_name[name], name)
            slots[name] = slot
        for name, pid in zip(new_names, new["params"]):
            states[pid] = slots[name]
        # C owns LR/WD and explicit parameter-name metadata; all Adam moments
        # and their per-parameter counters come unchanged from B.
        groups.append(copy.deepcopy(new))
    return {**saved, "state": states, "param_groups": groups}


class MainCDiffPhaseCConstantLR(MainPhaseCConstantLR):
    """Constant LR clock for the already-trained nine-role Phase B optimizer."""

    def initialize_from_phase_b(self, saved, old_optimizer):
        groups = old_optimizer.get("param_groups", [])
        rates = [group.get("lr") for group in groups]
        if (self.last_epoch != 0
                or tuple(group.get("name") for group in groups) != CURRENT_PHASE_B_GROUP_NAMES
                or tuple(group.get("name") for group in self.optimizer.param_groups)
                != CURRENT_PHASE_B_GROUP_NAMES
                or saved.get("last_epoch") != SOURCE_STEP
                or saved.get("_step_count") != SOURCE_STEP + 1
                or saved.get("cosine_start_step") != 100000
                or saved.get("cosine_end_step") != SOURCE_STEP
                or saved.get("cosine_min_ratio") != 1.
                or saved.get("cosine_discriminator_base_lrs") != self.cosine_discriminator_base_lrs
                or saved.get("base_lrs") != rates or rates != self.base_lrs
                or saved.get("lr_lambdas") != [None] * len(groups)
                or saved.get("_last_lr") != rates):
            raise ValueError("Nine-role Phase B scheduler/Adam must agree at absolute update120000")
        self.last_epoch = SOURCE_STEP
        self._step_count = SOURCE_STEP + 1
        self._last_lr = list(self.base_lrs)


__all__ = ["CURRENT_PHASE_B_GROUP_NAMES", "current_phase_b_parameter_roles",
           "carry_current_phase_b_adam", "MainCDiffPhaseCConstantLR"]
