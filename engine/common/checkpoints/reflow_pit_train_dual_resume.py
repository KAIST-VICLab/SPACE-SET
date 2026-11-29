"""In-memory SAR90k Adam/scheduler migration when opening both dual branches."""
from __future__ import annotations

import copy

from reflow_pit_frozen_dual_cfgdistill90k_train import GROUP_NAMES, SAR90KCosineLR
from reflow_pit_frozen_dual_model import GROUP_NAMES as DUAL_GROUP_NAMES
from reflow_pit_dual_learning_rate import generator_group_base_lrs


def add_fresh_eo_optimizer_groups(optimizer, saved):
    """Retain all five source roles/moments and append empty EO Adam roles.

    Called only by the explicit source90000 transition. Native seven-group
    resumes use ordinary strict restoration, without this hook.
    """
    previous, current = saved.get("param_groups", []), optimizer.state_dict()["param_groups"]
    if (tuple(group.get("name") for group in previous) != GROUP_NAMES
            or tuple(group.get("name") for group in current) != DUAL_GROUP_NAMES
            or optimizer.state):
        raise ValueError("Dual adaptation requires source five-group Adam and fresh seven-group Adam")
    for old, new in zip(previous, current):
        for key in ("name", "param_names", "algorithms", "optimizer_format", "muon_lr_scale"):
            if old.get(key) != new.get(key):
                raise ValueError(f"Source generator optimizer parameter mapping differs: {key}")
        if len(old["params"]) != len(new["params"]):
            raise ValueError("Source generator Adam group tensor counts differ")
    ids = [index for group in previous for index in group["params"]]
    if (any(type(index) is not int or index < 0 for index in ids)
            or len(ids) != len(set(ids)) or not set(saved["state"]).issubset(ids)):
        raise ValueError("Source generator Adam parameter indices are invalid")
    # Copy group metadata only: tensor moments can be large and are never edited.
    groups = copy.deepcopy(previous)
    next_index = max(ids, default=-1) + 1
    for group in current[len(previous):]:
        group = copy.deepcopy(group)
        size = len(group["params"])
        group["params"] = list(range(next_index, next_index + size))
        next_index += size
        groups.append(group)
    return {**saved, "param_groups": groups}


class TrainDualSAR90KCosineLR(SAR90KCosineLR):
    """Expand the source clock to the two newly added EO optimizer groups."""

    def __init__(self, optimizer, *, dual_learning_rate_scale=1., **kwargs):
        names = [group.get("name") for group in optimizer.param_groups]
        rates = generator_group_base_lrs(names, dual_learning_rate_scale=dual_learning_rate_scale)
        super().__init__(optimizer, generator_base_lrs=rates, **kwargs)

    def load_state_dict(self, state_dict):
        if "gan_cosine_phase" in state_dict:
            if (not self._allow_source_transition or self._source_transition_consumed
                    or len(self.optimizer.param_groups) != len(DUAL_GROUP_NAMES)):
                raise ValueError("EO scheduler roles may be added only at the source90000 transition")
            state_dict = copy.deepcopy(state_dict)
            for name, value in (("lr_lambdas", None), ("base_lrs", 5e-5), ("_last_lr", 5e-6)):
                if state_dict.get(name) != [value] * len(GROUP_NAMES):
                    raise ValueError(f"Unexpected source five-group scheduler field: {name}")
                state_dict[name] = [value] * len(DUAL_GROUP_NAMES)
        super().load_state_dict(state_dict)
