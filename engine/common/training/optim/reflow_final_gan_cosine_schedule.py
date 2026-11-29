"""Checkpointed G/D cosine schedules for the final curriculum's GAN phases."""
from __future__ import annotations

import copy
import math

from reflow_pixrestore_cosine import PixRestoreCosineLR, cosine_factor


GAN_COSINE_WINDOWS = {"eo": [40000, 60000], "sar": [80000, 90000], "full": [90000, 150000]}


class CurriculumGANCosineLR(PixRestoreCosineLR):
    """Apply a phase's curve at the restored global step to both optimizers.

    An old four-field PixRestore scheduler can enter EO once by supplying
    ``source_scheduler_contract`` and ``source_step``. Adjacent curriculum
    transitions instead supply ``source_phase`` and its exact boundary step:
    EO 60000 -> SAR, or SAR 90000 -> FULL. Native resumes omit all source args.

    When a phase transition changes generator groups, its converted scheduler
    state must retain the source phase's factor in ``_last_lr``. Loading keeps
    the global counters; ``bind_optimizers`` then sets the target phase's rates
    before the next update. No Adam state is read or modified by this scheduler.
    """

    _SOURCE_FIELDS = PixRestoreCosineLR.CONTRACT_FIELDS
    _POLICY_FIELDS = ("gan_cosine_version", "gan_cosine_phase", "gan_cosine_windows")
    CONTRACT_FIELDS = _SOURCE_FIELDS + _POLICY_FIELDS
    _TRANSITION_FIELDS = (
        "_source_scheduler_contract", "_source_phase", "_source_step",
        "_source_transition_consumed", "_rebased_source_state",
    )

    def __init__(self, optimizer, *, phase, min_ratio, discriminator_base_lrs,
                 source_phase=None, source_step=None, source_scheduler_contract=None):
        if phase not in GAN_COSINE_WINDOWS:
            raise ValueError("GAN cosine phase must be eo, sar, or full")
        if type(min_ratio) not in (int, float) or not math.isfinite(min_ratio) or not 0 <= min_ratio < 1:
            raise ValueError("GAN cosine minimum ratio must be finite and in [0, 1)")
        bases = list(discriminator_base_lrs)
        start, end = GAN_COSINE_WINDOWS[phase]
        target = self.contract(phase, min_ratio, bases)
        self._validate_four_field_contract({key: target[key] for key in self._SOURCE_FIELDS})
        if source_phase is not None and source_scheduler_contract is not None:
            raise ValueError("Choose an old scheduler migration or an adjacent phase transition")
        source = None
        if source_scheduler_contract is not None:
            self._validate_four_field_contract(source_scheduler_contract)
            if phase != "eo":
                raise ValueError("An old PixRestore scheduler can only migrate into the EO phase")
            source = copy.deepcopy(source_scheduler_contract)
        elif source_phase is not None:
            if (source_phase, phase) not in (("eo", "sar"), ("sar", "full")):
                raise ValueError("GAN cosine transitions require the immediately previous phase")
            boundary = GAN_COSINE_WINDOWS[source_phase][1]
            if source_step != boundary:
                raise ValueError("GAN cosine phase transition requires the exact previous phase endpoint")
            source = self.contract(source_phase, min_ratio, bases)
        if source is not None:
            if type(source_step) is not int or source_step < 0:
                raise ValueError("Source step must be a nonnegative integer")
        elif source_step is not None:
            raise ValueError("A source step requires an explicit scheduler or phase transition")
        self._source_scheduler_contract = source
        self._source_phase = source_phase
        self._source_step = source_step
        self._source_transition_consumed = False
        self._rebased_source_state = False
        self.gan_cosine_version = 1
        self.gan_cosine_phase = phase
        self.gan_cosine_windows = copy.deepcopy(GAN_COSINE_WINDOWS)
        super().__init__(optimizer, start_step=start, end_step=end, min_ratio=min_ratio,
                         discriminator_base_lrs=bases)

    @staticmethod
    def contract(phase, min_ratio, discriminator_base_lrs):
        """Return the complete immutable schedule contract for a curriculum phase."""
        start, end = GAN_COSINE_WINDOWS[phase]
        return dict(cosine_start_step=start, cosine_end_step=end,
                    cosine_min_ratio=float(min_ratio),
                    cosine_discriminator_base_lrs=list(discriminator_base_lrs),
                    gan_cosine_version=1, gan_cosine_phase=phase,
                    gan_cosine_windows=copy.deepcopy(GAN_COSINE_WINDOWS))

    @classmethod
    def _validate_four_field_contract(cls, contract):
        if not isinstance(contract, dict) or set(contract) != set(cls._SOURCE_FIELDS):
            raise ValueError("Source scheduler contract must contain exactly the four cosine fields")
        start, end = contract["cosine_start_step"], contract["cosine_end_step"]
        ratio, bases = contract["cosine_min_ratio"], contract["cosine_discriminator_base_lrs"]
        if type(start) is not int or type(end) is not int or not 0 <= start < end:
            raise ValueError("Invalid source cosine origin/end")
        if type(ratio) not in (float, int) or not math.isfinite(ratio) or not 0 <= ratio <= 1:
            raise ValueError("Invalid source cosine minimum ratio")
        if (not isinstance(bases, list) or not bases
                or any(type(v) not in (float, int) or not math.isfinite(v) or v <= 0 for v in bases)):
            raise ValueError("Invalid source discriminator base learning rates")

    def state_dict(self):
        state = super().state_dict()
        for name in self._TRANSITION_FIELDS:
            state.pop(name, None)
        return copy.deepcopy(state)

    def _validate_saved_clock(self, state, contract, *, old, expected_step=None):
        if not isinstance(state, dict):
            raise ValueError("Scheduler state must be a dictionary")
        expected_fields = set(self.state_dict())
        if old:
            expected_fields.difference_update(self._POLICY_FIELDS)
        if set(state) != expected_fields:
            raise ValueError("Saved scheduler has missing or unexpected state fields")
        for name, expected in contract.items():
            if state[name] != expected:
                raise ValueError(f"Saved GAN cosine scheduler differs for {name}")
        self._validate_four_field_contract({name: state[name] for name in self._SOURCE_FIELDS})
        if not old:
            if type(state["gan_cosine_version"]) is not int:
                raise ValueError("Invalid GAN cosine contract version")
            windows = state["gan_cosine_windows"]
            if (not isinstance(windows, dict) or set(windows) != set(GAN_COSINE_WINDOWS)
                    or any(not isinstance(window, list) or len(window) != 2
                           or any(type(step) is not int for step in window)
                           for window in windows.values())):
                raise ValueError("Invalid GAN cosine global policy windows")
        step = state["last_epoch"]
        if type(step) is not int or step < 0 or (expected_step is not None and step != expected_step):
            raise ValueError("Saved scheduler last_epoch does not match the required source step")
        if type(state["_step_count"]) is not int or state["_step_count"] != step + 1:
            raise ValueError("Saved scheduler counter _step_count disagrees with last_epoch")
        count = len(self.optimizer.param_groups)
        bases, rates, lambdas = (state[k] for k in ("base_lrs", "_last_lr", "lr_lambdas"))
        if (not isinstance(bases, list) or not isinstance(rates, list)
                or not isinstance(lambdas, list)
                or len(bases) != count or len(rates) != count or len(lambdas) != count):
            raise ValueError("Saved scheduler LR groups do not match the optimizer")
        if any(value is not None for value in lambdas):
            raise ValueError("Saved scheduler must use stateless function lambdas")
        factor = cosine_factor(step, contract["cosine_start_step"],
                               contract["cosine_end_step"], contract["cosine_min_ratio"])
        for base, rate in zip(bases, rates):
            if (type(base) not in (float, int) or not math.isfinite(base) or base <= 0
                    or type(rate) not in (float, int) or not math.isfinite(rate) or rate < 0
                    or not math.isclose(rate, base * factor, rel_tol=1e-12, abs_tol=0.)):
                raise ValueError("Saved scheduler base_lrs/_last_lr disagree with its cosine phase")
        if state.get("_get_lr_called_within_step", False):
            raise ValueError("Saved scheduler claims an unfinished LR calculation")

    def load_state_dict(self, state_dict):
        target = {name: copy.deepcopy(getattr(self, name)) for name in self.CONTRACT_FIELDS}
        source = self._source_scheduler_contract
        if source is None:
            self._validate_saved_clock(state_dict, target, old=False)
            super().load_state_dict(copy.deepcopy(state_dict))
            return
        if self._source_transition_consumed:
            raise ValueError("The explicit source scheduler transition was already consumed")
        self._validate_saved_clock(state_dict, source, old=self._source_phase is None,
                                   expected_step=self._source_step)
        copied = copy.deepcopy(state_dict)
        for name in self.CONTRACT_FIELDS:
            copied.pop(name, None)
        super().load_state_dict(copied)
        assert all(getattr(self, name) == target[name] for name in self.CONTRACT_FIELDS)
        self._source_transition_consumed = True
        self._rebased_source_state = True


__all__ = ["CurriculumGANCosineLR", "GAN_COSINE_WINDOWS"]
