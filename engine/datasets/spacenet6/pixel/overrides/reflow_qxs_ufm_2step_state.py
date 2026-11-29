"""Explicit Phase B -> two-step UFM continuation state transitions."""
from __future__ import annotations

import copy
from pathlib import Path

import torch

from reflow_sare import SAREAugmenter, SAREStatistics
from reflow_sare_gamma import (
    GEOSET_GAMMA_L16_L8_VARIANT, augment_geoset_gamma, geoset_gamma_config,
)

SOURCE_STEP, END_STEP = 120000, 150000
GENERATOR_GROUP_NAMES = (
    "sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone",
    "output_and_time", "native_repa_projector", "sar_pixel_skip",
    "pixel_variance_head", "eo_pixel_bottleneck", "eo_transformer_branch",
)


def phase_c_gamma_config(seed, end_step=END_STEP):
    """Retain the exact display Gamma operator; record the new active phase."""
    config = geoset_gamma_config(seed, variant=GEOSET_GAMMA_L16_L8_VARIANT)
    config.update(
        phase="C", phase_start=SOURCE_STEP, phase_end=end_step,
        continuation="qxs_ufm_connected_euler2_gamma_v1",
        student_draw_policy="once_per_image_reused_for_both_student_calls",
        teacher_sar="unaugmented", second_call_cfg_dropout="independent_of_augmentation",
    )
    return config


class PhaseCGammaAugmenter:
    """Same private RNG and Gamma draws as B, explicitly active at 120k..150k."""

    def __init__(self, *, seed=20261029, rank=0, device="cpu", end_step=END_STEP):
        self._source = SAREAugmenter(
            seed=seed, rank=rank, device=device, variant=GEOSET_GAMMA_L16_L8_VARIANT)
        self.config = phase_c_gamma_config(seed, end_step)
        self.rank = rank

    @property
    def generator(self):
        return self._source.generator

    def state_dict(self):
        result = self._source.state_dict()
        result["config"] = copy.deepcopy(self.config)
        return result

    def load_phase_b_state(self, state):
        """The only explicit B-to-C migration; preserves the exact RNG bytes."""
        self._source.load_state_dict(state)

    def load_state_dict(self, state):
        if not isinstance(state, dict) or state.get("config") != self.config:
            raise ValueError("Native UFM Phase C Gamma resume requires its exact Phase C config")
        translated = dict(state)
        translated["config"] = self._source.config.to_dict()
        self._source.load_state_dict(translated)

    @torch.no_grad()
    def augment(self, sar_packet, *, global_step, keep_mask=None, enabled=True):
        if (sar_packet.ndim != 4 or sar_packet.shape[1] not in (3, 4)
                or not sar_packet.is_floating_point()):
            raise ValueError("Phase C Gamma requires floating B,3/4,H,W SAR")
        source_device = torch.device(self.generator.device)
        if (source_device.type != sar_packet.device.type
                or source_device.type != "cpu" and source_device.index != sar_packet.device.index):
            raise ValueError("Phase C Gamma RNG and SAR must share their device")
        stats = SAREStatistics.zeros(sar_packet.device, variant=GEOSET_GAMMA_L16_L8_VARIANT)
        return augment_geoset_gamma(
            sar_packet, global_step=global_step, keep_mask=keep_mask, enabled=enabled,
            generator=self.generator, stats=stats, variant=GEOSET_GAMMA_L16_L8_VARIANT,
            phase_start=SOURCE_STEP, phase_end=self.config["phase_end"])


def validate_phase_c_gamma_checkpoint(path, seed, world, step, end_step=END_STEP):
    """CPU preflight of every rank sidecar without allocating a CUDA context."""
    if type(world) is not int or world < 1 or type(step) is not int:
        raise ValueError("Phase C Gamma checkpoint requires integer world size and clock")
    if not SOURCE_STEP <= step <= end_step:
        raise ValueError("Phase C Gamma checkpoint clock must lie in [120000,150000]")
    expected = phase_c_gamma_config(seed, end_step)
    for rank in range(world):
        file = Path(path) / f"sare_rng_state_{rank}.pt"
        if not file.is_file():
            raise ValueError(f"Phase C Gamma checkpoint lacks rank RNG: {file}")
        payload = torch.load(file, map_location="cpu", weights_only=True)
        if (not isinstance(payload, dict) or payload.get("global_step") != step
                or payload.get("num_processes") != world):
            raise ValueError("Phase C Gamma sidecar clock/rank count differs")
        state = payload.get("augmentation")
        if (not isinstance(state, dict)
                or set(state) != {"config", "rank", "generator_device_type", "rng_state"}
                or state["config"] != expected or state["rank"] != rank
                or state["generator_device_type"] not in ("cpu", "cuda")
                or not isinstance(state["rng_state"], torch.Tensor)
                or state["rng_state"].dtype != torch.uint8
                or state["rng_state"].ndim != 1 or state["rng_state"].numel() == 0):
            raise ValueError("Invalid Phase C Gamma private RNG payload")
        if state["generator_device_type"] == "cpu":
            PhaseCGammaAugmenter(seed=seed, rank=rank, end_step=end_step).load_state_dict(state)


def carry_phase_b_generator_adam(optimizer, saved):
    """Carry all nine ordered roles, including the now-frozen REPA reservation.

    No parameter is added or removed. The existing moments are retained by
    reference until optimizer.load_state_dict maps them to the live tensors.
    """
    previous = saved.get("param_groups", [])
    current = optimizer.state_dict()["param_groups"]
    if (tuple(g.get("name") for g in previous) != GENERATOR_GROUP_NAMES
            or tuple(g.get("name") for g in current) != GENERATOR_GROUP_NAMES
            or optimizer.state):
        raise ValueError("Phase B handoff requires a fresh native nine-group Adam optimizer")
    identifiers = [pid for group in previous for pid in group.get("params", [])]
    if (any(type(pid) is not int or pid < 0 for pid in identifiers)
            or len(set(identifiers)) != len(identifiers)
            or set(saved.get("state", {})) != set(identifiers)):
        raise ValueError("Phase B Adam must retain complete trained history for all nine groups")
    groups = []
    for old, new, live in zip(previous, current, optimizer.param_groups):
        if len(old["params"]) != len(new["params"]):
            raise ValueError("Phase B Adam parameter count differs from the preserved role layout")
        for key in ("betas", "eps", "amsgrad"):
            if old.get(key) != new.get(key):
                raise ValueError(f"Phase B/C Adam hyperparameters differ: {key}")
        if ("param_names" in old or "param_names" in new) and old.get("param_names") != new.get("param_names"):
            raise ValueError("Phase B/C Adam parameter-name mapping differs")
        for pid, parameter in zip(old["params"], live["params"]):
            slot = saved["state"][pid]
            if (set(slot) != {"step", "exp_avg", "exp_avg_sq"}
                    or not isinstance(slot["step"], torch.Tensor)
                    or slot["step"].numel() != 1 or not torch.isfinite(slot["step"]).all()
                    or slot["step"].item() <= 0
                    or any(not isinstance(slot[key], torch.Tensor)
                           or slot[key].shape != parameter.shape
                           for key in ("exp_avg", "exp_avg_sq"))):
                raise ValueError("Phase B Adam moments differ from the ordered live parameter geometry")
        groups.append({
            **old, "lr": new["lr"], "initial_lr": new["lr"], "weight_decay": new["weight_decay"],
        })
    return {**saved, "param_groups": groups}


def initialize_phase_c_scheduler(scheduler, saved, old_optimizer):
    """Keep absolute update counters while explicitly replacing the B clock."""
    old_groups = old_optimizer.get("param_groups", [])
    rates = [group.get("lr") for group in old_groups]
    if (scheduler.last_epoch != 0
            or tuple(g.get("name") for g in old_groups) != GENERATOR_GROUP_NAMES
            or saved.get("last_epoch") != SOURCE_STEP
            or saved.get("_step_count") != SOURCE_STEP + 1
            or saved.get("base_lrs") != [5e-5] * len(GENERATOR_GROUP_NAMES)
            or saved.get("_last_lr") != rates
            or rates != [5e-5] * len(GENERATOR_GROUP_NAMES)
            or saved.get("lr_lambdas") != [None] * len(GENERATOR_GROUP_NAMES)
            or saved.get("cosine_start_step") != 100000
            or saved.get("cosine_end_step") != SOURCE_STEP
            or saved.get("cosine_min_ratio") != 1.
            or saved.get("cosine_discriminator_base_lrs") != [5e-5]
            or len(scheduler.base_lrs) != len(GENERATOR_GROUP_NAMES)):
        raise ValueError("Phase B scheduler and nine-group Adam must agree at update120000")
    scheduler.last_epoch = SOURCE_STEP
    scheduler._step_count = SOURCE_STEP + 1
    scheduler._last_lr = list(scheduler.base_lrs)
