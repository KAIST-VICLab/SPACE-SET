"""One-step Phase C Gamma identity with unchanged B handoff and noise operator."""
from __future__ import annotations

from pathlib import Path

import torch

from reflow_qxs_ufm_2step_state import (
    SOURCE_STEP, END_STEP, GENERATOR_GROUP_NAMES,
    PhaseCGammaAugmenter as _PhaseCGammaAugmenter,
    carry_phase_b_generator_adam, initialize_phase_c_scheduler,
)
from reflow_sare_gamma import GEOSET_GAMMA_L16_L8_VARIANT, geoset_gamma_config


def phase_c_gamma_config(seed):
    config = geoset_gamma_config(seed, variant=GEOSET_GAMMA_L16_L8_VARIANT)
    config.update(
        phase="C", phase_start=SOURCE_STEP, phase_end=END_STEP,
        continuation="qxs_ufm_single_t0_gamma_v1",
        student_draw_policy="once_per_image_single_student_call",
        teacher_sar="unaugmented", condition_dropout=False,
    )
    return config


class PhaseCGammaAugmenter(_PhaseCGammaAugmenter):
    """Reuse the exact operator/RNG, distinguishing native one-step checkpoints."""

    def __init__(self, *, seed=20261029, rank=0, device="cpu"):
        super().__init__(seed=seed, rank=rank, device=device)
        self.config = phase_c_gamma_config(seed)


def validate_phase_c_gamma_checkpoint(path, seed, world, step):
    """Validate every one-step rank sidecar on CPU, including saved recipe."""
    if type(world) is not int or world < 1 or type(step) is not int:
        raise ValueError("One-step Gamma requires integer world size and clock")
    if not SOURCE_STEP <= step <= END_STEP:
        raise ValueError("One-step Gamma checkpoint clock must lie in [120000,150000]")
    expected = phase_c_gamma_config(seed)
    for rank in range(world):
        file = Path(path) / f"sare_rng_state_{rank}.pt"
        if not file.is_file():
            raise ValueError(f"One-step Gamma checkpoint lacks rank RNG: {file}")
        payload = torch.load(file, map_location="cpu", weights_only=True)
        if (not isinstance(payload, dict) or payload.get("global_step") != step
                or payload.get("num_processes") != world):
            raise ValueError("One-step Gamma sidecar clock/rank count differs")
        state = payload.get("augmentation")
        if (not isinstance(state, dict)
                or set(state) != {"config", "rank", "generator_device_type", "rng_state"}
                or state["config"] != expected or state["rank"] != rank
                or state["generator_device_type"] not in ("cpu", "cuda")
                or not isinstance(state["rng_state"], torch.Tensor)
                or state["rng_state"].dtype != torch.uint8
                or state["rng_state"].ndim != 1 or state["rng_state"].numel() == 0):
            raise ValueError("Invalid one-step Gamma private RNG payload")
        if state["generator_device_type"] == "cpu":
            PhaseCGammaAugmenter(seed=seed, rank=rank).load_state_dict(state)
