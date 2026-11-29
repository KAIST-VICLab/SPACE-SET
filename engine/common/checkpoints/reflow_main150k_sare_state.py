"""Strict Phase-B SARE provenance, opt-in arguments and per-rank RNG sidecars."""
from __future__ import annotations

import copy
import argparse
import json
from pathlib import Path

import torch

from reflow_sare import (
    DISCRETE_ENERGY_VARIANT, GEOSET_GAMMA_VARIANT, GEOSET_GAMMA_L16_L8_VARIANT,
    SARE_VARIANTS, SAREConfig, SAREAugmenter,
)

SARE_EXPERIMENT = "sare_rms_matched_v1"
SARE_SARMAE_EXPERIMENT = "sare_sarmae_progressive_v1"
SARE_DISCRETE_ENERGY_EXPERIMENT = DISCRETE_ENERGY_VARIANT
SARE_GEOSET_GAMMA_EXPERIMENT = GEOSET_GAMMA_VARIANT
SARE_GEOSET_GAMMA_L16_L8_EXPERIMENT = GEOSET_GAMMA_L16_L8_VARIANT
SARE_EXPERIMENTS = SARE_VARIANTS
SARE_RNG_PATTERN = "sare_rng_state_{rank}.pt"


def add_sare_arguments(parser):
    parser.add_argument("--sar-speckle", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--sar-speckle-mode", choices=("sare",), default="sare")
    parser.add_argument("--sar-speckle-seed", type=int, default=20261020)
    parser.add_argument("--sar-speckle-experiment", choices=SARE_EXPERIMENTS, default=None)
    parser.add_argument("--sar-speckle-allow-baseline-source", action=argparse.BooleanOptionalAction, default=False)
    return parser


def config_from_args(args):
    enabled = getattr(args, "sar_speckle", False)
    experiment = getattr(args, "sar_speckle_experiment", None)
    allow_source = getattr(args, "sar_speckle_allow_baseline_source", False)
    if type(enabled) is not bool or type(allow_source) is not bool:
        raise ValueError("sar_speckle and baseline-source override must be booleans")
    if enabled and experiment is None:
        experiment = SARE_EXPERIMENT
    if experiment is None:
        if allow_source:
            raise ValueError("A baseline branch override requires the SARE experiment")
        return None
    if (experiment not in SARE_EXPERIMENTS or getattr(args, "sar_speckle_mode", "sare") != "sare"):
        raise ValueError("Unknown SARE variant; Gamma and SARE cannot resume each other")
    phase = getattr(args, "final_phase", None)
    if enabled != (phase == "sar"):
        raise ValueError("SARE experiment enables perturbation only for Phase B (final_phase=sar)")
    if phase == "full" and allow_source:
        raise ValueError("SARE Phase C must inherit its SARE B120k, never a baseline source")
    return SAREConfig(seed=getattr(args, "sar_speckle_seed", 20261020), variant=experiment).to_dict()


def kd_enabled_from_args(args):
    selection = getattr(args, "main_kd_ablation", "on")
    if selection not in ("on", "off"):
        raise ValueError("main_kd_ablation must be on or off")
    if selection == "off" and getattr(args, "final_phase", None) != "sar":
        raise ValueError("The KD-off ablation is a Phase-B-only experiment")
    return selection == "on"


def enabled_kd_contract(contract):
    """Restore the unchanged A60k future-B recipe for transition comparison."""
    result = copy.deepcopy(contract)
    kd = result.get("sar_dual_kd", {})
    if kd.get("ablation") == "disabled_teacher_and_kd_loss_v1":
        kd.pop("ablation")
        kd["enabled"], kd["weight"] = True, 1.
    return result


def baseline_contract(contract):
    result = enabled_kd_contract(contract)
    result.pop("sar_speckle", None)
    kd = result.get("sar_dual_kd", {})
    kd["same_augmented_sar"] = True
    kd.pop("student_sar_perturbation", None)
    kd.pop("teacher_sar_perturbation", None)
    return result


def validate_metadata(metadata, expected):
    """Reject even partially recorded foreign augmentation provenance."""
    recorded = metadata.get("sar_speckle")
    curriculum = metadata.get("main150k_curriculum", {}).get("sar_speckle")
    if recorded != expected or curriculum != expected:
        raise ValueError("Checkpoint SARE configuration/mode differs (baseline/Gamma/SARE mixing is forbidden)")
    if expected is None and any(metadata.get(key) for key in (
            "sar_speckle_mode", "sar_speckle_enabled", "sar_speckle_experiment")):
        raise ValueError("Foreign SAR perturbation checkpoint cannot resume as baseline")


def validate_sare_checkpoint(path, seed, num_processes=None, *, variant=SARE_EXPERIMENT):
    """Validate all saved rank states without mutating any RNG stream."""
    path = Path(path)
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    expected = SAREConfig(seed=seed, variant=variant).to_dict()
    validate_metadata(metadata, expected)
    world = state.get("num_processes")
    if type(world) is not int or world < 1 or (num_processes is not None and world != num_processes):
        raise ValueError("SARE resume requires its saved rank count")
    if metadata.get("final_phase") == "full":
        source = metadata.get("source_checkpoint")
        if not source or source == str(path) or metadata.get("sar_speckle_enabled") is not False:
            raise ValueError("SARE Phase C requires a distinct SARE B120k source and disabled augmentation")
        source_metadata = validate_sare_checkpoint(source, seed, num_processes=world, variant=variant)
        source_state = json.loads((Path(source) / "training_state.json").read_text())
        if source_metadata.get("final_phase") != "sar" or source_state.get("global_step") != 120000:
            raise ValueError("SARE Phase C must inherit its native SARE B120k")
        if Path(metadata.get("teacher_checkpoint", "")).resolve() != Path(source).resolve():
            raise ValueError("SARE Phase C raw source and EMA endpoint teacher must match")
        return metadata
    for rank in range(world):
        file = path / SARE_RNG_PATTERN.format(rank=rank)
        if not file.is_file():
            raise ValueError(f"Native SARE checkpoint is missing required rank RNG state: {file}")
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved.get("global_step") != state.get("global_step") or saved.get("num_processes") != world:
            raise ValueError("SARE RNG state and training clock/rank count disagree")
        rng = saved.get("augmentation")
        # The sampler performs complete configuration, rank and byte-state
        # validation. CUDA state is validated on its native device at resume;
        # a CPU-only preflight still validates all immutable metadata here.
        if not isinstance(rng, dict):
            raise ValueError("Native SARE checkpoint lacks its augmentation RNG payload")
        if rng.get("config") != expected or rng.get("rank") != rank:
            raise ValueError("SARE rank RNG configuration differs")
        if rng.get("generator_device_type") == "cpu":
            SAREAugmenter(seed=seed, rank=rank, device="cpu", variant=variant).load_state_dict(rng)
        elif (rng.get("generator_device_type") != "cuda"
              or set(rng) != {"config", "rank", "generator_device_type", "rng_state"}
              or not isinstance(rng.get("rng_state"), torch.Tensor)
              or rng["rng_state"].dtype != torch.uint8 or rng["rng_state"].ndim != 1
              or rng["rng_state"].numel() == 0):
            raise ValueError("Invalid SARE generator state/device")
    return metadata
