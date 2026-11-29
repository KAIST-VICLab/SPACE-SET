"""SpaceNet6 SPACE-SET phase and validation contracts."""
from __future__ import annotations

import json
from pathlib import Path

FEEDER = "feeders.feeder.SpaceNetFeeder"
GEOSET_FEEDER = "feeders.feeder.GeoSetSpaceNetFeeder"
LFA_END = 130000
UPDATE_LIMITS = {"ept": (0, 60000), "spa": (60000, 120000), "lfa": (120000, LFA_END)}
BATCH = {"eo": 2, "sar": 2, "full": 1}
ACCUMULATION = {"eo": 4, "sar": 4, "full": 8}
GEOSET64_BATCH_CONTRACT = {
    "global_batch": 64, "num_processes": 2, "phase_microbatch": BATCH,
    "phase_accumulation": {"eo": 16, "sar": 16, "full": 32},
    "epoch_samples": 2560, "sampling": "shuffle_all_then_pad_from_next_seeded_permutation",
}
GEOSET64_MICRO32_CONTRACT = {
    **GEOSET64_BATCH_CONTRACT,
    "phase_microbatch": {"eo": 32, "sar": 32, "full": 32},
    "phase_accumulation": {"eo": 1, "sar": 1, "full": 1},
}
GEOSET64_QXS_CONTRACT = {
    **GEOSET64_BATCH_CONTRACT,
    "phase_microbatch": {"eo": 32, "sar": 32, "full": 16},
    "phase_accumulation": {"eo": 1, "sar": 1, "full": 2},
}
SPLIT_COUNTS = {"train": 2721, "test": 680}
GEOSET_COUNTS = {"train": 2558, "test": 495}
GEOSET_SPLIT_HASHES = {
    "train": "8720d40d11fd6dc2288c1cd0467a31252e3f3ed43e81dbded6a39bf92672b797",
    "test": "e154dacbf982cfa5946225cad26ddcf0cda0e7b447a6f14ad78919beaa48054f",
}
APPEARANCE = {
    "pixelgen_time_gamma": 1., "generator_gan_time_gamma": 1.,
    "discriminator_time_gamma": 0., "epsilon": .05, "clean_t_min": .3,
}
QXS_APPEARANCE = {**APPEARANCE, "generator_gan_time_gamma": 0.}


def appearance_for_profile(qxs_profile=False):
    return QXS_APPEARANCE if qxs_profile else APPEARANCE


def validate_saved_appearance(curriculum):
    qxs_profile = saved_space_batch_contract(curriculum) == GEOSET64_QXS_CONTRACT
    if curriculum.get("spacenet6_appearance") != appearance_for_profile(qxs_profile):
        raise ValueError("Saved SPACE-SET appearance weights differ from its training profile")


def data_protocol(args):
    return "geoset256" if getattr(args, "train_feeder", None) == GEOSET_FEEDER else "legacy512"


def space_batch_contract(effective_batch, feeder, microbatch=None, qxs_profile=False):
    if type(qxs_profile) is not bool:
        raise ValueError("The GeoSET QXS profile selector must be a boolean")
    if qxs_profile:
        if type(effective_batch) is not int or effective_batch != 64 or feeder != GEOSET_FEEDER or microbatch is not None:
            raise ValueError("The QXS profile requires GeoSET256 batch64 and supplies its own phase microbatches")
        return GEOSET64_QXS_CONTRACT
    if type(effective_batch) is int and effective_batch == 16 and microbatch is None:
        return None
    if type(effective_batch) is int and effective_batch == 64 and feeder == GEOSET_FEEDER:
        if microbatch is None:
            return GEOSET64_BATCH_CONTRACT
        if type(microbatch) is int and microbatch == 32:
            return GEOSET64_MICRO32_CONTRACT
    raise ValueError("SPACE-SET supports effective batch16 or GeoSET256 batch64 with default batches or microbatch32")


def space_accumulation(effective_batch, feeder, microbatch=None, qxs_profile=False):
    batch = space_batch_contract(effective_batch, feeder, microbatch, qxs_profile)
    return ACCUMULATION if batch is None else batch["phase_accumulation"]


def saved_space_batch_contract(contract):
    if "spacenet6_batch" not in contract:
        return None
    batch = contract["spacenet6_batch"]
    if (batch not in (GEOSET64_BATCH_CONTRACT, GEOSET64_MICRO32_CONTRACT, GEOSET64_QXS_CONTRACT)
            or contract.get("recipe", {}).get("train_feeder") != GEOSET_FEEDER):
        raise ValueError("Unrecognized native SPACE-SET batch contract")
    return batch


def saved_space_accumulation(contract):
    batch = saved_space_batch_contract(contract)
    return ACCUMULATION if batch is None else batch["phase_accumulation"]


def phase_batch_geometry(batch_contract, phase):
    if batch_contract is None:
        return BATCH[phase], ACCUMULATION[phase]
    return batch_contract["phase_microbatch"][phase], batch_contract["phase_accumulation"][phase]


def test_tile_count(protocol):
    if protocol == "geoset256":
        return GEOSET_COUNTS["test"]
    if protocol == "legacy512":
        return SPLIT_COUNTS["test"]
    raise ValueError(f"Unknown SpaceNet6 data protocol {protocol}")


def validate_data_args(args):
    feeder = args.train_feeder
    if feeder not in (FEEDER, GEOSET_FEEDER):
        raise ValueError("SPACE-SET requires a supported SpaceNet6 feeder")
    size, source = (256, 256) if feeder == GEOSET_FEEDER else (512, 900)
    for split in SPLIT_COUNTS:
        data = getattr(args, split + "_feeder_args")
        if (getattr(args, split + "_feeder") != feeder
                or data.get("crop_size") != size or data.get("load_size") != source):
            raise ValueError(f"{data_protocol(args)} requires matching feeders and source/crop {source}/{size}")
    train, test = args.train_feeder_args, args.test_feeder_args
    if (args.seed != 2025 or train.get("stateless_augmentation_seed") != args.seed
            or train.get("seeded_augmentation") is not True or train.get("uniform_dihedral") is not True
            or train.get("deterministic_crop") or test.get("deterministic_crop") is not True):
        raise ValueError("SpaceNet6 requires seeded uniform D4 training crops and center-crop validation")


def write_validation(directory, step, primary, paired, *, steps, protocol="legacy512"):
    count = test_tile_count(protocol)
    for values in (primary, paired):
        if not values or values.get("num_examples") != count:
            raise ValueError(f"{protocol} validation requires its complete {count}-tile test split")
    result = {
        "global_step": step, "sampler": "euler", "steps": steps, "weights": "ema",
        "test_tiles": count, "dataset_protocol": protocol, "evaluation": "native_training_validation",
        "seed_rule": "CPU FP32 seed 2025 + original test-list index",
        "primary": {"cfg": 2.5 if steps == 4 else 1., "nfe": 6 if steps == 4 else 2, **primary},
        "paired": {"cfg": 1. if steps == 4 else 1.5, "nfe": 4 if steps == 4 else 3, **paired},
    }
    dest = Path(directory) / "validation" / f"step-{step}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(dest)
