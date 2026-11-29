"""Dataset-specific main150k batches, shared by launchers and resume contracts."""
from __future__ import annotations

from reflow_spacenet6_protocol import (
    ACCUMULATION as SPACE_ACCUMULATION, BATCH as SPACE_BATCH, FEEDER as SPACE_FEEDER,
    GEOSET_FEEDER, saved_space_batch_contract, space_batch_contract)

LEGACY_BATCH_SIZES = {"eo": 8, "sar": 8, "full": 4}
QXS_BATCH_SIZES = {"eo": 32, "sar": 32, "full": 16}
ACCUMULATION_STEPS = {"eo": 1, "sar": 1, "full": 2}
QXS_FEEDER = "feeders.feeder.QXSFeeder"


def _is_qxs(train_feeder, test_feeder):
    feeders = (train_feeder, test_feeder)
    if QXS_FEEDER in feeders and feeders != (QXS_FEEDER, QXS_FEEDER):
        raise ValueError("QXS training and evaluation must both use QXSFeeder")
    return feeders == (QXS_FEEDER, QXS_FEEDER)


def qxs_batch_sizes(effective_batch_size=64):
    if type(effective_batch_size) is not int or effective_batch_size not in (16, 64):
        raise ValueError("QXS effective batch size must be 16 or 64")
    return dict(QXS_BATCH_SIZES if effective_batch_size == 64 else LEGACY_BATCH_SIZES)


def batch_sizes_for_args(args, *, validate_topology=True):
    phase = getattr(args, "final_phase", None)
    if phase not in LEGACY_BATCH_SIZES:
        raise ValueError("Main batch policy requires phase eo, sar or full")
    qxs = _is_qxs(getattr(args, "train_feeder", None), getattr(args, "test_feeder", None))
    batch = getattr(args, "batch_size", None)
    candidates = (LEGACY_BATCH_SIZES, QXS_BATCH_SIZES) if qxs else (LEGACY_BATCH_SIZES,)
    accumulations = ACCUMULATION_STEPS
    if getattr(args, "spacenet6_space_set", False):
        topology = space_batch_contract(getattr(args, "spacenet6_effective_batch", 16), args.train_feeder,
                                        getattr(args, "spacenet6_microbatch", None),
                                        getattr(args, "spacenet6_qxs_profile", False))
        candidates = (SPACE_BATCH if topology is None else topology["phase_microbatch"],)
        accumulations = SPACE_ACCUMULATION if topology is None else topology["phase_accumulation"]
    mapping = next((item for item in candidates if type(batch) is int and item[phase] == batch), None)
    if mapping is None:
        allowed = [item[phase] for item in candidates]
        raise ValueError(f"Main {phase} per-GPU batch must be one of {allowed} for this dataset")
    if validate_topology:
        world = getattr(args, "final_num_processes", None)
        accumulation = getattr(args, "gradient_accumulation_steps", None)
        if (type(world) is not int or world != 2 or type(accumulation) is not int
                or accumulation != accumulations[phase]):
            raise ValueError(f"Main {phase} requires two GPUs, batch{batch}, "
                             f"accumulation{accumulations[phase]}")
    return dict(mapping)


def batch_sizes_from_contract(contract):
    """Read the saved policy; checkpoints predating explicit maps use batch16."""
    if not isinstance(contract, dict):
        raise ValueError("Main batch policy requires a checkpoint curriculum")
    mapping = contract.get("phase_batch_sizes", LEGACY_BATCH_SIZES)
    if (not isinstance(mapping, dict) or set(mapping) != set(LEGACY_BATCH_SIZES)
            or any(type(value) is not int for value in mapping.values())):
        raise ValueError("Unsupported main checkpoint batch policy")
    if "spacenet6_appearance" in contract:
        recipe = contract.get("recipe", {})
        topology = saved_space_batch_contract(contract)
        expected = SPACE_BATCH if topology is None else topology["phase_microbatch"]
        if (recipe.get("train_feeder") not in (SPACE_FEEDER, GEOSET_FEEDER)
                or recipe.get("test_feeder") != recipe.get("train_feeder")
                or mapping != expected):
            raise ValueError("SpaceNet6 batch policy requires the native SPACE-SET checkpoint")
    elif mapping == QXS_BATCH_SIZES:
        recipe = contract.get("recipe", {})
        if not _is_qxs(recipe.get("train_feeder"), recipe.get("test_feeder")):
            raise ValueError("Effective batch64 is supported only for native QXS training")
    elif mapping != LEGACY_BATCH_SIZES:
        raise ValueError("Unsupported main checkpoint batch policy")
    return dict(mapping)
