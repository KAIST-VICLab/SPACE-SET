"""Dataset-specific main150k batches, shared by launchers and resume contracts."""
from __future__ import annotations

LEGACY_BATCH_SIZES = {"eo": 8, "sar": 8, "full": 4}
QXS_BATCH_SIZES = {"eo": 32, "sar": 32, "full": 16}
ACCUMULATION_STEPS = {"eo": 1, "sar": 1, "full": 2}
QXS_FEEDER = "feeders.feeder.QXSFeeder"
SAR2OPT_FEEDER = "feeders.feeder.SAROptFeeder"
SAR2OPT_MATCHED_BATCH64_KEY = "sar2opt_matched_batch64"
SAR2OPT_BATCH64_TRANSITION = "sar2opt_eo60000_accumulation1_to4_matched_batch64_v1"


def sar2opt_matched_batch64_policy():
    """Explicit Phase-B microbatch policy; the dataset's model layout is unchanged."""
    return {
        "version": 1, "phase": "sar", "num_processes": 2,
        "batch_size": 8, "gradient_accumulation_steps": 4,
        "nominal_effective_batch_size": 64,
        "source_phase": "eo", "source_step": 60000,
        "source_gradient_accumulation_steps": 1,
        "cursor_policy": "preserve_rank_local_microbatch_cursor",
        "epoch_tail_policy": "native_short_window_with_gradient_rescaling",
    }


def sar2opt_matched_batch64_enabled(args):
    enabled = getattr(args, SAR2OPT_MATCHED_BATCH64_KEY, False)
    if type(enabled) is not bool:
        raise ValueError("sar2opt_matched_batch64 must be a boolean")
    if enabled and (getattr(args, "final_phase", None) != "sar"
                    or (getattr(args, "train_feeder", None), getattr(args, "test_feeder", None))
                    != (SAR2OPT_FEEDER, SAR2OPT_FEEDER)):
        raise ValueError("Matched batch64 is restricted to SAR2Opt Phase B")
    return enabled


def sar2opt_matched_batch64_from_contract(contract):
    policy = contract.get(SAR2OPT_MATCHED_BATCH64_KEY)
    if policy is None:
        return False
    recipe = contract.get("recipe", {})
    if (policy != sar2opt_matched_batch64_policy()
            or contract.get("phase_batch_sizes") != LEGACY_BATCH_SIZES
            or (recipe.get("train_feeder"), recipe.get("test_feeder"))
            != (SAR2OPT_FEEDER, SAR2OPT_FEEDER)):
        raise ValueError("Invalid SAR2Opt matched-batch64 checkpoint policy")
    return True


def validate_sar2opt_matched_batch64_state(state, *, source=False):
    """Validate optimizer-boundary microbatch cursors before loading any state."""
    expected = {"num_processes": 2, "batch_size": 8,
                "gradient_accumulation_steps": 1 if source else 4}
    if any(type(state.get(key)) is not int or state[key] != value
           for key, value in expected.items()):
        raise ValueError("SAR2Opt batch64 requires EO source8x2acc1 or native SAR8x2acc4 resume")
    cursor, total = state.get("step_in_epoch"), state.get("batches_per_epoch")
    if (type(cursor) is not int or type(total) is not int or total < 1
            or not 0 <= cursor <= total or cursor != total and cursor % 4):
        raise ValueError("SAR2Opt matched-batch64 cursor must preserve a complete accumulation4 window or epoch tail")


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
    matched64 = sar2opt_matched_batch64_enabled(args)
    batch = getattr(args, "batch_size", None)
    candidates = (LEGACY_BATCH_SIZES, QXS_BATCH_SIZES) if qxs else (LEGACY_BATCH_SIZES,)
    mapping = next((item for item in candidates if type(batch) is int and item[phase] == batch), None)
    if mapping is None:
        allowed = [item[phase] for item in candidates]
        raise ValueError(f"Main {phase} per-GPU batch must be one of {allowed} for this dataset")
    if validate_topology:
        world = getattr(args, "final_num_processes", None)
        accumulation = getattr(args, "gradient_accumulation_steps", None)
        expected_accumulation = 4 if matched64 else ACCUMULATION_STEPS[phase]
        if (type(world) is not int or world != 2 or type(accumulation) is not int
                or accumulation != expected_accumulation):
            raise ValueError(f"Main {phase} requires two GPUs, batch{batch}, "
                             f"accumulation{expected_accumulation}")
    return dict(mapping)


def batch_sizes_from_contract(contract):
    """Read the saved policy; checkpoints predating explicit maps use batch16."""
    if not isinstance(contract, dict):
        raise ValueError("Main batch policy requires a checkpoint curriculum")
    mapping = contract.get("phase_batch_sizes", LEGACY_BATCH_SIZES)
    if (not isinstance(mapping, dict) or set(mapping) != set(LEGACY_BATCH_SIZES)
            or any(type(value) is not int for value in mapping.values())
            or mapping not in (LEGACY_BATCH_SIZES, QXS_BATCH_SIZES)):
        raise ValueError("Unsupported main checkpoint batch policy")
    if mapping == QXS_BATCH_SIZES:
        recipe = contract.get("recipe", {})
        if not _is_qxs(recipe.get("train_feeder"), recipe.get("test_feeder")):
            raise ValueError("Effective batch64 is supported only for native QXS training")
    sar2opt_matched_batch64_from_contract(contract)
    return dict(mapping)
