"""CPU validation for unfreezing the EO path of the one-step SAR student."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import re
import shutil
import sys

import reflow_sar_nokd_one_step_launch as one_step
from reflow_sar_nokd_launch import POLICY, student_optimizer_groups as frozen_optimizer_groups
from reflow_sar_distill_launch import _validate_binary_checkpoint, read_checkpoint
from reflow_wrapup_launch import REQUIRED, validate_output_directory

ROOT = Path(__file__).resolve().parent
SOURCE_STEP = 117000
SOURCE_RUN = ROOT / "work_dir/sar2opt_reflow_pixel_sar_nokd_one_step_from90000_130k"
SOURCE = SOURCE_RUN / f"checkpoint-{SOURCE_STEP}"
FULL_NO_KD_POLICY = "sar_pixel_all_active_trainable_no_kd_v1"
PRESERVED_FIELDS = one_step.PRESERVED_FIELDS
RECIPE_FIELDS = one_step.RECIPE_FIELDS


def is_full_metadata(metadata):
    marker = metadata.get("sar_nokd_one_step_full")
    return (one_step.is_one_step_metadata(metadata) and isinstance(marker, dict)
            and marker.get("format_version") == 1
            and type(marker.get("source_global_step")) is int and marker["source_global_step"] >= SOURCE_STEP
            and bool(marker.get("source_checkpoint"))
            and marker.get("source_optimizer_group_policy") == POLICY
            and marker.get("target_optimizer_group_policy") == FULL_NO_KD_POLICY
            and metadata.get("sar_optimizer_group_policy") == FULL_NO_KD_POLICY
            and metadata.get("freeze_eo_branch") is False
            and metadata.get("training_recipe", {}).get("sar_nokd_one_step_full") is True)


def latest_checkpoint(work_dir):
    root = Path(work_dir).expanduser().resolve()
    candidates = []
    for path in root.iterdir() if root.is_dir() else ():
        if path.is_symlink() or not path.is_dir() or not (
                path.name == "latest" or re.fullmatch(r"checkpoint-\d+", path.name)):
            continue
        try:
            metadata, state = read_checkpoint(path)
            step = state.get("global_step")
            endpoint = metadata.get("training_recipe", {}).get("num_iter")
            if (is_full_metadata(metadata) and type(step) is int and type(endpoint) is int
                    and SOURCE_STEP <= step <= endpoint):
                candidates.append((step, path.name, path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not candidates:
        raise ValueError(f"No complete full one-step checkpoint in {root}; omit --resume for the first run")
    return max(candidates)[2]


def validate_stage_args(args):
    if getattr(args, "sar_nokd_one_step_full", None) is not True:
        raise ValueError("This entry requires --sar-nokd-one-step-full")
    # Reuse the mature one-step recipe contract; only the milestone start and
    # student trainability change, not loss weights, dropout or the batch size.
    legacy_args = copy.copy(args)
    legacy_args.checkpoint_milestone_steps = list(range(100000, args.num_iter + 1, 10000))
    one_step.validate_stage_args(legacy_args)
    if args.num_iter <= SOURCE_STEP:
        raise ValueError("The absolute training endpoint must exceed 117000")
    expected = list(range(120000, args.num_iter + 1, 10000))
    if args.checkpoint_milestone_steps != expected:
        raise ValueError(f"Use future full-state milestones every 10000 updates: {expected}")


def validate_checkpoint_metadata(args, metadata, state):
    """True: expand the frozen-EO optimizer; False: resume all seven groups."""
    if not one_step.is_one_step_metadata(metadata):
        raise ValueError("Requires an existing fixed-zero one-step no-KD student checkpoint")
    initial = metadata.get("sar_nokd_one_step_full") is None
    recipe = metadata.get("training_recipe", {})
    if initial:
        if type(state.get("global_step")) is not int or state["global_step"] < SOURCE_STEP:
            raise ValueError("Initial EO unfreeze requires a one-step checkpoint at or after 117000")
        if recipe.get("sar_nokd_one_step_full"):
            raise ValueError("Missing full-finetuning transition history")
    elif not is_full_metadata(metadata):
        raise ValueError("Native full one-step checkpoint has inconsistent trainability or transition history")
    elif (recipe.get("sar_optimizer_group_policy") != FULL_NO_KD_POLICY
            or recipe.get("freeze_eo_branch") is not False):
        raise ValueError("Native full one-step optimizer policy must keep the EO path trainable")
    elif (type(state.get("global_step")) is not int
            or metadata["sar_nokd_one_step_full"]["source_global_step"] > state["global_step"]):
        raise ValueError("Full-finetuning source step cannot exceed the saved global step")

    # The existing checker verifies every saved objective, two-rank topology,
    # pure-noise semantics and source curriculum history. Normalize only the
    # explicitly authorized trainability expansion, leaving all other fields.
    saved = copy.deepcopy(metadata)
    legacy_args = copy.copy(args)
    if initial:
        saved_end = recipe.get("num_iter")
        if type(saved_end) is not int or recipe.get("lr_scheduler_num_steps") != saved_end:
            raise ValueError("Invalid saved one-step constant scheduler endpoint")
        legacy_args.num_iter = legacy_args.lr_scheduler_num_steps = saved_end
    else:
        saved["freeze_eo_branch"] = True
        saved["sar_optimizer_group_policy"] = POLICY
        saved["training_recipe"]["freeze_eo_branch"] = True
        saved["training_recipe"]["sar_optimizer_group_policy"] = POLICY
    if one_step.validate_checkpoint_metadata(legacy_args, saved, state):
        raise ValueError("Full finetuning cannot start a new progressive-to-one-step conversion")
    step = state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step < args.num_iter:
        raise ValueError(f"Expected unfinished checkpoint in [117000, {args.num_iter}); got {step!r}")
    return initial


def student_optimizer_groups(args, *, full=True):
    groups = frozen_optimizer_groups(args)
    if full:
        groups.extend((name, args.learning_rate, args.weight_decay)
                      for name in ("eo_pixel_bottleneck", "eo_transformer_branch"))
    return groups


def new_eo_adam_bytes(checkpoint):
    """Count two FP32 Adam moments from tensor shapes without loading weights."""
    from safetensors import safe_open

    with safe_open(Path(checkpoint) / "model.safetensors", framework="pt", device="cpu") as tensors:
        names = [name for name in tensors.keys() if name.startswith("opt_patch_embed.")
                 or (name.startswith("transformer.double_stream.") and ".eo." in name)]
        if not any(name.startswith("opt_patch_embed.") for name in names) or not any(".eo." in name for name in names):
            raise ValueError("Checkpoint lacks EO bottleneck/tower tensors for the unfreeze transition")
        return 8 * sum(math.prod(tensors.get_slice(name).get_shape()) for name in names)


def checkpoint_space_requirement(checkpoint, work_dir, *, native, milestone_steps=()):
    from preserve_reflow_checkpoint import _completed_step

    checkpoint, work_dir = Path(checkpoint).resolve(), Path(work_dir).resolve()
    snapshot_bytes = sum(path.stat().st_size for path in checkpoint.iterdir() if path.is_file())
    if not native:
        snapshot_bytes += new_eo_adam_bytes(checkpoint)
    copies = 1 if native and checkpoint.parent == work_dir else 2
    copies += sum(_completed_step(work_dir / "milestones" / f"checkpoint-{step}") != step
                  for step in set(milestone_steps))
    return copies * snapshot_bytes + 2 * 1024**3


def preflight(args):
    import torch
    from reflow_sar_distill_distributed import sar_distill_resume_topology

    validate_stage_args(args)
    checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    metadata, state = read_checkpoint(checkpoint)
    initial = validate_checkpoint_metadata(args, metadata, state)
    validate_output_directory(work_dir, checkpoint, source=SOURCE_RUN / "latest")
    _validate_binary_checkpoint(torch, checkpoint, state["global_step"],
                                student_optimizer_groups(args, full=not initial), num_processes=2,
                                discriminator_groups=[(name, args.patchgan_learning_rate, args.patchgan_weight_decay)
                                    for name in ("patchgan_conv_classifier", "patchgan_conditional_backbone")])
    for split in ("train", "test"):
        for name in ("dataroot", "listroot"):
            value = getattr(args, f"{split}_feeder_args")[name]
            if not Path(value).exists():
                raise ValueError(f"Missing {split} {name}: {value}")
    rows = sum(bool(row.strip()) for row in Path(args.train_feeder_args["listroot"]).read_text().splitlines())
    cursor, transition = sar_distill_resume_topology(
        state, metadata, num_processes=2, batch_size=8, accumulation_steps=1,
        batches_per_epoch=rows // 8 // 2, allow_transition=False)
    if transition is not None or cursor != state.get("step_in_epoch"):
        raise ValueError("Preserve the saved loader cursor and two-GPU topology")
    milestones = [step for step in args.checkpoint_milestone_steps if state["global_step"] < step <= args.num_iter]
    required_free = checkpoint_space_requirement(checkpoint, work_dir, native=not initial, milestone_steps=milestones)
    probe = work_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_free:
        raise ValueError(f"Free disk {free / 1024**3:.1f} GiB; need approximately {required_free / 1024**3:.1f} GiB")
    if torch.cuda.is_initialized():
        raise ValueError("CPU preflight unexpectedly initialized CUDA")
    print(f"CPU preflight passed: {state['global_step']} -> {args.num_iter} (+{args.num_iter-state['global_step']} updates).")
    print(f"Checkpoint: {checkpoint}\nOutput: {work_dir}")
    print("Train SAR + EO input/towers + shared backbone + time/AdaLN/RGB + active REPA projector; all G/D LR constant 5e-5.")
    print("Existing G/D weights, Adam moments, scheduler, rank RNG and loader cursor are preserved.")
    if initial:
        print(f"Append EO optimizer groups with fresh Adam moments; extra snapshot moments: {new_eo_adam_bytes(checkpoint)/1024**3:.2f} GiB.")
    print("t=0 pure noise; FM + REPA 0.5 + LPIPS 0.1 + DINO 0.01 + SAR-GAN 0.01; dropout remains 0.1.")
    print("No SAR VAE/KD teacher; frozen LPIPS/DINO feature extractors; VAPA factor 1 at t=0.")
    print(f"2 GPUs x batch 8 x accumulation 1 = effective batch 16; saved loader cursor {cursor}.")
    print("Validation: Euler 1-step, CFG 1.0; rolling checkpoints every 1000 updates, newest one retained.")
    print(f"Permanent full-state milestones: {milestones}; free disk {free / 1024**3:.1f} GiB.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "latest":
            print(latest_checkpoint(sys.argv[2]))
        else:
            import reflow_sar_nokd_one_step_full_main as entry

            preflight(entry.merge_yaml_config(entry.get_parser()))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
