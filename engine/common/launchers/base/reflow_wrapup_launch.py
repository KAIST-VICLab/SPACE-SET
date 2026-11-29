"""CPU preflight for the mature SAR-GAN 60K -> 80K C-Diff/FixMod wrapup."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "work_dir/sar2opt_reflow_vae_pixel_ablation_sar_patchgan_vapa_resume46000_60k/latest"
REQUIRED = ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
            "custom_checkpoint_0.pkl", "random_states_0.pkl", "training_state.json",
            "reflow_pixel_model_config.json")
WRAPUP_REQUIRED = REQUIRED + ("model_2.safetensors", "model_3.safetensors", "optimizer_2.bin",
                              "optimizer_3.bin", "fixmod_config.json", "fixmod.safetensors")
TRANSITION_FLAGS = ("resume_wrapup_cdiff_fixmod", "resume_add_cdiff", "resume_add_fixmod",
                    "resume_constant_learning_rate", "resume_extend_training_horizon")


def latest_checkpoint(work_dir):
    """Find the highest complete combined checkpoint; skip partial or unrelated saves."""
    root = Path(work_dir).expanduser().resolve()
    candidates = []
    for path in root.iterdir() if root.is_dir() else ():
        if path.is_symlink() or not path.is_dir() or not (
                path.name == "latest" or re.fullmatch(r"checkpoint-\d+", path.name)):
            continue
        try:
            if not all((path / name).is_file() and (path / name).stat().st_size > 0
                       for name in WRAPUP_REQUIRED):
                continue
            metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
            step = json.loads((path / "training_state.json").read_text())["global_step"]
            if (type(step) is not int or not 60000 <= step <= 80000
                    or not metadata.get("wrapup_cdiff_fixmod")
                    or metadata.get("cdiff", {}).get("model_index") != 3
                    or metadata.get("fixmod_joint", {}).get("model_index") != 2):
                continue
            candidates.append((step, path.name, path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not candidates:
        raise ValueError(f"No complete C-Diff/FixMod wrapup checkpoint in {root}; use the default 60K source for the first run.")
    return max(candidates)[2]


def validate_output_directory(work_dir, checkpoint, *, source=SOURCE):
    source_run = source.resolve().parent
    work_dir, checkpoint = Path(work_dir).resolve(), Path(checkpoint).resolve()
    if (work_dir == source_run or source_run in work_dir.parents or work_dir in source_run.parents
            or work_dir == checkpoint or checkpoint in work_dir.parents
            or work_dir in checkpoint.parents and work_dir != checkpoint.parent):
        raise ValueError("Choose a separate work_dir outside the original SAR-GAN run and source checkpoint.")
    if work_dir.exists() and (not work_dir.is_dir()
            or (any(work_dir.iterdir()) and work_dir != checkpoint.parent)):
        raise ValueError(f"Existing output: {work_dir}. Use --resume latest or a new --work-dir.")


def validate_stage_args(args):
    """Keep this reproducible launcher focused; trainer also validates saved contracts."""
    expected = {
        "phase": "train", "num_iter": 80000, "lr_scheduler_num_steps": 80000,
        "learning_rate": 5e-5, "backbone_lr_scale": 1.0, "sar_branch_lr_scale": .1,
        "weight_decay": .01, "lr_scheduler": "constant", "num_warmup": 0,
        "patch_size": 16, "freeze_sar_branch": True, "freeze_backbone": False,
        "batch_size": 8, "gradient_accumulation_steps": 2,
        "flow_timestep_sampling": "uniform", "force_zero_t_ratio": 0.,
        "repa_loss_weight": .5, "pixelgen_lpips_weight": .1, "pixelgen_dino_weight": .01,
        "pixelgen_t_min": .3, "pixelgen_time_gamma": 1., "perceptual_time_eps": .05,
        "pixelgen_start_step": 20000, "pixelgen_warmup_steps": 500,
        "patchgan_loss_weight": .01, "patchgan_discriminator_type": "sar_conditional",
        "patchgan_learning_rate": 1e-4, "patchgan_start_step": 40000,
        "patchgan_warmup_steps": 1000, "patchgan_clean_t_min": .3,
        "cdiff_loss": True, "cdiff_variant": "uknow_beta_nll", "cdiff_head": "frozen_rgb_conv",
        "cdiff_beta": .5, "cdiff_loss_weight": 1., "cdiff_conv_hidden_channels": 32,
        "cdiff_conv_initial_variance": .05, "fixmod_joint": True,
        "fixmod_architecture": "residual_unet", "fixmod_width": 32, "fixmod_blocks": 4,
        "inference_sampler": "euler", "num_inference_steps": 4, "guidance_scale": 2.5,
        "guidance_interval_min": .1, "guidance_interval_max": .7,
        "checkpoints_total_limit": 1, "checkpoints_limit_include_latest": True,
        "save_iter": 1000, "save_best_model": False, "validation_uncertainty": True,
    }
    for name, value in expected.items():
        if getattr(args, name) != value:
            raise ValueError(f"Wrapup launcher requires {name}={value!r}; got {getattr(args, name)!r}.")
    for name in ("eo_patch_adaptation", "fixmod_checkpoint", "fixmod_wavelet_color_fix", "use_ema",
                 "mfs_loss_weight", "peak_loss_weight", "seam_loss_weight", "patchgan_randpad_size"):
        if getattr(args, name):
            raise ValueError(f"This wrapup requires disabled {name}.")
    for name, value in vars(args).items():
        if name.startswith("resume_") and isinstance(value, bool) and name not in TRANSITION_FLAGS and value:
            raise ValueError(f"Preserve the source recipe: disable {name}.")
    if args.resume_source_num_processes is not None or args.checkpoint_milestone_steps:
        raise ValueError("Preserve the source batch topology and keep only rolling checkpoints in the new run.")


def _validate_optimizer(torch, path, expected_groups):
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    actual = [(g.get("name"), g.get("lr"), g.get("weight_decay")) for g in saved.get("param_groups", ())]
    if actual != expected_groups or not saved.get("state"):
        raise ValueError(f"Saved optimizer state/recipe mismatch in {path.name}: {actual} != {expected_groups}")


def preflight(args):
    import torch
    from reflow_pixel_train import resume_batch_topology
    from reflow_wrapup import validate_wrapup_checkpoint

    validate_stage_args(args)
    checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    for name in REQUIRED:
        if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
            raise ValueError(f"Incomplete full generator/discriminator checkpoint: {checkpoint / name}")
    state = json.loads((checkpoint / "training_state.json").read_text())
    metadata = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
    step = state.get("global_step")
    if step == args.num_iter:
        raise ValueError(f"Checkpoint already reached target step {args.num_iter}: {checkpoint}. No training started.")
    if type(step) is not int or not 60000 <= step < args.num_iter:
        raise ValueError(f"Expected checkpoint step in [60000, {args.num_iter}), found {step!r}.")
    validate_output_directory(work_dir, checkpoint)
    adding = validate_wrapup_checkpoint(args, checkpoint, metadata, for_resume=True)
    if adding and (checkpoint != SOURCE.resolve() or step != 60000):
        raise ValueError(f"Initialize this wrapup only from the exact mature SAR-GAN source: {SOURCE}")
    required = REQUIRED if adding else WRAPUP_REQUIRED
    for name in required:
        if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
            raise ValueError(f"Incomplete wrapup checkpoint: {checkpoint / name}")
    expected_groups = [("pixel_adapters", 5e-5, .01), ("reflow_backbone", 5e-5, .01),
                       ("native_repa_projector", 5e-5, .01), ("reflow_sar_branch", 5e-6, .01)]
    _validate_optimizer(torch, checkpoint / "optimizer.bin", expected_groups)
    _validate_optimizer(torch, checkpoint / "optimizer_1.bin",
                        [("patchgan_conv_classifier", 1e-4, 0.), ("patchgan_conditional_backbone", 1e-4, 0.)])
    if not adding:
        # Module optimizer group names are implementation details; preserve the saved LR/decay.
        for index in (2, 3):
            saved = torch.load(checkpoint / f"optimizer_{index}.bin", map_location="cpu", weights_only=True, mmap=True)
            groups = saved.get("param_groups", [])
            if (not groups or not saved.get("state")
                    or any(g.get("lr") != args.learning_rate or g.get("weight_decay") != args.weight_decay for g in groups)):
                raise ValueError(f"Incomplete or changed auxiliary optimizer_{index}.bin state.")
    scheduler = torch.load(checkpoint / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True, mmap=True)
    expected_lrs = [group[1] for group in expected_groups]
    if (scheduler.get("last_epoch") != step or scheduler.get("base_lrs") != expected_lrs
            or scheduler.get("_last_lr") != expected_lrs):
        raise ValueError(f"Saved generator scheduler step/LR mismatch: {scheduler}")
    # User-selected trusted local Accelerate state stores Python/NumPy RNG via pickle.
    # Inspect it without applying any RNG state or touching a GPU.
    rng = torch.load(checkpoint / "random_states_0.pkl", map_location="cpu", weights_only=False)
    if not all(name in rng for name in ("random_state", "numpy_random_seed", "torch_manual_seed",
                                       "torch_cuda_manual_seed")) or not rng["torch_cuda_manual_seed"]:
        raise ValueError("Incomplete Python/NumPy/Torch/CUDA random generator state.")
    from safetensors import safe_open
    for name in required:
        if name.endswith(".safetensors"):
            with safe_open(checkpoint / name, framework="pt", device="cpu") as tensors:
                if not list(tensors.keys()):
                    raise ValueError(f"Empty model state: {name}")
    for split in ("train", "test"):
        for name in ("dataroot", "listroot"):
            value = getattr(args, f"{split}_feeder_args")[name]
            if not Path(value).exists():
                raise ValueError(f"Missing {split} {name}: {value}")
    rows = sum(bool(row.strip()) for row in Path(args.train_feeder_args["listroot"]).read_text().splitlines())
    cursor, transition = resume_batch_topology(
        state, metadata, source_num_processes=None, num_processes=1, batch_size=args.batch_size,
        accumulation_steps=args.gradient_accumulation_steps, batches_per_epoch=rows // args.batch_size)
    if transition is not None or cursor != state.get("step_in_epoch"):
        raise ValueError("This continuation must preserve the source batch topology and data cursor.")
    snapshot_bytes = sum(path.stat().st_size for path in checkpoint.iterdir() if path.is_file())
    # Retention/save transactions may overlap two full snapshots; allow space for new heads.
    required_free = 2 * snapshot_bytes + 2 * 1024**3
    probe = work_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_free:
        raise ValueError(f"Free disk {free / 1024**3:.1f} GiB; need approximately {required_free / 1024**3:.1f} GiB. Use --work-dir on a filesystem with space.")
    if torch.cuda.is_initialized():
        raise ValueError("CPU preflight unexpectedly initialized CUDA.")
    print(f"CPU preflight passed. Physical GPU {args.gpu}; steps {step} -> {args.num_iter} (+{args.num_iter-step}).")
    print(f"Source: {checkpoint}\nOutput: {work_dir}")
    print(f"Restore generator and discriminator Adam, generator scheduler, RNG and cursor {cursor}; batch {args.batch_size} x accumulation {args.gradient_accumulation_steps}.")
    print(f"Constant LR: generator/FixMod/variance {args.learning_rate:g}, discriminator {args.patchgan_learning_rate:g}.")
    print(f"{'Add' if adding else 'Restore'} Conv U-Know beta={args.cdiff_beta:g} on raw FM, plus a small residual U-Net for existing LPIPS/DINO/GAN.")
    print("REPA/VAPA and mature perceptual/GAN weights are preserved; output losses t >= 0.3. No seam/MFS/peak or wavelet color fix.")
    print(f"Validation: Euler {args.num_inference_steps}-step, CFG {args.guidance_scale}, interval [{args.guidance_interval_min}, {args.guidance_interval_max}], uncertainty panels enabled.")
    print(f"Rolling checkpoints: {args.checkpoints_total_limit}, including latest; disk {free / 1024**3:.1f} GiB available.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "latest":
            print(latest_checkpoint(sys.argv[2]))
        else:
            import reflow_vae_pixel_main as entry
            preflight(entry.merge_yaml_config(entry.get_parser()))
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
