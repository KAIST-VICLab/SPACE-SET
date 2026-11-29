"""CPU-only validation of the 90K VAE-free SAR student's one-step continuation."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import sys

from reflow_sar_nokd_launch import (
    DISABLED, OBJECTIVE_FIELDS, POLICY, checkpoint_space_requirement, is_student_metadata,
    student_optimizer_groups,
)
from reflow_sar_distill_launch import _validate_binary_checkpoint, read_checkpoint
from reflow_wrapup_launch import REQUIRED, validate_output_directory

ROOT = Path(__file__).resolve().parent
SOURCE_STEP = 90000
SOURCE_RUN = ROOT / "work_dir/sar2opt_reflow_pixel_sar_nokd_progressive_from60000_90k"
SOURCE = SOURCE_RUN / "milestones/checkpoint-90000"
SOURCE_SCHEDULE = {
    "format_version": 1, "source_global_step": 60000, "stage_steps": 10000,
    "stage1_end": 70000, "stage2_end": 80000, "end_step": SOURCE_STEP,
    "stage1_sampling": "logit_normal", "stage2_sampling": "uniform", "stage3_sampling": "uniform",
    "logit_normal_mean": -.8, "logit_normal_std": .8,
    "pixelgen_start_step": 70000, "patchgan_start_step": 80000,
    "pixelgen_warmup_steps": 500, "patchgan_warmup_steps": 1000,
}
PRESERVED_FIELDS = tuple(dict.fromkeys((*OBJECTIVE_FIELDS,
    "reflow_model_name_or_path", "reflow_subfolder", "reflow_revision",
    "logit_normal_mean", "logit_normal_std", "repa_teacher_dtype", "repa_microbatch_size",
    "pixelgen_microbatch_size", "pixelgen_feature_checkpointing", "patchgan_microbatch_size")))
RECIPE_FIELDS = ("learning_rate", "backbone_lr_scale", "sar_branch_lr_scale", "weight_decay",
                 "lr_scheduler", "num_warmup", "max_grad_norm", "gradient_accumulation_steps",
                 "mixed_precision")


def is_one_step_metadata(metadata):
    marker = metadata.get("sar_nokd_one_step")
    return (is_student_metadata(metadata) and isinstance(marker, dict)
            and marker.get("format_version") == 1 and marker.get("source_global_step") == SOURCE_STEP
            and bool(marker.get("source_checkpoint"))
            and marker.get("source_progressive_schedule") == SOURCE_SCHEDULE
            and metadata.get("sar_nokd_progressive_schedule") is None)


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
            if (is_one_step_metadata(metadata) and type(step) is int and type(endpoint) is int
                    and SOURCE_STEP <= step <= endpoint):
                candidates.append((step, path.name, path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not candidates:
        raise ValueError(f"No complete one-step no-KD checkpoint in {root}; omit --resume for the first run")
    return max(candidates)[2]


def validate_stage_args(args):
    expected = {
        "phase": "train", "sar_nokd_one_step": True, "sar_nokd_progressive": False,
        "sar_nokd_num_processes": 2, "sar_nokd_stage_steps": 10000,
        "sar_nokd_allow_topology_change": False, "sar_nokd_extend_training_horizon": False,
        "learning_rate": 5e-5, "backbone_lr_scale": 1., "sar_branch_lr_scale": 1.,
        "weight_decay": .01, "lr_scheduler": "constant", "num_warmup": 0,
        "lr_scheduler_start_step": 0, "max_grad_norm": 1., "mixed_precision": "bf16",
        "batch_size": 8, "gradient_accumulation_steps": 1, "patch_size": 16,
        "opt_patch_embed_type": "conv_patch_bottleneck", "opt_patch_embed_bottleneck_dim": 256,
        "opt_token_dim": 1024, "freeze_sar_branch": False, "freeze_backbone": False,
        "prediction_type": "x0", "gamma": 1., "flow_timestep_sampling": "uniform",
        "flow_timestep_eps": .05, "flow_time_convention": "unscaled", "force_zero_t_ratio": 1.,
        "logit_normal_mean": -.8, "logit_normal_std": .8, "condition_drop_prob": .1,
        "repa_loss_weight": .5, "repa_block": 8, "repa_dim": 1024,
        "repa_time_gamma": 0., "repa_timestep_weighting": "none", "pixelgen_lpips_weight": .1,
        "pixelgen_dino_weight": .01, "pixelgen_t_min": 0., "pixelgen_time_gamma": 1.,
        "perceptual_time_eps": .05, "pixelgen_start_step": 70000, "pixelgen_warmup_steps": 500,
        "patchgan_loss_weight": .01, "patchgan_discriminator_type": "sar_conditional",
        "patchgan_learning_rate": 5e-5, "patchgan_start_step": 80000, "patchgan_warmup_steps": 1000,
        "patchgan_clean_t_min": 0., "patchgan_base_channels": 64, "patchgan_num_layers": 3,
        "patchgan_backbone_lr_scale": 1., "patchgan_freeze_backbone": False,
        "patchgan_weight_decay": 0., "patchgan_max_grad_norm": 1.,
        "inference_sampler": "euler", "num_inference_steps": 1, "guidance_scale": 1.,
        "guidance_interval_min": 0., "guidance_interval_max": 1., "sway_sampling_coef": 0.,
        "checkpoints_total_limit": 1, "checkpoints_limit_include_latest": True,
        "save_iter": 1000, "save_best_model": False,
    }
    for name, value in expected.items():
        actual = getattr(args, name, None)
        if actual != value or (isinstance(value, bool) and type(actual) is not bool):
            raise ValueError(f"One-step no-KD recipe requires {name}={value!r}; got {actual!r}")
    if type(args.num_iter) is not int or args.num_iter <= SOURCE_STEP or args.lr_scheduler_num_steps != args.num_iter:
        raise ValueError("Matching absolute training/scheduler endpoints must exceed 90000")
    if not args.resume_from_checkpoint or args.sar_nokd_source_checkpoint:
        raise ValueError("Use full --resume-from-checkpoint; no new SAR conversion or teacher source is allowed")
    for name in DISABLED:
        if getattr(args, name):
            raise ValueError(f"One-step no-KD continuation requires disabled {name}")
    for name, value in vars(args).items():
        if name.startswith("resume_") and isinstance(value, bool) and value:
            raise ValueError(f"Disable legacy transition flag {name}; use this dedicated entry")
    if args.resume_source_num_processes is not None:
        raise ValueError("Preserve the saved two-GPU topology; legacy source topology overrides are unsupported")
    expected_milestones = list(range(100000, args.num_iter + 1, 10000))
    if args.checkpoint_milestone_steps != expected_milestones:
        raise ValueError(f"Preserve full-state milestones every 10000 updates: {expected_milestones}")


def validate_checkpoint_metadata(args, metadata, state):
    """Return True only for the completed progressive-to-one-step transition."""
    if not is_student_metadata(metadata):
        raise ValueError("Resume requires the VAE-free no-KD SAR student, not a KD or VAE-SAR checkpoint")
    if metadata.get("sar_vae") is not None or metadata.get("sar_encoder_external"):
        raise ValueError("One-step no-KD continuation cannot construct a SAR VAE encoder")
    initial = metadata.get("sar_nokd_one_step") is None
    recipe = metadata.get("training_recipe", {})
    if initial:
        if (state.get("global_step") != SOURCE_STEP
                or metadata.get("sar_nokd_progressive_schedule") != SOURCE_SCHEDULE
                or recipe.get("sar_nokd_progressive_schedule") != SOURCE_SCHEDULE):
            raise ValueError("Initial one-step transition requires the completed 60K->90K progressive schedule")
        if (metadata.get("patchgan_active_timestep_sampling") != "uniform"
                or metadata.get("patchgan_clean_selection_probability") != .7):
            raise ValueError("Initial source must retain its mature Stage3 Uniform GAN sampling")
    elif not is_one_step_metadata(metadata) or recipe.get("sar_nokd_progressive_schedule") is not None:
        raise ValueError("Native one-step checkpoint has missing/inconsistent transition history or active progressive schedule")
    elif (recipe.get("sar_nokd_one_step") is not True
            or metadata.get("training_timestep_fixed") != 0.
            or metadata.get("patchgan_active_timestep_sampling") != "fixed_zero"
            or metadata.get("patchgan_clean_selection_probability") != 1.):
        raise ValueError("Native one-step checkpoint must retain fixed-zero training and GAN selection probability 1")
    expected_values = {name: getattr(args, name) for name in PRESERVED_FIELDS}
    if initial:
        expected_values.update(flow_timestep_sampling="logit_normal", pixelgen_t_min=.3, patchgan_clean_t_min=.3)
    for name, expected in expected_values.items():
        if metadata.get(name) != expected:
            raise ValueError(f"Preserve checkpoint setting {name}: {metadata.get(name)!r} != {expected!r}")
    for name in ("cdiff", "fixmod_joint", "wrapup_cdiff_fixmod", "mfs_loss_weight", "peak_loss_weight",
                 "seam_loss_weight", "patchgan_randpad_size", "dists_loss_weight", "eo_patch_adaptation"):
        if metadata.get(name):
            raise ValueError(f"Unsupported checkpoint objective/architecture: {name}")
    expected_policy = {"freeze_sar_branch": False, "freeze_backbone": False, "freeze_eo_branch": True,
                       "sar_optimizer_group_policy": POLICY, "patchgan_learning_rate": args.patchgan_learning_rate}
    for name, value in expected_policy.items():
        if metadata.get(name) != value:
            raise ValueError(f"Preserve checkpoint trainability/optimizer setting {name}")
    for name, value in {"optimizer": "AdamW", "sar_optimizer_group_policy": POLICY,
                        "freeze_eo_branch": True, "train_output_and_time": True, "kd_loss_weight": 0.}.items():
        if recipe.get(name) != value:
            raise ValueError(f"Preserve saved optimizer policy {name}")
    for name in RECIPE_FIELDS:
        if recipe.get(name) != getattr(args, name):
            raise ValueError(f"Preserve saved training recipe {name}")
    expected_end = SOURCE_STEP if initial else args.num_iter
    for name, value in {"force_zero_t_ratio": 0. if initial else 1.,
                        "num_iter": expected_end, "lr_scheduler_num_steps": expected_end}.items():
        if recipe.get(name) != value:
            raise ValueError(f"Unexpected saved {name}; native resume must retain the same --steps endpoint")
    if (state.get("num_processes") != args.sar_nokd_num_processes
            or state.get("batch_size") != args.batch_size
            or state.get("gradient_accumulation_steps") != args.gradient_accumulation_steps):
        raise ValueError("Preserve the saved two-GPU batch topology: 2 x batch 8 x accumulation 1")
    step = state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step < args.num_iter:
        raise ValueError(f"Expected unfinished checkpoint in [90000, {args.num_iter}); got {step!r}")
    if not initial:
        for name in ("inference_sampler", "num_inference_steps", "guidance_scale", "guidance_interval_min",
                     "guidance_interval_max", "sway_sampling_coef"):
            if metadata.get(name) != getattr(args, name):
                raise ValueError(f"Preserve saved one-step validation setting {name}")
    return initial


def preflight(args):
    import torch
    from reflow_sar_distill_distributed import sar_distill_resume_topology

    validate_stage_args(args)
    checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    metadata, state = read_checkpoint(checkpoint)
    initial = validate_checkpoint_metadata(args, metadata, state)
    if initial and checkpoint != SOURCE.resolve():
        raise ValueError(f"Start from the requested completed 90K milestone: {SOURCE}")
    validate_output_directory(work_dir, checkpoint, source=SOURCE_RUN / "latest")
    _validate_binary_checkpoint(torch, checkpoint, state["global_step"], student_optimizer_groups(args),
                                num_processes=2, discriminator_groups=[(name, 5e-5, 0.) for name in (
                                    "patchgan_conv_classifier", "patchgan_conditional_backbone")])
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
        raise ValueError("One-step continuation must preserve the saved loader cursor and GPU topology")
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
    print("Every training timestep is t=0 (pure noise); generator predicts one-step x0.")
    print("FM + REPA 0.5 + LPIPS 0.1 + DINO 0.01 + SAR-GAN 0.01; perceptual/GAN gates allow t=0.")
    print("VAPA remains max(1-t,0.05)^-1, exactly 1 at t=0; condition dropout remains 0.1.")
    print("No SAR VAE or KD teacher. Freeze EO input/towers; train SAR/shared/time/AdaLN/RGB/REPA.")
    print("Full G/D weights, Adam moments, scheduler, rank RNGs and loader cursor are retained; all G/D LR = constant 5e-5.")
    print(f"2 GPUs x batch 8 x accumulation 1 = effective batch 16; saved loader cursor {cursor}.")
    print("Validation: Euler 1-step, CFG 1.0 (no CFG); rolling checkpoints every 1000 updates, newest one retained.")
    print(f"Permanent full-state milestones: {milestones}; free disk {free / 1024**3:.1f} GiB.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "latest":
            print(latest_checkpoint(sys.argv[2]))
        else:
            import reflow_sar_nokd_one_step_main as entry

            preflight(entry.merge_yaml_config(entry.get_parser()))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
