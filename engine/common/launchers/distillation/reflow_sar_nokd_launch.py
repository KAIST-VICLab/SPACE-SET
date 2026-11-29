"""CPU-only checks for the teacher-free Stage3 SAR pixel replacement experiment."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import re
import shutil
import sys

from reflow_wrapup_launch import REQUIRED, SOURCE, validate_output_directory
from reflow_sar_distill_launch import SOURCE_GROUPS, _validate_binary_checkpoint, read_checkpoint
from reflow_sar_distill_resume import validate_sar_distill_horizon

SOURCE_STEP = 60000
POLICY = "sar_pixel_eo_frozen_output_trainable_no_kd_v1"
OBJECTIVE_FIELDS = (
    "prediction_type", "patch_size", "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim",
    "opt_token_dim", "gamma", "flow_timestep_sampling", "flow_timestep_eps", "flow_time_convention",
    "condition_drop_prob", "repa_loss_weight", "repa_block", "repa_dim", "repa_time_gamma",
    "repa_model_name_or_path", "repa_revision", "repa_input_size", "repa_timestep_weighting",
    "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_t_min", "pixelgen_time_gamma",
    "perceptual_time_eps", "pixelgen_start_step", "pixelgen_warmup_steps",
    "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision",
    "patchgan_loss_weight", "patchgan_discriminator_type", "patchgan_base_channels",
    "patchgan_num_layers", "patchgan_clean_t_min", "patchgan_start_step", "patchgan_warmup_steps",
    "patchgan_backbone_lr_scale", "patchgan_weight_decay", "patchgan_max_grad_norm",
)
DISABLED = ("cdiff_loss", "fixmod_joint", "fixmod_checkpoint", "eo_patch_adaptation", "use_ema",
            "mfs_loss_weight", "peak_loss_weight", "seam_loss_weight", "patchgan_randpad_size",
            "fixmod_wavelet_color_fix", "validation_uncertainty", "dists_loss_weight")


def is_student_metadata(metadata):
    marker = metadata.get("sar_pixel_no_kd")
    return (metadata.get("architecture") == "ReFlowSARNoKDStudent"
            and isinstance(marker, dict) and marker.get("format_version") == 1
            and marker.get("source_global_step") == SOURCE_STEP
            and marker.get("policy") == POLICY
            and marker.get("teacher_required") is False and marker.get("kd_loss_weight") == 0
            and not metadata.get("sar_distillation"))


def latest_checkpoint(work_dir, *, progressive=False):
    root = Path(work_dir).expanduser().resolve()
    candidates = []
    for path in root.iterdir() if root.is_dir() else ():
        if path.is_symlink() or not path.is_dir() or not (
                path.name == "latest" or re.fullmatch(r"checkpoint-\d+", path.name)):
            continue
        try:
            metadata, state = read_checkpoint(path)
            step = state.get("global_step")
            end = metadata.get("training_recipe", {}).get("num_iter")
            schedule = metadata.get("sar_nokd_progressive_schedule")
            matching_schedule = (isinstance(schedule, dict) and schedule.get("format_version") == 1
                                 if progressive else schedule is None)
            if (is_student_metadata(metadata) and matching_schedule and type(step) is int
                    and type(end) is int and SOURCE_STEP <= step <= end):
                candidates.append((step, path.name, path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not candidates:
        variant = "progressive " if progressive else ""
        raise ValueError(f"No complete {variant}no-KD SAR student checkpoint in {root}; omit --resume for the first run")
    return max(candidates)[2]


def validate_stage_args(args):
    world = args.sar_nokd_num_processes
    if type(world) is not int or world not in (1, 2):
        raise ValueError("No-KD SAR training supports one or two processes")
    if args.sar_nokd_allow_topology_change and (world != 2 or args.resume_from_checkpoint):
        raise ValueError("Topology change is supported only for the initial Stage3 1 -> 2 GPU transition")
    if world == 2 and not args.resume_from_checkpoint and not args.sar_nokd_allow_topology_change:
        raise ValueError("Initial two-GPU training requires --sar-nokd-allow-topology-change")
    if args.sar_nokd_extend_training_horizon and not args.resume_from_checkpoint:
        raise ValueError("Horizon extension requires --resume-from-checkpoint")
    progressive = getattr(args, "sar_nokd_progressive", False)
    if type(progressive) is not bool:
        raise ValueError("sar_nokd_progressive must be boolean")
    stage_steps = getattr(args, "sar_nokd_stage_steps", 10000)
    if type(stage_steps) is not int or stage_steps <= 0:
        raise ValueError("sar_nokd_stage_steps must be a positive integer")
    if progressive and args.sar_nokd_extend_training_horizon:
        raise ValueError("Progressive resume must preserve all three stage boundaries; horizon extension is unsupported")
    expected = {
        "phase": "train", "learning_rate": 5e-5, "backbone_lr_scale": 1., "sar_branch_lr_scale": 1.,
        "weight_decay": .01, "lr_scheduler": "constant", "num_warmup": 0, "lr_scheduler_start_step": 0,
        "max_grad_norm": 1., "mixed_precision": "bf16", "batch_size": 8,
        "gradient_accumulation_steps": 2 // world, "patch_size": 16,
        "opt_patch_embed_type": "conv_patch_bottleneck", "opt_patch_embed_bottleneck_dim": 256,
        "opt_token_dim": 1024, "freeze_sar_branch": False, "freeze_backbone": False,
        "prediction_type": "x0", "gamma": 1., "flow_timestep_sampling": "uniform",
        "flow_timestep_eps": .05, "flow_time_convention": "unscaled", "force_zero_t_ratio": 0.,
        "condition_drop_prob": .1, "repa_loss_weight": .5, "repa_block": 8, "repa_dim": 1024,
        "repa_time_gamma": 0., "repa_timestep_weighting": "none", "pixelgen_lpips_weight": .1,
        "pixelgen_dino_weight": .01, "pixelgen_t_min": .3, "pixelgen_time_gamma": 1.,
        "perceptual_time_eps": .05, "pixelgen_start_step": 20000, "pixelgen_warmup_steps": 500,
        "patchgan_loss_weight": .01, "patchgan_discriminator_type": "sar_conditional",
        "patchgan_learning_rate": 5e-5, "patchgan_start_step": 40000, "patchgan_warmup_steps": 1000,
        "patchgan_clean_t_min": .3, "patchgan_base_channels": 64, "patchgan_num_layers": 3,
        "patchgan_backbone_lr_scale": 1., "patchgan_freeze_backbone": False,
        "patchgan_weight_decay": 0., "patchgan_max_grad_norm": 1.,
        "inference_sampler": "euler", "num_inference_steps": 4, "guidance_scale": 2.5,
        "guidance_interval_min": .1, "guidance_interval_max": .7, "sway_sampling_coef": 0.,
        "checkpoints_total_limit": 1, "checkpoints_limit_include_latest": True,
        "save_iter": 1000, "save_best_model": False,
    }
    if progressive:
        expected.update(flow_timestep_sampling="logit_normal", logit_normal_mean=-.8, logit_normal_std=.8,
                        pixelgen_start_step=SOURCE_STEP + stage_steps,
                        patchgan_start_step=SOURCE_STEP + 2 * stage_steps,
                        num_iter=SOURCE_STEP + 3 * stage_steps,
                        lr_scheduler_num_steps=SOURCE_STEP + 3 * stage_steps)
    for name, value in expected.items():
        if getattr(args, name) != value:
            raise ValueError(f"No-KD Stage3 recipe requires {name}={value!r}; got {getattr(args, name)!r}")
    if type(args.num_iter) is not int or args.num_iter <= SOURCE_STEP or args.lr_scheduler_num_steps != args.num_iter:
        raise ValueError("Use matching absolute training/scheduler endpoints greater than 60000")
    if not args.resume_from_checkpoint and (not args.sar_nokd_source_checkpoint
            or Path(args.sar_nokd_source_checkpoint).expanduser().resolve() != SOURCE.resolve()):
        raise ValueError(f"Initialize from the requested original Stage3 source: {SOURCE}")
    for name in DISABLED:
        if getattr(args, name):
            raise ValueError(f"No-KD Stage3 replacement requires disabled {name}")
    for name, value in vars(args).items():
        if name.startswith("resume_") and isinstance(value, bool) and value:
            raise ValueError(f"Disable legacy transition flag {name}; use the dedicated no-KD entry")
    if args.resume_source_num_processes is not None or (args.checkpoint_milestone_steps and not progressive):
        raise ValueError("Use the dedicated no-KD topology flags; permanent milestones are supported for progressive training")


def _validate_objective(args, metadata):
    for name in OBJECTIVE_FIELDS:
        if metadata.get(name) != getattr(args, name):
            raise ValueError(f"Preserve Stage3 setting {name}: {metadata.get(name)!r} != {getattr(args, name)!r}")
    for name in ("cdiff", "fixmod_joint", "wrapup_cdiff_fixmod", "mfs_loss_weight", "peak_loss_weight",
                 "seam_loss_weight", "patchgan_randpad_size", "dists_loss_weight", "eo_patch_adaptation"):
        if metadata.get(name):
            raise ValueError(f"Checkpoint contains an unsupported objective/architecture: {name}")


def validate_source_metadata(args, metadata, state):
    if metadata.get("architecture") != "ReFlowVAEPixelDiT" or state.get("global_step") != SOURCE_STEP:
        raise ValueError("Initial source must be the original VAE-SAR Stage3 checkpoint at 60000")
    if state.get("num_processes", 1) != 1 or state.get("gradient_accumulation_steps", 2) != 2:
        raise ValueError("Initial Stage3 source must preserve its one-GPU accumulation-2 state")
    if metadata.get("freeze_sar_branch") is not True or metadata.get("freeze_backbone") is not False:
        raise ValueError("Source must have the original frozen SAR path and trained EO/shared path")
    if metadata.get("sar_distillation") or metadata.get("sar_pixel_no_kd"):
        raise ValueError("Initial source cannot be a previously converted SAR student")
    source_args = args
    if getattr(args, "sar_nokd_progressive", False):
        # This explicitly starts a new curriculum from a mature Stage3 source.
        # Validate the original source schedule rather than pretending its
        # already-trained perceptual/GAN objectives started at the new boundaries.
        source_args = copy.copy(args)
        source_args.flow_timestep_sampling = "uniform"
        source_args.pixelgen_start_step = 20000
        source_args.patchgan_start_step = 40000
    _validate_objective(source_args, metadata)
    recipe = metadata.get("training_recipe", {})
    for name, value in {"num_iter": SOURCE_STEP, "lr_scheduler_num_steps": SOURCE_STEP,
                        "lr_scheduler": "constant", "learning_rate": 5e-5, "num_warmup": 0,
                        "force_zero_t_ratio": 0., "gradient_accumulation_steps": 2,
                        "sar_branch_lr_scale": .1}.items():
        if recipe.get(name) != value:
            raise ValueError(f"Unexpected source training recipe {name}: {recipe.get(name)!r}")
    if metadata.get("patchgan_learning_rate") != 1e-4:
        raise ValueError("Initial source discriminator LR must be the saved Stage3 1e-4; target rebases it to 5e-5")


def validate_student_metadata(args, metadata, state):
    if not is_student_metadata(metadata):
        raise ValueError("Resume requires a no-KD SAR student, not a distillation or VAE-SAR checkpoint")
    from reflow_sar_nokd_progressive import progressive_schedule

    if metadata.get("sar_nokd_progressive_schedule") != progressive_schedule(args):
        raise ValueError("Resume must preserve the saved progressive flag, stage lengths, sampling and loss warmups")
    _validate_objective(args, metadata)
    if metadata.get("freeze_sar_branch") is not False or metadata.get("freeze_backbone") is not False:
        raise ValueError("Resume must preserve trainable SAR and shared paths")
    if metadata.get("sar_optimizer_group_policy") != POLICY:
        raise ValueError("Resume must preserve the no-KD EO-frozen/output-trainable optimizer policy")
    if state.get("num_processes", 1) != args.sar_nokd_num_processes:
        raise ValueError("Native no-KD student resume must retain its saved GPU count")
    step = state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step < args.num_iter:
        raise ValueError(f"Expected unfinished no-KD checkpoint in [60000, {args.num_iter}); got {step!r}")
    recipe = metadata.get("training_recipe", {})
    try:
        validate_sar_distill_horizon(recipe, vars(args), allow_extension=args.sar_nokd_extend_training_horizon)
    except ValueError as exc:
        raise ValueError(str(exc).replace("SAR distillation", "No-KD SAR").replace(
            "--sar-distill-extend-training-horizon", "--sar-nokd-extend-training-horizon")) from exc
    for name in ("learning_rate", "backbone_lr_scale", "sar_branch_lr_scale", "weight_decay", "lr_scheduler",
                 "num_warmup", "max_grad_norm", "gradient_accumulation_steps", "mixed_precision", "force_zero_t_ratio"):
        if recipe.get(name) != getattr(args, name):
            raise ValueError(f"Preserve saved student training recipe {name}")
    if metadata.get("patchgan_learning_rate") != args.patchgan_learning_rate:
        raise ValueError("Preserve saved discriminator learning rate on native resume")


def student_optimizer_groups(args):
    return [(name, args.learning_rate, args.weight_decay) for name in (
        "sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone", "output_and_time", "native_repa_projector")]


def checkpoint_space_requirement(checkpoint, work_dir, *, native, milestone_steps=()):
    """Additional free space for rolling-limit-1 atomic saves, without deleting files.

    A new output needs room for its first snapshot and its replacement while
    that first snapshot still exists. On same-directory native resume, the
    existing validated complete snapshot is already accounted for in disk usage:
    only its replacement needs additional space. The margin also covers logs,
    validation images, and modest checkpoint growth. Upcoming permanent copies
    need separate space; already completed milestones occupy existing disk usage.
    """
    checkpoint = Path(checkpoint).expanduser().resolve()
    work_dir = Path(work_dir).expanduser().resolve()
    snapshot_bytes = sum(path.stat().st_size for path in checkpoint.iterdir() if path.is_file())
    additional_snapshots = 1 if native and checkpoint.parent == work_dir else 2
    if milestone_steps:
        from preserve_reflow_checkpoint import _completed_step

        additional_snapshots += sum(
            _completed_step(work_dir / "milestones" / f"checkpoint-{step}") != step
            for step in set(milestone_steps)
        )
    return additional_snapshots * snapshot_bytes + 2 * 1024**3


def preflight(args):
    import torch
    from reflow_sar_distill_distributed import sar_distill_resume_topology

    validate_stage_args(args)
    native = bool(args.resume_from_checkpoint)
    checkpoint = Path(args.resume_from_checkpoint if native else args.sar_nokd_source_checkpoint).expanduser().resolve()
    work_dir = Path(args.work_dir).expanduser().resolve()
    metadata, state = read_checkpoint(checkpoint)
    validate_output_directory(work_dir, checkpoint, source=SOURCE)
    (validate_student_metadata if native else validate_source_metadata)(args, metadata, state)
    groups = student_optimizer_groups(args) if native else SOURCE_GROUPS
    discriminator_groups = [(name, 5e-5 if native else 1e-4, 0.) for name in (
        "patchgan_conv_classifier", "patchgan_conditional_backbone")]
    _validate_binary_checkpoint(torch, checkpoint, state["global_step"], groups,
                                num_processes=state.get("num_processes", 1), discriminator_groups=discriminator_groups)
    for split in ("train", "test"):
        for name in ("dataroot", "listroot"):
            path = getattr(args, f"{split}_feeder_args")[name]
            if not Path(path).exists():
                raise ValueError(f"Missing {split} {name}: {path}")
    rows = sum(bool(row.strip()) for row in Path(args.train_feeder_args["listroot"]).read_text().splitlines())
    world = args.sar_nokd_num_processes
    cursor, transition = sar_distill_resume_topology(
        state, metadata, num_processes=world, batch_size=args.batch_size,
        accumulation_steps=args.gradient_accumulation_steps, batches_per_epoch=rows // args.batch_size // world,
        allow_transition=args.sar_nokd_allow_topology_change)
    upcoming_milestones = [step for step in args.checkpoint_milestone_steps
                           if state["global_step"] < step <= args.num_iter]
    required_free = checkpoint_space_requirement(
        checkpoint, work_dir, native=native, milestone_steps=upcoming_milestones)
    probe = work_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_free:
        raise ValueError(f"Free disk {free / 1024**3:.1f} GiB; need approximately {required_free / 1024**3:.1f} GiB")
    if torch.cuda.is_initialized():
        raise ValueError("CPU preflight unexpectedly initialized CUDA")
    print(f"CPU preflight passed: {state['global_step']} -> {args.num_iter} (+{args.num_iter-state['global_step']} updates).")
    print(f"{'Resume student' if native else 'Initialize from Stage3'}: {checkpoint}\nOutput: {work_dir}")
    print("No SAR VAE or KD teacher is constructed. Copy EO bottleneck to SAR only at initial conversion.")
    print("Freeze EO bottleneck and EO dual-stream towers; train SAR, shared backbone, time/AdaLN/RGB and REPA projector.")
    print("Preserve retained Adam slots and G/D state; all trainable G/D learning rates are constant 5e-5.")
    if getattr(args, "sar_nokd_progressive", False):
        stage_steps = args.sar_nokd_stage_steps
        first_end, second_end = SOURCE_STEP + stage_steps, SOURCE_STEP + 2 * stage_steps
        print(f"{SOURCE_STEP}->{first_end}: FM + REPA 0.5, logit-normal(-0.8,0.8); G/D state is retained, D stays idle.")
        print(f"{first_end}->{second_end}: add VAPA LPIPS 0.1/DINO 0.01, switch to Uniform; perceptual warmup 500 steps.")
        print(f"{second_end}->{args.num_iter}: also train SAR-GAN 0.01; Uniform; GAN warmup 1000 steps.")
        print("One uninterrupted training run; existing G/D weights and Adam moments are never reinitialized at stage boundaries.")
        print("Perceptual/GAN use t >= 0.3 when their stages are active; discriminator receives no updates before Stage3.")
    else:
        print("FM + REPA 0.5 + VAPA LPIPS 0.1/DINO 0.01 + SAR-GAN 0.01; Uniform t; perceptual/GAN t >= 0.3.")
    print(f"{world} GPU(s) x batch 8 x accumulation {args.gradient_accumulation_steps} = effective batch 16; cursor {cursor}.")
    if transition:
        print(f"Initial 1 -> 2 GPU transition: cursor {state['step_in_epoch']} -> {cursor}; new rank receives a distinct RNG stream.")
    print(f"Validation Euler 4-step, CFG 2.5 [0.1,0.7]; one rolling checkpoint every {args.save_iter} steps; free disk {free / 1024**3:.1f} GiB.")
    if upcoming_milestones:
        print(f"Permanent full-state milestones: {upcoming_milestones}; saved under milestones/ outside rolling retention.")


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] in ("latest", "latest-progressive"):
            print(latest_checkpoint(sys.argv[2], progressive=sys.argv[1] == "latest-progressive"))
        else:
            import reflow_sar_nokd_main as entry

            preflight(entry.merge_yaml_config(entry.get_parser()))
    except (ValueError, OSError, KeyError) as exc:
        print(f"Preflight failed: {exc}", file=sys.stderr)
        raise SystemExit(2)
