"""CPU preflight for Stage3 60K -> raw-SAR student distillation."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

from reflow_wrapup_launch import REQUIRED, SOURCE, _validate_optimizer, validate_output_directory
from reflow_sar_distill_resume import validate_sar_distill_horizon

SOURCE_STEP = 60000
SOURCE_GROUPS = [("pixel_adapters", 5e-5, .01), ("reflow_backbone", 5e-5, .01),
                 ("native_repa_projector", 5e-5, .01), ("reflow_sar_branch", 5e-6, .01)]
D_GROUPS = [("patchgan_conv_classifier", 1e-4, 0.), ("patchgan_conditional_backbone", 1e-4, 0.)]
PARTIAL_POLICY = "sar_pixel_sar_towers_shared_only_v1"
FULL_POLICY = "sar_pixel_full_student_v1"


def learning_rate_override(args):
    return bool(getattr(args, "sar_distill_override_learning_rates", False)
                and getattr(args, "sar_distill_full_student", False)
                and args.phase == "train" and args.resume_from_checkpoint)


def is_student_metadata(metadata):
    marker = metadata.get("sar_distillation")
    return (metadata.get("architecture") == "ReFlowSARPixelStudent"
            and isinstance(marker, dict) and marker.get("format_version") == 1
            and marker.get("source_global_step") == SOURCE_STEP
            and marker.get("feature") == "final_rgb_preprojection"
            and marker.get("teacher_frozen") is True
            and marker.get("teacher_required_for_inference") is False)


def read_checkpoint(path):
    path = Path(path).expanduser().resolve()
    for name in REQUIRED:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError(f"Incomplete generator/discriminator training checkpoint: {path / name}")
    metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    saved_world = state.get("num_processes", 1)
    if type(saved_world) is not int or saved_world not in (1, 2):
        raise ValueError(f"Unsupported saved checkpoint world size: {saved_world!r}")
    for rank in range(saved_world):
        rng = path / f"random_states_{rank}.pkl"
        if not rng.is_file() or rng.stat().st_size == 0:
            raise ValueError(f"Incomplete per-rank training RNG checkpoint: {rng}")
    return metadata, state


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
            if (is_student_metadata(metadata) and type(step) is int and type(endpoint) is int
                    and SOURCE_STEP <= step <= endpoint):
                candidates.append((step, path.name, path))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    if not candidates:
        raise ValueError(f"No complete SAR-distillation student checkpoint in {root}; omit --resume for the first run.")
    return max(candidates)[2]


def validate_stage_args(args):
    world = getattr(args, "sar_distill_num_processes", 1)
    if type(world) is not int or world not in (1, 2):
        raise ValueError("SAR distillation supports exactly one or two processes.")
    allow_transition = getattr(args, "sar_distill_allow_topology_change", False)
    if type(allow_transition) is not bool:
        raise ValueError("sar_distill_allow_topology_change must be boolean.")
    if (world == 2 or allow_transition) and not (world == 2 and args.resume_from_checkpoint):
        raise ValueError("Two-GPU SAR distillation requires a full student resume.")
    full_student = getattr(args, "sar_distill_full_student", False)
    if type(full_student) is not bool:
        raise ValueError("sar_distill_full_student must be boolean.")
    if full_student and not args.resume_from_checkpoint:
        raise ValueError("Full-student training requires a full student resume.")
    override = getattr(args, "sar_distill_override_learning_rates", False)
    if type(override) is not bool:
        raise ValueError("sar_distill_override_learning_rates must be boolean.")
    if override and not learning_rate_override(args):
        raise ValueError("Learning-rate override requires full-student training resume.")
    unfrozen_lr = getattr(args, "sar_distill_unfrozen_lr", 5e-6)
    if isinstance(unfrozen_lr, bool) or not isinstance(unfrozen_lr, (float, int)) or not math.isfinite(unfrozen_lr) or unfrozen_lr <= 0:
        raise ValueError("sar_distill_unfrozen_lr must be a positive finite number.")
    if full_student and (not math.isfinite(args.patchgan_learning_rate) or args.patchgan_learning_rate <= 0):
        raise ValueError("patchgan_learning_rate must be a positive finite number.")
    expected = {
        "phase": "train", "learning_rate": 5e-5, "backbone_lr_scale": 1.,
        "sar_branch_lr_scale": 1., "weight_decay": .01,
        "lr_scheduler": "constant", "num_warmup": 0,
        "patch_size": 16, "opt_patch_embed_type": "conv_patch_bottleneck",
        "opt_patch_embed_bottleneck_dim": 256, "opt_token_dim": 1024,
        "freeze_sar_branch": False, "freeze_backbone": False,
        "batch_size": 8, "gradient_accumulation_steps": 2 // world, "mixed_precision": "bf16",
        "flow_timestep_sampling": "uniform", "force_zero_t_ratio": 0.,
        "prediction_type": "x0", "gamma": 1., "flow_time_convention": "unscaled", "condition_drop_prob": .1,
        "pixelgen_lpips_weight": .1, "pixelgen_dino_weight": .01,
        "pixelgen_t_min": .3, "pixelgen_time_gamma": 1., "perceptual_time_eps": .05,
        "repa_time_gamma": 0., "pixelgen_start_step": 20000, "pixelgen_warmup_steps": 500,
        "patchgan_loss_weight": .01, "patchgan_discriminator_type": "sar_conditional",
        "patchgan_learning_rate": args.patchgan_learning_rate if full_student else 1e-4,
        "patchgan_start_step": 40000,
        "patchgan_warmup_steps": 1000, "patchgan_clean_t_min": .3,
        "inference_sampler": "euler", "num_inference_steps": 4, "guidance_scale": 2.5,
        "guidance_interval_min": .1, "guidance_interval_max": .7,
        "checkpoints_total_limit": 1, "checkpoints_limit_include_latest": True,
        "save_iter": 1000, "save_best_model": False,
    }
    for name, value in expected.items():
        if getattr(args, name) != value:
            raise ValueError(f"Stage3 distillation launcher requires {name}={value!r}; got {getattr(args, name)!r}.")
    if args.repa_loss_weight != 0. and not (args.resume_from_checkpoint and args.repa_loss_weight == .5):
        raise ValueError("REPA 0.5 is supported only when preserving a matching legacy student's full training state.")
    if getattr(args, "sar_distill_extend_training_horizon", False) and not args.resume_from_checkpoint:
        raise ValueError("SAR distillation horizon extension requires a full student training resume.")
    if args.num_iter <= SOURCE_STEP or args.lr_scheduler_num_steps != args.num_iter:
        raise ValueError("Matching absolute training/scheduler endpoints must exceed 60000.")
    if not args.sar_distill_teacher_checkpoint or Path(args.sar_distill_teacher_checkpoint).resolve() != SOURCE.resolve():
        raise ValueError(f"Use the exact original Stage3 teacher: {SOURCE}")
    for name in ("cdiff_loss", "fixmod_joint", "fixmod_checkpoint", "eo_patch_adaptation", "use_ema",
                 "mfs_loss_weight", "peak_loss_weight", "seam_loss_weight", "patchgan_randpad_size",
                 "fixmod_wavelet_color_fix", "validation_uncertainty", "dists_loss_weight"):
        if getattr(args, name):
            raise ValueError(f"This Stage3 SAR replacement requires disabled {name}.")
    for name, value in vars(args).items():
        if name.startswith("resume_") and isinstance(value, bool) and value:
            raise ValueError(f"Disable legacy stage transition flag {name}.")
    if args.resume_source_num_processes is not None or args.checkpoint_milestone_steps:
        raise ValueError("Use the dedicated SAR topology transition and keep rolling student checkpoints.")


def validate_teacher_metadata(args, metadata, state):
    if metadata.get("architecture") != "ReFlowVAEPixelDiT" or state.get("global_step") != SOURCE_STEP:
        raise ValueError("Teacher must be the completed original VAE-SAR Stage3 checkpoint at 60000.")
    if state.get("num_processes", 1) != 1 or state.get("gradient_accumulation_steps", 2) != 2:
        raise ValueError("The original Stage3 teacher must retain its saved one-GPU, accumulation-2 topology.")
    if metadata.get("freeze_sar_branch") is not True or metadata.get("freeze_backbone") is not False:
        raise ValueError("Teacher must retain its pretrained frozen SAR VAE/branch and trained EO/shared backbone.")
    if metadata.get("repa_loss_weight") != .5:
        raise ValueError("The source Stage3 REPA weight must remain 0.5.")
    if args.repa_loss_weight != 0. and not (args.resume_from_checkpoint and args.repa_loss_weight == .5):
        raise ValueError("New students disable REPA; legacy student resume must preserve its saved REPA weight.")
    recipe = metadata.get("training_recipe", {})
    for name, value in {"num_iter": SOURCE_STEP, "lr_scheduler_num_steps": SOURCE_STEP,
                        "lr_scheduler": "constant", "learning_rate": 5e-5, "num_warmup": 0,
                        "force_zero_t_ratio": 0., "gradient_accumulation_steps": 2,
                        "sar_branch_lr_scale": .1}.items():
        if recipe.get(name) != value:
            raise ValueError(f"Unexpected teacher training recipe {name}: {recipe.get(name)!r}.")
    for name in ("cdiff", "fixmod_joint", "wrapup_cdiff_fixmod", "mfs_loss_weight",
                 "peak_loss_weight", "seam_loss_weight", "patchgan_randpad_size"):
        if metadata.get(name):
            raise ValueError(f"Teacher must use the original Stage3 objective without {name}.")
    names = ("prediction_type", "patch_size", "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim",
             "opt_token_dim", "gamma", "flow_timestep_sampling", "flow_timestep_eps", "flow_time_convention",
             "condition_drop_prob", "repa_block", "repa_dim", "repa_time_gamma",
             "repa_model_name_or_path", "repa_revision", "repa_input_size",
             "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_t_min", "pixelgen_time_gamma",
             "perceptual_time_eps", "pixelgen_start_step", "pixelgen_warmup_steps",
             "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision",
             "patchgan_loss_weight", "patchgan_discriminator_type", "patchgan_base_channels",
             "patchgan_num_layers", "patchgan_clean_t_min", "patchgan_start_step", "patchgan_warmup_steps",
             "patchgan_learning_rate", "patchgan_backbone_lr_scale", "patchgan_weight_decay",
             "sar_vae_model_name_or_path", "sar_vae_subfolder", "sar_vae_revision", "sar_vae_dtype")
    for name in names:
        if metadata.get(name) != getattr(args, name):
            if (name == "patchgan_learning_rate" and getattr(args, "sar_distill_full_student", False)
                    and args.resume_from_checkpoint and metadata.get(name) == 1e-4):
                continue
            raise ValueError(f"Keep teacher Stage3 setting {name}: {metadata.get(name)!r} != {getattr(args, name)!r}.")


def saved_full_student(metadata):
    """Recognize either explicit full policy marker, then validate consistency."""
    recipe = metadata.get("training_recipe", {})
    return (metadata.get("sar_optimizer_group_policy") == FULL_POLICY
            or recipe.get("sar_optimizer_group_policy") == FULL_POLICY
            or recipe.get("sar_distill_full_student") is True
            or bool(metadata.get("sar_distill_full_student")))


def validate_student_trainability(args, metadata):
    requested_full = getattr(args, "sar_distill_full_student", False)
    saved_full = saved_full_student(metadata)
    recipe = metadata.get("training_recipe", {})
    if saved_full and not requested_full:
        raise ValueError("A full-student checkpoint cannot resume with the partial/frozen EO policy.")
    if requested_full:
        policy = FULL_POLICY if saved_full else PARTIAL_POLICY
        if metadata.get("sar_optimizer_group_policy") != policy or recipe.get("sar_optimizer_group_policy") != policy:
            raise ValueError("Full-student continuation requires a consistent saved SAR optimizer policy.")
        if saved_full:
            if recipe.get("sar_distill_full_student") is not True:
                raise ValueError("Full-student checkpoint is missing its saved training recipe marker.")
            if recipe.get("sar_distill_unfrozen_lr") != args.sar_distill_unfrozen_lr and not learning_rate_override(args):
                raise ValueError("Preserve saved sar_distill_unfrozen_lr on full-student resume.")
            marker = metadata.get("sar_distill_full_student")
            if not isinstance(marker, dict) or marker.get("format_version") != 1:
                raise ValueError("Full-student checkpoint is missing its transition metadata.")
            if marker.get("unfrozen_lr") != recipe.get("sar_distill_unfrozen_lr"):
                raise ValueError("Full-student transition metadata has an inconsistent unfrozen_lr.")
            if metadata.get("freeze_eo_branch") is not False:
                raise ValueError("Full-student checkpoint must record its unfrozen EO branch.")
        elif metadata.get("freeze_eo_branch") is not True:
            raise ValueError("Initial full-student transition must start from the saved frozen EO policy.")
    return requested_full and not saved_full


def validate_student_metadata(args, metadata, state):
    if not is_student_metadata(metadata):
        raise ValueError("--resume requires a SAR-distillation student checkpoint, not the original teacher or another experiment.")
    validate_student_trainability(args, metadata)
    if metadata.get("repa_loss_weight") != args.repa_loss_weight:
        raise ValueError("Student resume must preserve saved repa_loss_weight; REPA-trained students cannot silently switch losses.")
    step = state.get("global_step")
    if type(step) is not int or not SOURCE_STEP <= step < args.num_iter:
        raise ValueError(f"Expected unfinished student checkpoint in [60000, {args.num_iter}), got {step!r}.")
    marker = metadata["sar_distillation"]
    if Path(marker.get("teacher_checkpoint", "")).resolve() != Path(args.sar_distill_teacher_checkpoint).resolve():
        raise ValueError("Resume must use the student's original frozen teacher checkpoint.")
    for name in ("loss_weight", "warmup_steps", "microbatch_size", "shared_lr_scale"):
        if marker.get(name) != getattr(args, "sar_distill_" + name):
            if name == "shared_lr_scale" and learning_rate_override(args):
                continue
            raise ValueError(f"Preserve saved distillation {name} on full student resume.")
    recipe = metadata.get("training_recipe", {})
    validate_sar_distill_horizon(
        recipe, vars(args),
        allow_extension=getattr(args, "sar_distill_extend_training_horizon", False),
    )
    for name in ("learning_rate", "lr_scheduler", "num_warmup",
                 "gradient_accumulation_steps", "mixed_precision", "force_zero_t_ratio"):
        if recipe.get(name) != getattr(args, name):
            if name == "learning_rate" and learning_rate_override(args):
                continue
            if name == "gradient_accumulation_steps" and getattr(args, "sar_distill_allow_topology_change", False):
                from reflow_sar_distill_distributed import sar_distill_resume_topology

                saved_world = state.get("num_processes")
                saved_batches = state.get("batches_per_epoch")
                if type(saved_world) is not int or type(saved_batches) is not int:
                    raise ValueError("A topology transition requires saved num_processes and batches_per_epoch.")
                sar_distill_resume_topology(
                    state, metadata, num_processes=args.sar_distill_num_processes,
                    batch_size=args.batch_size, accumulation_steps=args.gradient_accumulation_steps,
                    batches_per_epoch=saved_batches * saved_world // args.sar_distill_num_processes,
                    allow_transition=True,
                )
                continue
            raise ValueError(f"Preserve saved student training recipe {name}; use the same --steps value on resume.")
    if "patchgan_learning_rate" in metadata and metadata["patchgan_learning_rate"] != args.patchgan_learning_rate and not learning_rate_override(args):
        raise ValueError("Preserve saved patchgan_learning_rate unless explicit full-student LR override is enabled.")
    for filename, key in (("model.safetensors", "source_model_sha256"),
                          ("reflow_pixel_model_config.json", "source_metadata_sha256")):
        if marker.get(key):
            digest = hashlib.sha256()
            with (Path(args.sar_distill_teacher_checkpoint) / filename).open("rb") as source:
                for chunk in iter(lambda: source.read(8 * 1024**2), b""):
                    digest.update(chunk)
            if digest.hexdigest() != marker[key]:
                raise ValueError(f"Frozen teacher changed since student initialization: {filename}")


def _validate_binary_checkpoint(torch, checkpoint, step, groups, *, num_processes=1, discriminator_groups=None):
    from safetensors import safe_open

    _validate_optimizer(torch, checkpoint / "optimizer.bin", groups)
    _validate_optimizer(torch, checkpoint / "optimizer_1.bin",
                        D_GROUPS if discriminator_groups is None else discriminator_groups)
    scheduler = torch.load(checkpoint / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True, mmap=True)
    expected_lrs = [group[1] for group in groups]
    if (scheduler.get("last_epoch") != step or scheduler.get("base_lrs") != expected_lrs
            or scheduler.get("_last_lr") != expected_lrs):
        raise ValueError(f"Saved generator scheduler step/LR mismatch in {checkpoint}.")
    # The user-selected local Accelerate pickle contains Python/NumPy RNG state.
    for rank in range(num_processes):
        rng = torch.load(checkpoint / f"random_states_{rank}.pkl", map_location="cpu", weights_only=False)
        if not all(name in rng for name in ("random_state", "numpy_random_seed", "torch_manual_seed",
                                           "torch_cuda_manual_seed")):
            raise ValueError(f"Incomplete Python/NumPy/Torch RNG state for rank {rank}: {checkpoint}")
    for name in ("model.safetensors", "model_1.safetensors"):
        with safe_open(checkpoint / name, framework="pt", device="cpu") as tensors:
            if not list(tensors.keys()):
                raise ValueError(f"Empty model state: {checkpoint / name}")


def preflight(args):
    import torch
    from reflow_sar_distill_distributed import sar_distill_resume_topology

    validate_stage_args(args)
    teacher = Path(args.sar_distill_teacher_checkpoint).expanduser().resolve()
    teacher_metadata, teacher_state = read_checkpoint(teacher)
    validate_teacher_metadata(args, teacher_metadata, teacher_state)
    checkpoint = Path(args.resume_from_checkpoint).expanduser().resolve() if args.resume_from_checkpoint else teacher
    work_dir = Path(args.work_dir).expanduser().resolve()
    metadata, state = (read_checkpoint(checkpoint) if args.resume_from_checkpoint
                       else (teacher_metadata, teacher_state))
    if state.get("global_step") == args.num_iter:
        raise ValueError(f"Checkpoint already reached target step {args.num_iter}; no training started.")
    validate_output_directory(work_dir, checkpoint, source=teacher)
    full_transition = bool(getattr(args, "sar_distill_full_student", False) and not saved_full_student(metadata))
    if full_transition:
        validate_output_directory(work_dir, checkpoint, source=checkpoint)
    _validate_binary_checkpoint(torch, teacher, SOURCE_STEP, SOURCE_GROUPS)
    if args.resume_from_checkpoint:
        validate_student_metadata(args, metadata, state)
        groups = (saved_student_optimizer_groups(metadata) if learning_rate_override(args)
                  else student_optimizer_groups(args, full_student=saved_full_student(metadata)))
        discriminator_groups = (saved_discriminator_optimizer_groups(metadata)
                                if getattr(args, "sar_distill_full_student", False) else D_GROUPS)
        _validate_binary_checkpoint(torch, checkpoint, state["global_step"], groups,
                                    num_processes=state.get("num_processes", 1),
                                    discriminator_groups=discriminator_groups)
    for split in ("train", "test"):
        for name in ("dataroot", "listroot"):
            value = getattr(args, f"{split}_feeder_args")[name]
            if not Path(value).exists():
                raise ValueError(f"Missing {split} {name}: {value}")
    rows = sum(bool(row.strip()) for row in Path(args.train_feeder_args["listroot"]).read_text().splitlines())
    world = getattr(args, "sar_distill_num_processes", 1)
    cursor, transition = sar_distill_resume_topology(
        state, metadata, num_processes=world, batch_size=args.batch_size,
        accumulation_steps=args.gradient_accumulation_steps,
        batches_per_epoch=rows // args.batch_size // world,
        allow_transition=getattr(args, "sar_distill_allow_topology_change", False))
    snapshot_bytes = sum(path.stat().st_size for path in checkpoint.iterdir() if path.is_file())
    # Newly active ~134M FP32 parameters acquire two Adam moment tensors.
    # Keep room for both a completed snapshot and the next temporary snapshot.
    if full_transition:
        snapshot_bytes += math.ceil(1.1 * 1024**3)
    required_free = 2 * snapshot_bytes + 2 * 1024**3
    probe = work_dir
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if free < required_free:
        raise ValueError(f"Free disk {free / 1024**3:.1f} GiB; need approximately {required_free / 1024**3:.1f} GiB. Choose --work-dir on a filesystem with space.")
    if torch.cuda.is_initialized():
        raise ValueError("CPU preflight unexpectedly initialized CUDA.")
    step = state["global_step"]
    device_description = f"physical GPU {args.gpu}" if world == 1 else "2 GPU processes (physical devices selected by launcher)"
    print(f"CPU preflight passed. {device_description}; steps {step} -> {args.num_iter} (+{args.num_iter-step}).")
    print(f"Frozen teacher: {teacher}\nStudent output: {work_dir}")
    if args.resume_from_checkpoint:
        print(f"Resume student G/D, optimizers, scheduler, RNG and cursor from {checkpoint}.")
        previous_end = metadata["training_recipe"]["num_iter"]
        if previous_end != args.num_iter:
            print(f"Extend saved endpoint {previous_end} -> {args.num_iter}; keep the constant scheduler state and mature KD weight.")
    else:
        print("Copy teacher EO bottleneck to new SAR input; keep shared Adam slots and full D state. SAR input/tower Adam starts fresh.")
    print(f"Train SAR input/towers at {args.learning_rate:g}, shared blocks at {args.learning_rate * args.sar_distill_shared_lr_scale:g}; D at {args.patchgan_learning_rate:g}, constant LR.")
    if learning_rate_override(args):
        print("Explicit G/D learning-rate override: validate saved source rates first, then rebase requested rates without resetting Adam moments, optimizer counters or scheduler steps.")
    if getattr(args, "sar_distill_full_student", False):
        print(f"Train EO input/towers, time embedding, final AdaLN/RGB head and active REPA projector at {args.sar_distill_unfrozen_lr:g}; the whole teacher stays frozen.")
        if full_transition:
            print("Keep all existing G/D Adam slots and scheduler steps; append student_unfrozen with fresh Adam slots and no LR/KD warmup restart.")
        else:
            print("Resume all four saved student optimizer groups, including the previously unfrozen modules.")
    else:
        print("Freeze EO input/towers, time embedding, final norm/AdaLN/RGB head and REPA projector; freeze the whole teacher.")
    repa_status = (f"REPA x {args.repa_loss_weight:g} preserved" if args.repa_loss_weight else "REPA disabled")
    print(f"FM + VAPA LPIPS/DINO + SAR-GAN; {repa_status}. Add final EO feature MSE x {args.sar_distill_loss_weight:g}, ramp {args.sar_distill_warmup_steps} steps from 60000.")
    print("Uniform t; perceptual/GAN t >= 0.3. Validation Euler 4-step, CFG 2.5 [0.1,0.7]. Student inference has no VAE/teacher.")
    print(f"Batch {args.batch_size} per GPU x {world} GPUs x accumulation {args.gradient_accumulation_steps} = effective batch 16; cursor {cursor}.")
    if transition is not None:
        print(f"Checked topology transition: saved cursor {state['step_in_epoch']} -> {cursor}; keep optimizer/scheduler state. New rank uses a distinct RNG stream.")
    print(f"One rolling checkpoint every 1000 steps; disk {free / 1024**3:.1f} GiB available.")


def student_optimizer_groups(args, *, full_student=None):
    # Keep these names aligned with ReFlowSARPixelStudent.student_parameter_groups.
    groups = [("sar_pixel_bottleneck", args.learning_rate, args.weight_decay),
              ("sar_transformer_branch", args.learning_rate, args.weight_decay),
              ("shared_backbone", args.learning_rate * args.sar_distill_shared_lr_scale, args.weight_decay)]
    if full_student is None:
        full_student = getattr(args, "sar_distill_full_student", False)
    if full_student:
        groups.append(("student_unfrozen", args.sar_distill_unfrozen_lr, args.weight_decay))
    return groups


def _saved_positive_number(mapping, name):
    value = mapping.get(name)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"Saved {name} must be a positive finite number.")
    return float(value)


def saved_student_optimizer_groups(metadata):
    """Check source Adam/scheduler rates against the source recipe before rebasing."""
    recipe = metadata.get("training_recipe", {})
    lr = _saved_positive_number(recipe, "learning_rate")
    shared_scale = _saved_positive_number(recipe, "sar_distill_shared_lr_scale")
    if metadata["sar_distillation"].get("shared_lr_scale") != shared_scale:
        raise ValueError("Saved distillation and optimizer shared_lr_scale are inconsistent.")
    decay = recipe.get("weight_decay")
    if isinstance(decay, bool) or not isinstance(decay, (float, int)) or not math.isfinite(decay) or decay < 0:
        raise ValueError("Saved student weight_decay must be a finite nonnegative number.")
    groups = [("sar_pixel_bottleneck", lr, decay), ("sar_transformer_branch", lr, decay),
              ("shared_backbone", lr * shared_scale, decay)]
    if saved_full_student(metadata):
        groups.append(("student_unfrozen", _saved_positive_number(recipe, "sar_distill_unfrozen_lr"), decay))
    return groups


def saved_discriminator_optimizer_groups(metadata):
    lr = _saved_positive_number(metadata, "patchgan_learning_rate")
    scale = _saved_positive_number(metadata, "patchgan_backbone_lr_scale")
    decay = metadata.get("patchgan_weight_decay")
    if isinstance(decay, bool) or not isinstance(decay, (float, int)) or not math.isfinite(decay) or decay < 0:
        raise ValueError("Saved discriminator weight_decay must be finite and nonnegative.")
    return [("patchgan_conv_classifier", lr, decay), ("patchgan_conditional_backbone", lr * scale, decay)]


if __name__ == "__main__":
    try:
        if len(sys.argv) == 3 and sys.argv[1] == "latest":
            print(latest_checkpoint(sys.argv[2]))
        else:
            import reflow_sar_distill_main as entry

            preflight(entry.merge_yaml_config(entry.get_parser()))
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from error
