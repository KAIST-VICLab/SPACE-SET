"""Plan, check, launch and resume a fresh PiT-head final curriculum.

--check/--dry-run read configuration, dataset lists and small checkpoint clocks;
they never create models, download weights, write experiment files or launch jobs.
"""
from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys

import reflow_final_launch as base

ROOT = base.ROOT
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum_pit.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit")
PIT_OPTIONS = ("pit_pixel_hidden_size", "pit_depth", "pit_num_heads", "pit_attn_hidden_size",
               "pit_post_modulation", "pit_use_pixel_abs_pos", "pit_gradient_checkpointing")
ALIGNMENT_OPTIONS = ("repa_mode", "irepa_spatial_norm_alpha")


def checkpoint_info(path):
    from reflow_final_pit_contract import PIT_PROFILE
    info = base.read_checkpoint(path)
    if info[2]["final_curriculum"].get("dino_gan_profile") != PIT_PROFILE:
        raise ValueError("Only native PiT checkpoints can be resumed; start a fresh PiT run at step zero")
    return info


def build_plan(work_root, resume=None):
    # Base planning protects newer milestones, foreign run directories, partial
    # saves and nonempty fresh outputs. Apply the stronger PiT-only boundary too.
    if resume:
        for item in base._checkpoint_candidates(work_root):
            checkpoint_info(item[-1])
        checkpoint_info(base.latest_checkpoint(work_root) if resume == "latest" else resume)
    return base.build_plan(work_root, resume)


def phase_arguments(phase, *, config, work_root, gpus, pit_options=None):
    result = base.phase_arguments(phase, config=config, work_root=work_root, gpus=gpus)
    for field, value in (pit_options or {}).items():
        if field not in PIT_OPTIONS + ALIGNMENT_OPTIONS:
            raise ValueError(f"Unknown PiT override: {field}")
        if value is not None:
            result += ["--" + field.replace("_", "-"), str(value).lower() if type(value) is bool else str(value)]
    return result


def command_for_phase(phase, *, config, work_root, gpus, python=None, pit_options=None):
    command = [python or sys.executable, "-u"]
    if len(gpus) == 2:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    return command + [str(ROOT / "reflow_final_pit_main.py"), *phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus, pit_options=pit_options)]


def expected_contract(args):
    from reflow_final_train import RECIPE_KEYS
    from reflow_final_schedule import (BOUNDARIES, STAGE_NAMES, CONTRACT_VERSION, DINO_GAN_PROFILE,
                                       ONE_STEP_LOSS_WEIGHTS, MIXED_T0_PROBABILITY)
    from reflow_final_pit_contract import build_pit_contract
    return build_pit_contract({
        "version": CONTRACT_VERSION, "boundaries": list(BOUNDARIES), "stages": list(STAGE_NAMES),
        "dino_gan_profile": DINO_GAN_PROFILE, "one_step_loss_weights": dict(ONE_STEP_LOSS_WEIGHTS),
        "full_finetune_start_step": 90000, "mixed_t0_probability": MIXED_T0_PROBABILITY,
        "cosine_start_step": 100000, "cosine_end_step": 150000,
        "recipe": {key: getattr(args, key, None) for key in RECIPE_KEYS},
    }, args)


def validate_inputs(phase, *, config, work_root, gpus, future_source=False, pit_options=None):
    from reflow_final_pit_main import merge_yaml_config
    from reflow_final_pit_contract import compatible_pit_contract
    args = merge_yaml_config(argv=phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus, pit_options=pit_options))
    expected = expected_contract(args)
    for split in ("train", "test"):
        feeder = getattr(args, f"{split}_feeder_args")
        listing = Path(feeder["listroot"])
        if not Path(feeder["dataroot"]).is_dir() or not listing.is_file() or not listing.read_text().strip():
            raise ValueError(f"Missing {split} data root or nonempty sample list")
    path = phase.resume or phase.source
    if path is None or future_source:
        return args
    saved_phase, step, metadata, state = checkpoint_info(path)
    if phase.resume and saved_phase != phase.name:
        raise ValueError("Resume phase must match its PiT checkpoint")
    if phase.source and (saved_phase, step) != {"sar": ("eo", 60000), "full": ("sar", 90000)}.get(phase.name):
        raise ValueError("PiT transitions require completed EO60000/SAR90000 checkpoints")
    if (state.get("num_processes"), state.get("batch_size"), state.get("gradient_accumulation_steps")) != (
            len(gpus), args.batch_size, args.gradient_accumulation_steps):
        raise ValueError("Preserve the saved GPU count, batch size and accumulation")
    if not compatible_pit_contract(metadata["final_curriculum"], expected, phase=saved_phase, global_step=step):
        raise ValueError("Saved PiT head, REPA alignment, training recipe or cosine policy differs from the configuration")
    import torch
    from reflow_final_gan_cosine_schedule import CurriculumGANCosineLR
    clock = torch.load(Path(path) / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
    bases = clock.get("base_lrs")
    if not isinstance(bases, list) or not bases:
        raise ValueError("Saved PiT scheduler must contain nonempty optimizer LR groups")
    go = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": rate} for rate in bases])
    do = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.patchgan_learning_rate)
    transition = dict(source_phase=saved_phase, source_step=step) if phase.source else {}
    scheduler = CurriculumGANCosineLR(go, phase=phase.name, min_ratio=args.cosine_min_ratio,
                                    discriminator_base_lrs=[args.patchgan_learning_rate], **transition)
    scheduler.load_state_dict(clock)
    if scheduler.last_epoch != step:
        raise ValueError("Saved PiT scheduler and global step differ")
    scheduler.bind_optimizers(do, bases)
    print(f"{phase.name} continuation at {step}: G LR={scheduler.get_last_lr()}; "
          f"D LR={do.param_groups[0]['lr']:.12g}", flush=True)
    return args


def require_free_gpus(gpus):
    devices = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True)
    available = {parts[0].strip(): parts[1].strip()
                 for line in devices.splitlines() if len(parts := line.split(",")) == 2}
    if any(index not in available for index in gpus):
        raise ValueError("One or more selected GPU indices do not exist")
    selected = {available[index] for index in gpus}
    processes = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True)
    if any(line.split(",")[-1].strip() in selected for line in processes.splitlines()):
        raise ValueError("Selected GPUs are in use; choose free GPUs before launching PiT")


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", help="one physical GPU index; default 0")
    device.add_argument("--gpus", help="two distinct physical GPU indices, e.g. 0,1")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_ROOT)
    parser.add_argument("--resume", help="latest or a native PiT full-state checkpoint; no legacy import")
    for field in PIT_OPTIONS[:4]:
        parser.add_argument("--" + field.replace("_", "-"), type=int, default=None)
    for field in PIT_OPTIONS[4:]:
        parser.add_argument("--" + field.replace("_", "-"), type=base.parse_boolean, default=None)
    parser.add_argument("--repa-mode", choices=("repa", "irepa"), default=None,
                        help="override alignment mode; native resumes preserve their mode")
    parser.add_argument("--irepa-spatial-norm-alpha", type=float, default=None,
                        help="override iREPA teacher spatial mean subtraction (default 0.8)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read-only CPU preflight")
    mode.add_argument("--dry-run", action="store_true", help="read-only CPU preflight and exact training commands")
    return parser


def main(argv=None):
    options = get_parser().parse_args(argv)
    gpus = base.parse_gpus(options.gpus or options.gpu or "0")
    if options.gpu and len(gpus) != 1 or options.gpus and len(gpus) != 2:
        raise ValueError("--gpu selects one index; --gpus selects exactly two")
    config = options.config.expanduser().absolute()
    root = options.work_dir.expanduser().absolute()
    if not config.is_file():
        raise ValueError(f"Missing PiT config: {config}")
    overrides = {field: getattr(options, field) for field in PIT_OPTIONS + ALIGNMENT_OPTIONS
                 if getattr(options, field) is not None}
    environment = dict(os.environ)
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_CPU", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"):
        environment.pop(key, None)
        os.environ.pop(key, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus))
    plan = build_plan(root, options.resume)
    if not plan:
        source = base.latest_checkpoint(root) if options.resume == "latest" else Path(options.resume)
        phase, step, _, _ = checkpoint_info(source)
        validate_inputs(base.Phase(phase, step, step, resume=source), config=config, work_root=root,
                        gpus=gpus, pit_options=overrides)
        print(f"PiT curriculum already complete at 150000: {root}", flush=True)
        return 0
    for index, phase in enumerate(plan):
        args = validate_inputs(phase, config=config, work_root=root, gpus=gpus,
                               future_source=index > 0 and phase.source is not None, pit_options=overrides)
    print("PiT: fresh step 0 from the public ReFlowSET backbone; new pixel adapters and PiT head; no experiment import.")
    print(f"PiT P{args.patch_size}: pixel width={args.pit_pixel_hidden_size}, depth={args.pit_depth}, "
          f"attention width={args.pit_attn_hidden_size}, heads={args.pit_num_heads}, "
          f"post modulation={args.pit_post_modulation}, pixel absolute positions={args.pit_use_pixel_abs_pos}.")
    print(f"Checkpointing: PiT={args.pit_gradient_checkpointing}, backbone={args.gradient_checkpointing}. "
          "No RGB residual addition from noisy EO; PiT embeds noisy EO pixels as its input.")
    if args.repa_mode == "irepa":
        print(f"Alignment: iREPA; 3x3 Conv projector, teacher spatial z-score alpha={args.irepa_spatial_norm_alpha:g}, "
              f"epsilon=1e-6; frozen DINO teacher, EO block {args.repa_block}, cosine loss weight {args.repa_loss_weight:g}.")
    else:
        print("Alignment: REPA; per-token three-layer MLP projector, unmodified teacher patch features.")
    print("EO 0-60k / SAR 60-90k / FULL 90-150k; G GAN=0.05, D=1 in all active GAN windows.")
    print("SAR-conditioned frozen-DINO GAN; G/D cosine 5e-5 -> 5e-6 at EO40-60k, SAR80-90k, FULL90-150k.")
    print("G LR=5e-5 outside GAN windows; D pauses at 60-80k. Preserve D/head/Adam across phases.")
    print("FULL: all G branches train at 90k; P(t=0)=0.1 until 100k, then t=0; full cosine continues across 100k.")
    print("Full validation every 10 epochs through 100k, every 2 afterwards, plus stage ends; best DISTS and 10k milestones.")
    print(f"GPUs {','.join(gpus)}; effective batch 16; output {root}", flush=True)
    for phase in plan:
        print(f"Planned {phase.name}: {phase.start}->{phase.end}", flush=True)
        if options.dry_run:
            print("CUDA_VISIBLE_DEVICES=" + shlex.quote(",".join(gpus)) + " " + shlex.join(command_for_phase(
                phase, config=config, work_root=root, gpus=gpus, pit_options=overrides)), flush=True)
    if options.check or options.dry_run:
        return 0
    require_free_gpus(gpus)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another PiT launcher is using {root}") from exc
        for phase in build_plan(root, options.resume):
            if not phase.resume:
                base._empty_output(root / phase.name)
            validate_inputs(phase, config=config, work_root=root, gpus=gpus, pit_options=overrides)
            subprocess.run(command_for_phase(phase, config=config, work_root=root, gpus=gpus, pit_options=overrides),
                           cwd=ROOT, env=environment, check=True)
            completed = root / phase.name / "milestones" / f"checkpoint-{phase.end}"
            if checkpoint_info(completed)[:2] != (phase.name, phase.end):
                raise ValueError(f"Child exited without a completed PiT {phase.name} checkpoint at {phase.end}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"PiT curriculum: {error}", file=sys.stderr)
        raise SystemExit(2)
