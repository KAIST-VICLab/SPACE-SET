"""Plan, validate, launch and resume the three-phase final training curriculum.

Importing this module uses no tensor libraries. --check/--dry-run parse training
configuration and read dataset/checkpoint metadata but never construct models.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

from preserve_reflow_checkpoint import _completed_step
from reflow_final_schedule import MIXED_T0_PROBABILITY, CONTRACT_VERSION, DINO_GAN_PROFILE, ONE_STEP_LOSS_WEIGHTS

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum")
MODEL_CONFIG = "reflow_pixel_model_config.json"
PHASES = ("eo", "sar", "full")
PHASE_LIMITS = {"eo": (0, 60000), "sar": (60000, 90000), "full": (90000, 150000)}


@dataclass(frozen=True)
class Phase:
    name: str
    start: int
    end: int
    resume: Path | None = None
    source: Path | None = None


def read_checkpoint(path):
    path = Path(path).expanduser().absolute()
    step = _completed_step(path)
    if step is None:
        raise ValueError(f"Incomplete full-state checkpoint: {path}")
    metadata = json.loads((path / MODEL_CONFIG).read_text())
    state = json.loads((path / "training_state.json").read_text())
    phase = metadata.get("final_phase")
    if not isinstance(metadata.get("final_curriculum"), dict) or phase not in PHASES:
        raise ValueError(f"Only native final-curriculum checkpoints can be resumed: {path}")
    if not PHASE_LIMITS[phase][0] <= step <= PHASE_LIMITS[phase][1]:
        raise ValueError(f"Checkpoint phase and step disagree: {phase}, {step}, {path}")
    return phase, step, metadata, state


def _checkpoint_candidates(work_root):
    """List completed native rolling/milestone checkpoints without loading tensors."""
    candidates = []
    for phase in PHASES:
        run = Path(work_root) / phase
        for checkpoint in [run / "latest", *run.glob("checkpoint-*"), *run.glob("milestones/checkpoint-*")]:
            if _completed_step(checkpoint) is None:
                continue
            saved_phase, step, _, _ = read_checkpoint(checkpoint)
            if saved_phase != phase:
                raise ValueError(f"Checkpoint stored under the wrong phase: {checkpoint}")
            candidates.append((step, PHASES.index(phase), int(checkpoint.name == "latest"), checkpoint))
    return candidates


def latest_checkpoint(work_root):
    """Select the highest completed native step, including permanent milestones."""
    candidates = _checkpoint_candidates(work_root)
    if not candidates:
        raise ValueError(f"No complete native checkpoint found under {work_root}")
    return max(candidates, key=lambda item: item[:3])[-1]


def _empty_output(path, *, allow_launch_lock=False):
    path = Path(path)
    if path.is_symlink() or path.exists() and not path.is_dir():
        raise ValueError(f"Output must be an ordinary directory: {path}")
    if path.exists() and any(child.name != ".launch.lock" or not allow_launch_lock for child in path.iterdir()):
        raise ValueError(f"Existing results in {path}; use --resume latest or choose a new --work-dir")


def build_plan(work_root, resume=None):
    work_root = Path(work_root).expanduser().absolute()

    def transition_source(phase):
        previous = PHASES[PHASES.index(phase) - 1]
        return work_root / previous / "milestones" / f"checkpoint-{PHASE_LIMITS[phase][0]}"

    if not resume:
        _empty_output(work_root, allow_launch_lock=True)
        return [Phase(name, *PHASE_LIMITS[name], source=transition_source(name) if index else None)
                for index, name in enumerate(PHASES)]
    checkpoint = latest_checkpoint(work_root) if resume == "latest" else Path(resume).expanduser().absolute()
    phase, step, _, _ = read_checkpoint(checkpoint)
    phase_root = (work_root / phase).resolve()
    if phase_root not in checkpoint.resolve().parents:
        raise ValueError(f"Resume checkpoint must belong to {phase_root}; choose its original --work-dir")
    phase_index = PHASES.index(phase)
    if resume != "latest":
        candidates = _checkpoint_candidates(work_root)
        if candidates and max(item[:2] for item in candidates) > (step, phase_index):
            raise ValueError("Historical resume would reuse later permanent milestones; use --resume latest")
    for later in PHASES[phase_index + 1:]:
        _empty_output(work_root / later)
    endpoint = PHASE_LIMITS[phase][1]
    plan = [Phase(phase, step, endpoint, resume=checkpoint)] if step < endpoint else []
    for index in range(phase_index + 1, len(PHASES)):
        name = PHASES[index]
        source = checkpoint if index == phase_index + 1 and step == endpoint else transition_source(name)
        plan.append(Phase(name, *PHASE_LIMITS[name], source=source))
    return plan


def parse_gpus(value):
    if not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:,(?:0|[1-9][0-9]*))?", value):
        raise ValueError("Choose one GPU or two distinct GPUs, e.g. --gpu 0 or --gpus 0,1")
    indices = value.split(",")
    if len(set(indices)) != len(indices):
        raise ValueError("GPU indices must be distinct")
    return indices


def phase_arguments(phase, *, config, work_root, gpus, pixel_detailer=None):
    world = len(gpus)
    args = ["--config", str(config), "--final-phase", phase.name,
            "--work-dir", str(Path(work_root) / phase.name), "--final-num-processes", str(world),
            "--batch-size", "8", "--gradient-accumulation-steps", str(2 // world),
            "--gpu", gpus[0], "--checkpoint-save-lock", str(Path(work_root) / ".checkpoint.lock")]
    if pixel_detailer is not None:
        if type(pixel_detailer) is not bool:
            raise ValueError("pixel_detailer override must be a boolean")
        args += ["--pixel-detailer", str(pixel_detailer).lower()]
    if phase.resume:
        args += ["--resume-from-checkpoint", str(phase.resume)]
    if phase.source:
        args += ["--final-source-checkpoint", str(phase.source)]
    return args


def command_for_phase(phase, *, config, work_root, gpus, python=None, pixel_detailer=None):
    command = [python or sys.executable, "-u"]
    if len(gpus) == 2:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    return command + [str(ROOT / "reflow_final_main.py"), *phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus, pixel_detailer=pixel_detailer)]


def validate_inputs(phase, *, config, work_root, gpus, future_source=False, pixel_detailer=None):
    # Imported only by preflight; model constructors are never called here.
    from reflow_final_main import merge_yaml_config
    args = merge_yaml_config(argv=phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus, pixel_detailer=pixel_detailer))
    for split in ("train", "test"):
        feeder = getattr(args, f"{split}_feeder_args")
        if not Path(feeder["dataroot"]).is_dir():
            raise ValueError(f"Missing {split} data root: {feeder['dataroot']}")
        listing = Path(feeder["listroot"])
        if not listing.is_file() or not any(line.strip() for line in listing.read_text().splitlines()):
            raise ValueError(f"Missing or empty {split} list: {listing}")
    checkpoint = phase.resume or phase.source
    if checkpoint and not future_source:
        saved_phase, step, metadata, state = read_checkpoint(checkpoint)
        if phase.source:
            expected_source = {"sar": ("eo", 60000), "full": ("sar", 90000)}.get(phase.name)
            if (saved_phase, step) != expected_source:
                raise ValueError("SAR/full transitions require the completed EO 60000/SAR 90000 checkpoint")
        if phase.resume and saved_phase != phase.name:
            raise ValueError("Native resume phase must match the checkpoint")
        if state.get("num_processes", 1) != len(gpus):
            raise ValueError("Preserve the saved GPU count on resume and phase transitions")
        from reflow_final_train import RECIPE_KEYS
        from reflow_final_schedule import BOUNDARIES, STAGE_NAMES, compatible_contract
        expected = {
            "version": CONTRACT_VERSION, "boundaries": list(BOUNDARIES), "stages": list(STAGE_NAMES),
            "dino_gan_profile": DINO_GAN_PROFILE,
            "one_step_loss_weights": dict(ONE_STEP_LOSS_WEIGHTS),
            "full_finetune_start_step": 90000,
            "mixed_t0_probability": MIXED_T0_PROBABILITY, "cosine_start_step": 100000,
            "cosine_end_step": 150000,
            "recipe": {key: getattr(args, key, None) for key in RECIPE_KEYS},
        }
        if not compatible_contract(metadata.get("final_curriculum"), expected,
                                   phase=saved_phase, global_step=step):
            saved_recipe = metadata.get("final_curriculum", {}).get("recipe", {})
            changed = [key for key in RECIPE_KEYS if saved_recipe.get(key) != expected["recipe"][key]]
            raise ValueError("Saved final curriculum differs from configuration: " +
                             (", ".join(changed) if changed else "schedule/version/GAN profile (require native PixRestore curriculum v3)"))
    return args


def parse_boolean(value):
    if value.lower() not in {"true", "false"}:
        raise argparse.ArgumentTypeError("use true or false")
    return value.lower() == "true"


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--gpu", help="one physical GPU index; default 0")
    device.add_argument("--gpus", help="two distinct physical GPU indices, e.g. 0,1")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_ROOT,
                        help="parent directory containing separate eo/, sar/ and full/ runs")
    parser.add_argument("--resume", help="latest or a native full-state checkpoint directory")
    parser.add_argument("--pixel-detailer", type=parse_boolean, default=None, metavar="{true,false}",
                        help="override the config's optional residual detailer for every phase; cannot change on resume")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="CPU preflight; no training or downloads")
    mode.add_argument("--dry-run", action="store_true", help="CPU preflight and exact child commands")
    return parser


def main(argv=None):
    options = get_parser().parse_args(argv)
    gpus = parse_gpus(options.gpus or options.gpu or "0")
    if options.gpu and len(gpus) != 1 or options.gpus and len(gpus) != 2:
        raise ValueError("--gpu selects one index; --gpus selects exactly two")
    config = options.config.expanduser().absolute()
    work_root = options.work_dir.expanduser().absolute()
    if not config.is_file():
        raise ValueError(f"Missing config: {config}")
    # Clear inherited distributed variables for both parent preflight and fresh
    # child launch. torchrun supplies new rank variables to its own children.
    environment = dict(os.environ)
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_CPU", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"):
        environment.pop(key, None)
        os.environ.pop(key, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus))
    plan = build_plan(work_root, options.resume)
    if not plan:
        print(f"Curriculum already complete at 150000: {work_root}", flush=True)
        return 0
    phase_args = None
    for index, phase in enumerate(plan):
        phase_args = validate_inputs(phase, config=config, work_root=work_root, gpus=gpus,
                        pixel_detailer=options.pixel_detailer,
                        future_source=index > 0 and phase.source is not None)
    print("EO: 0-20k FM+REPA; 20-40k +multilayer DINO/LPIPS; 40-60k +frozen-DINO GAN.")
    print("SAR: 60-70k FM+REPA; 70-80k +multilayer DINO/LPIPS; 80-90k +frozen-DINO GAN.")
    print(f"FULL fine-tuning: unfreeze EO at 90k; 90-100k P(t=0)={MIXED_T0_PROBABILITY:g} (10%); 100-150k t=0, cosine LR.")
    print("G loss weights: EO/SAR preserve their original coefficients; 90-150k FM=1, REPA=LPIPS=DINO=GAN=0.5. D coefficient=1.")
    print("GAN: same PixRestore SN/LeakyReLU heads and layer-summed soft-target BCE throughout; retain head/SN/Adam state across EO, SAR and full.")
    print("All generator branches train from 90k; DINO stays frozen. Total 150000 updates.")
    print("Pixel detailer: " + ("enabled from step zero; raw SAR + noisy OPT + timestep; no base RGB input."
                               if phase_args.pixel_detailer else "disabled; original RGB head."))
    print("Full test including FID/DISTS: every 10 epochs through 100k, every 2 epochs at 100-150k, plus stage ends; per-stage best DISTS; permanent full state every 10000.")
    print(f"GPUs {','.join(gpus)}; effective batch 16; output {work_root}", flush=True)
    for phase in plan:
        print(f"Planned {phase.name}: {phase.start}->{phase.end}", flush=True)
        if options.dry_run:
            print("CUDA_VISIBLE_DEVICES=" + shlex.quote(",".join(gpus)) + " " + shlex.join(command_for_phase(
                phase, config=config, work_root=work_root, gpus=gpus,
                pixel_detailer=options.pixel_detailer)), flush=True)
    if options.check or options.dry_run:
        return 0
    work_root.mkdir(parents=True, exist_ok=True)
    with (work_root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another curriculum launcher is using {work_root}") from exc
        # Recheck under the lock so simultaneous launch attempts cannot race.
        plan = build_plan(work_root, options.resume)
        for phase in plan:
            if not phase.resume:
                _empty_output(work_root / phase.name)
            validate_inputs(phase, config=config, work_root=work_root, gpus=gpus,
                            pixel_detailer=options.pixel_detailer)
            subprocess.run(command_for_phase(phase, config=config, work_root=work_root, gpus=gpus,
                                             pixel_detailer=options.pixel_detailer),
                           cwd=ROOT, env=environment, check=True)
            completed = latest_checkpoint(work_root)
            saved_phase, step, _, _ = read_checkpoint(completed)
            if saved_phase != phase.name or step != phase.end:
                raise ValueError(f"Child exited without a complete {phase.name} checkpoint at {phase.end}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"Final curriculum: {error}", file=sys.stderr)
        raise SystemExit(2)
