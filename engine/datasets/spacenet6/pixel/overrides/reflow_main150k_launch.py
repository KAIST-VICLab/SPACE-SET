"""Launch and resume the DINOv3-SAT EO60k / SAR60k / Euler2-30k experiment.

Preflight modes only read configuration, cached assets and checkpoint state.
Each phase runs in a separate process and retains its own training history.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

from preserve_reflow_checkpoint import _completed_step
from reflow_final_launch import _empty_output, parse_gpus
from reflow_main150k_ab_contract import (
    MARKER, PROFILE, PHASE_LIMITS, PHASE_BATCH_SIZES, PHASE_ACCUMULATION_STEPS,
    validate_ema_state,
)
from reflow_main150k_batch import batch_sizes_for_args, batch_sizes_from_contract

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_pit_dinosat_main150k.yaml"
PHASES = ("eo", "sar", "full")
C_MARKER = "main150k_phase_c"
MODEL_CONFIG = "reflow_pixel_model_config.json"


@dataclass(frozen=True)
class Phase:
    name: str
    start: int
    end: int
    resume: Path | None = None
    source: Path | None = None


def read_manifest(path):
    path = Path(path).expanduser().resolve()
    data = yaml.safe_load(path.read_text())
    if (not isinstance(data, dict) or data.get("version") != 2 or data.get("profile") != PROFILE
            or data.get("phase_limits") != {key: list(value) for key, value in PHASE_LIMITS.items()}
            or data.get("phase_batch_sizes") != PHASE_BATCH_SIZES
            or data.get("phase_accumulation_steps") != PHASE_ACCUMULATION_STEPS
            or data.get("num_processes") != 2):
        raise ValueError("Require the explicit EO60k/SAR60k/PhaseC30k two-GPU main experiment manifest")
    for key in ("ab_config", "phase_c_config"):
        value = Path(data[key]).expanduser()
        data[key] = (value if value.is_absolute() else path.parent / value).resolve()
        if not data[key].is_file():
            raise ValueError(f"Missing phase configuration: {data[key]}")
    data["manifest_path"] = path
    return data


def checkpoint_info(path):
    path = Path(path).expanduser().absolute()
    step = _completed_step(path)
    if step is None:
        raise ValueError(f"Incomplete full-state checkpoint: {path}")
    metadata = json.loads((path / MODEL_CONFIG).read_text())
    state = json.loads((path / "training_state.json").read_text())
    phase = metadata.get("final_phase")
    contract = metadata.get(MARKER)
    if (phase not in PHASES or not isinstance(contract, dict) or contract.get("profile") != PROFILE
            or phase == "full" and not isinstance(metadata.get(C_MARKER), dict)):
        raise ValueError(f"Only this native DINOv3-SAT main experiment may be resumed: {path}")
    if not PHASE_LIMITS[phase][0] <= step <= PHASE_LIMITS[phase][1]:
        raise ValueError(f"Phase and checkpoint update disagree: {phase}/{step}")
    saved_batch_sizes = batch_sizes_from_contract(contract)
    batch_size = saved_batch_sizes[phase]
    # Existing A/B runs used accumulation2. Their full optimizer-boundary
    # snapshots may resume with accumulation1 while keeping the microbatch cursor.
    allowed_accumulation = (2,) if phase == "full" else ((1, 2) if batch_size == 8 else (1,))
    if "spacenet6_appearance" in contract:
        from reflow_spacenet6_protocol import saved_space_accumulation
        allowed_accumulation = (saved_space_accumulation(contract)[phase],)
    if (tuple(state.get(key) for key in ("num_processes", "batch_size")) != (2, batch_size)
            or state.get("gradient_accumulation_steps") not in allowed_accumulation):
        raise ValueError(f"Native {phase} resume requires two ranks, batch{batch_size} "
                         f"and saved accumulation in {allowed_accumulation}")
    if phase == "full":
        if not metadata.get("ema_enabled"):
            raise ValueError("Phase C checkpoints must include their EMA history")
    else:
        status = validate_ema_state(metadata, state)
        if not status["legacy"] and status["pending"] and any(
                (path / name).exists() for name in ("ema.safetensors", "ema_state.json")):
            raise ValueError("A pre-GAN native checkpoint must not contain stale EMA files")
    return phase, step, metadata, state


def checkpoint_candidates(root):
    root = Path(root).expanduser().absolute()
    candidates = []
    for phase in PHASES:
        directory = root / phase
        paths = {directory / "latest", *directory.glob("checkpoint-*"),
                 *directory.glob("milestones/checkpoint-*"), directory / "best_fid", directory / "best_dists",
                 *directory.glob("best_fid/*"), *directory.glob("best_dists/*")}
        for path in sorted(paths):
            if _completed_step(path) is None:
                continue
            saved_phase, step, _, _ = checkpoint_info(path)
            if saved_phase != phase or directory.resolve() not in path.resolve().parents:
                raise ValueError(f"Checkpoint is stored outside its own phase: {path}")
            candidates.append((step, PHASES.index(phase), path.name == "latest", path))
    return candidates


def latest_checkpoint(root):
    candidates = checkpoint_candidates(root)
    if not candidates:
        raise ValueError(f"No complete main-experiment checkpoint under {root}")
    return max(candidates)[-1]


def build_plan(root, resume=None):
    root = Path(root).expanduser().absolute()

    def source_for(phase):
        previous = PHASES[PHASES.index(phase) - 1]
        return root / previous / "milestones" / f"checkpoint-{PHASE_LIMITS[phase][0]}"

    if resume is None:
        _empty_output(root, allow_launch_lock=True)
        return [Phase(name, *PHASE_LIMITS[name], source=source_for(name) if index else None)
                for index, name in enumerate(PHASES)]
    checkpoint = latest_checkpoint(root) if resume == "latest" else Path(resume).expanduser().absolute()
    phase, step, metadata, _ = checkpoint_info(checkpoint)
    if (root / phase).resolve() not in checkpoint.resolve().parents:
        raise ValueError("Resume within the original experiment output directory")
    index = PHASES.index(phase)
    candidates = checkpoint_candidates(root)
    if candidates and max(item[:2] for item in candidates) > (step, index):
        raise ValueError("Use --resume latest to preserve newer checkpoints and logs")
    for later in PHASES[index + 1:]:
        _empty_output(root / later)
    end = PHASE_LIMITS[phase][1]
    source = Path(metadata[C_MARKER]["source_checkpoint"]) if phase == "full" else None
    plan = [Phase(phase, step, end, resume=checkpoint, source=source)] if step < end else []
    for following in range(index + 1, len(PHASES)):
        name = PHASES[following]
        source = checkpoint if following == index + 1 and step == end else source_for(name)
        plan.append(Phase(name, *PHASE_LIMITS[name], source=source))
    return plan


def phase_config(manifest, phase):
    key = "phase_c_config" if phase == "full" else "ab_config"
    config = yaml.safe_load(Path(manifest[key]).read_text())
    config.update(manifest.get("phase_overrides", {}).get(phase, {}))
    config.update(batch_size=manifest["phase_batch_sizes"][phase],
                  gradient_accumulation_steps=manifest["phase_accumulation_steps"][phase])
    return config


def phase_arguments(phase, *, manifest, root):
    config_path = manifest["phase_c_config" if phase.name == "full" else "ab_config"]
    batch_size = manifest["phase_batch_sizes"][phase.name]
    accumulation = manifest["phase_accumulation_steps"][phase.name]
    arguments = ["--config", str(config_path), "--final-phase", phase.name,
                 "--work-dir", str(Path(root) / phase.name), "--gpu", "0",
                 "--final-num-processes", "2", "--batch-size", str(batch_size),
                 "--gradient-accumulation-steps", str(accumulation),
                 "--checkpoint-save-lock", str(Path(root) / ".checkpoint.lock")]
    for name, value in manifest.get("phase_overrides", {}).get(phase.name, {}).items():
        option = name.replace("_", "-")
        if isinstance(value, bool):
            arguments += ["--" + ("" if value else "no-") + option]
        else:
            encoded = json.dumps(value) if isinstance(value, (dict, list)) or value is None else str(value)
            arguments += ["--" + option, encoded]
    if phase.name == "full":
        if phase.source is None:
            raise ValueError("Phase C requires its completed Phase B teacher checkpoint")
        arguments += ["--source-checkpoint", str(phase.source), "--teacher-checkpoint", str(phase.source),
                      "--resume-from-checkpoint", str(phase.resume or phase.source)]
    else:
        if phase.resume:
            arguments += ["--resume-from-checkpoint", str(phase.resume)]
        if phase.source:
            arguments += ["--final-source-checkpoint", str(phase.source)]
        if phase.name == "sar":
            teacher = phase.source or Path(root) / "eo/milestones/checkpoint-60000"
            if phase.resume:
                _, _, metadata, _ = checkpoint_info(phase.resume)
                teacher = metadata.get("sar_dual_kd_teacher_checkpoint")
                if not teacher:
                    raise ValueError("SAR resume checkpoint must identify its original KD teacher")
            arguments += ["--main-kd-teacher-checkpoint", str(teacher)]
    return arguments


def command_for_phase(phase, *, manifest, root, python=None):
    script = "reflow_main150k_phase_c_train.py" if phase.name == "full" else "reflow_main150k_ab_main.py"
    return [python or sys.executable, "-u", "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2",
            str(ROOT / script), *phase_arguments(phase, manifest=manifest, root=root)]


def validate_assets(manifest):
    """Require cached official weights; preflight never downloads or builds a model."""
    from huggingface_hub import try_to_load_from_cache
    snapshot = Path(manifest["dino_local_snapshot"])
    for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
        if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0:
            raise ValueError(f"Missing local DINOv3-SAT asset: {snapshot / name}")
    model = json.loads((snapshot / "config.json").read_text())
    if (model.get("hidden_size"), model.get("num_hidden_layers"), model.get("patch_size")) != (1024, 24, 16):
        raise ValueError("DINOv3-SAT must be the ViT-L/16 model with1024-wide features")
    for phase in ("eo", "sar", "full"):
        data = phase_config(manifest, phase)
        if (data["repa_model_name_or_path"] != str(snapshot)
                or data["pixelgen_dino_model_name_or_path"] != str(snapshot)):
            raise ValueError("Both phase configs must use the same cached SAT model for every DINO loss")
    ab = phase_config(manifest, "eo")
    for model_key, folder_key, revision_key in (
        ("reflow_model_name_or_path", "reflow_subfolder", "reflow_revision"),
        ("sar_vae_model_name_or_path", "sar_vae_subfolder", "sar_vae_revision"),
    ):
        for filename in ("config.json", "diffusion_pytorch_model.safetensors"):
            model_path = Path(ab[model_key])
            cached = (str(model_path / ab[folder_key] / filename) if model_path.is_dir()
                      else try_to_load_from_cache(ab[model_key], f"{ab[folder_key]}/{filename}", revision=ab[revision_key]))
            if not isinstance(cached, str) or not Path(cached).is_file():
                raise ValueError(f"Missing cached public ReFlowSET asset: {ab[folder_key]}/{filename}")


def validate_phase(phase, *, manifest, root, future_source=False):
    arguments = phase_arguments(phase, manifest=manifest, root=root)
    checkpoint = phase.resume or phase.source
    if checkpoint is not None and not future_source:
        _, _, metadata, _ = checkpoint_info(checkpoint)
        if batch_sizes_from_contract(metadata[MARKER]) != manifest["phase_batch_sizes"]:
            raise ValueError("Checkpoint batch policy differs from the requested experiment; "
                             "use the original effective batch or a fresh output directory")
    if phase.name == "full":
        from reflow_main150k_phase_c_train import parse_training_args, make_contract, validate_native_checkpoint, validate_phase_b_source
        args = parse_training_args(arguments)
        if not future_source:
            if phase.resume:
                validate_native_checkpoint(phase.resume, make_contract(args))
            else:
                validate_phase_b_source(phase.source)
    else:
        from reflow_main150k_ab_main import merge_yaml_config
        from reflow_main150k_ab_contract import build_contract, validate_source
        args = merge_yaml_config(argv=arguments)
        checkpoint = phase.resume or phase.source
        if checkpoint is not None and not future_source:
            _, _, metadata, state = checkpoint_info(checkpoint)
            validate_source(metadata, state, build_contract(args), phase=phase.name,
                            transition=phase.source is not None,
                            allow_ept_power2_fork=getattr(args, "ept_allow_power2_fork", False))
    if (args.batch_size, args.gradient_accumulation_steps, args.final_num_processes) != (
            manifest["phase_batch_sizes"][phase.name], manifest["phase_accumulation_steps"][phase.name], 2):
        raise ValueError("Parsed batch/accumulation must match the requested phase manifest")
    if batch_sizes_for_args(args) != manifest["phase_batch_sizes"]:
        raise ValueError("Phase batch policy differs from the selected dataset")
    for split in ("train", "test"):
        feeder = getattr(args, split + "_feeder_args")
        listing = Path(feeder["listroot"])
        if not Path(feeder["dataroot"]).is_dir() or not listing.is_file() or not listing.read_text().strip():
            raise ValueError(f"Missing {split} dataset or sample list")
    return args


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--resume", help="latest or a native checkpoint from this same output root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    return parser


def main(argv=None):
    options = get_parser().parse_args(argv)
    manifest = read_manifest(options.config)
    return run_experiment(options, manifest)


def run_experiment(options, manifest):
    """Run the same curriculum with resolved, server-local dataset/model paths."""
    root = (options.work_dir or Path(manifest["work_dir"])).expanduser().absolute()
    gpus = parse_gpus(options.gpus)
    if len(gpus) != 2:
        raise ValueError("Main experiment uses exactly two GPUs")
    environment = dict(os.environ)
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_CPU", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"):
        environment.pop(key, None)
        os.environ.pop(key, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus))
    validate_assets(manifest)
    plan = build_plan(root, options.resume)
    for index, phase in enumerate(plan):
        validate_phase(phase, manifest=manifest, root=root, future_source=index > 0 and phase.source is not None)
    print("DINOv3-SAT main experiment: EO0-60k + SAR60-120k + two-step adaptation120-150k.", flush=True)
    if manifest.get("dataset_description"):
        print(manifest["dataset_description"], flush=True)
    print("EO/SAR stages:20k each; stage1logit-normal(-0.8,0.8), stages2/3uniform; perceptual VAPA and t>=0.3 gates.", flush=True)
    print("Phase A: remove EO VAE encoder/decoder; frozen original SAR VAE+condition branch. Public ReFlowSET initialization.", flush=True)
    print("Phase B: copy EO pixel adapter to SAR, retain the Phase A SAR dual tower; freeze EO-LPA, train SAR-LPA+shared/time/PiT; full-dual semantic KD from Phase A EMA.", flush=True)
    print("Phase A/B GAN: unconditional EO-only DINO heads, real GT; G/D weights0.05/1, D WD0.01; constant G/D LR5e-5 in every stage. Generator SAR conditioning and semantic KD are retained.", flush=True)
    print("Phase C: same GT/teacher no-REL objective, inherited gradient0.1, both LPA/dual towers train; REPA projector frozen.", flush=True)
    print("Phase C unconditional GAN: G/D weights0.6, D WD0.01; constant LR5e-5. Phase B EMA teacher Euler4 CFG6NFE -> studentEuler2 lastCFG1.5/3NFE.", flush=True)
    print("Discriminator weights, spectral-norm buffers and Adam history continue A -> B -> C; constant LR5e-5 and WD0.01 throughout, without resetting moments.", flush=True)
    ab_batch, c_batch = manifest["phase_batch_sizes"]["eo"], manifest["phase_batch_sizes"]["full"]
    effective_batch = ab_batch * manifest["phase_accumulation_steps"]["eo"] * 2
    print(f"Effective batch{effective_batch} throughout: A/B two GPUs x batch{ab_batch} x accumulation1; "
          f"C two GPUs x batch{c_batch} x accumulation2.", flush=True)
    print("EMA0.999: A/B stages I/II have no EMA and validate raw; initialize from current raw at EO40000/SAR100000 when GAN starts. Phase C uses EMA from120000. BF16, PiT/perceptual checkpointing ON.", flush=True)
    print(f"DINOv3-SAT: {manifest['dino_local_snapshot']}", flush=True)
    print(f"Output and TensorBoard histories: {root}/{{eo,sar,full}}", flush=True)
    for phase in plan:
        print(f"Planned {phase.name}: {phase.start}->{phase.end}; resume={phase.resume}; source={phase.source}", flush=True)
        if options.dry_run:
            print("CUDA_VISIBLE_DEVICES=" + shlex.quote(",".join(gpus)) + " " + shlex.join(
                command_for_phase(phase, manifest=manifest, root=root)), flush=True)
    if options.check or options.dry_run:
        print("Read-only CPU preflight complete; no models, GPUs or training were started.", flush=True)
        return 0
    if not plan:
        print("This main experiment has already completed150000 updates.", flush=True)
        return 0
    from reflow_final_pit_launch import require_free_gpus
    require_free_gpus(gpus)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another launcher is already using {root}") from error
        for phase in build_plan(root, options.resume):
            if not phase.resume:
                _empty_output(root / phase.name)
            validate_phase(phase, manifest=manifest, root=root)
            subprocess.run(command_for_phase(phase, manifest=manifest, root=root), cwd=ROOT, env=environment, check=True)
            completed = root / phase.name / "milestones" / f"checkpoint-{phase.end}"
            if checkpoint_info(completed)[:2] != (phase.name, phase.end):
                raise ValueError(f"Training exited without a complete {phase.name} milestone at{phase.end}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"DINOv3-SAT main150k: {error}", file=sys.stderr)
        raise SystemExit(2)
