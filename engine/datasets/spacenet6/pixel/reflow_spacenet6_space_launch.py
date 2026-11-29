"""Launch one SPACE-SET phase on the SpaceNet6 translation split."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from preserve_reflow_checkpoint import _completed_step
from reflow_final_launch import parse_gpus
import reflow_main150k_launch as native
from reflow_spacenet6_protocol import (
    ACCUMULATION, BATCH, FEEDER, GEOSET_COUNTS, GEOSET_FEEDER, GEOSET_SPLIT_HASHES,
    UPDATE_LIMITS, space_batch_contract)

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "work_dir"
SPLITS = ROOT / "data/SpaceNet_split"
GEOSET_ROOT = ROOT.parent / "dataset/GeoSET"
GEOSET_SPLITS = GEOSET_ROOT / "source-59c965b0bbcdad00ec46cdf871fe998d6c4b30ec/splits/spacenet6"
NAMES = {"ept": "eo", "spa": "sar", "lfa": "full"}
PRECEDING = {"sar": "eo", "full": "sar"}


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--phase", choices=NAMES, required=True)
    parser.add_argument("--protocol", choices=("geoset256",), default="geoset256")
    parser.add_argument("--effective-batch", type=int, choices=(16, 64), default=16,
                        help="Total examples per optimizer update; batch64 is supported on GeoSET256")
    parser.add_argument("--microbatch", type=int, choices=(32,),
                        help="Use 32 samples per GPU and accumulation 1 in every GeoSET256 batch64 phase")
    parser.add_argument("--qxs-profile", action="store_true",
                        help="Use the completed QXS EPT/SPA/LFA training settings on GeoSET256 batch64")
    parser.add_argument("--lfa-checkpointing", choices=("eo", "full"), default="eo",
                        help="LFA student activation checkpointing: EO dual towers, or all backbone blocks on microbatch32")
    parser.add_argument("--work-dir", type=Path, help="A separate root for all three phases of this protocol")
    parser.add_argument("--reflow-model", type=Path, required=True,
                        help="Local SpaceNet6 baseline export containing transformer/, vae/, scheduler/")
    parser.add_argument("--data-root", type=Path, help="For geoset256: the directory containing chips/")
    parser.add_argument("--split-root", type=Path, help="Directory containing the protocol's official split lists")
    parser.add_argument("--gpus", default="0,1")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Parse the recipe and report pending inputs")
    mode.add_argument("--run", action="store_true", help="Automatically resume and finish the phase and evaluation")
    return parser


def resolve_paths(options):
    geoset = options.protocol == "geoset256"
    if options.effective_batch == 64 and not geoset:
        raise ValueError("SPACE-SET batch64 requires --protocol geoset256")
    if options.microbatch is not None and options.effective_batch != 64:
        raise ValueError("--microbatch 32 requires --effective-batch 64")
    if options.lfa_checkpointing == "full" and options.microbatch != 32:
        raise ValueError("--lfa-checkpointing full requires --microbatch 32")
    if options.work_dir is None:
        run_name = "spacenet6_geoset256_170k" if geoset else "spacenet6_170k"
        if options.effective_batch == 64:
            run_name = "spacenet6_geoset256_bs64_170k"
        if options.qxs_profile:
            run_name = "spacenet6_geoset256_bs64_qxs_170k"
        elif options.microbatch == 32:
            run_name = "spacenet6_geoset256_bs64_micro32_170k"
        options.work_dir = RUNS / run_name / "space_set"
    profile_file = options.work_dir / "training_profile.json"
    if options.qxs_profile and (options.microbatch is not None or options.lfa_checkpointing != "eo"):
        raise ValueError("--qxs-profile selects both the per-phase microbatch and LFA checkpointing")
    if profile_file.exists():
        if json.loads(profile_file.read_text()) != {"profile": "qxs"}:
            raise ValueError(f"Unknown training profile in {profile_file}")
        # A running ReFlowSET pipeline assembled its phase arguments before the
        # user selected QXS. Its queued phase workers pick up that decision here.
        options.qxs_profile = True
        options.microbatch = None
        options.lfa_checkpointing = "eo"
    if options.qxs_profile and (not geoset or options.effective_batch != 64):
        raise ValueError("The QXS profile requires GeoSET256 and effective batch 64")
    if options.data_root is None:
        options.data_root = GEOSET_ROOT / "spacenet6" if geoset else ROOT.parent / "dataset/SpaceNet6"
    if options.split_root is None:
        options.split_root = GEOSET_SPLITS if geoset else SPLITS


def build_manifest(options):
    from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT
    from reflow_sare import GEOSET_GAMMA_L16_L8_VARIANT
    resolve_paths(options)
    manifest = native.read_manifest(native.DEFAULT_CONFIG)
    model = str(options.reflow_model.expanduser().resolve())
    snapshot = manifest["dino_local_snapshot"]
    geoset = options.protocol == "geoset256"
    size, source_size = (256, 256) if geoset else (512, 900)
    feeder = GEOSET_FEEDER if geoset else FEEDER
    batch_contract = space_batch_contract(options.effective_batch, feeder, options.microbatch,
                                          qxs_profile=options.qxs_profile)
    split_root = options.split_root.expanduser().resolve()
    pattern = "{}.txt" if geoset else "{}_eo_list_080.txt"
    data = dict(dataroot=str(options.data_root.expanduser().resolve()), load_size=source_size, crop_size=size)
    common = dict(
        spacenet6_space_set=True, spacenet6_effective_batch=options.effective_batch,
        train_feeder=feeder, test_feeder=feeder,
        train_feeder_args=dict(data, listroot=str(split_root / pattern.format("train")),
                               hflip=True, vflip=True, rot=True, seeded_augmentation=True,
                               uniform_dihedral=True, stateless_augmentation_seed=2025),
        test_feeder_args=dict(data, listroot=str(split_root / pattern.format("test")), deterministic_crop=True),
        sarmae_input_size=size, repa_input_size=size,
        reflow_model_name_or_path=model, reflow_subfolder="transformer", reflow_revision=None,
        repa_model_name_or_path=snapshot, repa_revision=None,
        pixelgen_dino_model_name_or_path=snapshot, pixelgen_dino_revision=None,
    )
    if options.microbatch is not None:
        common["spacenet6_microbatch"] = options.microbatch
    if options.qxs_profile:
        common["spacenet6_qxs_profile"] = True
    ab = dict(common, sar_vae_input_size=size, sar_vae_model_name_or_path=model,
              sar_vae_subfolder="vae", sar_vae_revision=None)
    augmentation = dict(sar_speckle=True, sar_speckle_experiment=GEOSET_GAMMA_L16_L8_VARIANT,
                        sar_speckle_seed=20261029)
    spa = dict(ab, **augmentation, sar_speckle_mode="sare", main_kd_ablation="on",
               main_kd_teacher_weights="ema", main_kd_weight=1., main_kd_warmup_steps=1000,
               sar_pixel_skip=True, pit_cdiff_rf=True, pit_cdiff_rf_variant=PIT_CDIFF_RF_BETA1_VARIANT,
               main_joint_eo=True, main_eo_gradient_checkpointing=True,
               main_eo_gradient_checkpointing_start_step=100000)
    full = dict(common, **augmentation, eo_stream_gradient_checkpointing=True, eval_update_interval=10000)
    if options.lfa_checkpointing == "full":
        full.update(gradient_checkpointing=True, eo_stream_gradient_checkpointing=False)
    manifest.update(work_dir=str(options.work_dir.resolve()),
                    phase_batch_sizes=dict(BATCH if batch_contract is None else batch_contract["phase_microbatch"]),
                    phase_accumulation_steps=dict(ACCUMULATION if batch_contract is None else batch_contract["phase_accumulation"]),
                    phase_overrides={"eo": ab, "sar": spa, "full": full})
    return manifest


def build_plan(root, stage):
    name = NAMES[stage]
    start, end = UPDATE_LIMITS[stage]
    directory = root / name
    source = root / PRECEDING[name] / "milestones" / f"checkpoint-{start}" if name in PRECEDING else None
    paths = {directory / "latest", *directory.glob("checkpoint-*"), *directory.glob("milestones/checkpoint-*"),
             directory / "best_fid", directory / "best_dists", *directory.glob("best_fid/*"),
             *directory.glob("best_dists/*")}
    candidates = []
    for path in paths:
        step = _completed_step(path)
        if step is not None:
            if directory not in path.resolve().parents or not start <= step <= end:
                raise ValueError(f"Checkpoint outside the requested phase: {path}")
            candidates.append((step, path.name == "latest", path))
    if not candidates:
        return native.Phase(name, start, end, source=source)
    step, _, resume = max(candidates)
    return native.Phase(name, step, end, source=source if name == "full" else None, resume=resume)


def validate_geoset_baseline(export, effective_batch=16, microbatch=None):
    run = json.loads((export.parent / "run.json").read_text())
    config = run["config"]
    if (export.name != "step_0040000" or config["data"].get("path_rule") != "geoset_spacenet6"
            or config["data"].get("resolution") != 256 or config["train"].get("steps") != 40000
            or run.get("splits_sha256") != GEOSET_SPLIT_HASHES
            or run.get("data_recipe") != "geoset_official_png256_PIL_L_repeated3_EO_RGB_paired_D4_v1"):
        raise ValueError("GeoSET256 stages require the matched 40000-update GeoSET256 ReFlowSET baseline")
    required_baseline_batch = 64 if effective_batch == 64 else 32
    if config["train"].get("global_batch_size") != required_baseline_batch:
        raise ValueError(f"GeoSET256 SPACE batch{effective_batch} requires the batch{required_baseline_batch} baseline")
    if microbatch == 32 and config["train"].get("micro_batch_size") != 32:
        raise ValueError("GeoSET256 SPACE microbatch32 requires the physical microbatch32 ReFlowSET baseline")


def audit_inputs(options, manifest):
    if options.protocol == "geoset256":
        from feeders.feeder import GeoSetSpaceNetFeeder
        from PIL import Image
        missing = 0
        total = 2 * sum(GEOSET_COUNTS.values())
        for split, expected in GEOSET_COUNTS.items():
            listing = options.split_root / f"{split}.txt"
            if hashlib.sha256(listing.read_bytes()).hexdigest() != GEOSET_SPLIT_HASHES[split]:
                raise ValueError(f"GeoSET requires the released ordered {split} list at {listing}")
            dataset = GeoSetSpaceNetFeeder(str(options.data_root), str(listing))
            if len(dataset) != expected:
                raise ValueError(f"Expected {expected} official {split} pairs")
            for path in (*dataset.sar_paths, *dataset.eo_paths):
                if not path.is_file():
                    missing += 1
                    continue
                with Image.open(path) as chip:
                    if chip.format != "PNG" or chip.mode != "RGB" or chip.size != (256, 256):
                        raise ValueError(f"Invalid GeoSET RGB 256x256 chip {path}")
    pending = [f"{missing} of {total} paired dataset files"] if missing else []
    export = options.reflow_model
    if export.exists():
        if options.protocol == "geoset256":
            validate_geoset_baseline(export, options.effective_batch, 32 if options.qxs_profile else options.microbatch)
        for name in ("model_index.json", "scheduler/scheduler_config.json"):
            if not (export / name).is_file():
                raise ValueError(f"Incomplete local baseline export: {export / name}")
        native.validate_assets(manifest)
    else:
        pending.append(f"baseline export {export}")
    return pending


def phase_args(phase, manifest, root):
    raw = native.phase_arguments(phase, manifest=manifest, root=root)
    if phase.name == "full":
        from reflow_qxs_ufm_2step_train import parse_training_args
        return parse_training_args(raw), raw
    from reflow_main150k_ab_main import merge_yaml_config
    if phase.name == "sar" and phase.source:
        raw.append("--sar-speckle-allow-baseline-source")
    return merge_yaml_config(argv=raw), raw


def validate_phase(phase, args, root):
    from reflow_main150k_ab_contract import validate_checkpoint
    from reflow_main150k_sare_state import validate_sare_checkpoint
    from reflow_spacenet6_protocol import appearance_for_profile
    if phase.source and _completed_step(phase.source) is None:
        if phase.source.exists():
            raise ValueError(f"Incomplete predecessor checkpoint: {phase.source}")
        return [f"predecessor {phase.source}"]
    if phase.name == "full":
        from reflow_qxs_ufm_2step_train import (
            make_contract, validate_native_checkpoint, validate_phase_b_source, validate_source_recipe)
        metadata, _ = validate_phase_b_source(phase.source)
        validate_source_recipe(args, metadata)
        if phase.resume:
            validate_native_checkpoint(phase.resume, make_contract(args))
    elif phase.source or phase.resume:
        checkpoint = phase.resume or phase.source
        name, step, metadata, _ = native.checkpoint_info(checkpoint)
        expected = PRECEDING[phase.name] if phase.source else phase.name
        appearance = appearance_for_profile(args.spacenet6_qxs_profile)
        if (name != expected or metadata[native.MARKER].get("spacenet6_appearance") != appearance
                or phase.source and step != phase.start):
            raise ValueError(f"Expected the matching SpaceNet6 {expected} checkpoint: {checkpoint}")
        validate_checkpoint(checkpoint, args, transition=phase.source is not None)
        if name == "sar":
            validate_sare_checkpoint(checkpoint, args.sar_speckle_seed, num_processes=2,
                                     variant=args.sar_speckle_experiment)
            teacher = root / "eo/milestones/checkpoint-60000"
            if Path(args.main_kd_teacher_checkpoint).resolve() != teacher or _completed_step(teacher) != 60000:
                raise ValueError(f"SPA requires its original EPT teacher {teacher}")
    return []


def terminal_report(root, stage, protocol="legacy512"):
    from reflow_spacenet6_terminal_eval import validate_terminal_report
    name, step = NAMES[stage], UPDATE_LIMITS[stage][1]
    directory = root / name
    checkpoint = directory / "milestones" / f"checkpoint-{step}"
    if _completed_step(checkpoint) != step:
        raise ValueError(f"Missing completed milestone {checkpoint}")
    return validate_terminal_report(directory, step, protocol)


def run_phase(options, root, gpus):
    manifest = build_manifest(options)
    phase = build_plan(root, options.phase)
    args, raw = phase_args(phase, manifest, root)
    pending = audit_inputs(options, manifest) + validate_phase(phase, args, root)
    profile = " QXS" if options.qxs_profile else ""
    print(f"SpaceNet6 {options.protocol}{profile} {options.phase}: {phase.start}->{phase.end}, "
          f"{manifest['phase_batch_sizes'][phase.name]} per GPU x 2 "
          f"x {manifest['phase_accumulation_steps'][phase.name]} accumulation, output {args.work_dir}.", flush=True)
    if pending:
        print("Pending: " + ", ".join(pending), flush=True)
        if options.run:
            raise ValueError("Training requires all plan inputs")
    if not options.run:
        return
    if phase.start == phase.end:
        milestone = root / phase.name / "milestones" / f"checkpoint-{phase.end}"
        if not milestone.exists():
            from preserve_reflow_checkpoint import archive_checkpoint
            from reflow_checkpoint_storage import checkpoint_save_lock
            with checkpoint_save_lock(args.checkpoint_save_lock):
                archive_checkpoint(root / phase.name, phase.end, source_directory=phase.resume)
        try:
            terminal_report(root, options.phase, options.protocol)
        except (ValueError, OSError):
            print("Restoring terminal checkpoint for validation.", flush=True)
        else:
            return
    script = "reflow_qxs_ufm_2step_train.py" if phase.name == "full" else "reflow_main150k_ab_main.py"
    prefix = [sys.executable, "-u", "-m", "torch.distributed.run", "--standalone",
              "--nproc_per_node=2", str(ROOT / script)]
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus))
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_CPU", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"):
        env.pop(key, None)
    while True:
        subprocess.run([*prefix, *raw], cwd=ROOT, env=env, check=True)
        finished = build_plan(root, options.phase)
        args, raw = phase_args(finished, manifest, root)
        if validate_phase(finished, args, root):
            raise ValueError("Completed phase has a missing predecessor")
        if finished.start == phase.end:
            break
        boundary = {"sar": 100002, "full": 120002}.get(phase.name)
        if finished.start != boundary or not phase.start < finished.start:
            raise ValueError(f"Worker exited before completing {phase.end}")
        for rank in range(2):
            report = root / phase.name / "boundary_smoke" / f"{boundary}-rank{rank}.json"
            if not report.is_file():
                raise ValueError(f"Missing optimizer-boundary memory record {report}")
        print(f"Restoring full {phase.name} state at {boundary} for remaining optimizer updates.", flush=True)
        phase = finished
    terminal_report(root, options.phase, options.protocol)


def main(argv=None):
    options = get_parser().parse_args(argv)
    resolve_paths(options)
    gpus = parse_gpus(options.gpus)
    if len(gpus) != 2:
        raise ValueError("SpaceNet6 training requires two GPU ranks")
    root = options.work_dir.expanduser().resolve()
    if options.run:
        root.mkdir(parents=True, exist_ok=True)
        with (root / ".space-set-launch.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_phase(options, root, gpus)
    else:
        run_phase(options, root, gpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
