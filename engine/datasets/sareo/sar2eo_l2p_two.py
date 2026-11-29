"""Train SAR-EO connected Euler two-step LFA from SPA update 120000 to 130000."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

from sar2eo_l2p_ab import (FEEDER, PixelCheckpointingMixin, add_pixel_checkpointing_argument,
                           add_world_size_argument, batch_policy, complete_update_loader,
                           geometry_policy, pixel_checkpointing_mode, resolve_pixel_batch, stage_lock, use_native_sources,
                           verify_pixel_checkpointing)

START, END = 120_000, 130_000
MARKER = "sar2eo_ufm_2step_phase_c"
REVISION = "sar2eo_ufm_2step_gamma16_8_v1"


def source_directory(options):
    return options.run_dir.resolve() / "spa/milestones/checkpoint-120000"


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_world_size_argument(parser)
    add_pixel_checkpointing_argument(parser)
    for name in ("root", "train-list", "eval-list", "run-dir", "reflow", "dino-sat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accum", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-updates", type=int, help="Maximum additional optimizer updates")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-config", action="store_true", help="Resolve native options on CPU")
    return parser


def validate_sar2eo_spa(source, args, world):
    required = ["model.safetensors", "ema.safetensors", "optimizer.bin",
                "model_1.safetensors", "optimizer_1.bin", "ema_state.json"]
    required += [f"random_states_{i}.pkl" for i in range(world)]
    required += [f"sare_rng_state_{i}.pt" for i in range(world)]
    for name in required:
        path = source / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Incomplete SPA B120k checkpoint, missing {path}")
    state = json.loads((source / "training_state.json").read_text())
    metadata = json.loads((source / "reflow_pixel_model_config.json").read_text())
    if (metadata.get("sar2eo_stage") != "spa" or metadata.get("final_phase") != "sar"
            or state.get("global_step") != START
            or state.get("num_processes") != world):
        raise ValueError("Expected the completed SAR2EO SPA B120k checkpoint with matching world size")
    curriculum = metadata["main150k_curriculum"]
    expected = curriculum["sar2eo_training"]
    if (expected["train_manifest_sha256"] != hashlib.sha256(args.train_list.read_bytes()).hexdigest()
            or expected["monitor_manifest_sha256"] != hashlib.sha256(args.eval_list.read_bytes()).hexdigest()):
        raise ValueError("Phase B and C manifests have different contents")
    recipe = curriculum["recipe"]
    if (Path(recipe["reflow_model_name_or_path"]).resolve() != args.reflow.resolve()
            or Path(recipe["repa_model_name_or_path"]).resolve() != args.dino_sat.resolve()):
        raise ValueError("Phase B and C ReFlowSET or DINO source differs")
    for split, manifest in (("train", args.train_list), ("test", args.eval_list)):
        feeder = recipe[f"{split}_feeder_args"]
        if (recipe[f"{split}_feeder"] != "sar2eo_data.Sar2eoFeeder"
                or Path(feeder["dataroot"]).resolve() != args.root.resolve()
                or Path(feeder["listroot"]).resolve() != manifest.resolve()):
            raise ValueError(f"Phase B {split} SAR2EO feeder/data differs from C")
    ema = json.loads((source / "ema_state.json").read_text())
    if ema["decay"] != .999 or ema["start_step"] + ema["num_updates"] != START:
        raise ValueError("Phase B EMA does not cover update 120000")
    return metadata


def validate_source(checkpoint, options):
    import reflow_qxs_ufm_2step_train as native

    path = Path(checkpoint).resolve()
    if path != source_directory(options):
        raise ValueError(f"Two-step LFA requires this run's own SPA milestone: {path}")
    world = options.world_size
    metadata = validate_sar2eo_spa(path, options, world)
    state = json.loads((path / "training_state.json").read_text())
    curriculum = metadata["main150k_curriculum"]
    recipe = curriculum["sar2eo_training"]
    if (curriculum["profile"] != "sar2eo_ept_spa_lfa_v1" or recipe["dataset"] != "GeoSET-SAR2EO"
            or recipe["num_processes"] != world
            or state["batch_size"] * state["gradient_accumulation_steps"] * world != 64):
        raise ValueError(f"SPA must use the SAR-EO effective batch 64 recipe with {world} ranks")
    backbone = metadata["reflow_backbone_config"]
    if (metadata["architecture"] != "PiTSARModel" or metadata["prediction_type"] != "x0"
            or metadata["output_head"] != "pit" or metadata.get("weights_variant", "raw") != "raw"
            or metadata["flow_time_convention"] != "unscaled"
            or metadata["pit_cdiff_rf"] != native.pit_cdiff_rf_config(variant=native.PIT_CDIFF_RF_BETA1_VARIANT)
            or backbone["pit_cdiff_rf_config"] != metadata["pit_cdiff_rf"]
            or backbone["sar_pixel_skip_config"] != native.sar_pixel_skip_config()
            or backbone["train_eo"] is not True or backbone["eo_learning_rate_scale"] != 1.
            or backbone["train_repa_projector"] is not True):
        raise ValueError("SPA must contain the trained joint-EO beta1/no-half PiT and SAR detail branch")
    if (metadata["patchgan_discriminator_type"] != "dino_multilayer"
            or metadata.get("patchgan_condition_source") is not None
            or curriculum["ab_gan"]["input"] != "eo_only"):
        raise ValueError("SPA must provide the trained unconditional DINO discriminator")
    native._require_checkpoint_files(path, state)
    native.validate_sare_checkpoint(path, metadata["sar_speckle"]["seed"], num_processes=world,
                                    variant=native.GEOSET_GAMMA_L16_L8_VARIANT)
    native.legacy.validate_ema_state(metadata, state)
    ema = json.loads((path / "ema_state.json").read_text())
    if (metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999
            or metadata.get("ema_start_step") != ema["start_step"]
            or metadata.get("ema_num_updates") != ema["num_updates"]):
        raise ValueError("SPA's EMA metadata must match the frozen 120000-update teacher")
    return metadata, state


@contextmanager
def sar2eo_policy(options):
    """Bind data/clock contracts in this worker, retaining the native trainer and its loss."""
    import reflow_qxs_ufm_2step_state as gamma
    import reflow_qxs_ufm_2step_train as native

    @lru_cache(maxsize=1)
    def source(checkpoint):
        return validate_source(checkpoint, options)

    previous = (native.validate_phase_b_source, native.MARKER, native.REVISION,
                native.END_STEP, native.legacy.END_STEP, gamma.END_STEP)
    try:
        native.validate_phase_b_source, native.MARKER, native.REVISION = source, MARKER, REVISION
        # The native Gamma end is an activity cutoff, not a strength ramp.
        native.END_STEP = native.legacy.END_STEP = gamma.END_STEP = END
        yield
    finally:
        (native.validate_phase_b_source, native.MARKER, native.REVISION,
         native.END_STEP, native.legacy.END_STEP, gamma.END_STEP) = previous


def resolve_args(options, native_root):
    import reflow_qxs_ufm_2step_train as native
    from reflow_pixel_main import merge_yaml_config
    import yaml

    resolve_pixel_batch(options, "two-step")
    base = yaml.safe_load((native_root / "configs/sar2opt_pit_dinosat_main150k_phase_c.yaml").read_text())
    data = {"dataroot": str(options.root.resolve()), "load_size": 256, "crop_size": 256}
    source = str(source_directory(options))
    reflow, dino = str(options.reflow.resolve()), str(options.dino_sat.resolve())
    parser = native.get_parser()
    parser.set_defaults(**{
        **base, **native.PHASE_C_OPTIONS, "config": None,
        "train_feeder": FEEDER, "test_feeder": FEEDER,
        "train_feeder_args": {**data, "listroot": str(options.train_list.resolve()), "train": True,
                              "hflip": True, "vflip": True, "rot": True, "seeded_augmentation": True,
                              "seed": 2025},
        "test_feeder_args": {**data, "listroot": str(options.eval_list.resolve()), "train": False},
        "reflow_model_name_or_path": reflow, "sar_vae_model_name_or_path": reflow,
        "reflow_subfolder": "transformer", "sar_vae_subfolder": "vae",
        "reflow_revision": None, "sar_vae_revision": None,
        "repa_model_name_or_path": dino, "pixelgen_dino_model_name_or_path": dino,
        "repa_revision": None, "pixelgen_dino_revision": None,
        "repa_input_size": 256, "sar_vae_input_size": 256, "sarmae_input_size": 256,
        "work_dir": str(options.run_dir.resolve() / "two_step"), "source_checkpoint": source,
        "teacher_checkpoint": source, "resume_from_checkpoint": source, "num_worker": options.workers,
        "final_num_processes": options.world_size, "batch_size": options.batch_size,
        "gradient_accumulation_steps": options.accum, "num_iter": END, "lr_scheduler_num_steps": END,
    })
    previous = sys.argv
    try:
        sys.argv = previous[:1]
        args = merge_yaml_config(parser)
    finally:
        sys.argv = previous
    args.checkpoint_milestone_steps = []
    args.resume_source_num_processes = args.resume_target_num_processes = options.world_size
    args.sar2eo_pixel_checkpointing = pixel_checkpointing_mode(options)
    batch_policy(args)
    geometry_policy(args)
    return args


def select_resume(args, resume):
    import reflow_qxs_ufm_2step_train as native

    directory = Path(args.work_dir)
    if directory.is_symlink() or directory.exists() and not directory.is_dir():
        raise ValueError(f"Expected an ordinary stage directory: {directory}")
    if not directory.exists() or not any(directory.iterdir()):
        return START, args.source_checkpoint
    if not resume:
        raise FileExistsError(f"Existing two-step output: {directory}; use --resume")
    checkpoints = [p for p in directory.glob("checkpoint-*") if p.name[11:].isdigit()]
    if not checkpoints:
        # Interrupted drafts have hidden names and are never promoted on resume.
        return START, args.source_checkpoint
    latest = max(checkpoints, key=lambda p: int(p.name[11:]))
    metadata, state = native.validate_native_checkpoint(latest, native.phase_c_contract(args))
    step = state["global_step"]
    if (latest.name != f"checkpoint-{step}" or not START < step <= END
            or metadata.get("sar2eo_stage") != "two_step" or metadata["ema_num_updates"] != step - START):
        raise ValueError(f"Invalid two-step checkpoint or EMA clock: {latest}")
    return step, str(latest)


def trainer_class():
    import torch.distributed as dist
    import reflow_qxs_ufm_2step_train as native

    class Trainer(PixelCheckpointingMixin, native.QXSUFMTwoStepTrainer):
        @property
        def model_summary(self):
            return "SAR-EO LFA 120000..130000; connected Euler2, four-step SPA EMA teacher, last-call CFG1.5"

        def _load_resume_state(self, checkpoint_path, state, topology_transition):
            super()._load_resume_state(checkpoint_path, state, topology_transition)
            if not self._experiment_initial_transition and self.accelerator.num_processes != 2:
                # Upstream's explicit native-resume RNG check covers only two ranks.
                native.restore_sar_distill_rng(checkpoint_path, self.accelerator,
                                               source_num_processes=state["num_processes"])

        def _model_metadata(self):
            metadata = super()._model_metadata()
            curriculum = metadata["main150k_curriculum"]
            curriculum["boundaries"][-1] = END
            curriculum["phase_limits"]["full"] = [START, END]
            curriculum["stages"][-1] = "two_step_adaptation"
            curriculum["sar2eo_training"]["boundaries"][-1] = END
            metadata.update(sar2eo_stage="two_step", dataset="GeoSET-SAR2EO",
                            initialization="sar2eo_spa120000_raw")
            return metadata

        def save_training_state(self, directory, global_step, epoch, *, step_in_epoch=None):
            path = Path(directory)
            if path.name == "latest" or path.name == f"checkpoint-{global_step}":
                path = Path(self.args.work_dir) / f"checkpoint-{global_step}"
                staging = [str(path.with_name(f".{path.name}-{uuid4().hex}"))
                           if self.accelerator.is_main_process else None]
                dist.broadcast_object_list(staging, src=0)
                draft = Path(staging[0])
                super().save_training_state(draft, global_step, epoch, step_in_epoch=step_in_epoch)
                if self.accelerator.is_main_process:
                    metadata, state = native.validate_native_checkpoint(draft, self._experiment_marker)
                    if state["global_step"] != global_step or metadata["ema_num_updates"] != global_step - START:
                        raise ValueError(f"Two-step checkpoint/EMA update mismatch at {global_step}")
                    draft.rename(path)
                    self._prune_numbered_checkpoints(path)
                self.accelerator.wait_for_everyone()
            else:
                # Native best-FID/DISTS exports have their own atomic publication paths.
                super().save_training_state(path, global_step, epoch, step_in_epoch=step_in_epoch)

    return Trainer


def train(options, args):
    import torch.distributed as dist
    import reflow_qxs_ufm_2step_train as native
    from reflow_dual_stream_pixel_main import _finish_trainer
    from reflow_pixel_main import init_seed, load_data
    from utils import Report

    native.validate_phase_b_source(args.source_checkpoint)
    selection = [select_resume(args, options.resume) if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(selection, src=0)
    step, args.resume_from_checkpoint = selection[0]
    if step == END:
        return
    init_seed(args.seed)
    loaders = load_data(args)
    loaders["train"] = complete_update_loader(loaders["train"], global_batch=64)
    trainer = trainer_class()(args, loaders)
    try:
        verify_pixel_checkpointing(trainer)
        train_log = None
        if trainer.accelerator.is_main_process:
            train_log = Report(args.work_dir, "sar2eo_2step_train")
            trainer._scheduled_validation_log = Report(args.work_dir, "sar2eo_2step_monitor")
        trainer._scheduled_validation_enabled = options.max_updates is None
        if step != trainer.resume_global_step:
            raise ValueError("Two-step checkpoint and native optimizer clocks differ")
        epoch = trainer.resume_epoch + 1
        if options.max_updates is not None:
            args.num_iter = min(END, step + options.max_updates)
        while step < args.num_iter:
            loaders["train"].dataset.set_epoch(epoch - 1)
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("No optimizer update completed")
            if trainer.current_step_in_epoch == len(trainer.train_data_loader):
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
    finally:
        _finish_trainer(trainer)


def main(argv=None):
    options = get_parser().parse_args(argv)
    if options.workers < 0 or options.max_updates is not None and options.max_updates < 1:
        raise ValueError("workers must be nonnegative and max-updates must be positive")
    native_root = use_native_sources()
    with sar2eo_policy(options):
        args = resolve_args(options, native_root)
        if options.check_config:
            print(json.dumps({"stage": "two-step", "start": START, "end": args.num_iter,
                              "sampler": args.inference_sampler, "steps": args.num_inference_steps,
                              "source": args.source_checkpoint, "teacher": args.teacher_checkpoint,
                              "feeder": args.train_feeder, "ranks": options.world_size, "batch": args.batch_size,
                              "accum": args.gradient_accumulation_steps,
                              "pixel_checkpointing": args.sar2eo_pixel_checkpointing or "qxs-native",
                              "output": args.work_dir}, indent=2))
            return
        import torch
        import torch.distributed as dist
        if int(os.environ.get("WORLD_SIZE", "1")) != options.world_size or not torch.cuda.is_available():
            raise RuntimeError(f"Launch {options.world_size} CUDA ranks with torchrun")
        lock = stage_lock(Path(args.work_dir).parent, "two_step") if int(os.environ["RANK"]) == 0 else nullcontext()
        with lock:
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
            dist.init_process_group("nccl", device_id=device)
            try:
                train(options, args)
            finally:
                if dist.is_initialized():
                    dist.destroy_process_group()


if __name__ == "__main__":
    main()
