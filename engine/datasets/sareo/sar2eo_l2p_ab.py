"""SAR2EO EPT and SPA workers. Start one worker per GPU with torchrun."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
from uuid import uuid4

from sar2eo_native import use_native_sources

FEEDER = "sar2eo_data.Sar2eoFeeder"
STAGES = {"ept": ("eo", 0, 60000), "spa": ("sar", 60000, 120000)}
SUPPORTED_WORLDS = (2, 4)


def add_world_size_argument(parser):
    parser.add_argument("--world-size", type=int, choices=SUPPORTED_WORLDS,
                        default=os.environ.get("WORLD_SIZE", "4"), help="number of torchrun ranks")


def add_pixel_checkpointing_argument(parser):
    parser.add_argument("--pixel-checkpointing", choices=("none", "pit-only"),
                        help="Override the native QXS activation-checkpointing policy for this stage")


def pixel_checkpointing_mode(options):
    return getattr(options, "pixel_checkpointing", None)


def resolve_pixel_batch(options, stage):
    """Use the launcher's stage batch when workers are invoked directly."""
    from sar2eo_pipeline import stage_batch
    per_rank = 64 // options.world_size
    if options.batch_size is None and options.accum is not None:
        if options.accum <= 0 or per_rank % options.accum:
            raise ValueError("The accumulation count must divide the samples per rank per update")
        options.batch_size = per_rank // options.accum
    else:
        options.batch_size = stage_batch(options, stage)
    if options.batch_size <= 0 or per_rank % options.batch_size:
        raise ValueError("The per-GPU batch must divide the samples per rank per update")
    if options.accum is None:
        options.accum = per_rank // options.batch_size


def _configure_student_checkpointing(trainer, model, mode):
    if mode not in ("none", "pit-only"):
        raise ValueError(f"Unknown pixel checkpointing mode: {mode}")
    model.disable_gradient_checkpointing()
    model.disable_eo_gradient_checkpointing()
    model.pixel_pit.gradient_checkpointing = mode == "pit-only"
    skip = getattr(model, "sar_pixel_skip", None)
    if skip is not None:
        skip.cnn_gradient_checkpointing = False
    if hasattr(trainer, "_main_eo_gradient_checkpointing"):
        # The SPA trainer reapplies its EO policy before each forward.
        trainer._main_eo_gradient_checkpointing = False


def _disable_loss_checkpointing(loss):
    # The native GAN shares the perceptual wrapper's DINO feature extractor.
    # Its LPIPS network and the DINO extractor have separate runtime switches.
    if loss is not None:
        for module in loss.modules():
            if hasattr(module, "feature_checkpointing"):
                module.feature_checkpointing = False


def configure_pixel_checkpointing(trainer, mode):
    """Set the same runtime switches on an already built trainer, e.g. for a memory probe."""
    if mode is not None:
        _configure_student_checkpointing(trainer, trainer.accelerator.unwrap_model(trainer.model), mode)
        _disable_loss_checkpointing(trainer.pixelgen_loss_fn)


def verify_pixel_checkpointing(trainer):
    """Check the effective switches after native initialization and checkpoint restore."""
    mode = getattr(trainer.args, "sar2eo_pixel_checkpointing", None)
    if mode is None:
        return
    model = trainer.accelerator.unwrap_model(trainer.model)
    skip = getattr(model, "sar_pixel_skip", None)
    loss = trainer.pixelgen_loss_fn
    active = {
        "pit_head": bool(model.pixel_pit.gradient_checkpointing),
        "backbone": bool(model.gradient_checkpointing),
        "eo_tower": bool(model.eo_gradient_checkpointing),
        "eo_tower_scheduled": bool(getattr(trainer, "_main_eo_gradient_checkpointing", False)),
        "sar_cnn": bool(skip is not None and skip.cnn_gradient_checkpointing),
        "loss_features": bool(loss is not None and any(
            getattr(module, "feature_checkpointing", False) for module in loss.modules())),
    }
    if {name for name, enabled in active.items() if enabled} != ({"pit_head"} if mode == "pit-only" else set()):
        raise RuntimeError(f"SAR-EO pixel checkpointing expected {mode}, found {active}")
    trainer.accelerator.print(f"SAR-EO pixel activation checkpointing after initialization: {active}")


class PixelCheckpointingMixin:
    """Bind the requested policy when constructing each module, before DDP and resume."""

    def _use_host_activations(self):
        return (getattr(self.args, "sar2eo_pixel_checkpointing", None) == "pit-only"
                and self.args.final_num_processes == 2 and self.args.batch_size == 32)

    def train(self, train_log, global_step, epoch):
        from sar2eo_activation_memory import offload_saved_activations

        with offload_saved_activations(self) if self._use_host_activations() else nullcontext():
            return super().train(train_log, global_step, epoch)

    def _build_model(self):
        model = super()._build_model()
        mode = getattr(self.args, "sar2eo_pixel_checkpointing", None)
        if mode is not None:
            _configure_student_checkpointing(self, model, mode)
        return model

    def _configure_pixelgen_loss(self, network):
        loss = super()._configure_pixelgen_loss(network)
        if getattr(self.args, "sar2eo_pixel_checkpointing", None) is not None:
            _disable_loss_checkpointing(loss)
        return loss

    def _model_metadata(self):
        metadata = super()._model_metadata()
        mode = getattr(self.args, "sar2eo_pixel_checkpointing", None)
        if mode is not None:
            metadata.update(checkpointing_scope=mode, gradient_checkpointing=False,
                            pit_gradient_checkpointing=mode == "pit-only",
                            pixelgen_feature_checkpointing=False, main_eo_gradient_checkpointing=False,
                            sar2eo_offload_saved_activations=self._use_host_activations())
            metadata.pop("main_eo_gradient_checkpointing_start_step", None)
        return metadata


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    add_world_size_argument(parser)
    add_pixel_checkpointing_argument(parser)
    parser.add_argument("--stage", choices=tuple(STAGES), required=True)
    for name in ("root", "train-list", "eval-list", "run-dir", "reflow", "dino-sat"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--accum", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-updates", type=int, help="Additional optimizer updates in this invocation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--check-config", action="store_true", help="Resolve and validate arguments without training")
    return parser


def batch_policy(args, *, validate_topology=True):
    if (args.train_feeder, args.test_feeder) != (FEEDER, FEEDER):
        raise ValueError("Both loaders must use the SAR2EO paired feeder")
    world = args.final_num_processes
    if validate_topology and world not in SUPPORTED_WORLDS:
        raise ValueError("SAR2EO requires two or four ranks")
    if (args.batch_size < 1 or args.gradient_accumulation_steps < 1
            or args.batch_size * args.gradient_accumulation_steps * world != 64):
        raise ValueError("SAR2EO requires world_size × per-GPU batch × accumulation = 64")
    # A and B preserve the Adam state and the exact rank-local loader cursor.
    # Phase C gets its own runtime contract after the B milestone.
    return {"eo": args.batch_size, "sar": args.batch_size}


def geometry_policy(args):
    for data in (args.train_feeder_args, args.test_feeder_args):
        if (data["load_size"], data["crop_size"]) != (256, 256):
            raise ValueError("SAR2EO uses native 256x256 geometry")
    if (args.sar_vae_input_size, args.repa_input_size) != (256, 256):
        raise ValueError("VAE and REPA must use the native tile")


@contextmanager
def stage_lock(run, stage):
    run.mkdir(parents=True, exist_ok=True)
    with (run / f".{stage}.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Another {stage} run is active in {run}") from error
        yield


@contextmanager
def native_ab_policy():
    """Bind the experiment's data/batch rules to the native trainer's two policy hooks.

    The original worker imports these functions by name and supports only QXS
    and SAR2Opt. Keep all other native model, loss and transition validation.
    """
    import reflow_main150k_ab_contract as contract
    import reflow_main150k_ab_main as worker
    old = worker.batch_sizes_for_args, worker.validate_geometry, contract.batch_sizes_for_args
    try:
        worker.batch_sizes_for_args = contract.batch_sizes_for_args = batch_policy
        worker.validate_geometry = geometry_policy
        yield
    finally:
        worker.batch_sizes_for_args, worker.validate_geometry, contract.batch_sizes_for_args = old


def latest_checkpoint(directory, stage, world_size=None):
    from preserve_reflow_checkpoint import _completed_step
    directory = Path(directory)
    paths = [*directory.glob("checkpoint-*"), *directory.glob("milestones/checkpoint-*")]
    phase, lower, upper = STAGES[stage]
    candidates = []
    for path in paths:
        step = _completed_step(path)
        if step is None:
            continue
        metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
        world = json.loads((path / "training_state.json").read_text())["num_processes"]
        if world_size is not None and world != world_size:
            raise ValueError(f"{path} was trained with {world} ranks; resume with that process count")
        if (metadata.get("final_phase") != phase or not lower < step <= upper
                or metadata.get("sar2eo_stage") != stage):
            raise ValueError(f"Unexpected stage in checkpoint {path}")
        if stage == "spa" and any(not (path / f"sare_rng_state_{rank}.pt").is_file()
                                   for rank in range(world)):
            continue
        candidates.append((step, path))
    if not candidates:
        raise FileNotFoundError(f"No complete {stage} checkpoint in {directory}")
    return max(candidates)


def stage_start(directory, stage, *, resume, world_size=None):
    """Called by rank zero under its stage lock, before any trainer writes."""
    if directory.is_symlink() or directory.exists() and not directory.is_dir():
        raise ValueError(f"Expected an ordinary stage directory: {directory}")
    if not directory.exists() or not any(directory.iterdir()):
        return None, None
    if not resume:
        raise FileExistsError(f"Existing stage output in {directory}; use --resume")
    try:
        return latest_checkpoint(directory, stage, world_size)
    except FileNotFoundError:
        backup = directory.with_name(f".{stage}.interrupted-{uuid4().hex}")
        directory.rename(backup)
        print(f"Preserved incomplete {stage} output at {backup}; restarting from its source", flush=True)
        return None, None


def distributed_start(directory, stage, resume):
    import torch.distributed as dist
    payload = [None]
    if dist.get_rank() == 0:
        try:
            payload[0] = {"selection": stage_start(directory, stage, resume=resume,
                                                    world_size=dist.get_world_size())}
        except (OSError, ValueError) as error:
            payload[0] = {"error": str(error)}
    dist.broadcast_object_list(payload, src=0)
    if "error" in payload[0]:
        raise RuntimeError(payload[0]["error"])
    return payload[0]["selection"]


def native_arguments(options, native, resume=None):
    from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT
    from reflow_sare_gamma import GEOSET_GAMMA_L16_L8_VARIANT
    phase = STAGES[options.stage][0]
    root = options.root.expanduser().resolve()
    run = options.run_dir.expanduser().resolve()
    reflow, dino = (str(path.expanduser().resolve()) for path in (options.reflow, options.dino_sat))
    common = {"dataroot": str(root), "load_size": 256, "crop_size": 256}
    train = {**common, "listroot": str(options.train_list.resolve()), "train": True, "hflip": True,
             "vflip": True, "rot": True, "seeded_augmentation": True, "seed": 2025}
    monitor = {**common, "listroot": str(options.eval_list.resolve()), "train": False}
    arguments = [
        "--config", str(native / "configs/sar2opt_pit_dinosat_main150k_ab.yaml"),
        "--final-phase", phase, "--work-dir", str(run / options.stage),
        "--train-feeder", FEEDER, "--test-feeder", FEEDER,
        "--train-feeder-args", json.dumps(train), "--test-feeder-args", json.dumps(monitor),
        "--batch-size", str(options.batch_size), "--gradient-accumulation-steps", str(options.accum),
        "--final-num-processes", str(options.world_size), "--num-worker", str(options.workers),
        "--reflow-model-name-or-path", reflow, "--reflow-subfolder", "transformer",
        "--sar-vae-model-name-or-path", reflow, "--sar-vae-subfolder", "vae",
        "--reflow-revision", "none", "--sar-vae-revision", "none",
        "--sar-vae-input-size", "256", "--repa-input-size", "256",
        "--repa-model-name-or-path", dino, "--pixelgen-dino-model-name-or-path", dino,
        "--repa-revision", "none", "--pixelgen-dino-revision", "none",
        "--checkpoint-save-lock", str(run / ".ab-checkpoint.lock"),
    ]
    if phase == "sar":
        source = str(run / "ept/milestones/checkpoint-60000")
        arguments.extend(["--sar-speckle", "--sar-speckle-experiment", GEOSET_GAMMA_L16_L8_VARIANT,
                          "--sar-speckle-seed", "20261029", "--sar-pixel-skip", "--pit-cdiff-rf",
                          "--pit-cdiff-rf-variant", PIT_CDIFF_RF_BETA1_VARIANT,
                          "--main-joint-eo", "--main-eo-gradient-checkpointing",
                          "--main-eo-gradient-checkpointing-start-step", "100000",
                          "--main-kd-teacher-checkpoint", source])
        if resume is None:
            arguments.extend(["--final-source-checkpoint", source, "--sar-speckle-allow-baseline-source"])
    if resume is not None:
        arguments.extend(["--resume-from-checkpoint", str(resume)])
    return arguments


def resolve_native_args(options, native, resume=None):
    import reflow_main150k_ab_main as worker
    resolve_pixel_batch(options, options.stage)
    parser = worker.get_parser()
    for action in parser._actions:
        if action.dest == "final_num_processes":
            action.choices = SUPPORTED_WORLDS
    args = worker.merge_yaml_config(parser=parser, argv=native_arguments(options, native, resume))
    args.sar2eo_pixel_checkpointing = pixel_checkpointing_mode(options)
    return args


def stage_contract(options):
    resolve_pixel_batch(options, options.stage)
    def identity(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {
        "dataset": "GeoSET-SAR2EO", "boundaries": [0, 20000, 40000, 60000, 80000, 100000, 120000, 160000],
        "num_processes": options.world_size, "batch_size": options.batch_size, "accum": options.accum,
        "fresh_training_seed": "2025_before_trainer_initialization",
        "train_manifest_sha256": identity(options.train_list),
        "monitor_manifest_sha256": identity(options.eval_list),
    }


def configure_contract(contract, recipe):
    contract.update(profile="sar2eo_ept_spa_lfa_v1", boundaries=recipe["boundaries"],
                    sar2eo_training=recipe)
    contract["phase_limits"]["full"] = [120000, 160000]
    contract["stages"][-1] = "one_step_adaptation"
    return contract


def check_latent_export(options):
    manifest = json.loads((options.reflow / "sar2eo_export.json").read_text())
    contract = manifest["contract"]
    if (manifest["step"] != 40000 or contract["end"] != 40000
            or Path(contract["dataset"]).resolve() != options.root.resolve()
            or contract["split_sha256"] != hashlib.sha256(options.train_list.read_bytes()).hexdigest()):
        raise ValueError("L2P requires the SAR2EO latent EMA40000 trained on this manifest")


def complete_update_loader(loader, *, global_batch):
    """Draw a new permutation each epoch and omit only its incomplete global batch."""
    from torch.utils.data import DataLoader, RandomSampler
    dataset = loader.dataset
    full_count = (len(dataset) // global_batch) * global_batch
    if not full_count:
        raise ValueError("Training data is smaller than one global batch")
    if full_count == len(dataset):
        return loader
    sampler = RandomSampler(dataset, replacement=False, num_samples=full_count)
    return DataLoader(dataset, batch_size=loader.batch_size, sampler=sampler, drop_last=True,
                      num_workers=loader.num_workers, persistent_workers=loader.persistent_workers,
                      pin_memory=loader.pin_memory, generator=loader.generator)


def run_training(options, args):
    from reflow_dual_stream_pixel_main import _finish_trainer
    from reflow_main150k_ab_train import Main150KEOTrainer, Main150KSARTrainer
    from reflow_pixel_main import init_seed, load_data
    from reflow_pixel_train import ReFlowPixelTrainer
    from utils import Report
    parent = Main150KEOTrainer if options.stage == "ept" else Main150KSARTrainer
    recipe = stage_contract(options)
    # A resumed model keeps the seed history of its original EPT initialization.
    source = args.resume_from_checkpoint or args.final_source_checkpoint
    if source:
        metadata = json.loads((Path(source) / "reflow_pixel_model_config.json").read_text())
        source_recipe = metadata.get("main150k_curriculum", {}).get("sar2eo_training", {})
        if "fresh_training_seed" in source_recipe:
            recipe["fresh_training_seed"] = source_recipe["fresh_training_seed"]
    initialization = "sar2eo_ept60000_raw"
    if options.stage == "ept":
        exported_step = json.loads((options.reflow / "sar2eo_export.json").read_text())["step"]
        initialization = f"sar2eo_latent_ema{exported_step}"

    class Trainer(PixelCheckpointingMixin, parent):
        def _build_final_contract(self):
            return configure_contract(super()._build_final_contract(), recipe)

        def _model_metadata(self):
            return {**super()._model_metadata(), "sar2eo_stage": options.stage,
                    "initialization": initialization}

        def save_training_state(self, directory, global_step, epoch, *, step_in_epoch=None):
            # Write a new directory for each step. Resume scans only numbered
            # checkpoints and completed milestones, never a half-overwritten latest.
            path = Path(self.args.work_dir) / f"checkpoint-{global_step}"
            super().save_training_state(path, global_step, epoch, step_in_epoch=step_in_epoch)

    init_seed(args.seed)
    loaders = load_data(args)
    loaders["train"] = complete_update_loader(loaders["train"], global_batch=64)
    trainer = Trainer(args, loaders)
    try:
        verify_pixel_checkpointing(trainer)
        if not len(trainer.train_data_loader):
            raise ValueError("No rank-local training batches")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        if options.max_updates is not None:
            args.num_iter = min(args.num_iter, step + options.max_updates)
        train_log = val_log = None
        if trainer.accelerator.is_main_process:
            train_log = Report(args.work_dir, "sar2eo_train")
            val_log = Report(args.work_dir, "sar2eo_monitor")
        while step < args.num_iter:
            loaders["train"].dataset.set_epoch(epoch - 1)
            prev = step
            step = trainer.train(train_log, step, epoch)
            if step <= prev:
                raise RuntimeError("No optimizer update completed")
            complete_epoch = trainer.current_step_in_epoch == len(trainer.train_data_loader)
            if options.max_updates is None and (step % 20000 == 0 or complete_epoch and epoch % 10 == 0):
                # Train-sourced monitor series; all transfers use fixed boundary weights.
                ReFlowPixelTrainer.val(trainer, val_log, epoch, 0, global_step=step)
            if complete_epoch:
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
    finally:
        _finish_trainer(trainer)


def main(argv=None):
    options = get_parser().parse_args(argv)
    if options.workers < 0 or options.max_updates is not None and options.max_updates < 1:
        raise ValueError("workers must be nonnegative and max-updates must be positive")
    native = use_native_sources()
    from preserve_reflow_checkpoint import _completed_step, archive_checkpoint

    directory = options.run_dir.expanduser().resolve() / options.stage
    primary = int(os.environ.get("RANK", "0")) == 0
    lock = stage_lock(directory.parent, options.stage) if primary and not options.check_config else nullcontext()
    if options.check_config:
        with native_ab_policy():
            resume = latest_checkpoint(directory, options.stage, options.world_size)[1] if options.resume else None
            args = resolve_native_args(options, native, resume)
        print(json.dumps({"stage": options.stage, "phase_limit": args.num_iter, "feeder": args.train_feeder,
                          "ranks": options.world_size, "batch": args.batch_size, "accum": args.gradient_accumulation_steps,
                          "pixel_checkpointing": args.sar2eo_pixel_checkpointing or "qxs-native",
                          "source": args.final_source_checkpoint, "native_source": str(native),
                          "resume": args.resume_from_checkpoint}, indent=2))
        return
    import torch
    import torch.distributed as dist
    if int(os.environ.get("WORLD_SIZE", "1")) != options.world_size or not torch.cuda.is_available():
        raise RuntimeError(f"Launch {options.world_size} CUDA ranks with torchrun")
    check_latent_export(options)
    if options.stage == "spa":
        teacher = directory.parent / "ept/milestones/checkpoint-60000"
        if _completed_step(teacher) != 60000:
            raise ValueError(f"SPA requires a complete EPT60000 checkpoint: {teacher}")
    with lock, native_ab_policy():
        device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
        torch.cuda.set_device(device)
        dist.init_process_group("nccl", device_id=device)
        try:
            step, resume = distributed_start(directory, options.stage, options.resume)
            args = resolve_native_args(options, native, resume)
            if step == STAGES[options.stage][2]:
                # Recover a crash between a completed save and milestone promotion.
                milestone = directory / "milestones" / f"checkpoint-{step}"
                if primary and _completed_step(milestone) != step:
                    archive_checkpoint(directory, step, source_directory=resume)
                return
            run_training(options, args)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


if __name__ == "__main__":
    main()
