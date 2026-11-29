"""Train a pixel-space x0 DiT initialized from the ReFlowSET backbone.

Example::

    accelerate launch --mixed_precision bf16 reflow_pixel_main.py \
        --config configs/sar2opt_reflow_pixel_x0_repa.yaml

This is a separate experiment entry point so existing U-Net PixelCDiffSET
checkpoints and configuration contracts remain unchanged.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
import traceback

import numpy as np
import torch
import yaml

from reflow_pixel_model import resolve_opt_patch_embed_bottleneck_dim
from reflow_pixel_train import (
    ReFlowPixelTrainer,
    validate_sway_sampling_coef,
)
from utils import Report

from spaceset_core.config.arguments import (
    YamlAction,
    optional_string,
    get_parser,
)
from spaceset_core.config.validation import merge_yaml_config


def import_class(import_str):
    module_name, _separator, class_name = import_str.rpartition(".")
    if not module_name:
        raise ImportError(
            f"A fully-qualified feeder class is required: {import_str}"
        )
    __import__(module_name)
    try:
        return getattr(sys.modules[module_name], class_name)
    except AttributeError as error:
        formatted = traceback.format_exception(*sys.exc_info())
        raise ImportError(
            f"Class {class_name} cannot be found ({formatted})"
        ) from error


def init_seed(seed):
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def load_data(args):
    TrainFeeder = import_class(args.train_feeder)
    TestFeeder = import_class(args.test_feeder)
    train_data = TrainFeeder(**args.train_feeder_args)
    sampler = None
    if getattr(args, "spacenet6_space_set", False) and getattr(args, "spacenet6_effective_batch", 16) == 64:
        from reflow_spacenet6_protocol import GEOSET64_BATCH_CONTRACT, GEOSET_COUNTS
        if len(train_data) != GEOSET_COUNTS["train"]:
            raise ValueError("GeoSET256 batch64 requires the complete training split")
        # Complete the last optimizer batch using the first two tiles of a
        # second seeded permutation. Accelerate recreates both on native resume.
        sampler = torch.utils.data.RandomSampler(
            train_data, replacement=False, num_samples=GEOSET64_BATCH_CONTRACT["epoch_samples"])
    loader_kwargs = {
        "num_workers": args.num_worker,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": args.num_worker > 0,
    }
    return {
        "train": torch.utils.data.DataLoader(
            train_data,
            batch_size=args.batch_size,
            shuffle=sampler is None,
            sampler=sampler,
            drop_last=True,
            **loader_kwargs,
        ),
        "test": torch.utils.data.DataLoader(
            TestFeeder(**args.test_feeder_args),
            batch_size=args.test_batch_size,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        ),
    }


def _finish_trainer(trainer):
    """Flush optional logging and always attempt Accelerator shutdown."""

    try:
        close_tensorboard = getattr(trainer, "close_tensorboard", None)
        if callable(close_tensorboard):
            close_tensorboard()
    finally:
        trainer.accelerator.end_training()


def train(args):
    trainer = ReFlowPixelTrainer(args, load_data(args))
    try:
        is_main = trainer.accelerator.is_main_process
        train_log = (
            Report(args.work_dir, "reflow_pixel_train") if is_main else None
        )
        val_log = (
            Report(args.work_dir, "reflow_pixel_val") if is_main else None
        )
        global_step = trainer.resume_global_step
        if not trainer.train_data_loader:
            raise ValueError("The ReFlow pixel training data loader is empty")
        steps_per_epoch = max(
            1,
            math.ceil(
                len(trainer.train_data_loader)
                / args.gradient_accumulation_steps
            ),
        )
        remaining_steps = max(args.num_iter - global_step, 0)
        skipped_updates = math.ceil(
            getattr(trainer, "resume_step_in_epoch", 0) / args.gradient_accumulation_steps
        )
        total_epochs = trainer.resume_epoch + (
            math.ceil((remaining_steps + skipped_updates) / steps_per_epoch)
            if remaining_steps else 0
        )
        if is_main:
            effective_batch = (
                args.batch_size
                * trainer.accelerator.num_processes
                * args.gradient_accumulation_steps
            )
            train_log.write(
                f"Processes: {trainer.accelerator.num_processes}\t"
                f"per-GPU batch: {args.batch_size}\t"
                f"gradient accumulation: {args.gradient_accumulation_steps}\t"
                f"effective batch: {effective_batch}"
            )
            train_log.write(trainer.model_summary)
            if getattr(args, "resume_from_checkpoint", None):
                train_log.write(
                    f"Full-state resume from {args.resume_from_checkpoint} at step {global_step}"
                )
            if trainer.warm_start_summary:
                train_log.write(trainer.warm_start_summary)
            dists_objective = ""
            if args.dists_loss_weight > 0:
                dists_objective = (
                    f" + {args.dists_loss_weight:g} * DISTS VAPA "
                    f"(gamma={args.dists_time_gamma:g}, "
                    f"eps={args.dists_time_eps:g}, "
                    f"size={args.dists_loss_size or 'native'})"
                )
            train_log.write(
                "Objective: x0-parameterized RGB flow-matching velocity MSE + "
                f"{args.repa_loss_weight:g} * block-{args.repa_block}/GT-EO "
                f"native REPA ({args.repa_timestep_weighting})"
                + dists_objective
                + (
                    trainer.pixelgen_objective_summary()
                    if (
                        getattr(args, "pixelgen_lpips_weight", 0.0) > 0
                        or getattr(args, "pixelgen_dino_weight", 0.0) > 0
                    ) else ""
                )
            )
            time_upper = (
                1.0 - args.flow_timestep_eps
                if getattr(args, "flow_time_convention", "unscaled") == "legacy_eps_scaled"
                else 1.0
            )
            train_log.write(
                f"Flow timestep sampling: {args.flow_timestep_sampling} on "
                f"[0, {time_upper:g}); velocity denominator floor={args.flow_timestep_eps:g}"
            )
            if args.repa_time_gamma > 0 or args.pixelgen_time_gamma > 0:
                train_log.write(trainer.perceptual_time_summary())

        best_psnr = trainer.best_psnr
        best_epoch = trainer.best_epoch
    except BaseException:
        _finish_trainer(trainer)
        raise
    try:
        for epoch_index in range(trainer.resume_epoch, total_epochs):
            epoch = epoch_index + 1
            if is_main:
                train_log.write(
                    f"========= ReFlow Pixel Epoch {epoch} of {total_epochs} ========="
                )
            global_step = trainer.train(train_log, global_step, epoch)
            if args.save_epoch and epoch % args.save_epoch == 0:
                trainer.save_training_state(
                    os.path.join(args.work_dir, f"epoch-{epoch}"),
                    global_step,
                    epoch,
                )
            should_validate = (
                args.val_len > 0
                and (
                    (args.eval_epoch > 0 and epoch % args.eval_epoch == 0)
                    or global_step >= args.num_iter
                )
            )
            if should_validate:
                psnr = trainer.val(
                    val_log,
                    epoch,
                    args.val_len,
                    global_step=global_step,
                )
                if psnr > best_psnr:
                    best_psnr, best_epoch = psnr, epoch
                    trainer.save_best_model(epoch, global_step, psnr)
                if is_main:
                    val_log.write(
                        f"Best PSNR: {best_psnr:.6f}\t"
                        f"Best Epoch: {best_epoch}"
                    )
            if global_step >= args.num_iter:
                break
    finally:
        _finish_trainer(trainer)


def test(args):
    trainer = ReFlowPixelTrainer(args, load_data(args))
    try:
        test_log = (
            Report(args.work_dir, "reflow_pixel_test")
            if trainer.accelerator.is_main_process
            else None
        )
        trainer.val(test_log, "test", args.val_len)
    finally:
        _finish_trainer(trainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if "LOCAL_RANK" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(arguments.gpu)
    init_seed(arguments.seed)
    if arguments.phase == "train":
        train(arguments)
    else:
        test(arguments)
