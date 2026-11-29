"""Train the retained dual-stream ReFlowSET pixel architecture.

Example::

    accelerate launch --mixed_precision bf16 \
        reflow_dual_stream_pixel_main.py \
        --config configs/sar2opt_reflow_dual_stream_pixel_x0_repa.yaml

This entry point is intentionally separate from :mod:`reflow_pixel_main`.
It shares that module's argument contract, validation, seeding, and paired
data-loader construction, but selects :class:`ReFlowDualStreamPixelTrainer`
and uses distinct run and log names.
"""

from __future__ import annotations

import math
import os

from reflow_dual_stream_pixel_train import ReFlowDualStreamPixelTrainer
from reflow_pixel_main import (
    get_parser as get_reflow_pixel_parser,
)
from reflow_pixel_main import (
    init_seed,
    load_data,
    merge_yaml_config,
)
from utils import Report

DEFAULT_CONFIG = "configs/sar2opt_reflow_dual_stream_pixel_x0_repa.yaml"
DEFAULT_WORK_DIR = (
    "./work_dir/"
    "sar2opt_reflow_dual_stream_official_sarmae4_optbottleneck_x0_native_repa"
)


def _finish_trainer(trainer):
    """Flush optional logging and always attempt Accelerator shutdown."""

    try:
        close_tensorboard = getattr(trainer, "close_tensorboard", None)
        if callable(close_tensorboard):
            close_tensorboard()
    finally:
        trainer.accelerator.end_training()


def get_parser():
    """Return the shared pixel-ReFlow parser with dual-stream defaults."""
    parser = get_reflow_pixel_parser()
    parser.description = (
        "ReFlowSET-initialized pixel DiT retaining separate SAR and noisy-OPT "
        "streams through all eight transferred dual-stream blocks"
    )
    parser.set_defaults(
        config=DEFAULT_CONFIG,
        work_dir=DEFAULT_WORK_DIR,
        train_feeder="feeders.feeder.SAROptFeeder",
        test_feeder="feeders.feeder.SAROptFeeder",
        sarmae_checkpoint_path="../checkpoints/SARMAE_vitl_checkpoint-last",
        tensorboard=True,
    )
    return parser


def train(args, *, trainer_class=None):
    """Run dual-stream training with the shared ReFlow pixel loop contract."""
    trainer_class = trainer_class or ReFlowDualStreamPixelTrainer
    trainer = trainer_class(args, load_data(args))
    try:
        is_main = trainer.accelerator.is_main_process
        train_log = (
            Report(args.work_dir, "reflow_dual_stream_pixel_train")
            if is_main
            else None
        )
        val_log = (
            Report(args.work_dir, "reflow_dual_stream_pixel_val")
            if is_main
            else None
        )
        global_step = trainer.resume_global_step
        if not trainer.train_data_loader:
            raise ValueError(
                "The ReFlow dual-stream pixel training data loader is empty"
            )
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
                f"gradient accumulation: "
                f"{args.gradient_accumulation_steps}\t"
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
            patchgan_objective = ""
            if getattr(args, "patchgan_loss_weight", 0.0) > 0:
                sar_conditional = getattr(args, "patchgan_discriminator_type", "sdxl_optical") == "sar_conditional"
                backbone_description = "convolutional backbone" if sar_conditional else "SDXL prefix"
                trainable_part = (
                    "classifier only"
                    if (
                        args.patchgan_freeze_backbone
                        or args.patchgan_backbone_lr_scale == 0
                    )
                    else (
                        f"classifier + {backbone_description} at "
                        f"{args.patchgan_backbone_lr_scale:g}x LR"
                    )
                )
                if sar_conditional:
                    patchgan_objective = (
                        f" + {args.patchgan_loss_weight:g} * SAR-conditional "
                        f"PatchGAN (paired SAR+EO, layers={args.patchgan_num_layers}, "
                        f"channels={args.patchgan_base_channels}, "
                        f"G/D flow_t>={args.patchgan_clean_t_min:g}, "
                        f"{trainable_part}, warmup={args.patchgan_warmup_steps} "
                        f"from step {args.patchgan_start_step})"
                    )
                else:
                    patchgan_objective = (
                        f" + {args.patchgan_loss_weight:g} * optical-only SDXL "
                        f"PatchGAN (first {args.patchgan_retained_down_blocks} down "
                        f"block(s), MLP={args.patchgan_classifier_hidden_dim}, "
                        f"flow_t>={args.patchgan_clean_t_min:g}, "
                        f"SDXL timestep={args.patchgan_sdxl_timestep}, "
                        f"{trainable_part}, warmup={args.patchgan_warmup_steps})"
                    )
            train_log.write(
                "Objective: dual-stream x0-parameterized RGB flow-matching "
                "velocity MSE + "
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
                + patchgan_objective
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
            if getattr(args, "repa_time_gamma", 0.0) > 0 or getattr(args, "pixelgen_time_gamma", 0.0) > 0:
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
                    "========= ReFlow Dual-Stream Pixel Epoch "
                    f"{epoch} of {total_epochs} ========="
                )
            global_step = trainer.train(train_log, global_step, epoch)
            if args.save_epoch and epoch % args.save_epoch == 0:
                trainer.save_training_state(
                    os.path.join(args.work_dir, f"epoch-{epoch}"),
                    global_step,
                    epoch,
                )
            should_validate = args.val_len > 0 and (
                (args.eval_epoch > 0 and epoch % args.eval_epoch == 0)
                or global_step >= args.num_iter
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


def test(args, *, trainer_class=None):
    """Evaluate a dual-stream checkpoint with an experiment-specific log."""
    trainer_class = trainer_class or ReFlowDualStreamPixelTrainer
    trainer = trainer_class(args, load_data(args))
    try:
        test_log = (
            Report(args.work_dir, "reflow_dual_stream_pixel_test")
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
