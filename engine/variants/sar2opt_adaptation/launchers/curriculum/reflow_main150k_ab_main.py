"""EO0-60k and SAR60-120k main curriculum; no training starts during import/check."""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import argparse
import math
import sys
from pathlib import Path

from reflow_final_pit_main import get_parser as original_parser
from reflow_pixel_main import merge_yaml_config as merge_pixel_config, optional_string
from reflow_main150k_ab_contract import (
    BOUNDARIES, PHASE_LIMITS, SPA_BOTH_OFF_SETTINGS, build_contract, validate_checkpoint,
    eo_stream_training_policy, eo_checkpointing_options,
)
from reflow_main150k_batch import batch_sizes_for_args
from reflow_main150k_data import validate_geometry, is_sat_teacher
from reflow_main150k_sare_state import add_sare_arguments, config_from_args, kd_enabled_from_args
from reflow_sar_pixel_skip import config_from_args as pixel_skip_config_from_args
from reflow_pit_cdiff import PIT_CDIFF_RF_VARIANT, PIT_CDIFF_RF_VARIANTS

ROOT = Path(__file__).resolve().parent


def get_parser():
    parser = original_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(ROOT / "configs/sar2opt_pit_dinosat_main150k_ab.yaml"),
                        use_ema=True, ema_decay=.999, eval_weights="auto")
    parser.add_argument("--main-kd-teacher-checkpoint", type=optional_string, default=None)
    parser.add_argument("--main-kd-teacher-weights", choices=("raw", "ema"), default="ema")
    parser.add_argument("--main-kd-weight", type=float, default=1.)
    parser.add_argument("--main-kd-warmup-steps", type=int, default=1000)
    parser.add_argument("--main-kd-microbatch-size", type=int, default=1)
    parser.add_argument("--main-kd-ablation", choices=("on", "off"), default="on",
                        help="Phase-B controlled ablation; off omits KD teacher construction and loss")
    parser.add_argument("--main-spa-timestep-ablation", choices=("canonical", "both-off"), default="canonical",
                        help="Phase B: both-off applies perceptual/GAN losses at every t with unit timestep weights")
    parser.add_argument("--main-train-eo-stream", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Phase B: also train EO-LPA and EO dual-DiT towers at the base LR5e-5")
    parser.add_argument("--main-dual-stream-gradient-checkpointing", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="Recompute joint EO/SAR dual DiT blocks during backward in Phase B")
    parser.add_argument("--main-dual-stream-checkpoint-start-step", type=int, default=None,
                        help="Enable dual checkpointing from this completed update; omitted means always enabled")
    parser.add_argument("--main-eo-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=False,
                        help="Recompute the EO towers of joint dual blocks during Phase-B backward")
    parser.add_argument("--main-eo-gradient-checkpointing-start-step", type=int, default=None,
                        help="Enable EO tower checkpointing from this completed update; omitted means always enabled")
    parser.add_argument("--sar2opt-matched-batch64", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="SAR2Opt Phase B: batch8 x2 GPUs xacc4, explicitly branching EO60000 acc1")
    parser.add_argument("--sar-pixel-skip", action="store_true",
                        help="Add the scratch CNN64x4 timestep-gated SAR residual before PiT")
    parser.add_argument("--pit-cdiff-rf", action="store_true",
                        help="Replace Phase-B FM with shared-feature pixel-velocity C-Diff RF NLL")
    parser.add_argument("--pit-cdiff-rf-variant", choices=PIT_CDIFF_RF_VARIANTS,
                        default=PIT_CDIFF_RF_VARIANT,
                        help="Immutable C-Diff RF loss recipe; beta1_full fixes beta=1 and removes the half coefficient")
    parser.add_argument("--pit-cdiff-uncertainty", action=argparse.BooleanOptionalAction,
                        default=False, help="Save PiT conditional variance maps beside validation EO")
    parser.add_argument("--pit-cdiff-uncertainty-max-images", type=int, default=32,
                        help="Fixed validation examples with uncertainty panels across ranks; 0=all")
    return add_sare_arguments(parser)


def validate_args(args, *, output_head="pit"):
    """Validate the main recipe without opening checkpoints or constructing CUDA."""
    if output_head not in ("pit", "dip"):
        raise ValueError("Unsupported EO output head")
    config_from_args(args)
    if output_head == "pit":
        kd_enabled_from_args(args)
    elif (args.final_phase != "eo" or args.main_kd_ablation != "off"
          or args.main_kd_weight != 0. or args.main_kd_teacher_checkpoint):
        raise ValueError("DiP EO conversion has no SAR KD phase or teacher")
    eo_stream_training_policy(args)
    eo_checkpointing_options(args)
    if getattr(args, "main_dual_stream_gradient_checkpointing", False) and args.final_phase != "sar":
        raise ValueError("Selective dual-stream checkpointing is a Phase-B-only option")
    checkpoint_start = getattr(args, "main_dual_stream_checkpoint_start_step", None)
    if checkpoint_start is not None:
        if (not getattr(args, "main_dual_stream_gradient_checkpointing", False)
                or type(checkpoint_start) is not int or not 60000 <= checkpoint_start < 120000):
            raise ValueError("Dual checkpoint start requires enabled Phase-B checkpointing and step60000..119999")
    skip = pixel_skip_config_from_args(args)
    if (getattr(args, "pit_cdiff_rf_variant", PIT_CDIFF_RF_VARIANT) != PIT_CDIFF_RF_VARIANT
            and not getattr(args, "pit_cdiff_rf", False)):
        raise ValueError("A non-default PiT C-Diff RF variant requires --pit-cdiff-rf")
    if getattr(args, "pit_cdiff_uncertainty", False) and not getattr(args, "pit_cdiff_rf", False):
        raise ValueError("PiT uncertainty visualization requires --pit-cdiff-rf")
    if getattr(args, "pit_cdiff_uncertainty_max_images", 32) < 0:
        raise ValueError("PiT uncertainty max images must be nonnegative (0=all)")
    if getattr(args, "pit_cdiff_rf", False) and getattr(args, "validation_uncertainty", False):
        raise ValueError("Use --pit-cdiff-uncertainty for the PiT head, not --validation-uncertainty")
    if skip is not None and args.final_phase != "sar":
        raise ValueError("The SAR pixel skip is supported only in Phase B")
    if getattr(args, "pit_cdiff_rf", False):
        if (args.final_phase != "sar" or args.gamma != 1.
                or args.flow_timestep_eps != .05 or args.pit_pixel_hidden_size != 16):
            raise ValueError("PiT C-Diff RF requires Phase B, gamma1, velocity eps.05 and width16")
        if args.max_grad_norm != 1.:
            raise ValueError("PiT C-Diff RF preserves the current generator gradient clip1")
    if args.final_phase not in ("eo", "sar"):
        raise ValueError("Phase A/B entry point supports final_phase eo or sar")
    if args.init_from_pixel_checkpoint:
        raise ValueError("Use the released backbone for EO and explicit native main phase transitions")
    forbidden = [name for name, value in vars(args).items()
                 if name.startswith("resume_") and name != "resume_from_checkpoint" and value]
    if forbidden:
        raise ValueError("Main curriculum manages resume transitions internally: " + ", ".join(forbidden))
    if args.final_source_checkpoint and args.resume_from_checkpoint:
        raise ValueError("Select a phase source or native resume, not both")
    if args.final_phase == "eo" and args.final_source_checkpoint:
        raise ValueError("EO phase starts from the released ReFlowSET backbone")
    if args.final_phase == "sar" and not (args.final_source_checkpoint or args.resume_from_checkpoint):
        raise ValueError("SAR phase requires EO60000 source or a native SAR resume")
    if (args.patch_size != 16 or args.opt_patch_embed_type != "conv_patch_bottleneck"
            or args.opt_patch_embed_bottleneck_dim != 256 or args.prediction_type != "x0"
            or args.eo_patch_adaptation or args.freeze_backbone or args.pixel_detailer
            or args.repa_mode != "repa"):
        raise ValueError("Main curriculum uses original P16/K256 pixel adapters, PiT and REPA")
    batch_sizes_for_args(args)
    if (not args.use_ema or args.ema_decay != .999 or args.eval_weights != "auto"
            or args.init_weights != "raw"):
        raise ValueError("Main A/B uses raw evaluation in stages I/II, then EMA .999 from stage III; use eval_weights=auto")
    required = dict(learning_rate=5e-5, patchgan_learning_rate=5e-5, weight_decay=.01,
                    patchgan_weight_decay=.01, repa_loss_weight=.5, pixelgen_lpips_weight=.1,
                    pixelgen_dino_weight=.01, patchgan_loss_weight=.05, condition_drop_prob=.1,
                    cosine_min_ratio=1., backbone_lr_scale=1., sar_branch_lr_scale=1.,
                    pixelgen_time_gamma=1., repa_time_gamma=0., perceptual_time_eps=.05,
                    pixelgen_t_min=.3, patchgan_clean_t_min=.3)
    if getattr(args, "main_spa_timestep_ablation", "canonical") == "both-off":
        if args.final_phase != "sar":
            raise ValueError("Both-off timestep ablation requires Phase B (final_phase=sar)")
        if args.main_kd_ablation == "on":
            if args.main_kd_teacher_weights != "ema":
                raise ValueError("Both-off SPA uses the source EPT EMA for SAR KD")
            if (args.final_source_checkpoint and args.main_kd_teacher_checkpoint
                    and Path(args.final_source_checkpoint).resolve() != Path(args.main_kd_teacher_checkpoint).resolve()):
                raise ValueError("Both-off SPA must initialize student and teacher from the same EPT checkpoint")
        for key, value in SPA_BOTH_OFF_SETTINGS.items():
            setattr(args, key, value)
        required.update(SPA_BOTH_OFF_SETTINGS)
    for name, expected in required.items():
        if getattr(args, name) != expected:
            raise ValueError(f"Main A/B {name} must remain {expected}")
    if args.lr_scheduler != "constant" or args.num_warmup != 0:
        raise ValueError("Use constant G/D LR5e-5 in every A/B stage, without LR warmup or decay")
    if args.gradient_checkpointing:
        raise ValueError("Preserve backbone checkpointing off; PiT/perceptual checkpointing are separate")
    if not getattr(args, output_head + "_gradient_checkpointing") or not args.pixelgen_feature_checkpointing:
        raise ValueError("Main curriculum keeps output-head and perceptual feature checkpointing enabled")
    if (args.dino_layers != [2, 5, 9, 13, 17, 21] or args.dino_hidden_dim != 512
            or args.patchgan_backbone_lr_scale != 0. or not args.patchgan_freeze_backbone):
        raise ValueError("Preserve the six-layer frozen DINO feature discriminator and width512 heads")
    validate_geometry(args)
    if args.repa_block != 8 or args.repa_dim != 1024 or args.dino_feature_dim != 1024:
        raise ValueError("Production main model uses REPA at all-eight-dual-block endpoint, width1024")
    if args.repa_timestep_weighting != "none" or args.flow_time_convention != "unscaled":
        raise ValueError("Preserve unscaled flow time and unweighted REPA")
    if args.pixelgen_warmup_steps != 500 or args.patchgan_warmup_steps != 1000:
        raise ValueError("Preserve perceptual500/GAN1000-update warmups")
    if output_head == "pit" and (not math.isfinite(float(args.main_kd_weight)) or args.main_kd_weight != 1.
            or args.main_kd_warmup_steps != 1000 or args.main_kd_microbatch_size < 1):
        raise ValueError("Semantic KD uses weight1, warmup1000 and a positive teacher microbatch")
    if args.dists_loss_weight or args.cdiff_loss or args.fixmod_joint or args.fixmod_checkpoint:
        raise ValueError("Main A/B contains only FM/REPA/perceptual/GAN and SAR semantic KD")
    if any(getattr(args, name) for name in ("seam_loss_weight", "mfs_loss_weight", "peak_loss_weight")):
        raise ValueError("Extra spatial losses are not part of the main curriculum")
    if args.repa_model_name_or_path != args.pixelgen_dino_model_name_or_path or args.repa_revision != args.pixelgen_dino_revision:
        raise ValueError("All DINO supervision must use the same frozen DINOv3-SAT checkpoint")
    if not is_sat_teacher(args.repa_model_name_or_path):
        raise ValueError("Main curriculum requires DINOv3-SAT493M, not the LVD1689M teacher")
    args.final_source_checkpoint = optional_string(args.final_source_checkpoint)
    args.main_kd_teacher_checkpoint = optional_string(args.main_kd_teacher_checkpoint)
    args.freeze_sar_branch = args.final_phase == "eo"
    args.num_iter = PHASE_LIMITS[args.final_phase][1]
    args.lr_scheduler_num_steps = 150000
    args.pixelgen_start_step = 20000 if args.final_phase == "eo" else 80000
    args.patchgan_start_step = 40000 if args.final_phase == "eo" else 100000
    args.flow_timestep_sampling = "logit_normal"
    args.force_zero_t_ratio = 0.
    args.num_inference_steps, args.inference_sampler = 4, "euler"
    args.guidance_scale, args.guidance_interval_min, args.guidance_interval_max = 2.5, .1, .7
    args.sarmae_dtype, args.sarmae_input_size = args.sar_vae_dtype, args.sar_vae_input_size
    args.sarmae_microbatch_size = args.sar_vae_microbatch_size
    args.sar_vae_model_name_or_path = optional_string(args.sar_vae_model_name_or_path) or args.reflow_model_name_or_path
    args.sar_vae_revision = optional_string(args.sar_vae_revision) or args.reflow_revision
    args.sar_vae_subfolder = optional_string(args.sar_vae_subfolder)
    args.patchgan_discriminator_type = "dino_multilayer"
    args.val_distribution_metrics = args.full_val_metrics = args.val_dists = True
    args.val_len, args.eval_epoch, args.test_batch_size = 1000000000, 10, 1
    args.save_iter, args.save_epoch, args.save_best_model = 1000, 0, False
    args.checkpoints_total_limit, args.checkpoints_limit_include_latest = 1, True
    start, end = PHASE_LIMITS[args.final_phase]
    args.checkpoint_milestone_steps = list(range(start + 10000, end + 1, 10000))
    return args


def merge_yaml_config(parser=None, argv=None):
    parser = parser or get_parser()
    previous = sys.argv
    if argv is not None:
        sys.argv = [previous[0], *argv]
    try:
        args = merge_pixel_config(parser)
    finally:
        sys.argv = previous
    try:
        return validate_args(args)
    except (ValueError, TypeError) as error:
        parser.error(str(error))


def train(args, trainer_class):
    from reflow_pixel_main import load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    trainer = trainer_class(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "main150k_train") if trainer.accelerator.is_main_process else None
        val_log = Report(args.work_dir, "main150k_val") if trainer.accelerator.is_main_process else None
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        while step < args.num_iter:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("Training returned without an optimizer update")
            complete_epoch = trainer.current_step_in_epoch == len(trainer.train_data_loader)
            if step in BOUNDARIES or complete_epoch and epoch % 10 == 0 or step >= args.num_iter:
                trainer.val(val_log, epoch, args.val_len, global_step=step)
            if step >= args.num_iter:
                break
            if complete_epoch:
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
    finally:
        _finish_trainer(trainer)


def main(argv=None):
    args = merge_yaml_config(argv=argv)
    from reflow_vae_pixel_main import init_seed
    from reflow_main150k_ab_train import Main150KEOTrainer, Main150KSARTrainer
    init_seed(args.seed)
    trainer = Main150KEOTrainer if args.final_phase == "eo" else Main150KSARTrainer
    if args.phase != "train":
        raise ValueError("Use the saved model evaluation tools for test-only inference")
    train(args, trainer)


if __name__ == "__main__":
    main()
