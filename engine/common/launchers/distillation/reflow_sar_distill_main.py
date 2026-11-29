"""Distill the Stage3 SAR VAE into an EO-initialized raw-SAR patch bottleneck."""
from __future__ import annotations

import argparse
import math

# Keep physical GPU selection ahead of imports which can probe CUDA.
if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports

    configure_cuda_before_imports()

import reflow_vae_pixel_main as vae_main
from reflow_pixel_main import optional_string

DEFAULT_CONFIG = "configs/sar2opt_reflow_pixel_sar_distill_from60000_80k.yaml"
DEFAULT_WORK_DIR = "./work_dir/sar2opt_reflow_pixel_sar_distill_no_repa_from60000_80k"


def get_parser():
    parser = vae_main.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_DIR,
                        freeze_sar_branch=False, sar_branch_lr_scale=1.0, repa_loss_weight=0.0)
    parser.add_argument("--sar-distill-teacher-checkpoint", type=optional_string, default=None,
                        help="frozen original Stage3 teacher; required for training, unused at inference")
    parser.add_argument("--sar-distill-loss-weight", type=float, default=1.0,
                        help="coefficient of final post-LayerNorm/AdaLN EO-token MSE against the frozen teacher")
    parser.add_argument("--sar-distill-warmup-steps", type=int, default=1000,
                        help="ramp only the new distillation coefficient from the original teacher step")
    parser.add_argument("--sar-distill-microbatch-size", type=int, default=1,
                        help="number of images in each no-grad teacher forward")
    parser.add_argument("--sar-distill-shared-lr-scale", type=float, default=0.1,
                        help="shared Transformer LR relative to learning_rate; SAR input and towers use learning_rate")
    parser.add_argument("--sar-distill-extend-training-horizon", action="store_true", default=False,
                        help="explicitly extend both absolute endpoints on full student resume, retaining all optimizer/scheduler state")
    parser.add_argument("--sar-distill-num-processes", type=int, choices=(1, 2), default=1,
                        help="expected training world size; two GPUs require full student resume and accumulation 1")
    parser.add_argument("--sar-distill-allow-topology-change", action="store_true", default=False,
                        help="allow the checked one-GPU to two-GPU student resume while preserving effective batch 16")
    parser.add_argument("--sar-distill-full-student", action="store_true", default=False,
                        help="unfreeze all active student modules on full resume; the teacher stays frozen")
    parser.add_argument("--sar-distill-unfrozen-lr", type=float, default=5e-6,
                        help="constant learning rate for newly unfrozen EO/time/output and active REPA modules")
    parser.add_argument("--sar-distill-override-learning-rates", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="explicitly rebase G/D learning rates on full-student training resume, preserving Adam and scheduler counters")
    return parser


def merge_yaml_config(parser):
    # All existing objective/data checks still apply. The inherited entry's
    # SAR-unfreeze check assumes the *old VAE architecture* is fully resumed.
    # Our initial student is constructed from teacher_checkpoint instead, so
    # hide only this legacy freeze policy during inherited validation.
    parse_args = parser.parse_args

    def parse_with_legacy_freeze(*positional, **keywords):
        args = parse_args(*positional, **keywords)
        args._sar_distill_requested_freeze = args.freeze_sar_branch
        args.freeze_sar_branch = True
        return args

    parser.parse_args = parse_with_legacy_freeze
    try:
        args = vae_main.merge_yaml_config(parser)
    finally:
        parser.parse_args = parse_args
    args.freeze_sar_branch = args._sar_distill_requested_freeze
    del args._sar_distill_requested_freeze
    args.sar_distill_teacher_checkpoint = optional_string(args.sar_distill_teacher_checkpoint)
    for name in ("sar_distill_loss_weight", "sar_distill_shared_lr_scale", "sar_distill_unfrozen_lr"):
        value = getattr(args, name)
        if isinstance(value, bool):
            parser.error(f"--{name.replace('_', '-')} must be a positive finite number")
        try:
            value = float(value)
        except (ValueError, TypeError):
            parser.error(f"--{name.replace('_', '-')} must be a positive finite number")
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be a positive finite number")
        setattr(args, name, value)
    for name, minimum in (("sar_distill_warmup_steps", 0), ("sar_distill_microbatch_size", 1)):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            parser.error(f"--{name.replace('_', '-')} must be an integer >= {minimum}")
    if args.freeze_sar_branch is not False or args.freeze_backbone:
        parser.error("SAR distillation trains the SAR input/towers and shared backbone; use --no-freeze-sar-branch --no-freeze-backbone")
    if args.sar_branch_lr_scale != 1.0:
        parser.error("SAR distillation uses --sar-branch-lr-scale 1; set shared LR using --sar-distill-shared-lr-scale")
    if args.patch_size != 16 or args.opt_patch_embed_type != "conv_patch_bottleneck":
        parser.error("SAR distillation requires the P16 conv_patch_bottleneck student architecture")
    if args.prediction_type != "x0":
        parser.error("SAR distillation preserves Stage3 --prediction-type x0")
    if type(args.sar_distill_full_student) is not bool:
        parser.error("--sar-distill-full-student must be a boolean")
    if args.sar_distill_full_student and args.phase == "train" and not args.resume_from_checkpoint:
        parser.error("--sar-distill-full-student requires a full student training resume")
    if type(args.sar_distill_override_learning_rates) is not bool:
        parser.error("--sar-distill-override-learning-rates must be a boolean")
    if args.sar_distill_override_learning_rates and not (
            args.sar_distill_full_student and args.phase == "train" and args.resume_from_checkpoint):
        parser.error("--sar-distill-override-learning-rates requires full-student training resume")
    if args.repa_loss_weight != 0.0 and not (
            args.repa_loss_weight == 0.5 and (
                args.phase == "train" and args.resume_from_checkpoint
                or args.phase == "test" and args.checkpoint)):
        parser.error("New SAR distillation disables REPA; weight 0.5 is allowed only on full resume of a matching legacy student")
    if type(args.sar_distill_extend_training_horizon) is not bool:
        parser.error("--sar-distill-extend-training-horizon must be a boolean")
    if args.sar_distill_extend_training_horizon and not (
            args.phase == "train" and args.resume_from_checkpoint):
        parser.error("--sar-distill-extend-training-horizon requires a full student training resume")
    if type(args.sar_distill_num_processes) is not int or args.sar_distill_num_processes not in (1, 2):
        parser.error("--sar-distill-num-processes must be 1 or 2")
    if type(args.sar_distill_allow_topology_change) is not bool:
        parser.error("--sar-distill-allow-topology-change must be a boolean")
    if args.phase == "train" and (args.sar_distill_num_processes == 2 or args.sar_distill_allow_topology_change):
        if not (args.phase == "train" and args.resume_from_checkpoint and args.sar_distill_num_processes == 2):
            parser.error("Two-GPU SAR distillation requires a full student training resume")
        if args.batch_size != 8 or args.gradient_accumulation_steps != 1:
            parser.error("Two-GPU SAR distillation requires batch_size=8 and gradient_accumulation_steps=1 (effective batch 16)")
    if args.lr_scheduler != "constant" or args.num_warmup != 0 or args.lr_scheduler_start_step != 0:
        parser.error("SAR distillation uses constant LR without scheduler warmup; distillation has its own coefficient ramp")
    if args.init_from_pixel_checkpoint:
        parser.error("Initialize from --sar-distill-teacher-checkpoint; --init-from-pixel-checkpoint is not supported")
    for name in ("cdiff_loss", "fixmod_joint", "fixmod_checkpoint", "eo_patch_adaptation",
                 "fixmod_wavelet_color_fix", "use_ema", "mfs_loss_weight", "peak_loss_weight",
                 "seam_loss_weight", "patchgan_randpad_size", "validation_uncertainty", "dists_loss_weight"):
        if getattr(args, name):
            parser.error(f"This Stage3 SAR replacement experiment requires disabled {name}")
    for name, value in vars(args).items():
        if name.startswith("resume_") and isinstance(value, bool) and value:
            parser.error(f"SAR distillation uses its own source/resume transition; disable {name}")
    if args.resume_source_num_processes is not None:
        parser.error("Use --sar-distill-allow-topology-change for a checked SAR student topology transition")
    if args.phase == "train":
        if not args.sar_distill_teacher_checkpoint:
            parser.error("--sar-distill-teacher-checkpoint is required for training")
        if args.num_iter <= 60000 or args.lr_scheduler_num_steps != args.num_iter:
            parser.error("Set matching absolute --num-iter and --lr-scheduler-num-steps greater than 60000")
        if args.sar_distill_warmup_steps >= args.num_iter - 60000:
            parser.error("Distillation warmup must be shorter than the added training duration")
        if args.patchgan_loss_weight <= 0 or args.patchgan_discriminator_type != "sar_conditional":
            parser.error("Preserve the existing Stage3 SAR-conditional PatchGAN")
    return args


def train(args):
    from reflow_sar_distill_train import ReFlowSARDistillTrainer

    return vae_main.dual_main.train(args, trainer_class=ReFlowSARDistillTrainer)


def test(args):
    from reflow_sar_distill_train import ReFlowSARDistillTrainer

    return vae_main.dual_main.test(args, trainer_class=ReFlowSARDistillTrainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    vae_main.init_seed(arguments.seed)
    if arguments.phase == "train":
        train(arguments)
    else:
        test(arguments)
