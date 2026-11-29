"""Pixel EO generation with the released ReFlowSET SAR VAE and projection.

Stage 1 freezes SAR-specific weights; resume with --no-freeze-sar-branch
to train the projection and SAR transformer towers while retaining Adam state.
The SAR VAE always remains frozen. EO/shared transformers, the EO bottleneck,
RGB head, and EO-only REPA/PixelGen losses use the existing training loop.
"""
from __future__ import annotations

import argparse
import math

# Dependency imports may probe CUDA before torch reports itself initialized.
# Select visibility first so direct --gpu runs use the requested physical GPU.
if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports

    configure_cuda_before_imports()

import reflow_dual_stream_pixel_main as dual_main
from reflow_pixel_main import init_seed, optional_string
from reflow_pixel_main import merge_yaml_config as merge_pixel_config
from reflow_vae_pixel_train import ReFlowVAEPixelTrainer

DEFAULT_CONFIG = "configs/sar2opt_reflow_vae_pixel_frozen_sar.yaml"
DEFAULT_WORK_DIR = "./work_dir/sar2opt_reflow_vae_pixel_frozen_sar"


def get_parser():
    parser = dual_main.get_parser()
    parser.add_argument("--seam-loss-weight", type=float, default=0.0,
                        help="coefficient for FIT GT cross-boundary gradient matching plus eta-weighted predicted boundary jump; 0 disables")
    parser.add_argument("--seam-eta", type=float, default=0.5,
                        help="nonnegative weight of the predicted boundary jump magnitude within the seam loss")
    parser.add_argument("--seam-t-min", type=float, default=0.3,
                        help="apply seam supervision only at t >= this clean-time threshold, without VAPA")
    parser.add_argument("--seam-start-step", type=int, default=0,
                        help="absolute first step of the seam stage; preserve this on subsequent resumes")
    parser.add_argument("--seam-warmup-steps", type=int, default=0,
                        help="linearly ramp seam weight over this many updates after seam_start_step")
    parser.add_argument("--resume-add-seam", action=argparse.BooleanOptionalAction, default=False,
                        help="add seam supervision on full training resume while retaining all generator training state")
    parser.add_argument("--cdiff-loss", action=argparse.BooleanOptionalAction, default=False,
                        help="replace velocity MSE with the selected uncertainty objective; retain REPA and output perceptual losses")
    parser.add_argument("--cdiff-variant", choices=["literal", "uknow_beta_nll"], default="literal",
                        help="literal confidence residual norm, or U-Know Gaussian beta-NLL with a copied RGB Linear variance head")
    parser.add_argument("--cdiff-head", choices=["linear_patch", "frozen_rgb_conv"], default="linear_patch",
                        help="U-Know variance head: copied patch Linear, or a frozen independent RGB projection followed by spatial/time-conditioned convolutions")
    parser.add_argument("--cdiff-conv-hidden-channels", type=int, default=32)
    parser.add_argument("--cdiff-conv-initial-variance", type=float, default=0.05,
                        help="positive constant initial variance for the convolutional U-Know head")
    parser.add_argument("--validation-uncertainty", action=argparse.BooleanOptionalAction, default=False,
                        help="save confidence/variance panels from the final conditional sampling evaluation; test phase loads the saved auxiliary head")
    parser.add_argument("--cdiff-beta", type=float, default=1.0)
    parser.add_argument("--cdiff-tau", type=float, default=0.0)
    parser.add_argument("--cdiff-reduction", choices=["rms", "l2"], default="rms",
                        help="per-image unsquared norm, then batch mean: rms divides L2 by sqrt(C*H*W); l2 is the literal unnormalized norm")
    parser.add_argument("--cdiff-loss-weight", type=float, default=1.0)
    parser.add_argument("--cdiff-min-confidence", type=float, default=1e-3)
    parser.add_argument("--cdiff-max-confidence", type=float, default=10.0)
    parser.add_argument("--cdiff-initial-confidence", type=float, default=1.0)
    parser.add_argument("--cdiff-context", choices=["final_eo_tokens", "final_rgb_preprojection"],
                        default="final_eo_tokens",
                        help="confidence input: legacy final EO tokens, or the same post-LayerNorm/time-AdaLN feature that enters the RGB linear projection")
    parser.add_argument("--cdiff-detach-context", action=argparse.BooleanOptionalAction, default=True,
                        help="stop the confidence-head input gradient into the backbone; prediction gradients retain confidence weighting")
    parser.add_argument("--cdiff-detach-multiplier", action=argparse.BooleanOptionalAction, default=False,
                        help="literal: detach c**beta in residual; U-Know requires true for the outer variance**beta weight")
    parser.add_argument("--resume-add-cdiff", action=argparse.BooleanOptionalAction, default=False,
                        help="replace MSE and append a fresh confidence head/Adam after restoring a full P16 perceptual checkpoint")
    parser.add_argument("--resume-replace-cdiff-head", action=argparse.BooleanOptionalAction, default=False,
                        help="restore the linear U-Know generator state, then replace its variance head and Adam with a fresh frozen-RGB Conv head")
    parser.add_argument("--fixmod-joint", action=argparse.BooleanOptionalAction, default=False,
                        help="jointly train a small final-RGB postprocessor; FM/REPA stay raw, existing output losses backpropagate through FixMod into G")
    parser.add_argument("--fixmod-architecture", choices=["residual_cnn", "residual_unet"], default="residual_cnn",
                        help="legacy full-resolution residual CNN, or a small residual U-Net with two down/up stages")
    parser.add_argument("--fixmod-width", type=int, default=32)
    parser.add_argument("--fixmod-blocks", type=int, default=4)
    parser.add_argument("--fixmod-wavelet-color-fix", action=argparse.BooleanOptionalAction, default=False,
                        help="test only: restore low-frequency color from raw generated EO after FixMod; no GT/SAR color reference")
    parser.add_argument("--fixmod-wavelet-levels", type=int, default=5,
                        help="number of undecimated binomial low-pass stages (1..8; default 5)")
    parser.add_argument("--fixmod-wavelet-strength", type=float, default=1.0,
                        help="low-frequency color replacement strength in [0,1]; 0 leaves FixMod unchanged")
    parser.add_argument("--resume-add-fixmod", action=argparse.BooleanOptionalAction, default=False,
                        help="append a fresh FixMod/Adam after fully restoring the existing generator/discriminator checkpoint")
    parser.add_argument("--resume-wrapup-cdiff-fixmod", action=argparse.BooleanOptionalAction, default=False,
                        help="explicitly add a Conv U-Know variance head and joint residual FixMod to a full SAR-GAN checkpoint while extending the constant-LR horizon; disable on later resumes")
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_DIR,
                        sar_conditioning="reflow_vae", sarmae_checkpoint_path=None)
    parser.add_argument("--fixmod-checkpoint", type=optional_string, default=None,
                        help="optional TinyEOFixMod directory; phase=test only, applied once to final generated EO after all sampling/CFG")
    parser.add_argument("--eo-patch-adaptation", action=argparse.BooleanOptionalAction, default=False,
                        help="adapt a P16 pixel checkpoint to EO P32; keep SAR VAE/input/towers frozen at P16, use input replication and 5000-step backbone/head LR warmup")
    parser.add_argument("--sar-vae-model-name-or-path", type=optional_string, default=None,
                        help="defaults to the same model repository as the ReFlowSET transformer")
    parser.add_argument("--sar-vae-subfolder", type=optional_string, default="sar2opt/vae")
    parser.add_argument("--sar-vae-revision", type=optional_string, default=None,
                        help="defaults to the pinned ReFlowSET transformer revision")
    parser.add_argument("--sar-vae-dtype", choices=["fp32", "bf16", "fp16"], default="fp32")
    parser.add_argument("--sar-vae-input-size", type=int, default=512)
    parser.add_argument("--sar-vae-microbatch-size", type=int, default=1)
    parser.add_argument("--freeze-sar-branch", action=argparse.BooleanOptionalAction, default=True,
                        help="freeze the original SAR projection and the SAR towers; VAE stays frozen in either stage")
    parser.add_argument("--sar-branch-lr-scale", type=float, default=0.1,
                        help="SAR learning-rate multiplier relative to learning_rate once unfrozen")
    parser.add_argument("--resume-override-timestep-sampling",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="allow changing only uniform/logit_normal sampling on a full training resume")
    parser.add_argument("--resume-constant-learning-rate",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="on full resume, switch cosine/constant scheduling to the configured constant LR without resetting optimizer or global step")
    parser.add_argument("--resume-cosine-learning-rate",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="on full resume, apply local num_warmup steps from lr_scheduler_start_step then cosine decay to lr_scheduler_num_steps, retaining optimizer and global step")
    parser.add_argument("--resume-extend-training-horizon",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="with a constant or cosine resume override, allow increasing the absolute training and scheduler endpoints without resetting progress")
    parser.add_argument("--lr-scheduler-start-step", type=int, default=0,
                        help="absolute start of a resumed cosine stage; keep this fixed when resuming later checkpoints from the same stage")
    parser.add_argument("--resume-override-perceptual-weighting",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="allow changing only perceptual timestep weighting on a full training resume")
    parser.add_argument("--resume-add-patchgan",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="add a fresh SAR-conditional PatchGAN when fully resuming a checkpoint without GAN, retaining generator optimizer, scheduler, RNG and progress")
    parser.add_argument("--resume-disable-patchgan",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="disable existing SAR-conditional PatchGAN on full resume, retaining generator optimizer, scheduler, RNG and progress; requires GAN weight and RandPad size zero")
    parser.add_argument("--resume-add-mfs", action=argparse.BooleanOptionalAction, default=False,
                        help="add masked Fourier amplitude supervision on full resume; mfs_start_step must match the source global step")
    parser.add_argument("--mfs-loss-weight", type=float, default=0.0,
                        help="coefficient for masked mean RGB Fourier-amplitude L1, orthonormal FFT, without VAPA")
    parser.add_argument("--mfs-period", type=int, default=16,
                        help="artifact period in original output pixels, not FFT crop size")
    parser.add_argument("--mfs-band-half-width", type=int, default=1,
                        help="inclusive frequency-bin radius around harmonics; 1 selects three-bin bands")
    parser.add_argument("--mfs-t-min", type=float, default=0.3)
    parser.add_argument("--mfs-start-step", type=int, default=0)
    parser.add_argument("--mfs-warmup-steps", type=int, default=1000)
    parser.add_argument("--resume-add-peak", action=argparse.BooleanOptionalAction, default=False,
                        help="add local GT-excess Fourier log-power suppression on full resume; peak_start_step must match the source global step")
    parser.add_argument("--peak-loss-weight", type=float, default=0.0,
                        help="coefficient for local Fourier log-power excess above GT in artifact harmonic bands; 0 disables")
    parser.add_argument("--peak-period", type=int, default=16,
                        help="artifact period in original output pixels")
    parser.add_argument("--peak-crop-size", type=int, default=128,
                        help="side length of aligned, non-overlapping generated/GT FFT crops")
    parser.add_argument("--peak-band-half-width", type=int, default=1,
                        help="inclusive frequency-bin radius around artifact harmonics")
    parser.add_argument("--peak-eps", type=float, default=1e-6,
                        help="positive epsilon inside log(power + epsilon)")
    parser.add_argument("--peak-margin", type=float, default=0.0,
                        help="allowed generated-minus-GT excess in natural-log power before penalizing")
    parser.add_argument("--peak-t-min", type=float, default=0.3)
    parser.add_argument("--peak-start-step", type=int, default=0)
    parser.add_argument("--peak-warmup-steps", type=int, default=1000)
    parser.add_argument("--patchgan-randpad-size", type=int, default=0,
                        help="paired SAR/real/fake reflection padding before D and G adversarial forwards; 0 disables, 8 samples offsets 0..7")
    parser.add_argument("--resume-add-pixelgen",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="add output LPIPS/DINO on full resume from a non-perceptual, non-GAN checkpoint; pixelgen_start_step must equal its global step and generator optimizer state is retained")
    parser.add_argument("--resume-source-num-processes", type=int, default=None,
                        help="declare the source world size for an explicit full-state topology transition that preserves effective batch size")
    parser.add_argument("--resume-target-num-processes", type=int, choices=(1, 2), default=None,
                        help="declare the target process count for CPU preflight; training verifies the actual distributed world size")
    parser.add_argument("--checkpoint-milestone-steps", type=int, nargs="*", default=[],
                        help="preserve independent full checkpoints for these steps in milestones/, outside the rolling retention limit")
    parser.add_argument("--checkpoint-save-lock", type=optional_string, default=None,
                        help="shared lock file for serializing checkpoint writes across independent runs")
    parser.add_argument("--checkpoints-limit-include-latest",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="count the latest resumable checkpoint toward checkpoints_total_limit")
    parser.add_argument("--resume-one-step-finetuning",
                        action=argparse.BooleanOptionalAction, default=False,
                        help="fully resume an existing SAR-conditional GAN at t=0 only, opening the PatchGAN and output perceptual gates while retaining both models and optimizers")
    return parser


def merge_yaml_config(parser):
    args = merge_pixel_config(parser)
    if not isinstance(args.resume_wrapup_cdiff_fixmod, bool):
        parser.error("--resume-wrapup-cdiff-fixmod must be a YAML boolean or CLI toggle")
    wrapup_components = (args.cdiff_loss and args.cdiff_variant == "uknow_beta_nll"
                         and args.cdiff_head == "frozen_rgb_conv" and args.fixmod_joint
                         and args.patchgan_loss_weight > 0
                         and args.patchgan_discriminator_type == "sar_conditional")
    wrapup_add_flags = ("resume_add_cdiff", "resume_add_fixmod", "resume_constant_learning_rate",
                        "resume_extend_training_horizon")
    if args.resume_wrapup_cdiff_fixmod:
        if (args.phase != "train" or not args.resume_from_checkpoint or args.init_from_pixel_checkpoint
                or not wrapup_components or not all(getattr(args, name) is True for name in wrapup_add_flags)):
            parser.error("--resume-wrapup-cdiff-fixmod requires a full train resume with Conv U-Know, joint FixMod, existing SAR PatchGAN, --resume-add-cdiff, --resume-add-fixmod, --resume-constant-learning-rate and --resume-extend-training-horizon")
    elif args.phase == "train" and wrapup_components and any(getattr(args, name) for name in wrapup_add_flags):
        parser.error("Adding C-Diff/FixMod to SAR-GAN or extending this wrapup requires --resume-wrapup-cdiff-fixmod; later wrapup resumes disable all stage transition flags")
    for name in ("seam_loss_weight", "seam_eta", "seam_t_min"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")
    if args.seam_loss_weight < 0 or args.seam_eta < 0:
        parser.error("Seam weight and eta must be nonnegative")
    if not 0 <= args.seam_t_min <= 1:
        parser.error("--seam-t-min must be in [0,1]")
    for name in ("seam_start_step", "seam_warmup_steps"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be a nonnegative integer")
    if not isinstance(args.resume_add_seam, bool):
        parser.error("--resume-add-seam must be a YAML boolean or CLI toggle")
    if args.phase == "train":
        if args.resume_add_seam and (args.seam_loss_weight <= 0 or not args.resume_from_checkpoint
                                     or args.init_from_pixel_checkpoint):
            parser.error("--resume-add-seam requires positive --seam-loss-weight and a full training resume")
        if args.seam_loss_weight > 0 and args.seam_start_step >= args.num_iter:
            parser.error("--seam-start-step must be smaller than --num-iter")
    if not isinstance(args.validation_uncertainty, bool):
        parser.error("--validation-uncertainty must be a boolean")
    if args.validation_uncertainty and args.phase == "train" and not args.cdiff_loss:
        parser.error("--validation-uncertainty requires confidence/variance-head training")
    if args.cdiff_variant not in ("literal", "uknow_beta_nll"):
        parser.error("--cdiff-variant must be literal or uknow_beta_nll")
    for name in ("cdiff_loss", "cdiff_detach_context", "cdiff_detach_multiplier", "resume_add_cdiff",
                 "resume_replace_cdiff_head"):
        if not isinstance(getattr(args, name), bool):
            parser.error(f"{name} must be a boolean")
    for name in ("cdiff_beta", "cdiff_tau", "cdiff_loss_weight", "cdiff_min_confidence",
                 "cdiff_max_confidence", "cdiff_initial_confidence", "cdiff_conv_initial_variance"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")
    if (args.cdiff_beta < 0 or (args.cdiff_variant == "literal" and args.cdiff_beta == 0)
            or args.cdiff_loss_weight < 0):
        parser.error("C-Diff beta must be positive and loss weight must be nonnegative")
    if not 0 < args.cdiff_min_confidence < args.cdiff_initial_confidence < args.cdiff_max_confidence:
        parser.error("C-Diff confidence bounds require 0 < min < initial < max")
    if args.cdiff_reduction not in ("rms", "l2"):
        parser.error("--cdiff-reduction must be rms or l2")
    if args.cdiff_context not in ("final_eo_tokens", "final_rgb_preprojection"):
        parser.error("--cdiff-context must be final_eo_tokens or final_rgb_preprojection")
    if args.cdiff_head not in ("linear_patch", "frozen_rgb_conv"):
        parser.error("--cdiff-head must be linear_patch or frozen_rgb_conv")
    if (isinstance(args.cdiff_conv_hidden_channels, bool)
            or not isinstance(args.cdiff_conv_hidden_channels, int)
            or args.cdiff_conv_hidden_channels < 1):
        parser.error("--cdiff-conv-hidden-channels must be a positive integer")
    if args.cdiff_conv_initial_variance <= 1e-6:
        parser.error("--cdiff-conv-initial-variance must be greater than the 1e-6 variance floor")
    if args.cdiff_head == "frozen_rgb_conv" and (not args.cdiff_loss or args.cdiff_variant != "uknow_beta_nll"):
        parser.error("--cdiff-head frozen_rgb_conv requires --cdiff-loss and --cdiff-variant uknow_beta_nll")
    if args.resume_add_cdiff and args.resume_replace_cdiff_head:
        parser.error("--resume-add-cdiff and --resume-replace-cdiff-head are mutually exclusive")
    if args.phase == "train" and args.resume_replace_cdiff_head and (
            not args.resume_from_checkpoint
            or not args.cdiff_loss or args.cdiff_variant != "uknow_beta_nll"
            or args.cdiff_head != "frozen_rgb_conv"):
        parser.error("--resume-replace-cdiff-head requires a full train-phase U-Know resume with --cdiff-head frozen_rgb_conv")
    if args.phase == "train" and args.resume_add_cdiff and (not args.cdiff_loss or not args.resume_from_checkpoint):
        parser.error("--resume-add-cdiff requires --cdiff-loss and a full training resume")
    if args.cdiff_loss and args.phase == "train":
        if args.cdiff_variant == "uknow_beta_nll":
            if (args.cdiff_context != "final_rgb_preprojection" or args.cdiff_detach_context
                    or not args.cdiff_detach_multiplier):
                parser.error("U-Know requires final_rgb_preprojection, no feature detach, and detached outer variance multiplier")
        if not args.resume_from_checkpoint or args.init_from_pixel_checkpoint:
            parser.error("C-Diff training requires a full --resume-from-checkpoint")
        if args.cdiff_loss_weight <= 0:
            parser.error("Enabled C-Diff training requires a positive --cdiff-loss-weight")
        if args.lr_scheduler != "constant" or args.num_warmup != 0 or args.use_ema:
            parser.error("C-Diff continuation currently requires constant LR, no warmup, and no EMA")
        if args.patch_size != 16 or args.eo_patch_adaptation or not args.freeze_sar_branch:
            parser.error("C-Diff continuation currently requires P16 with a frozen SAR branch")
        if args.mixed_precision == "fp16":
            parser.error("C-Diff continuation supports bf16 or no mixed precision")
        if args.fixmod_checkpoint or ((args.patchgan_loss_weight != 0 or args.fixmod_joint) and not wrapup_components):
            parser.error("C-Diff continuation currently requires disabled PatchGAN and FixMod")
        cdiff_transition_flags = (
            "resume_override_learning_rates", "resume_constant_learning_rate", "resume_cosine_learning_rate",
            "resume_extend_training_horizon", "resume_override_timestep_sampling", "resume_override_perceptual_weighting",
            "resume_add_pixelgen", "resume_add_patchgan", "resume_disable_patchgan", "resume_add_mfs",
            "resume_add_peak", "resume_one_step_finetuning", "resume_add_fixmod",
        )
        if any(getattr(args, name) for name in cdiff_transition_flags
               if not (args.resume_wrapup_cdiff_fixmod and name in wrapup_add_flags)):
            parser.error("C-Diff continuation preserves the source recipe; disable other resume transition overrides")
        if wrapup_components and (args.resume_replace_cdiff_head or args.resume_add_seam
                                  or args.mfs_loss_weight != 0 or args.peak_loss_weight != 0
                                  or args.seam_loss_weight != 0 or args.patchgan_randpad_size != 0):
            parser.error("C-Diff/FixMod wrapup preserves SAR-GAN without head replacement, MFS, peak, seam or RandPad changes")
    for name in ("fixmod_joint", "resume_add_fixmod", "fixmod_wavelet_color_fix"):
        if not isinstance(getattr(args, name), bool):
            parser.error(f"{name} must be a boolean")
    if args.fixmod_architecture not in ("residual_cnn", "residual_unet"):
        parser.error("--fixmod-architecture must be residual_cnn or residual_unet")
    for name in ("fixmod_width", "fixmod_blocks"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            parser.error(f"{name} must be a positive integer")
    if args.resume_add_fixmod and (not args.fixmod_joint or args.phase != "train" or not args.resume_from_checkpoint):
        parser.error("--resume-add-fixmod requires --fixmod-joint and a full training resume")
    if args.fixmod_joint and args.phase == "train":
        if not args.resume_from_checkpoint or args.init_from_pixel_checkpoint:
            parser.error("--fixmod-joint training requires a full --resume-from-checkpoint")
        if args.lr_scheduler != "constant" or args.num_warmup != 0 or args.use_ema or args.eo_patch_adaptation:
            parser.error("Joint FixMod currently requires the constant-LR non-EMA P16 recipe without warmup")
        if args.patch_size != 16 or args.mixed_precision == "fp16":
            parser.error("Joint FixMod supports P16 with bf16 or no mixed precision")
        if not any(float(getattr(args, name, 0)) > 0 for name in (
            "pixelgen_lpips_weight", "pixelgen_dino_weight", "dists_loss_weight",
            "patchgan_loss_weight", "mfs_loss_weight", "peak_loss_weight",
        )):
            parser.error("Joint FixMod requires at least one existing output loss")
    if args.fixmod_checkpoint is not None and not isinstance(args.fixmod_checkpoint, str):
        parser.error("--fixmod-checkpoint must be a path string or null")
    args.fixmod_checkpoint = optional_string(args.fixmod_checkpoint)
    if args.fixmod_checkpoint and args.phase != "test":
        parser.error("--fixmod-checkpoint requires --phase test; train the postprocessor with the dedicated FixMod training entry point")
    levels = args.fixmod_wavelet_levels
    if isinstance(levels, bool) or not isinstance(levels, int) or not 1 <= levels <= 8:
        parser.error("--fixmod-wavelet-levels must be an integer in [1,8]")
    strength = args.fixmod_wavelet_strength
    if (isinstance(strength, bool) or not isinstance(strength, (int, float))
            or not math.isfinite(strength) or not 0 <= strength <= 1):
        parser.error("--fixmod-wavelet-strength must be finite and in [0,1]")
    if args.fixmod_wavelet_color_fix and args.phase != "test":
        parser.error("--fixmod-wavelet-color-fix requires --phase test; this option is an inference-only comparison")
    for name in ("peak_loss_weight", "peak_eps", "peak_margin", "peak_t_min"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")
    if args.peak_loss_weight < 0 or args.peak_margin < 0 or args.peak_eps <= 0:
        parser.error("Peak weight and margin must be nonnegative, and peak_eps must be positive")
    if not 0 <= args.peak_t_min <= 1:
        parser.error("--peak-t-min must be in [0,1]")
    for name in ("peak_period", "peak_crop_size", "peak_band_half_width", "peak_start_step", "peak_warmup_steps"):
        value = getattr(args, name)
        minimum = 2 if name == "peak_period" else 1 if name == "peak_crop_size" else 0
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            parser.error(f"--{name.replace('_', '-')} must be an integer >= {minimum}")
    if args.peak_loss_weight > 0:
        if args.sar_vae_input_size % args.peak_crop_size:
            parser.error("--peak-crop-size must divide --sar-vae-input-size exactly")
        from reflow_peak import build_peak_mask
        try:
            build_peak_mask(args.peak_crop_size, args.peak_crop_size,
                            period=args.peak_period, band_half_width=args.peak_band_half_width)
        except (ValueError, TypeError) as error:
            parser.error(str(error))
        if args.peak_start_step >= args.num_iter and args.phase == "train":
            parser.error("--peak-start-step must be smaller than --num-iter")
    for name in ("mfs_loss_weight", "mfs_t_min"):
        raw = getattr(args, name)
        if isinstance(raw, bool) or not isinstance(raw, (int, float)) or not math.isfinite(raw):
            parser.error(f"--{name.replace('_', '-')} must be a finite number")
    if args.mfs_loss_weight < 0 or not 0 <= args.mfs_t_min <= 1:
        parser.error("MFS weight must be nonnegative and mfs_t_min must be in [0,1]")
    for name in ("mfs_period", "mfs_band_half_width", "mfs_start_step", "mfs_warmup_steps", "patchgan_randpad_size"):
        value = getattr(args, name)
        if isinstance(value, bool) or not isinstance(value, int) or value < (1 if name == "mfs_period" else 0):
            parser.error(f"--{name.replace('_', '-')} must be a {'positive' if name == 'mfs_period' else 'nonnegative'} integer")
    if args.mfs_loss_weight > 0:
        from reflow_mfs import build_mfs_mask
        try:
            build_mfs_mask(args.sar_vae_input_size, args.sar_vae_input_size,
                           period=args.mfs_period, band_half_width=args.mfs_band_half_width)
        except (ValueError, TypeError) as error:
            parser.error(str(error))
        if args.mfs_start_step >= args.num_iter and args.phase == "train":
            parser.error("--mfs-start-step must be smaller than --num-iter")
    if args.patchgan_randpad_size and (
        args.patchgan_loss_weight <= 0 or args.patchgan_discriminator_type != "sar_conditional"
    ):
        parser.error("--patchgan-randpad-size requires an enabled SAR-conditional PatchGAN")
    if args.patchgan_randpad_size >= args.sar_vae_input_size:
        parser.error("--patchgan-randpad-size must be smaller than the input size for reflect padding")
    if args.sar_conditioning != "reflow_vae":
        parser.error("this entry point requires ReFlowSET VAE SAR conditioning")
    if not isinstance(args.eo_patch_adaptation, bool):
        parser.error("--eo-patch-adaptation must be a YAML boolean or CLI toggle")
    if args.eo_patch_adaptation:
        if args.patch_size != 32 or args.opt_patch_embed_type != "conv_patch_bottleneck":
            parser.error("--eo-patch-adaptation requires --patch-size 32 and conv_patch_bottleneck")
        if not args.freeze_sar_branch:
            parser.error("EO-only patch adaptation requires --freeze-sar-branch; SAR stays P16")
        if args.phase == "train":
            if not (args.init_from_pixel_checkpoint or args.resume_from_checkpoint):
                parser.error("EO patch adaptation requires --init-from-pixel-checkpoint (P16), or --resume-from-checkpoint (adapted P32)")
            if args.learning_rate != 5e-5 or args.backbone_lr_scale != 1.0:
                parser.error("Paper EO patch adaptation uses learning_rate=5e-5 and backbone_lr_scale=1")
            if args.lr_scheduler != "constant" or args.num_warmup != 5000:
                parser.error("EO patch adaptation requires lr_scheduler=constant and num_warmup=5000; input is exempt from warmup")
            if args.num_iter <= 5000:
                parser.error("EO patch adaptation num_iter must exceed the 5000-step warmup")
            if args.pixelgen_start_step != 0 or args.pixelgen_warmup_steps != 0:
                parser.error("EO patch adaptation preserves mature perceptual losses: pixelgen_start_step=0 and pixelgen_warmup_steps=0")
            if args.patchgan_loss_weight != 0:
                parser.error("EO patch adaptation keeps the existing perceptual stage; disable PatchGAN")
            if args.repa_projector_checkpoint is not None:
                parser.error("EO patch adaptation transfers the source REPA projector; no external projector checkpoint")
            if args.lr_scheduler_start_step != 0 or any(getattr(args, name) for name in (
                "resume_override_learning_rates", "resume_constant_learning_rate", "resume_cosine_learning_rate",
                "resume_extend_training_horizon", "resume_override_timestep_sampling", "resume_override_perceptual_weighting",
                "resume_add_pixelgen", "resume_add_patchgan", "resume_disable_patchgan", "resume_add_mfs", "resume_add_peak", "resume_one_step_finetuning",
            )):
                parser.error("EO patch adaptation uses its own fresh stage/scheduler; disable legacy resume transition overrides")
    milestones = args.checkpoint_milestone_steps
    if not isinstance(milestones, list) or any(
        isinstance(step, bool) or not isinstance(step, int) or step <= 0
        for step in milestones
    ):
        parser.error("--checkpoint-milestone-steps must be a list of positive integer steps")
    args.checkpoint_milestone_steps = sorted(set(milestones))
    if not isinstance(args.checkpoints_limit_include_latest, bool):
        parser.error("--checkpoints-limit-include-latest must be a YAML boolean or CLI toggle")
    if args.checkpoint_save_lock is not None and not isinstance(args.checkpoint_save_lock, str):
        parser.error("--checkpoint-save-lock must be a path string or null")
    args.checkpoint_save_lock = optional_string(args.checkpoint_save_lock)
    if not isinstance(args.freeze_sar_branch, bool):
        parser.error("--freeze-sar-branch must be a YAML boolean or CLI toggle")
    if args.phase == "train" and not args.freeze_sar_branch and not args.resume_from_checkpoint:
        parser.error("SAR unfreezing requires --resume-from-checkpoint to preserve the adaptation state")
    if not isinstance(args.resume_override_timestep_sampling, bool):
        parser.error("--resume-override-timestep-sampling must be a YAML boolean or CLI toggle")
    if args.resume_override_timestep_sampling and (
        args.phase != "train" or not args.resume_from_checkpoint
    ):
        parser.error("--resume-override-timestep-sampling requires a train-phase full resume")
    for name in ("resume_constant_learning_rate", "resume_cosine_learning_rate",
                 "resume_extend_training_horizon", "resume_override_perceptual_weighting",
                 "resume_add_patchgan", "resume_disable_patchgan", "resume_add_pixelgen", "resume_add_mfs", "resume_add_peak", "resume_one_step_finetuning"):
        flag = "--" + name.replace("_", "-")
        if not isinstance(getattr(args, name), bool):
            parser.error(f"{flag} must be a YAML boolean or a CLI toggle")
        if getattr(args, name) and (args.phase != "train" or not args.resume_from_checkpoint):
            parser.error(f"{flag} requires a train-phase full resume")
    if args.resume_add_patchgan and (
        args.patchgan_loss_weight <= 0 or args.patchgan_discriminator_type != "sar_conditional"
    ):
        parser.error("--resume-add-patchgan requires positive --patchgan-loss-weight and --patchgan-discriminator-type sar_conditional")
    if args.resume_disable_patchgan and (
        args.patchgan_loss_weight != 0 or args.patchgan_randpad_size != 0
        or args.resume_add_patchgan
    ):
        parser.error("--resume-disable-patchgan requires --patchgan-loss-weight 0, --patchgan-randpad-size 0 and --no-resume-add-patchgan")
    if args.resume_add_mfs and args.mfs_loss_weight <= 0:
        parser.error("--resume-add-mfs requires positive --mfs-loss-weight")
    if args.resume_add_peak and args.peak_loss_weight <= 0:
        parser.error("--resume-add-peak requires positive --peak-loss-weight")
    if args.resume_add_pixelgen and (
        max(args.pixelgen_lpips_weight, args.pixelgen_dino_weight) <= 0
        or args.patchgan_loss_weight != 0
    ):
        parser.error("--resume-add-pixelgen requires positive output perceptual weight and disabled PatchGAN")
    source_processes = args.resume_source_num_processes
    if args.resume_target_num_processes is not None and (
        args.phase != "train" or not args.resume_from_checkpoint or source_processes is None
    ):
        parser.error("--resume-target-num-processes requires a train-phase full resume and --resume-source-num-processes")
    if source_processes is not None:
        if isinstance(source_processes, bool) or not isinstance(source_processes, int) or source_processes < 1:
            parser.error("--resume-source-num-processes must be a positive integer")
        if args.phase != "train" or not args.resume_from_checkpoint:
            parser.error("--resume-source-num-processes requires a train-phase full resume")
    if args.resume_one_step_finetuning and (
        args.force_zero_t_ratio != 1.0 or isinstance(args.force_zero_t_ratio, bool)
        or args.patchgan_clean_t_min != 0.0 or args.pixelgen_t_min != 0.0
        or args.patchgan_loss_weight <= 0 or args.patchgan_discriminator_type != "sar_conditional"
    ):
        parser.error("--resume-one-step-finetuning requires --force-zero-t-ratio 1, --patchgan-clean-t-min 0, --pixelgen-t-min 0 and an enabled SAR-conditional PatchGAN")
    if args.resume_constant_learning_rate and (args.lr_scheduler != "constant" or args.num_warmup != 0):
        parser.error("--resume-constant-learning-rate requires --lr-scheduler constant --num-warmup 0")
    if args.resume_constant_learning_rate and args.resume_cosine_learning_rate:
        parser.error("constant and cosine resume overrides are mutually exclusive")
    if args.resume_extend_training_horizon and not (
        args.resume_cosine_learning_rate or args.resume_constant_learning_rate
    ):
        parser.error("--resume-extend-training-horizon requires --resume-cosine-learning-rate or --resume-constant-learning-rate")
    start = args.lr_scheduler_start_step
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        parser.error("--lr-scheduler-start-step must be a nonnegative integer")
    end = args.lr_scheduler_num_steps if args.lr_scheduler_num_steps is not None else args.num_iter
    if start >= end:
        parser.error("--lr-scheduler-start-step must be smaller than the absolute scheduler endpoint")
    if start > 0 or args.resume_cosine_learning_rate:
        if args.lr_scheduler != "cosine":
            parser.error("resumed cosine scheduling requires --lr-scheduler cosine")
        warmup = args.num_warmup
        if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup < end - start:
            parser.error("--num-warmup must be a nonnegative integer smaller than the resumed schedule duration")
        if args.phase == "train" and not args.resume_from_checkpoint:
            parser.error("--lr-scheduler-start-step requires a full training resume")
    try:
        scale = float(args.sar_branch_lr_scale)
    except (TypeError, ValueError):
        parser.error("--sar-branch-lr-scale must be finite and positive")
    if isinstance(args.sar_branch_lr_scale, bool) or not math.isfinite(scale) or scale <= 0:
        parser.error("--sar-branch-lr-scale must be finite and positive")
    args.sar_branch_lr_scale = scale
    if args.freeze_backbone or args.backbone_lr_scale == 0:
        parser.error("this recipe trains the EO/shared backbone; use --freeze-sar-branch for SAR-only freezing")
    if args.sar_vae_input_size != 512:
        parser.error("the current SAR2OPT VAE/pixel recipe requires --sar-vae-input-size 512")
    if (isinstance(args.sar_vae_microbatch_size, bool)
            or not isinstance(args.sar_vae_microbatch_size, int)
            or args.sar_vae_microbatch_size < 1):
        parser.error("--sar-vae-microbatch-size must be a positive integer")
    if args.sar_vae_dtype not in {"fp32", "bf16", "fp16"}:
        parser.error("--sar-vae-dtype must be fp32, bf16, or fp16")
    for split in ("train", "test"):
        if getattr(args, f"{split}_feeder") != "feeders.feeder.SAROptFeeder":
            parser.error("the pretrained SAR VAE recipe requires SAROptFeeder with uint8/127.5-1 normalization")
    args.sar_vae_model_name_or_path = (
        optional_string(args.sar_vae_model_name_or_path) or args.reflow_model_name_or_path
    )
    args.sar_vae_subfolder = optional_string(args.sar_vae_subfolder)
    args.sar_vae_revision = optional_string(args.sar_vae_revision) or args.reflow_revision
    # Internal compatibility with the shared trainer's frozen-encoder hook;
    # no SARMAE weights or ViT feature extraction are used by this entry point.
    args.sarmae_dtype = args.sar_vae_dtype
    args.sarmae_input_size = args.sar_vae_input_size
    args.sarmae_microbatch_size = args.sar_vae_microbatch_size
    return args


def train(args):
    return dual_main.train(args, trainer_class=ReFlowVAEPixelTrainer)


def test(args):
    return dual_main.test(args, trainer_class=ReFlowVAEPixelTrainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    init_seed(arguments.seed)
    if arguments.phase == "train":
        train(arguments)
    else:
        test(arguments)
