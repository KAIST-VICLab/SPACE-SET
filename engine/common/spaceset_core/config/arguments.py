"""Command-line options shared by ReFlow pixel trainers."""

from __future__ import annotations

import argparse

import yaml


class YamlAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        setattr(namespace, self.dest, yaml.safe_load(values))


def optional_string(value):
    if value is None:
        return None
    if isinstance(value, str) and value.strip().lower() in {
        "", "null", "none", "~"
    }:
        return None
    return str(value)


def add_main_lfa_endpoint(parser, native_end):
    parser.add_argument("--main-stop-at", type=int, choices=(130000, native_end),
                        default=native_end, help="Stop at a saved LFA milestone with the original LR schedule.")


def get_parser():
    parser = argparse.ArgumentParser(
        description=(
            "ReFlowSET-initialized PointDiT-style pixel DiT with frozen "
            "multi-layer SARMAE conditioning and native block-8 REPA"
        )
    )
    parser.add_argument(
        "--config", default="configs/sar2opt_reflow_pixel_x0_repa.yaml"
    )
    parser.add_argument(
        "--work-dir",
        default=(
            "./work_dir/"
            "sar2opt_reflow_sarmae4_pointdit_optbottleneck_x0_native_repa"
        ),
    )
    parser.add_argument("--phase", choices=["train", "test"], default="train")
    parser.add_argument("--seed", type=int, default=2025)
    parser.add_argument("--gpu", type=int, default=0)

    # Paired images. Separate train/test feeder classes prevent a mixed train
    # set from leaking into validation.
    parser.add_argument(
        "--train-feeder", default="feeders.feeder.SAROptFeeder"
    )
    parser.add_argument(
        "--test-feeder", default="feeders.feeder.SAROptFeeder"
    )
    parser.add_argument("--train-feeder-args", action=YamlAction, default={})
    parser.add_argument("--test-feeder-args", action=YamlAction, default={})
    parser.add_argument("--num-worker", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--test-batch-size", type=int, default=1)

    # Published ReFlowSET SAR2Opt transformer. The active EO transformer trunk,
    # time embedding, and final AdaLN are transferred; the OPT bottleneck embed,
    # PointDiT-style joint input projection, and RGB patch head are new.
    parser.add_argument(
        "--reflow-model-name-or-path",
        default="JeonghyeokDo/ReFlowSET",
    )
    parser.add_argument(
        "--reflow-subfolder", type=optional_string,
        default="sar2opt/transformer",
    )
    parser.add_argument(
        "--reflow-revision", type=optional_string, default=None
    )
    parser.add_argument(
        "--cache-dir", type=optional_string, default=None
    )
    parser.add_argument(
        "--local-files-only", action=argparse.BooleanOptionalAction,
        default=False,
    )

    # Pixel/SAR token adapters. SARMAE is a permanently frozen ViT-L/16. Its
    # normalized, CLS-free intermediate patch tokens are channel-concatenated
    # before the trainable joint projection.
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument(
        "--sarmae-checkpoint-path",
        default="../checkpoints/checkpoint_epoch_0002.pth",
    )
    parser.add_argument(
        "--sarmae-variant", choices=["base", "large"], default="large"
    )
    parser.add_argument(
        "--sarmae-dtype",
        choices=["fp32", "fp16", "bf16"],
        default="bf16",
    )
    parser.add_argument("--sarmae-input-size", type=int, default=512)
    parser.add_argument(
        "--sarmae-num-intermediate-layers", type=int, default=4
    )
    parser.add_argument(
        "--sarmae-layer-indices",
        action=YamlAction,
        default=[5, 11, 17, 23],
        help=(
            "Optional zero-based SARMAE block indices as a YAML list. Use "
            "null to select PointDiT-style equal spacing automatically."
        ),
    )
    parser.add_argument("--sarmae-microbatch-size", type=int, default=1)
    parser.add_argument("--opt-token-dim", type=int, default=1024)
    parser.add_argument(
        "--opt-patch-embed-type",
        choices=["conv_patch_bottleneck", "conv_patch"],
        default="conv_patch_bottleneck",
        help=(
            "conv_patch uses one Conv2d(3,D,P16/16); "
            "conv_patch_bottleneck uses a K-wide two-convolution projection"
        ),
    )
    parser.add_argument(
        "--opt-patch-embed-bottleneck-dim",
        type=int,
        default=128,
        help=(
            "K in Conv2d(3,K,P16/16) -> Conv2d(K,D,1); D is the fixed "
            "ReFlowSET hidden width; ignored with conv_patch"
        ),
    )
    parser.add_argument(
        "--freeze-backbone", action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--gradient-checkpointing", action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Rectified flow. The deployed head predicts RGB x0 patches, while the
    # optimization target remains the flow velocity field.
    parser.add_argument("--prediction-type", choices=["x0"], default="x0")
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument(
        "--flow-timestep-sampling",
        choices=["uniform", "logit_normal"],
        default="uniform",
    )
    parser.add_argument("--logit-normal-mean", type=float, default=0.0)
    parser.add_argument("--logit-normal-std", type=float, default=1.0)
    parser.add_argument(
        "--flow-time-convention",
        choices=["unscaled", "legacy_eps_scaled"],
        default="unscaled",
        help="unscaled flow time, or the original (1-eps)-scaled training and inference grid",
    )
    parser.add_argument(
        "--flow-timestep-eps",
        type=float,
        default=0.05,
        help=(
            "Velocity denominator floor; legacy_eps_scaled also uses "
            "1-eps as the training-time scale and inference endpoint"
        ),
    )
    parser.add_argument(
        "--force-zero-t-ratio",
        type=float,
        default=0.0,
        help=(
            "Probability of replacing a sampled training timestep with exactly "
            "t=0 (PointDiT rectified sampling); the input remains Gaussian noise"
        ),
    )
    parser.add_argument("--condition-drop-prob", type=float, default=0.1)

    # Native ReFlowSET REPA: block-8 fused hidden -> 3-layer projector, aligned
    # against frozen clean-GT DINO patch tokens.
    parser.add_argument("--repa-loss-weight", type=float, default=0.5)
    parser.add_argument("--repa-time-gamma", type=float, default=0.0,
                        help="multiply per-sample REPA by max(1-t, perceptual_time_eps)^(-gamma)")
    parser.add_argument("--pixelgen-time-gamma", type=float, default=0.0,
                        help="multiply per-sample LPIPS and output DINO losses by inverse-time weights")
    parser.add_argument("--perceptual-time-eps", type=float, default=0.05,
                        help="denominator floor shared by REPA and PixelGen time weights; no mean normalization")
    parser.add_argument("--repa-block", type=int, default=8)
    parser.add_argument("--repa-dim", type=int, default=1024)
    parser.add_argument(
        "--repa-projector-checkpoint",
        type=optional_string,
        default=None,
        help=(
            "Optional separately-saved native projector state. The public "
            "ReFlowSET transformer checkpoint does not contain this module."
        ),
    )
    parser.add_argument(
        "--repa-model-name-or-path",
        default="facebook/dinov3-vitl16-pretrain-lvd1689m",
    )
    parser.add_argument(
        "--repa-revision", type=optional_string, default=None
    )
    parser.add_argument("--repa-input-size", type=int, default=512)
    parser.add_argument("--repa-microbatch-size", type=int, default=1)
    parser.add_argument(
        "--repa-timestep-weighting",
        choices=["none", "linear_t"],
        default="linear_t",
    )
    parser.add_argument(
        "--repa-teacher-dtype",
        choices=["fp32", "fp16", "bf16"],
        default="bf16",
    )
    parser.add_argument(
        "--repa-trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    # Optimizer/checkpointing.
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--lr-scheduler", default="cosine")
    parser.add_argument("--num-iter", type=int, default=20000)
    parser.add_argument(
        "--lr-scheduler-num-steps",
        type=int,
        default=None,
        help=(
            "learning-rate schedule horizon; defaults to --num-iter and may "
            "be longer when training stops before the schedule finishes"
        ),
    )
    parser.add_argument("--num-warmup", type=int, default=1000)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument(
        "--mixed-precision", choices=["no", "fp16", "bf16"], default="bf16"
    )
    parser.add_argument(
        "--resume-from-checkpoint", type=optional_string, default=None
    )
    parser.add_argument(
        "--resume-override-learning-rates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "on full resume, apply configured learning-rate bases at the saved "
            "scheduler step while retaining optimizer moments and training state"
        ),
    )
    parser.add_argument(
        "--init-from-pixel-checkpoint",
        type=optional_string,
        default=None,
        help=(
            "strict model-only warm start for a new optimization stage; "
            "optimizer, scheduler, RNG, epoch, and global step are reset"
        ),
    )
    parser.add_argument("--checkpoint", type=optional_string, default=None)
    parser.add_argument(
        "--use-ema",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="maintain FP32 exponential moving averages after optimizer updates",
    )
    parser.add_argument("--ema-decay", type=float, default=0.9999)
    parser.add_argument(
        "--eval-weights",
        choices=["auto", "raw", "ema"],
        default="auto",
        help="validation/test weights; auto uses EMA when available, otherwise raw",
    )
    parser.add_argument(
        "--init-weights",
        choices=["raw", "ema"],
        default="raw",
        help="weights to load for --init-from-pixel-checkpoint model-only warm starts",
    )

    # Optional x0-space perceptual adaptation. DISTS is fixed; gradients flow
    # only through its generated-image input back into the pixel model.
    parser.add_argument("--dists-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--dists-loss-size",
        type=int,
        default=0,
        help=(
            "maximum image side used by training DISTS; zero keeps full "
            "resolution and values >=32 enable aspect-preserving downsampling"
        ),
    )
    parser.add_argument(
        "--dists-time-gamma",
        type=float,
        default=0.0,
        help=(
            "exponent in the per-example DISTS VAPA factor "
            "max(1-t, eps)^(-gamma); zero gives ordinary mean DISTS"
        ),
    )
    parser.add_argument(
        "--dists-time-eps",
        type=float,
        default=None,
        help=(
            "denominator floor for DISTS VAPA; by default reuse "
            "--flow-timestep-eps"
        ),
    )
    parser.add_argument(
        "--dists-loss-warmup-steps",
        type=int,
        default=0,
        help=(
            "linearly ramp the DISTS coefficient over the first N updates "
            "of this optimization stage"
        ),
    )

    # Optional PixelGen-style predicted-image guidance. The existing losses
    # and teacher-loading behavior are unchanged while both weights are zero.
    parser.add_argument("--pixelgen-lpips-weight", type=float, default=0.0)
    parser.add_argument("--pixelgen-dino-weight", type=float, default=0.0)
    parser.add_argument(
        "--pixelgen-t-min",
        type=float,
        default=0.3,
        help="apply output perceptual losses only where data-directed flow t is at least this value",
    )
    parser.add_argument(
        "--pixelgen-start-step", type=int, default=0,
        help="first global optimizer step at which output perceptual losses are active",
    )
    parser.add_argument(
        "--pixelgen-warmup-steps", type=int, default=500,
        help="linearly ramp output perceptual losses from --pixelgen-start-step",
    )
    parser.add_argument(
        "--pixelgen-dino-model-name-or-path",
        type=optional_string,
        default="facebook/dinov2-base",
    )
    parser.add_argument(
        "--pixelgen-dino-revision", type=optional_string, default=None
    )
    parser.add_argument("--pixelgen-microbatch-size", type=int, default=1)
    parser.add_argument(
        "--pixelgen-feature-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recompute predicted-image teacher features during backward to reduce memory",
    )

    # Optional adversarial guidance: the existing optical-only SDXL projection
    # or a convolutional discriminator conditioned on the paired SAR image.
    # The entire path is dormant when patchgan_loss_weight is zero.
    parser.add_argument("--patchgan-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--patchgan-discriminator-type",
        choices=["sdxl_optical", "sar_conditional", "dino_multilayer"],
        default="sdxl_optical",
        help="SDXL, SAR-conditioned PatchGAN, or DINO features (dedicated DINO GAN entry)",
    )
    parser.add_argument("--patchgan-base-channels", type=int, default=64,
                        help="first convolution width of the SAR-conditional PatchGAN")
    parser.add_argument("--patchgan-num-layers", type=int, default=3,
                        help="stride-2 convolution count of the SAR-conditional PatchGAN")
    parser.add_argument("--patchgan-start-step", type=int, default=0,
                        help="absolute GAN stage origin; warmup uses steps since this origin, which stays fixed on later resumes")
    parser.add_argument(
        "--patchgan-model-name-or-path",
        type=optional_string,
        default="stabilityai/stable-diffusion-xl-base-1.0",
    )
    parser.add_argument(
        "--patchgan-revision", type=optional_string, default=None
    )
    parser.add_argument(
        "--patchgan-variant", type=optional_string, default="fp16"
    )
    parser.add_argument(
        "--patchgan-unet-subfolder", type=optional_string, default="unet"
    )
    parser.add_argument(
        "--patchgan-vae-subfolder", type=optional_string, default="vae"
    )
    parser.add_argument(
        "--patchgan-retained-down-blocks",
        type=int,
        default=1,
        help="number of leading SDXL U-Net down blocks retained by the discriminator",
    )
    parser.add_argument(
        "--patchgan-classifier-hidden-dim", type=int, default=256
    )
    parser.add_argument(
        "--patchgan-clean-t-min",
        type=float,
        default=0.8,
        help=(
            "apply adversarial losses only to samples whose data-directed flow "
            "time satisfies flow_t >= this threshold"
        ),
    )
    parser.add_argument(
        "--patchgan-sdxl-timestep",
        type=int,
        default=0,
        help="fixed SDXL training timestep supplied to the discriminator U-Net prefix",
    )
    parser.add_argument("--patchgan-microbatch-size", type=int, default=1)
    parser.add_argument("--patchgan-learning-rate", type=float, default=1e-5)
    parser.add_argument(
        "--patchgan-backbone-lr-scale", type=float, default=0.1
    )
    parser.add_argument("--patchgan-weight-decay", type=float, default=0.0)
    parser.add_argument("--patchgan-max-grad-norm", type=float, default=1.0)
    parser.add_argument("--patchgan-warmup-steps", type=int, default=1000)
    parser.add_argument(
        "--patchgan-freeze-backbone",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "freeze the retained pretrained SDXL U-Net layers and train only "
            "the classifier"
        ),
    )

    # Sampling/validation/logging.
    parser.add_argument(
        "--inference-sampler", choices=["heun", "euler"], default="heun",
        help="integrator used for validation/test metrics and generated images",
    )
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument(
        "--sway-sampling-coef",
        "--sway-sampling-coefficient",
        dest="sway_sampling_coef",
        type=float,
        default=None,
        help=(
            "F5 Sway coefficient for the ReFlow inference grid; -1 "
            "concentrates evaluations near the noise endpoint, while "
            "omission or zero keeps the uniform schedule"
        ),
    )
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument(
        "--guidance-interval-min",
        type=float,
        default=0.0,
        help="inclusive lower flow-time boundary for CFG; zero is the noise endpoint",
    )
    parser.add_argument(
        "--guidance-interval-max",
        type=float,
        default=1.0,
        help="inclusive upper flow-time boundary for CFG; one is the clean endpoint",
    )
    parser.add_argument("--val-len", type=int, default=10)
    parser.add_argument(
        "--full-val-metrics", action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--val-dists", action=argparse.BooleanOptionalAction,
        default=False,
        help="Report DISTS during validation using frozen VGG features.",
    )
    parser.add_argument("--log-iter", type=int, default=10)
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Write main-process training/validation events for TensorBoard.",
    )
    parser.add_argument(
        "--tensorboard-log-dir",
        type=optional_string,
        default=None,
        help="Event directory; defaults to <work-dir>/tensorboard.",
    )
    parser.add_argument("--tensorboard-flush-secs", type=int, default=30)
    parser.add_argument(
        "--tensorboard-log-images",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--tensorboard-image-interval", type=int, default=500)
    parser.add_argument("--tensorboard-max-images", type=int, default=1)
    parser.add_argument("--save-iter", type=int, default=5000)
    parser.add_argument(
        "--save-best-model",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save best-validation model weights; disabling retains best-metric tracking only.",
    )
    parser.add_argument(
        "--checkpoints-total-limit",
        type=int,
        default=None,
        help=(
            "maximum number of checkpoint-<step> directories to retain; "
            "omission (or YAML null) keeps every numbered checkpoint"
        ),
    )
    parser.add_argument("--save-epoch", type=int, default=0)
    parser.add_argument("--eval-epoch", type=int, default=1)
    return parser
