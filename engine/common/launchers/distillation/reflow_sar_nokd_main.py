"""Replace the SAR VAE with an EO-initialized pixel input, without a KD teacher."""
from __future__ import annotations

import argparse

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports

    configure_cuda_before_imports()

import reflow_vae_pixel_main as vae_main
from reflow_pixel_main import optional_string

DEFAULT_CONFIG = "configs/sar2opt_reflow_pixel_sar_nokd_from60000_80k.yaml"
DEFAULT_WORK_DIR = "./work_dir/sar2opt_reflow_pixel_sar_nokd_from60000_80k"


def get_parser():
    parser = vae_main.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_DIR,
                        freeze_sar_branch=False, sar_branch_lr_scale=1., repa_loss_weight=.5)
    parser.add_argument("--sar-nokd-source-checkpoint", type=optional_string, default=None,
                        help="original Stage3 60K checkpoint used once to initialize the student; no teacher is loaded")
    parser.add_argument("--sar-nokd-num-processes", type=int, choices=(1, 2), default=1,
                        help="one GPU with accumulation 2 or two GPUs with accumulation 1; batch 8 per GPU")
    parser.add_argument("--sar-nokd-allow-topology-change", action="store_true", default=False,
                        help="allow only the initial Stage3 1-GPU to student 2-GPU transition")
    parser.add_argument("--sar-nokd-extend-training-horizon", action="store_true", default=False,
                        help="explicitly increase the constant-LR endpoint on native student resume")
    parser.add_argument("--sar-nokd-progressive", action=argparse.BooleanOptionalAction, default=False,
                        help="schedule FM+REPA/logit-normal, then perceptual+VAPA/uniform, then GAN/uniform")
    parser.add_argument("--sar-nokd-stage-steps", type=int, default=10000,
                        help="optimizer updates in each of the three progressive stages from global step 60000")
    return parser


def merge_yaml_config(parser, *, stage_validator=None, allow_frozen_sar=False):
    # The VAE entry's legacy SAR unfreeze guard requires a same-architecture
    # resume. Hide only that guard; every inherited objective check still runs.
    parse_args = parser.parse_args

    def parse_with_legacy_freeze(*positional, **keywords):
        args = parse_args(*positional, **keywords)
        args._sar_nokd_requested_freeze = args.freeze_sar_branch
        args.freeze_sar_branch = True
        return args

    parser.parse_args = parse_with_legacy_freeze
    try:
        args = vae_main.merge_yaml_config(parser)
    finally:
        parser.parse_args = parse_args
    args.freeze_sar_branch = args._sar_nokd_requested_freeze
    del args._sar_nokd_requested_freeze
    args.sar_nokd_source_checkpoint = optional_string(args.sar_nokd_source_checkpoint)
    for name in ("sar_nokd_allow_topology_change", "sar_nokd_extend_training_horizon", "sar_nokd_progressive"):
        if type(getattr(args, name)) is not bool:
            parser.error(f"--{name.replace('_', '-')} must be a boolean")
    if type(args.sar_nokd_stage_steps) is not int or args.sar_nokd_stage_steps <= 0:
        parser.error("--sar-nokd-stage-steps must be a positive integer")
    if type(args.sar_nokd_num_processes) is not int or args.sar_nokd_num_processes not in (1, 2):
        parser.error("--sar-nokd-num-processes must be 1 or 2")
    if args.init_from_pixel_checkpoint:
        parser.error("Initialize using --sar-nokd-source-checkpoint, or resume a no-KD student")
    if type(args.freeze_sar_branch) is not bool:
        parser.error("--freeze-sar-branch must be a boolean")
    if (args.freeze_sar_branch and not allow_frozen_sar) or args.freeze_backbone:
        parser.error("No-KD SAR replacement trains the SAR path and shared backbone; disable both freeze flags")
    if args.patch_size != 16 or args.opt_patch_embed_type != "conv_patch_bottleneck":
        parser.error("No-KD SAR replacement requires the P16 conv_patch_bottleneck architecture")
    if args.prediction_type != "x0":
        parser.error("No-KD SAR replacement preserves Stage3 prediction_type=x0")
    if args.phase == "train":
        if stage_validator is None:
            from reflow_sar_nokd_launch import validate_stage_args

            stage_validator = validate_stage_args

        try:
            stage_validator(args)
        except ValueError as exc:
            parser.error(str(exc))
    elif not args.checkpoint:
        parser.error("Student inference requires --checkpoint; the original Stage3 source is unnecessary")
    return args


def train(args):
    from reflow_sar_nokd_train import ReFlowSARNoKDTrainer

    return vae_main.dual_main.train(args, trainer_class=ReFlowSARNoKDTrainer)


def test(args):
    from reflow_sar_nokd_train import ReFlowSARNoKDTrainer

    return vae_main.dual_main.test(args, trainer_class=ReFlowSARNoKDTrainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    vae_main.init_seed(arguments.seed)
    train(arguments) if arguments.phase == "train" else test(arguments)
