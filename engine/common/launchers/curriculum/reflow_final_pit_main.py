"""Fresh ReFlow final curriculum with a PixelDiT-style PiT RGB head."""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

from pathlib import Path

import reflow_final_main as base

ROOT = base.ROOT
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum_pit.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit")
PIT_OPTIONS = ("pit_pixel_hidden_size", "pit_depth", "pit_num_heads", "pit_attn_hidden_size",
               "pit_post_modulation", "pit_use_pixel_abs_pos", "pit_gradient_checkpointing")


def get_parser():
    parser = base.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_WORK_ROOT / "eo"),
                        patchgan_loss_weight=.05, cosine_min_ratio=.1)
    parser.add_argument("--pit-pixel-hidden-size", type=int, default=16)
    parser.add_argument("--pit-depth", type=int, default=4)
    parser.add_argument("--pit-num-heads", type=int, default=16)
    parser.add_argument("--pit-attn-hidden-size", type=int, default=1024)
    parser.add_argument("--pit-post-modulation", action=base.YamlAction, default=True)
    parser.add_argument("--pit-use-pixel-abs-pos", action=base.YamlAction, default=True)
    parser.add_argument("--pit-gradient-checkpointing", action=base.YamlAction, default=True)
    parser.add_argument("--repa-mode", choices=("repa", "irepa"), default="repa",
                        help="intermediate EO alignment: original MLP REPA or 3x3 Conv + spatial-normalized teacher iREPA")
    parser.add_argument("--irepa-spatial-norm-alpha", type=float, default=0.8,
                        help="iREPA teacher spatial mean subtraction strength in [0,1]; official JiT default 0.8")
    return parser


def merge_yaml_config(parser=None, argv=None):
    parser = parser or get_parser()
    args = base.merge_yaml_config(parser, argv)
    if args.pixel_detailer:
        parser.error("PiT replaces the RGB patch head; pixel_detailer must remain false")
    for field in PIT_OPTIONS[:4]:
        if type(getattr(args, field)) is not int or getattr(args, field) < 1:
            parser.error(f"{field} must be a positive integer")
    for field in PIT_OPTIONS[4:]:
        if type(getattr(args, field)) is not bool:
            parser.error(f"{field} must be a YAML boolean or true/false")
    from reflow_final_pit_contract import pit_config_from_args, repa_alignment_from_args
    try:
        pit_config_from_args(args)
        repa_alignment_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if (args.learning_rate != 5e-5 or args.patchgan_learning_rate != 5e-5
            or args.cosine_min_ratio != .1 or args.patchgan_loss_weight != .05):
        parser.error("PiT ablation preserves GAN=0.05 and G/D cosine LR 5e-5 to 5e-6")
    if (args.backbone_lr_scale != 1.0 or args.patchgan_backbone_lr_scale != 0.0
            or not args.patchgan_freeze_backbone):
        parser.error("PiT uses backbone LR scale 1 and a frozen DINO discriminator feature extractor")
    return args


def main(argv=None):
    args = merge_yaml_config(argv=argv)
    from reflow_final_pit_train import PiTEOTrainer, PiTSARTrainer, PiTFullTrainer
    trainer = {"eo": PiTEOTrainer, "sar": PiTSARTrainer, "full": PiTFullTrainer}[args.final_phase]
    base.vae_main.init_seed(args.seed)
    if args.phase == "train":
        base.train(args, trainer)
    else:
        base.vae_main.dual_main.test(args, trainer_class=trainer)


if __name__ == "__main__":
    main()
