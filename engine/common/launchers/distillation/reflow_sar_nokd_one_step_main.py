"""One-step adversarial continuation of the completed VAE-free SAR student."""
from __future__ import annotations

import argparse

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports

    configure_cuda_before_imports()

import reflow_sar_nokd_main as nokd_main

DEFAULT_CONFIG = "configs/sar2opt_reflow_pixel_sar_nokd_one_step_from90000_130k.yaml"
DEFAULT_WORK_DIR = "./work_dir/sar2opt_reflow_pixel_sar_nokd_one_step_from90000_130k"


def get_parser():
    parser = nokd_main.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_DIR)
    parser.add_argument("--sar-nokd-one-step", action=argparse.BooleanOptionalAction, default=True,
                        help="continue the completed 90K no-KD student with every training timestep fixed at zero")
    return parser


def merge_yaml_config(parser):
    from reflow_sar_nokd_one_step_launch import validate_stage_args

    return nokd_main.merge_yaml_config(parser, stage_validator=validate_stage_args)


def train(args):
    from reflow_sar_nokd_one_step_train import ReFlowSARNoKDOneStepTrainer

    return nokd_main.vae_main.dual_main.train(args, trainer_class=ReFlowSARNoKDOneStepTrainer)


def test(args):
    from reflow_sar_nokd_one_step_train import ReFlowSARNoKDOneStepTrainer

    return nokd_main.vae_main.dual_main.test(args, trainer_class=ReFlowSARNoKDOneStepTrainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    nokd_main.vae_main.init_seed(arguments.seed)
    train(arguments) if arguments.phase == "train" else test(arguments)
