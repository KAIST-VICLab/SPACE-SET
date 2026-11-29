"""Unfreeze the EO path for full one-step VAE-free SAR student finetuning."""
from __future__ import annotations

import argparse

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports

    configure_cuda_before_imports()

import reflow_sar_nokd_one_step_main as one_step_main
import reflow_sar_nokd_main as nokd_main

DEFAULT_CONFIG = "configs/sar2opt_reflow_pixel_sar_nokd_one_step_full_from117000_130k.yaml"
DEFAULT_WORK_DIR = "./work_dir/sar2opt_reflow_pixel_sar_nokd_one_step_full_from117000_130k"


def get_parser():
    parser = one_step_main.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_DIR)
    parser.add_argument("--sar-nokd-one-step-full", action=argparse.BooleanOptionalAction, default=True,
                        help="unfreeze EO input and EO attention towers while preserving every one-step loss")
    return parser


def merge_yaml_config(parser):
    from reflow_sar_nokd_one_step_full_launch import validate_stage_args

    return nokd_main.merge_yaml_config(parser, stage_validator=validate_stage_args)


def train(args):
    from reflow_sar_nokd_one_step_full_train import ReFlowSARNoKDOneStepFullTrainer

    return nokd_main.vae_main.dual_main.train(args, trainer_class=ReFlowSARNoKDOneStepFullTrainer)


def test(args):
    from reflow_sar_nokd_one_step_full_train import ReFlowSARNoKDOneStepFullTrainer

    return nokd_main.vae_main.dual_main.test(args, trainer_class=ReFlowSARNoKDOneStepFullTrainer)


if __name__ == "__main__":
    arguments = merge_yaml_config(get_parser())
    nokd_main.vae_main.init_seed(arguments.seed)
    train(arguments) if arguments.phase == "train" else test(arguments)
