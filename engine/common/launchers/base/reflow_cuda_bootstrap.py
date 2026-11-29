"""Choose CUDA visibility before imports can probe the CUDA runtime."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Sequence

import yaml


DEFAULT_VAE_CONFIG = "configs/sar2opt_reflow_vae_pixel_frozen_sar.yaml"


def configure_cuda_before_imports(
    argv: Sequence[str] | None = None,
    *,
    default_config: str | None = DEFAULT_VAE_CONFIG,
) -> int | None:
    """Apply CLI GPU > YAML GPU > GPU 0 without importing torch.

    Distributed launchers own CUDA visibility for nonnegative LOCAL_RANK.
    LOCAL_RANK=-1 denotes standalone execution, matching Accelerate.
    Other command-line arguments are left to the full training parser.
    """
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    local_rank_value = os.environ.get("LOCAL_RANK", "-1")
    try:
        local_rank = int(local_rank_value)
    except ValueError:
        raise ValueError("LOCAL_RANK must be -1 or a nonnegative integer") from None
    if local_rank < -1:
        raise ValueError("LOCAL_RANK must be -1 or a nonnegative integer")
    if local_rank >= 0:
        return None

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", default=default_config)
    parser.add_argument("--gpu", type=int, default=None)
    arguments, _unknown = parser.parse_known_args(argv)
    configured_gpu = 0
    if arguments.config:
        with Path(arguments.config).open() as file:
            config = yaml.safe_load(file) or {}
        if not isinstance(config, dict):
            parser.error("training config must be a YAML mapping")
        configured_gpu = config.get("gpu", 0)
    selected = arguments.gpu if arguments.gpu is not None else configured_gpu
    if isinstance(selected, bool) or not isinstance(selected, (int, str)):
        parser.error("--gpu must be a nonnegative integer")
    try:
        selected = int(selected)
    except ValueError:
        parser.error("--gpu must be a nonnegative integer")
    if selected < 0:
        parser.error("--gpu must be a nonnegative integer")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(selected)
    return selected
