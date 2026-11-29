"""Shared RGB normalization for frozen DINO feature networks.

SAT-493M and LVD-1689M use different RGB statistics. Keep the normalization
attached to a loaded teacher so REPA, perceptual guidance and GAN features
cannot silently disagree when they share that teacher. Spatial transforms
remain the responsibility of each loss, preserving the existing patch grid.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from pathlib import Path


DINOV3_SAT_VITL16 = "facebook/dinov3-vitl16-pretrain-sat493m"
DINOV3_SAT_REVISION = "f692fa42da72c6797b67cd73494a168d1120d3ee"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SAT493M_MEAN = (0.430, 0.411, 0.296)
SAT493M_STD = (0.213, 0.156, 0.143)


@dataclass(frozen=True)
class DinoImageNormalization:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    profile: str


def _config_value(config, name, default=None):
    return config.get(name, default) if isinstance(config, Mapping) else getattr(config, name, default)


def _rgb_values(values, name, *, positive=False):
    try:
        result = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"DINO {name} must contain three finite RGB values") from exc
    if len(result) != 3 or not all(math.isfinite(value) for value in result):
        raise ValueError(f"DINO {name} must contain three finite RGB values")
    if positive and not all(value > 0 for value in result):
        raise ValueError("DINO image_std must be strictly positive")
    return result


def _cached_processor_config(model_name_or_path, *, revision=None, cache_dir=None):
    """Read a processor if already available; never download or resize images."""
    if not model_name_or_path:
        return None
    path = Path(model_name_or_path)
    if path.is_dir():
        processor_path = path / "preprocessor_config.json"
    else:
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(
            str(model_name_or_path), "preprocessor_config.json",
            revision=revision, cache_dir=cache_dir,
        )
        processor_path = Path(cached) if isinstance(cached, str) else None
    if processor_path is None or not processor_path.is_file():
        return None
    with processor_path.open() as stream:
        data = json.load(stream)
    if not isinstance(data, Mapping):
        raise ValueError("DINO preprocessor_config.json must contain an object")
    return data


def dino_image_normalization(teacher, *, model_name_or_path=None, revision=None,
                             cache_dir=None) -> DinoImageNormalization:
    """Resolve a shared teacher's RGB statistics without changing legacy LVD.

    Official SAT constants are a fallback when the caller cached only model
    weights. They match Meta's image transforms and the pinned HF processor.
    Explicit processor metadata for SAT is checked against that contract.
    Teachers injected without an identity retain the original ImageNet path.
    """
    previous = getattr(teacher, "_reflow_dino_image_normalization", None)
    if previous is not None and model_name_or_path is None:
        return previous
    config = getattr(teacher, "config", None)
    configured_name = _config_value(config, "_name_or_path", "")
    names = (model_name_or_path, configured_name)
    is_sat = any("sat493m" in str(name).lower() for name in names if name)
    processor = None
    for name in names:
        if name:
            processor = _cached_processor_config(
                name, revision=revision or _config_value(config, "_commit_hash"),
                cache_dir=cache_dir,
            )
            if processor is not None:
                break
    if processor is not None:
        if not processor.get("do_normalize", True):
            raise ValueError("DINO feature losses require normalized RGB inputs")
        mean = _rgb_values(processor.get("image_mean"), "image_mean")
        std = _rgb_values(processor.get("image_std"), "image_std", positive=True)
        if is_sat and (mean != SAT493M_MEAN or std != SAT493M_STD):
            raise ValueError("DINOv3 SAT-493M processor must use official satellite RGB statistics")
    elif is_sat:
        mean, std = SAT493M_MEAN, SAT493M_STD
    elif previous is not None:
        return previous
    else:
        mean, std = IMAGENET_MEAN, IMAGENET_STD
    profile = ("sat493m" if (mean, std) == (SAT493M_MEAN, SAT493M_STD)
               else "imagenet" if (mean, std) == (IMAGENET_MEAN, IMAGENET_STD)
               else "processor")
    result = DinoImageNormalization(mean, std, profile)
    if teacher is not None:
        teacher._reflow_dino_image_normalization = result
    return result


__all__ = [
    "DINOV3_SAT_VITL16", "DINOV3_SAT_REVISION", "IMAGENET_MEAN", "IMAGENET_STD",
    "SAT493M_MEAN", "SAT493M_STD", "DinoImageNormalization", "dino_image_normalization",
]
