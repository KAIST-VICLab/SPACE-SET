"""A tiny learned RGB postprocessor inspired by the role of GenDR-Pix FixMod.

This is an independent implementation, not the paper's unpublished U-Net.
Apply it once to the final sampled EO image, after the denoising trajectory.
The legacy CNN uses only stride-one convolutions. An optional small residual
U-Net adds two average-pooling / bilinear-resize scales and concatenated skips.
Both operate on the full RGB image and start as the identity.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


FIXMOD_WEIGHTS_NAME = "fixmod.safetensors"
FIXMOD_CONFIG_NAME = "fixmod_config.json"
_FORMAT_VERSION = 1


def _positive_integer(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


class _SpatialResidualBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.depthwise = nn.Conv2d(
            width, width, 3, padding=1, groups=width, padding_mode="replicate"
        )
        self.activation = nn.SiLU()
        self.pointwise = nn.Conv2d(width, width, 1)

    def forward(self, features: Tensor) -> Tensor:
        return features + self.pointwise(self.activation(self.depthwise(features)))


class TinyEOFixMod(nn.Module):
    """Predict an RGB residual without clamping the output during training.

    Inputs are floating, nonempty BCHW RGB tensors using the generator's
    [-1, 1] image convention. Values outside that range are allowed so the
    generator output does not need to be clipped before correction. The
    zero-initialized final convolution makes the initial map exactly identity.
    With the defaults this has 2,179 parameters and an 11x11 receptive field.
    """

    def __init__(self, width: int = 16, num_blocks: int = 3) -> None:
        super().__init__()
        self.width = _positive_integer(width, "width")
        self.num_blocks = _positive_integer(num_blocks, "num_blocks")
        self.input_conv = nn.Conv2d(
            3, self.width, 3, padding=1, padding_mode="replicate"
        )
        self.activation = nn.SiLU()
        self.blocks = nn.Sequential(
            *[_SpatialResidualBlock(self.width) for _ in range(self.num_blocks)]
        )
        self.output_conv = nn.Conv2d(
            self.width, 3, 3, padding=1, padding_mode="replicate"
        )
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        self.checkpoint_metadata: dict[str, Any] = {}

    @property
    def config(self) -> dict[str, Any]:
        """Return the complete architectural contract used by checkpoint loading."""
        return {
            "name": "TinyEOFixMod",
            "width": self.width,
            "num_blocks": self.num_blocks,
            "input_channels": 3,
            "kernel_size": 3,
            "padding_mode": "replicate",
            "activation": "silu",
            "residual_output": True,
            "normalization": None,
            "resampling": None,
        }

    @property
    def receptive_field(self) -> int:
        return 5 + 2 * self.num_blocks

    def forward(self, image: Tensor) -> Tensor:
        if not isinstance(image, Tensor):
            raise TypeError("FixMod input must be a torch tensor")
        if image.ndim != 4 or image.shape[1] != 3 or any(d < 1 for d in image.shape):
            raise ValueError("FixMod input must be a nonempty BCHW RGB tensor")
        if not image.is_floating_point():
            raise TypeError("FixMod input must have a floating-point dtype")
        features = self.blocks(self.activation(self.input_conv(image)))
        return image + self.output_conv(features)

    def save_pretrained(
        self, directory: str | Path, *, metadata: Mapping[str, Any] | None = None
    ) -> Path:
        return save_fixmod(self, directory, metadata=metadata)

    @classmethod
    def from_pretrained(
        cls,
        directory: str | Path,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype | None = None,
    ) -> "TinyEOFixMod":
        return load_fixmod(directory, device=device, dtype=dtype)


class TinyEOResidualUNet(TinyEOFixMod):
    """Small two-level RGB residual U-Net with zero-initialized output.

    Widths are W/2W/4W. Average pooling downsamples; bilinear interpolation
    to the exact skip shape upsamples, followed by 1x1 channel fusion. No
    transposed convolution, normalization, or clipping is used. ``num_blocks``
    is the number of depthwise/pointwise residual blocks at each of five sites.
    """

    def __init__(self, width: int = 32, num_blocks: int = 4) -> None:
        nn.Module.__init__(self)
        self.width = _positive_integer(width, "width")
        self.num_blocks = _positive_integer(num_blocks, "num_blocks")
        w = self.width
        self.input_conv = nn.Conv2d(3, w, 3, padding=1, padding_mode="replicate")
        self.activation = nn.SiLU()
        blocks = lambda channels: nn.Sequential(
            *[_SpatialResidualBlock(channels) for _ in range(self.num_blocks)]
        )
        self.encoder0 = blocks(w)
        self.down1 = nn.Conv2d(w, 2*w, 1)
        self.encoder1 = blocks(2*w)
        self.down2 = nn.Conv2d(2*w, 4*w, 1)
        self.bottleneck = blocks(4*w)
        self.up1_fuse = nn.Conv2d(6*w, 2*w, 1)
        self.decoder1 = blocks(2*w)
        self.up0_fuse = nn.Conv2d(3*w, w, 1)
        self.decoder0 = blocks(w)
        self.output_conv = nn.Conv2d(w, 3, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)
        self.checkpoint_metadata: dict[str, Any] = {}

    @property
    def config(self) -> dict[str, Any]:
        return {
            "name": "TinyEOResidualUNet", "width": self.width, "num_blocks": self.num_blocks,
            "input_channels": 3, "kernel_size": 3, "padding_mode": "replicate",
            "activation": "silu", "residual_output": True, "normalization": None,
            "resampling": "avg_pool2_bilinear_align_corners_false",
            "levels": 2, "channel_multipliers": [1, 2, 4], "skip_connections": "concatenate",
        }

    @property
    def receptive_field(self):
        # Bilinear sampling depends on odd-sized skip alignment; do not reuse
        # the legacy CNN's exact stride-one receptive-field formula.
        return None

    def forward(self, image: Tensor) -> Tensor:
        if not isinstance(image, Tensor):
            raise TypeError("FixMod input must be a torch tensor")
        if image.ndim != 4 or image.shape[1] != 3 or image.shape[0] < 1 or min(image.shape[-2:]) < 4:
            raise ValueError("Residual U-Net input must be nonempty BCHW RGB with H,W >= 4")
        if not image.is_floating_point():
            raise TypeError("FixMod input must have a floating-point dtype")
        skip0 = self.encoder0(self.activation(self.input_conv(image)))
        down1 = F.avg_pool2d(skip0, 2, 2, ceil_mode=True, count_include_pad=False)
        skip1 = self.encoder1(self.activation(self.down1(down1)))
        down2 = F.avg_pool2d(skip1, 2, 2, ceil_mode=True, count_include_pad=False)
        center = self.bottleneck(self.activation(self.down2(down2)))
        up1 = F.interpolate(center, size=skip1.shape[-2:], mode="bilinear", align_corners=False)
        up1 = self.decoder1(self.activation(self.up1_fuse(torch.cat((up1, skip1), dim=1))))
        up0 = F.interpolate(up1, size=skip0.shape[-2:], mode="bilinear", align_corners=False)
        features = self.decoder0(self.activation(self.up0_fuse(torch.cat((up0, skip0), dim=1))))
        return image + self.output_conv(features)


def _read_config(directory: Path) -> dict[str, Any]:
    with (directory / FIXMOD_CONFIG_NAME).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    expected_fields = {"format_version", "architecture", "metadata", "weights_sha256"}
    if not isinstance(config, dict) or set(config) != expected_fields:
        raise ValueError(f"Invalid FixMod config fields; expected {sorted(expected_fields)}")
    if type(config["format_version"]) is not int or config["format_version"] != _FORMAT_VERSION:
        raise ValueError(f"Unsupported FixMod format_version: {config['format_version']!r}")
    architecture = config["architecture"]
    if not isinstance(architecture, dict):
        raise ValueError("FixMod architecture must be a JSON object")
    width = _positive_integer(architecture.get("width"), "width")
    num_blocks = _positive_integer(architecture.get("num_blocks"), "num_blocks")
    # Build the canonical configuration without allocating a model or consuming RNG.
    expected_architecture = {
        "name": "TinyEOFixMod", "width": width, "num_blocks": num_blocks,
        "input_channels": 3, "kernel_size": 3, "padding_mode": "replicate",
        "activation": "silu", "residual_output": True,
        "normalization": None, "resampling": None,
    }
    if architecture.get("name") == "TinyEOResidualUNet":
        expected_architecture.update(
            name="TinyEOResidualUNet", resampling="avg_pool2_bilinear_align_corners_false",
            levels=2, channel_multipliers=[1, 2, 4], skip_connections="concatenate",
        )
        multipliers = architecture.get("channel_multipliers")
        if not isinstance(multipliers, list) or any(type(value) is not int for value in multipliers):
            raise ValueError("U-Net channel multipliers must be integer values")
    if architecture != expected_architecture or any(
        type(architecture.get(key)) is not type(value)
        for key, value in expected_architecture.items()
    ):
        raise ValueError("Unsupported or inconsistent FixMod architecture settings")
    if not isinstance(config["metadata"], dict):
        raise ValueError("FixMod metadata must be a JSON object")
    digest = config["weights_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(
        character not in "0123456789abcdef" for character in digest
    ):
        raise ValueError("Invalid FixMod weights_sha256")
    return config


def save_fixmod(
    model: TinyEOFixMod,
    directory: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save standalone weights and a versioned JSON configuration.

    The config is published last, with a weights digest to reject incomplete
    or mixed checkpoints. Optimizer and training RNG state belong to the trainer.
    """
    if not isinstance(model, TinyEOFixMod):
        raise TypeError("save_fixmod expects a TinyEOFixMod model")
    metadata = model.checkpoint_metadata if metadata is None else metadata
    if not isinstance(metadata, Mapping) or any(not isinstance(key, str) for key in metadata):
        raise ValueError("FixMod metadata must be a mapping with string keys")
    # Validate JSON serializability before touching an existing checkpoint.
    metadata = json.loads(json.dumps(dict(metadata), allow_nan=False))
    state = {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()}
    if any(not torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError("Cannot save FixMod with non-finite weights")
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".fixmod-", delete=False) as handle:
            weights_tmp = Path(handle.name)
            temporary_paths.append(weights_tmp)
        save_file(state, str(weights_tmp))
        config = {
            "format_version": _FORMAT_VERSION,
            "architecture": model.config,
            "metadata": metadata,
            "weights_sha256": hashlib.sha256(weights_tmp.read_bytes()).hexdigest(),
        }
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory, prefix=".fixmod-", delete=False
        ) as handle:
            config_tmp = Path(handle.name)
            temporary_paths.append(config_tmp)
            json.dump(config, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(weights_tmp, directory / FIXMOD_WEIGHTS_NAME)
        os.replace(config_tmp, directory / FIXMOD_CONFIG_NAME)
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
    return directory


def load_fixmod(
    directory: str | Path,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype | None = None,
) -> TinyEOFixMod:
    """Load a complete standalone checkpoint strictly, in evaluation mode.

    If dtype is omitted the saved floating-point weight dtype is preserved.
    Call ``train()`` explicitly before continuing postprocessor training.
    """
    directory = Path(directory)
    config = _read_config(directory)
    weights_path = directory / FIXMOD_WEIGHTS_NAME
    if hashlib.sha256(weights_path.read_bytes()).hexdigest() != config["weights_sha256"]:
        raise ValueError("FixMod weights/config digest mismatch; checkpoint is incomplete or modified")
    state = load_file(str(weights_path), device="cpu")
    if not state or any(not value.is_floating_point() for value in state.values()):
        raise ValueError("FixMod weights must be nonempty floating-point tensors")
    state_dtypes = {value.dtype for value in state.values()}
    if len(state_dtypes) != 1:
        raise ValueError("FixMod checkpoint contains mixed weight dtypes")
    if any(not torch.isfinite(value).all().item() for value in state.values()):
        raise ValueError("FixMod checkpoint contains non-finite weights")
    if dtype is not None and (not isinstance(dtype, torch.dtype) or not dtype.is_floating_point):
        raise ValueError("FixMod dtype must be a floating-point torch.dtype")
    model_class = TinyEOResidualUNet if config["architecture"]["name"] == "TinyEOResidualUNet" else TinyEOFixMod
    model = model_class(
        width=config["architecture"]["width"], num_blocks=config["architecture"]["num_blocks"]
    ).to(dtype=dtype or next(iter(state_dtypes)))
    model.load_state_dict(state, strict=True)
    model.checkpoint_metadata = config["metadata"]
    return model.to(device=device).eval()
