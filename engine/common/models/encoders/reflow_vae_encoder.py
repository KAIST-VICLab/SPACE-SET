"""Frozen, encoder-only FLUX.2 condition matching released ReFlowSET latents."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from reflow_vae_pixel_model import PINNED_REFLOW_REVISION, REFLOW_VAE_LATENT_CHANNELS


def _load_reflow_vae_class():
    try:
        return importlib.import_module("reflowset.autoencoder_flux2").AutoencoderFlux2
    except ModuleNotFoundError as error:
        if error.name not in {"reflowset", "reflowset.autoencoder_flux2"}:
            raise
        source_root = Path(__file__).resolve().parent / "ReFlowSET" / "src"
        if not (source_root / "reflowset" / "autoencoder_flux2.py").is_file():
            raise ModuleNotFoundError("ReFlowSET/src must be available beside C-DiffSET") from error
        sys.path.insert(0, str(source_root))
        return importlib.import_module("reflowset.autoencoder_flux2").AutoencoderFlux2


def _floating_dtype(value: str | torch.dtype) -> torch.dtype:
    if isinstance(value, str):
        names = {"fp32": torch.float32, "float32": torch.float32,
                 "bf16": torch.bfloat16, "bfloat16": torch.bfloat16,
                 "fp16": torch.float16, "float16": torch.float16}
        value = names.get(value.lower())
    if value not in {torch.float32, torch.bfloat16, torch.float16}:
        raise ValueError(f"unsupported VAE floating dtype: {value}")
    return value


class FrozenReFlowVAEEncoder(nn.Module):
    """Return normalized packed mean latents, without a decoder or sampling.

    The source class owns the exact encoder, posterior-mean, channel-major
    pack and checkpoint BatchNorm operations. Full source loading is validated
    before releasing the unused decoder. FP32 is the default for this codec;
    parent mixed precision cannot silently autocast its encoder operations.
    """

    def __init__(
        self,
        model_name_or_path: str,
        *,
        subfolder: str | None = "sar2opt/vae",
        revision: str | None = PINNED_REFLOW_REVISION,
        dtype: str | torch.dtype = "float32",
        input_size: int = 512,
        encoder_microbatch_size: int = 1,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        autoencoder: nn.Module | None = None,
    ) -> None:
        super().__init__()
        if isinstance(input_size, bool) or not isinstance(input_size, int) or input_size <= 0 or input_size % 16:
            raise ValueError("VAE input_size must be a positive multiple of 16")
        if isinstance(encoder_microbatch_size, bool) or not isinstance(encoder_microbatch_size, int) or encoder_microbatch_size < 1:
            raise ValueError("VAE encoder_microbatch_size must be a positive integer")
        self.storage_dtype = _floating_dtype(dtype)
        self.model_name_or_path = str(model_name_or_path)
        self.checkpoint_path = self.model_name_or_path
        self.subfolder = subfolder
        self.revision = revision
        self.input_size = input_size
        self.encoder_microbatch_size = encoder_microbatch_size
        self.patch_size = 16
        self.patch_grid = (input_size // 16, input_size // 16)
        self.concatenated_dim = self.feature_dim = self.out_dim = REFLOW_VAE_LATENT_CHANNELS
        # Compatibility attributes for the shared trainer's single feature slot.
        self.layer_indices = (0,)
        self.layer_count = 1
        self.depth = 0
        self.variant = "flux2"
        self.semantic_projector_dim = None
        self.checkpoint_loading_verified = autoencoder is None
        if autoencoder is None:
            kwargs: dict[str, Any] = dict(
                revision=revision,
                torch_dtype=self.storage_dtype,
                local_files_only=local_files_only,
                output_loading_info=True,
            )
            if subfolder is not None:
                kwargs["subfolder"] = subfolder
            if cache_dir is not None:
                kwargs["cache_dir"] = cache_dir
            autoencoder, loading_info = _load_reflow_vae_class().from_pretrained(
                self.model_name_or_path, **kwargs,
            )
            failures = {name: loading_info.get(name) for name in (
                "missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"
            ) if loading_info.get(name)}
            if failures:
                raise RuntimeError(f"ReFlow VAE checkpoint did not load exactly: {failures}")
        if getattr(autoencoder, "latent_channels", None) != 128 or getattr(autoencoder, "spatial_factor", None) != 16:
            raise ValueError("ReFlow VAE must expose 128 packed channels at spatial factor 16")
        if not isinstance(getattr(autoencoder, "bn", None), nn.BatchNorm2d):
            raise TypeError("ReFlow VAE must expose its checkpoint BatchNorm2d")
        if autoencoder.bn.num_features != 128 or autoencoder.bn.eps != 1e-4 or autoencoder.bn.affine:
            raise ValueError("ReFlow VAE needs affine-free 128-channel BatchNorm with eps=1e-4")
        if not autoencoder.bn.track_running_stats:
            raise ValueError("ReFlow VAE BatchNorm must use saved running statistics")
        if not callable(getattr(autoencoder, "encode", None)):
            raise TypeError("ReFlow VAE must expose encode()")
        self.autoencoder = autoencoder
        self.decoder_discarded = hasattr(autoencoder, "decoder")
        if self.decoder_discarded:
            del autoencoder.decoder
        self.to(dtype=self.storage_dtype)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        nn.Module.train(self, False)
        return self

    def requires_grad_(self, requires_grad: bool = True):
        nn.Module.requires_grad_(self, False)
        return self

    @torch.no_grad()
    def forward(self, sar_m11: Tensor) -> tuple[Tensor, tuple[int, int]]:
        if not isinstance(sar_m11, Tensor) or sar_m11.ndim != 4 or sar_m11.shape[0] < 1 or sar_m11.shape[1] != 3:
            raise ValueError("VAE SAR input must be a non-empty [B,3,H,W] tensor")
        if tuple(sar_m11.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(f"VAE SAR input must have spatial size {self.input_size}x{self.input_size}")
        if not sar_m11.is_floating_point():
            raise TypeError("VAE SAR input must be floating point")
        if not bool(torch.isfinite(sar_m11).all()) or bool((sar_m11.amin() < -1.000001) | (sar_m11.amax() > 1.000001)):
            raise ValueError("VAE SAR input must be finite and normalized to [-1,1]")
        reference = next(self.autoencoder.parameters())
        if reference.device != sar_m11.device:
            raise ValueError(f"VAE input device {sar_m11.device} differs from encoder {reference.device}")
        self.eval()
        chunks = []
        with torch.autocast(device_type=sar_m11.device.type, enabled=False):
            for chunk in sar_m11.split(self.encoder_microbatch_size):
                latent = self.autoencoder.encode(chunk.to(dtype=reference.dtype))
                expected = (chunk.shape[0], 128, *self.patch_grid)
                if tuple(latent.shape) != expected:
                    raise RuntimeError(f"unexpected ReFlow VAE latent shape {tuple(latent.shape)}, expected {expected}")
                if not bool(torch.isfinite(latent).all()):
                    raise RuntimeError("ReFlow VAE produced nonfinite latent values")
                chunks.append(latent.flatten(2).transpose(1, 2).contiguous())
        return torch.cat(chunks, dim=0), self.patch_grid

    def provenance(self) -> dict[str, Any]:
        return {
            "encoder_type": "FrozenReFlowFlux2VAE",
            "checkpoint_format": "reflowset_flux2_vae",
            "checkpoint_path": self.model_name_or_path,
            "model_name_or_path": self.model_name_or_path,
            "subfolder": self.subfolder,
            "revision": self.revision,
            "checkpoint_loading_verified": self.checkpoint_loading_verified,
            "input_size": self.input_size,
            "input_normalization": "uint8_div_127_5_minus_1_rgb",
            "latent_channels": 128,
            "spatial_factor": 16,
            "latent_mode": "posterior_mean",
            "packing": "pixel_unshuffle_2_channel_major",
            "normalization": "checkpoint_batchnorm_running_statistics",
            "batchnorm_eps": self.autoencoder.bn.eps,
            "dtype": str(self.storage_dtype).removeprefix("torch."),
            "frozen": True,
            "decoder_discarded": self.decoder_discarded,
            "encoder_microbatch_size": self.encoder_microbatch_size,
        }


__all__ = ["FrozenReFlowVAEEncoder"]
