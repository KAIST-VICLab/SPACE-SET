"""Frozen multi-layer SARMAE tokens for PointDiT-style conditioning.

Two deliberately separate checkpoint contracts are supported:

* :class:`SARMAEMultiLayerTokenEncoder` keeps the existing GUSO/DINO-adapted
  checkpoint path used by the original pixel-ReFlow experiment.
* :class:`OfficialSARMAEMultiLayerTokenEncoder` imports the encoder-only
  ``sar_encoder`` namespace from Wenquandan777/SARMAE's official pretraining
  checkpoint.  Its learned MAE decoder and pretraining projectors are never
  constructed or retained.

Both paths return normalized patch tokens from equally spaced ViT blocks,
matching PointDiT's intermediate-feature extraction contract.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from os import PathLike
from os.path import abspath
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _load_sarmae_module():
    """Import the sibling PixelDiT SARMAE implementation independently of CWD."""

    try:
        module = importlib.import_module("diffusion.model.sarmae")
    except ModuleNotFoundError as error:
        if error.name not in {
            "diffusion",
            "diffusion.model",
            "diffusion.model.sarmae",
        }:
            raise
        source_root = Path(__file__).resolve().parents[1] / "PixelDiT" / "t2i"
        module_path = source_root / "diffusion" / "model" / "sarmae.py"
        if not module_path.is_file():
            raise ModuleNotFoundError(
                "Could not import PixelDiT's adapted SARMAE loader. Keep "
                "PixelDiT/t2i beside C-DiffSET or install its diffusion package."
            ) from error
        source_root_text = str(source_root)
        if source_root_text not in sys.path:
            sys.path.insert(0, source_root_text)
        module = importlib.import_module("diffusion.model.sarmae")
    return module


_sarmae_module = _load_sarmae_module()
AdaptedSARMAEEncoder = _sarmae_module.AdaptedSARMAEEncoder
SARMAEViTEncoder = _sarmae_module.SARMAEViTEncoder
resolve_sarmae_dtype = _sarmae_module.resolve_sarmae_dtype

OFFICIAL_SARMAE_CHECKPOINT_FORMAT = "official_sarmae_pretrain"
OFFICIAL_SARMAE_REPOSITORY = "Wenquandan777/SARMAE"
# Retain the original constant names for callers of the ViT-L artifact.
OFFICIAL_SARMAE_FILENAME = "SARMAE_vitl_checkpoint-last"
OFFICIAL_SARMAE_SHA256 = (
    "467fb878c74e6e9e8bea6e8505e1a0302d68439b9ca89d29e1eb3f1531067770"
)
OFFICIAL_SARMAE_SIZE_BYTES = 3_964_172_454
OFFICIAL_SARMAE_BASE_FILENAME = "SARMAE_vitb_checkpoint-last"
OFFICIAL_SARMAE_BASE_SHA256 = (
    "ead8d93aaebeebbeeef43805495071738d9d63c05d7138015fdb1d9957308f6f"
)
OFFICIAL_SARMAE_BASE_SIZE_BYTES = 1_357_698_663
_OFFICIAL_SARMAE_ARTIFACTS = {
    "base": (
        OFFICIAL_SARMAE_BASE_FILENAME,
        OFFICIAL_SARMAE_BASE_SIZE_BYTES,
        OFFICIAL_SARMAE_BASE_SHA256,
    ),
    "large": (
        OFFICIAL_SARMAE_FILENAME,
        OFFICIAL_SARMAE_SIZE_BYTES,
        OFFICIAL_SARMAE_SHA256,
    ),
}

_ENCODER_ROOTS = {"patch_embed", "cls_token", "pos_embed", "blocks", "norm"}
_DECODER_ROOTS = {
    "mask_token",
    "decoder_embed",
    "decoder_pos_embed",
    "decoder_blocks",
    "decoder_norm",
    "decoder_pred",
}
_AUXILIARY_ROOTS = {
    "optical_encoder",
    "optical_encoder_ema",
    "sar_projector",
    # ViT-B pretraining uses this alignment head instead of sar_projector.
    "sar_alignment_ffn",
    "optical_projector",
    "optical_projector_ema",
}


@dataclass(frozen=True)
class OfficialSARMAELoadReport:
    """Auditable summary of one official encoder-only checkpoint import."""

    checkpoint_path: Path
    official_filename: str
    official_artifact_sha256: str
    source_epoch_index: int
    completed_epochs: int
    checkpoint_model: str
    checkpoint_input_size: int
    enable_sar_noise: bool | None
    encoder_keys: tuple[str, ...]
    excluded_decoder_keys: tuple[str, ...]
    excluded_auxiliary_keys: tuple[str, ...]
    source_grid: tuple[int, int]
    target_grid: tuple[int, int]
    position_transfer: str
    checkpoint_size_bytes: int
    checkpoint_sha256: str | None
    checkpoint_sha256_verified: bool


def _checkpoint_arg(args: Any, name: str, default: Any = None) -> Any:
    if isinstance(args, Mapping):
        return args.get(name, default)
    return getattr(args, name, default)


def _canonical_official_variant(value: Any) -> str:
    normalized = str(value).strip().lower().replace("-", "_")
    if normalized in {"base", "vit_base", "mae_vit_base_patch16"}:
        return "base"
    if normalized in {"large", "vit_large", "mae_vit_large_patch16"}:
        return "large"
    raise ValueError(f"unsupported official SARMAE model variant: {value!r}")


def _official_variant_spec(variant: str) -> tuple[int, int, int]:
    if variant == "base":
        return 768, 12, 12
    if variant == "large":
        return 1024, 24, 16
    raise AssertionError(f"unhandled official SARMAE variant: {variant}")


def _load_official_checkpoint(path: Path) -> Mapping[str, Any]:
    """Memory-map the official checkpoint without allowing arbitrary globals."""

    load_kwargs = {
        "map_location": "cpu",
        "weights_only": True,
        "mmap": True,
    }
    safe_globals = getattr(torch.serialization, "safe_globals", None)
    try:
        if safe_globals is None:  # pragma: no cover - older supported PyTorch.
            checkpoint = torch.load(path, **load_kwargs)
        else:
            with safe_globals([argparse.Namespace]):
                checkpoint = torch.load(path, **load_kwargs)
    except TypeError:  # pragma: no cover - PyTorch without mmap/weights_only.
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"official SARMAE checkpoint must be a mapping: {path}")
    if not isinstance(checkpoint.get("model"), Mapping):
        raise TypeError("official SARMAE checkpoint is missing its model mapping")
    return checkpoint


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _square_position_grid(position: Tensor) -> tuple[int, int]:
    if position.ndim != 3 or position.shape[0] != 1 or position.shape[1] <= 1:
        raise ValueError(
            "official SARMAE pos_embed must have shape [1, 1 + patches, dim]"
        )
    side = math.isqrt(int(position.shape[1]) - 1)
    if side * side != int(position.shape[1]) - 1:
        raise ValueError("official SARMAE patch position count must form a square")
    return side, side


def resize_absolute_position_embedding(
    position: Tensor,
    *,
    target_grid: tuple[int, int],
) -> tuple[Tensor, tuple[int, int], str]:
    """Resize only patch positions in FP32 while preserving the CLS position."""

    source_grid = _square_position_grid(position)
    target_grid = tuple(map(int, target_grid))
    if len(target_grid) != 2 or min(target_grid) <= 0:
        raise ValueError(f"invalid target position grid: {target_grid}")
    if source_grid == target_grid:
        return position, source_grid, "none"

    cls_position = position[:, :1].clone()
    patch_position = (
        position[:, 1:]
        .float()
        .reshape(
            1,
            source_grid[0],
            source_grid[1],
            position.shape[-1],
        )
    )
    patch_position = patch_position.permute(0, 3, 1, 2)
    patch_position = F.interpolate(
        patch_position,
        size=target_grid,
        mode="bicubic",
        align_corners=False,
    )
    patch_position = patch_position.permute(0, 2, 3, 1).reshape(
        1,
        target_grid[0] * target_grid[1],
        position.shape[-1],
    )
    resized = torch.cat((cls_position, patch_position.to(position.dtype)), dim=1)
    return resized, source_grid, "bicubic_align_corners_false"


def _canonical_official_model_state(
    source: Mapping[str, Any],
) -> dict[str, Tensor]:
    """Remove an optional, globally consistent DistributedDataParallel prefix."""

    string_keys = [key for key in source if isinstance(key, str)]
    if len(string_keys) != len(source):
        raise TypeError("official SARMAE model state keys must all be strings")
    prefixed = [key.startswith("module.") for key in string_keys]
    if any(prefixed) and not all(prefixed):
        raise RuntimeError(
            "official SARMAE model state mixes module.-prefixed and plain keys"
        )
    strip_module = bool(prefixed and all(prefixed))
    canonical: dict[str, Tensor] = {}
    for raw_key in string_keys:
        key = raw_key[len("module.") :] if strip_module else raw_key
        if key in canonical:
            raise RuntimeError(f"duplicate canonical checkpoint key: {key!r}")
        value = source[raw_key]
        if not isinstance(value, Tensor):
            raise TypeError(f"checkpoint value for {raw_key!r} is not a tensor")
        canonical[key] = value
    return canonical


def _official_encoder_state(
    encoder: nn.Module,
    source: Mapping[str, Any],
    *,
    target_grid: tuple[int, int],
) -> tuple[
    dict[str, Tensor],
    tuple[str, ...],
    tuple[str, ...],
    tuple[int, int],
    str,
]:
    canonical = _canonical_official_model_state(source)
    encoder_state: dict[str, Tensor] = {}
    excluded_decoder: list[str] = []
    excluded_auxiliary: list[str] = []
    for key, value in canonical.items():
        if not key.startswith("sar_encoder."):
            root = key.split(".", 1)[0]
            if root not in _AUXILIARY_ROOTS:
                raise RuntimeError(f"unknown official model namespace in {key!r}")
            excluded_auxiliary.append(key)
            continue
        local_key = key[len("sar_encoder.") :]
        root = local_key.split(".", 1)[0]
        if root in _DECODER_ROOTS:
            excluded_decoder.append(key)
        elif root in _ENCODER_ROOTS:
            encoder_state[local_key] = value
        else:
            raise RuntimeError(
                f"unknown official sar_encoder namespace root in {key!r}"
            )

    if not encoder_state:
        raise RuntimeError("checkpoint contains no official sar_encoder weights")
    expected = set(encoder.state_dict())
    actual = set(encoder_state)
    if actual != expected:
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        raise RuntimeError(
            "official SARMAE encoder state does not exactly match the runtime "
            f"architecture; missing={missing[:8]}, unexpected={unexpected[:8]}"
        )
    position = encoder_state.get("pos_embed")
    if not isinstance(position, Tensor):
        raise TypeError("official SARMAE encoder state lacks tensor pos_embed")
    resized, source_grid, transfer = resize_absolute_position_embedding(
        position,
        target_grid=target_grid,
    )
    encoder_state["pos_embed"] = resized
    return (
        encoder_state,
        tuple(sorted(excluded_decoder)),
        tuple(sorted(excluded_auxiliary)),
        source_grid,
        transfer,
    )


def equally_spaced_layer_indices(depth: int, layer_count: int) -> tuple[int, ...]:
    """Return PointDiT's zero-based, equally spaced intermediate block ids."""

    if isinstance(depth, bool) or int(depth) < 1:
        raise ValueError("depth must be a positive integer")
    if isinstance(layer_count, bool) or not 1 <= int(layer_count) <= int(depth):
        raise ValueError("layer_count must lie in [1, depth]")
    depth, layer_count = int(depth), int(layer_count)
    return tuple(
        int((index + 1) * depth / layer_count) - 1 for index in range(layer_count)
    )


def _intermediate_feature_spec(
    encoder: nn.Module,
    *,
    layer_count: int,
    layer_indices: Sequence[int] | None,
) -> tuple[int, int, tuple[int, ...]]:
    blocks = getattr(encoder, "blocks", None)
    if not isinstance(blocks, nn.ModuleList) or not blocks:
        raise TypeError("SARMAE encoder must expose a non-empty blocks ModuleList")
    depth = len(blocks)
    if layer_indices is None:
        indices = equally_spaced_layer_indices(depth, layer_count)
    else:
        if isinstance(layer_count, bool) or int(layer_count) < 1:
            raise ValueError("layer_count must be a positive integer")
        indices = tuple(int(index) for index in layer_indices)
        if len(indices) != int(layer_count):
            raise ValueError(
                "layer_indices length must equal layer_count, got "
                f"{len(indices)} and {layer_count}"
            )
    if not indices:
        raise ValueError("at least one SARMAE intermediate layer is required")
    if tuple(sorted(set(indices))) != indices:
        raise ValueError("layer_indices must be unique and strictly increasing")
    if indices[0] < 0 or indices[-1] >= depth:
        raise ValueError(f"layer_indices must lie in [0, {depth - 1}], got {indices}")

    feature_dim = getattr(encoder, "embed_dim", None)
    if feature_dim is None:
        normalized_shape = getattr(encoder.norm, "normalized_shape", None)
        if isinstance(normalized_shape, int):
            feature_dim = normalized_shape
        elif normalized_shape:
            feature_dim = normalized_shape[-1]
    if feature_dim is None or int(feature_dim) < 1:
        raise ValueError("could not infer SARMAE encoder feature dimension")
    return depth, int(feature_dim), indices


class SARMAEMultiLayerTokenEncoder(AdaptedSARMAEEncoder):
    """Return channel-concatenated, normalized SARMAE patch-token taps.

    With the workspace's ViT-L/16 checkpoint and ``layer_count=4``, blocks
    ``[5, 11, 17, 23]`` (zero based) are selected.  Every block output is
    passed through the encoder's shared final LayerNorm, its CLS token is
    removed, and the four ``[B, P, 1024]`` tensors are concatenated to
    ``[B, P, 4096]`` in ascending layer order.

    The encoder remains frozen and in eval mode.  The adapted checkpoint's
    semantic projector is loaded strictly for checkpoint validation, but it is
    deliberately bypassed here because PointDiT consumes intermediate ViT
    features directly.
    """

    def __init__(
        self,
        checkpoint_path,
        *,
        dtype: str | torch.dtype = "bfloat16",
        input_size: int | None = None,
        variant: str | None = None,
        layer_count: int = 4,
        layer_indices: Sequence[int] | None = None,
        encoder_microbatch_size: int = 1,
        encoder: nn.Module | None = None,
        projector: nn.Module | None = None,
    ) -> None:
        super().__init__(
            checkpoint_path,
            dtype=dtype,
            input_size=input_size,
            variant=variant,
            encoder_microbatch_size=encoder_microbatch_size,
            encoder=encoder,
            projector=projector,
        )
        self.depth, self.feature_dim, indices = _intermediate_feature_spec(
            self.encoder,
            layer_count=layer_count,
            layer_indices=layer_indices,
        )
        self.layer_indices = indices
        self.layer_count = len(indices)
        self.concatenated_dim = self.feature_dim * self.layer_count
        self.semantic_projector_dim = self.out_dim
        self.out_dim = self.concatenated_dim
        # The parent loaded the projector for strict checkpoint validation.
        # It is not part of this feature path and can be released immediately.
        del self.projector
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True):
        """Keep all SARMAE feature extraction deterministic and frozen."""

        nn.Module.train(self, False)
        self.encoder.eval()
        return self

    def requires_grad_(self, requires_grad: bool = True):
        """SARMAE is an external frozen feature extractor by construction."""

        nn.Module.requires_grad_(self, False)
        return self

    def _encode_intermediate_chunk(self, sar_m11: Tensor) -> Tensor:
        tokens = self.encoder.patch_embed(sar_m11)
        expected_patches = self.patch_grid[0] * self.patch_grid[1]
        if tokens.ndim != 3 or tokens.shape[1] != expected_patches:
            raise RuntimeError(
                f"unexpected SARMAE patch embedding shape {tuple(tokens.shape)}; "
                f"expected [B,{expected_patches},C]"
            )
        tokens = tokens + self.encoder.pos_embed[:, 1:, :].to(tokens)
        cls_token = self.encoder.cls_token + self.encoder.pos_embed[:, :1, :]
        tokens = torch.cat(
            (cls_token.to(tokens).expand(tokens.shape[0], -1, -1), tokens),
            dim=1,
        )

        requested = set(self.layer_indices)
        features = []
        for block_index, block in enumerate(self.encoder.blocks):
            tokens = block(tokens)
            if block_index in requested:
                normalized = self.encoder.norm(tokens)
                features.append(normalized[:, 1:, :])
        if len(features) != self.layer_count:
            raise RuntimeError(
                "SARMAE did not produce every requested intermediate layer: "
                f"requested={self.layer_indices}, produced={len(features)}"
            )
        concatenated = torch.cat(features, dim=-1)
        expected = (
            sar_m11.shape[0],
            expected_patches,
            self.concatenated_dim,
        )
        if tuple(concatenated.shape) != expected:
            raise RuntimeError(
                f"unexpected concatenated SARMAE shape {tuple(concatenated.shape)}; "
                f"expected {expected}"
            )
        return concatenated

    @torch.no_grad()
    def forward(self, sar_m11: Tensor) -> tuple[Tensor, tuple[int, int]]:
        """Encode fixed-size ``[-1,1]`` SAR as ``(tokens, patch_grid)``."""

        self._validate_input(sar_m11)
        if tuple(sar_m11.shape[-2:]) != (self.input_size, self.input_size):
            raise ValueError(
                f"SARMAE checkpoint expects {(self.input_size, self.input_size)}, "
                f"got {tuple(sar_m11.shape[-2:])}"
            )
        try:
            reference = next(self.encoder.parameters())
        except StopIteration as error:
            raise RuntimeError("SARMAE encoder has no parameters") from error
        if sar_m11.device != reference.device:
            raise ValueError(
                f"SARMAE input is on {sar_m11.device}, encoder is on {reference.device}"
            )

        chunks = [
            self._encode_intermediate_chunk(chunk.to(dtype=reference.dtype)).detach()
            for chunk in sar_m11.split(self.encoder_microbatch_size, dim=0)
        ]
        return torch.cat(chunks, dim=0), self.patch_grid

    def provenance(self) -> dict[str, Any]:
        """Return stable checkpoint/feature metadata for experiment manifests."""

        report = self.load_report
        return {
            "checkpoint_path": str(report.checkpoint_path),
            "checkpoint_epoch": report.epoch,
            "checkpoint_global_step": report.global_step,
            "variant": self.variant,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "depth": self.depth,
            "feature_dim": self.feature_dim,
            "layer_indices": list(self.layer_indices),
            "concatenated_dim": self.concatenated_dim,
            "dtype": str(self.storage_dtype).removeprefix("torch."),
            "frozen": True,
            "uses_semantic_projector": False,
        }


class OfficialSARMAEMultiLayerTokenEncoder(SARMAEMultiLayerTokenEncoder):
    """Frozen intermediate tokens from the official SARMAE pretraining model.

    The checkpoint was pretrained at 224 pixels.  A caller may select a larger
    square runtime resolution (512 in the dual-stream experiment); only the
    absolute patch position table is bicubically transferred.  All encoder
    tensors are otherwise strict-loaded, and no MAE decoder or projector is
    constructed.
    """

    def __init__(
        self,
        checkpoint_path: str | PathLike[str],
        *,
        dtype: str | torch.dtype = "bfloat16",
        input_size: int | None = None,
        variant: str | None = None,
        layer_count: int = 4,
        layer_indices: Sequence[int] | None = None,
        encoder_microbatch_size: int = 1,
        encoder: nn.Module | None = None,
        verify_artifact: bool = True,
    ) -> None:
        nn.Module.__init__(self)
        if (
            isinstance(encoder_microbatch_size, bool)
            or int(encoder_microbatch_size) <= 0
        ):
            raise ValueError("encoder_microbatch_size must be a positive integer")

        # Keep the stable, user-facing path in manifests even when it is a
        # symlink to a Git-LFS object. ``is_file`` below still validates the
        # resolved target before torch.load follows it.
        path = Path(abspath(Path(checkpoint_path).expanduser()))
        if not path.is_file():
            raise FileNotFoundError(f"SARMAE checkpoint is not a regular file: {path}")
        checkpoint_size_bytes = path.stat().st_size
        checkpoint_sha256 = None
        # Read the weights-only metadata before choosing the pinned artifact;
        # callers may omit variant and let the checkpoint identify itself.
        checkpoint = _load_official_checkpoint(path)
        checkpoint_args = checkpoint.get("args")
        if checkpoint_args is None:
            raise TypeError("official SARMAE checkpoint is missing its args metadata")
        checkpoint_model = str(_checkpoint_arg(checkpoint_args, "model", ""))
        checkpoint_variant = _canonical_official_variant(checkpoint_model)
        if variant is not None:
            configured_variant = _canonical_official_variant(variant)
            if configured_variant != checkpoint_variant:
                raise ValueError(
                    f"configured SARMAE variant={variant!r} does not match official "
                    f"checkpoint variant={checkpoint_model!r}"
                )
        official_filename, official_size_bytes, official_sha256 = (
            _OFFICIAL_SARMAE_ARTIFACTS[checkpoint_variant]
        )
        if verify_artifact:
            if checkpoint_size_bytes != official_size_bytes:
                raise ValueError(
                    "official SARMAE artifact size mismatch: "
                    f"{checkpoint_size_bytes} != {official_size_bytes}"
                )
            checkpoint_sha256 = _sha256_file(path)
            if checkpoint_sha256 != official_sha256:
                raise ValueError(
                    "official SARMAE artifact SHA-256 mismatch: "
                    f"{checkpoint_sha256} != {official_sha256}"
                )
        checkpoint_input_size = int(_checkpoint_arg(checkpoint_args, "input_size", 0))
        if checkpoint_input_size <= 0:
            raise ValueError("official SARMAE checkpoint input_size must be positive")

        canonical_state = _canonical_official_model_state(checkpoint["model"])
        source_position = canonical_state.get("sar_encoder.pos_embed")
        patch_weight = canonical_state.get("sar_encoder.patch_embed.proj.weight")
        if not isinstance(source_position, Tensor):
            raise TypeError("official checkpoint lacks tensor sar_encoder.pos_embed")
        if not isinstance(patch_weight, Tensor):
            raise TypeError(
                "official checkpoint lacks tensor sar_encoder patch projection"
            )
        if patch_weight.ndim != 4:
            raise ValueError("official SARMAE patch projection must be 4-D")
        source_grid = _square_position_grid(source_position)
        checkpoint_patch = tuple(map(int, patch_weight.shape[-2:]))
        if checkpoint_patch[0] != checkpoint_patch[1]:
            raise ValueError(
                f"only square official SARMAE patches are supported: {checkpoint_patch}"
            )
        patch_size = checkpoint_patch[0]
        if (
            source_grid
            != (
                checkpoint_input_size // patch_size,
                checkpoint_input_size // patch_size,
            )
            or checkpoint_input_size % patch_size
        ):
            raise ValueError(
                "official checkpoint input_size, patch kernel, and position grid "
                "are inconsistent"
            )

        requested_input_size = (
            checkpoint_input_size if input_size is None else int(input_size)
        )
        if requested_input_size <= 0 or requested_input_size % patch_size:
            raise ValueError(
                "official SARMAE runtime input_size must be a positive multiple "
                f"of patch size {patch_size}, got {requested_input_size}"
            )
        target_grid = (
            requested_input_size // patch_size,
            requested_input_size // patch_size,
        )
        if encoder is None:
            embed_dim, depth, num_heads = _official_variant_spec(checkpoint_variant)
            if int(source_position.shape[-1]) != embed_dim:
                raise ValueError(
                    "official checkpoint position width does not match its model "
                    f"variant: {source_position.shape[-1]} != {embed_dim}"
                )
            encoder = SARMAEViTEncoder(
                img_size=requested_input_size,
                patch_size=patch_size,
                in_chans=int(patch_weight.shape[1]),
                embed_dim=embed_dim,
                depth=depth,
                num_heads=num_heads,
            )

        patch_embed = getattr(encoder, "patch_embed", None)
        encoder_patch = getattr(patch_embed, "patch_size", None)
        if isinstance(encoder_patch, int):
            encoder_patch = (encoder_patch, encoder_patch)
        if tuple(encoder_patch or ()) != (patch_size, patch_size):
            raise ValueError(
                "runtime encoder patch size does not match official checkpoint: "
                f"{encoder_patch} != {(patch_size, patch_size)}"
            )
        if int(getattr(patch_embed, "num_patches", -1)) != (
            target_grid[0] * target_grid[1]
        ):
            raise ValueError(
                "runtime encoder patch embedding does not match requested input grid"
            )

        (
            encoder_state,
            excluded_decoder,
            excluded_auxiliary,
            loaded_source_grid,
            position_transfer,
        ) = _official_encoder_state(
            encoder,
            canonical_state,
            target_grid=target_grid,
        )
        if loaded_source_grid != source_grid:
            raise AssertionError("official SARMAE source-grid validation diverged")
        encoder.load_state_dict(encoder_state, strict=True)

        self.encoder = encoder
        self.input_size = requested_input_size
        self.patch_size = patch_size
        self.patch_grid = target_grid
        self.encoder_microbatch_size = int(encoder_microbatch_size)
        self.variant = checkpoint_variant
        self.storage_dtype = resolve_sarmae_dtype(dtype)
        self.checkpoint_path = path
        self.depth, self.feature_dim, indices = _intermediate_feature_spec(
            self.encoder,
            layer_count=layer_count,
            layer_indices=layer_indices,
        )
        self.layer_indices = indices
        self.layer_count = len(indices)
        self.concatenated_dim = self.feature_dim * self.layer_count
        self.semantic_projector_dim = None
        self.out_dim = self.concatenated_dim

        source_epoch_index = int(checkpoint.get("epoch", -1))
        self.load_report = OfficialSARMAELoadReport(
            checkpoint_path=path,
            official_filename=official_filename,
            official_artifact_sha256=official_sha256,
            source_epoch_index=source_epoch_index,
            completed_epochs=(source_epoch_index + 1 if source_epoch_index >= 0 else 0),
            checkpoint_model=checkpoint_model,
            checkpoint_input_size=checkpoint_input_size,
            enable_sar_noise=(
                None
                if _checkpoint_arg(checkpoint_args, "enable_sar_noise", None) is None
                else bool(_checkpoint_arg(checkpoint_args, "enable_sar_noise"))
            ),
            encoder_keys=tuple(sorted(encoder_state)),
            excluded_decoder_keys=excluded_decoder,
            excluded_auxiliary_keys=excluded_auxiliary,
            source_grid=source_grid,
            target_grid=target_grid,
            position_transfer=position_transfer,
            checkpoint_size_bytes=checkpoint_size_bytes,
            checkpoint_sha256=checkpoint_sha256,
            checkpoint_sha256_verified=bool(verify_artifact),
        )

        self.to(dtype=self.storage_dtype)
        self.requires_grad_(False)
        self.eval()
        # Release mmap-backed decoder, projector, optimizer, and scaler storage.
        del checkpoint, canonical_state, encoder_state

    def provenance(self) -> dict[str, Any]:
        """Return official artifact and 224-to-runtime transfer metadata."""

        report = self.load_report
        return {
            "checkpoint_format": OFFICIAL_SARMAE_CHECKPOINT_FORMAT,
            "checkpoint_path": str(report.checkpoint_path),
            "official_repository": OFFICIAL_SARMAE_REPOSITORY,
            "official_filename": report.official_filename,
            "official_artifact_sha256": report.official_artifact_sha256,
            "checkpoint_sha256": report.checkpoint_sha256,
            "checkpoint_sha256_verified": report.checkpoint_sha256_verified,
            "source_epoch_index": report.source_epoch_index,
            "completed_epochs": report.completed_epochs,
            "checkpoint_model": report.checkpoint_model,
            "checkpoint_input_size": report.checkpoint_input_size,
            "checkpoint_enable_sar_noise": report.enable_sar_noise,
            "checkpoint_size_bytes": report.checkpoint_size_bytes,
            "variant": self.variant,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "source_position_grid": list(report.source_grid),
            "runtime_position_grid": list(report.target_grid),
            "position_transfer": report.position_transfer,
            "encoder_key_count": len(report.encoder_keys),
            "excluded_decoder_key_count": len(report.excluded_decoder_keys),
            "excluded_auxiliary_key_count": len(report.excluded_auxiliary_keys),
            "depth": self.depth,
            "feature_dim": self.feature_dim,
            "layer_indices": list(self.layer_indices),
            "concatenated_dim": self.concatenated_dim,
            "dtype": str(self.storage_dtype).removeprefix("torch."),
            "frozen": True,
            "uses_semantic_projector": False,
        }


__all__ = [
    "OfficialSARMAEMultiLayerTokenEncoder",
    "SARMAEMultiLayerTokenEncoder",
    "equally_spaced_layer_indices",
    "resize_absolute_position_embedding",
]
