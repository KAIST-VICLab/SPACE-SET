"""Frozen official SARMAE ViT-L/16 last-layer patch tokens for SAR REPA.

This encoder-only adapter intentionally has no dependency on the older adapted
PixelDiT SARMAE loader.  Its timm PatchEmbed/Block layout matches the official
SARMAE pretraining encoder, and every retained tensor is strict-loaded from the
pinned, public ViT-L checkpoint.  No decoder, projector, random masking, image
augmentation, resize, or pooling participates in the teacher feature path.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

SARMAE_REPOSITORY = "Wenquandan777/SARMAE"
SARMAE_FILENAME = "SARMAE_vitl_checkpoint-last"
SARMAE_CHECKPOINT_SHA256 = "467fb878c74e6e9e8bea6e8505e1a0302d68439b9ca89d29e1eb3f1531067770"
SARMAE_CHECKPOINT_SIZE_BYTES = 3_964_172_454
SARMAE_FEATURE_DIM = 1024
SARMAE_MODEL_ID = "sarmae_vit_large_patch16_official"
SARMAE_SOURCE_REVISION = "official_sarmae_pretrain_encoder_only_v1"
_CONTRACT_KEYS = (
    "model_id", "source_revision", "source_sha256", "checkpoint_sha256",
    "feature_dim", "patch_size", "pretrained_input_size", "normalization_mean",
    "normalization_std", "feature_path",
)
_ENCODER_ROOTS = frozenset({"patch_embed", "cls_token", "pos_embed", "blocks", "norm"})
_DECODER_ROOTS = frozenset({
    "mask_token", "decoder_embed", "decoder_pos_embed", "decoder_blocks",
    "decoder_norm", "decoder_pred",
})
_AUXILIARY_ROOTS = frozenset({
    "optical_encoder", "optical_encoder_ema", "sar_projector", "sar_alignment_ffn",
    "optical_projector", "optical_projector_ema",
})


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_metadata() -> dict[str, Any]:
    return {
        "model_id": SARMAE_MODEL_ID,
        "source_revision": SARMAE_SOURCE_REVISION,
        "feature_dim": SARMAE_FEATURE_DIM,
        "patch_size": 16,
        "pretrained_input_size": 224,
        "normalization_mean": 0.5,
        "normalization_std": 0.5,
        "feature_path": "ordered_unmasked_encoder.blocks[23]->norm(eps=1e-6)->drop_cls;fp32;patch_pos_bicubic_align_corners_false",
    }


def _runtime_source_metadata() -> dict[str, Any]:
    """Hash executable feature/preprocessing code without constructing a model."""
    import timm
    from timm.models.vision_transformer import Block
    from timm.layers import PatchEmbed

    # Block can move Attention/Mlp across timm modules between releases.
    parameters = inspect.signature(Block).parameters
    classes = {"block": Block, "patch_embed": PatchEmbed}
    for name in ("attn_layer", "mlp_layer"):
        implementation = parameters.get(name)
        if implementation is not None and inspect.isclass(implementation.default):
            classes[name] = implementation.default
    paths = {"adapter": Path(__file__).resolve()}
    paths.update({name: Path(inspect.getfile(cls)).resolve() for name, cls in classes.items()})
    source_hashes = {name: _sha256_file(path) for name, path in sorted(paths.items())}
    fingerprint = {
        "source_hashes": source_hashes,
        "timm_version": timm.__version__,
        "torch_version": torch.__version__,
    }
    digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    return {**fingerprint, "source_sha256": digest}


def inspect_sarmae_repa_artifacts(
    checkpoint_path: str | Path,
    *,
    expected_checkpoint_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify local official weights and fingerprint code without a ViT allocation."""
    if not checkpoint_path:
        raise ValueError("SARMAE requires --sarmae-repa-checkpoint (official ViT-L pretrained weights)")
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"SARMAE checkpoint is missing: {path}. Obtain {SARMAE_FILENAME} from "
            f"https://huggingface.co/{SARMAE_REPOSITORY}. No random teacher fallback is supported."
        )
    stat = path.stat()
    if stat.st_size != SARMAE_CHECKPOINT_SIZE_BYTES:
        raise ValueError(
            f"Official SARMAE ViT-L checkpoint size mismatch: {stat.st_size} != "
            f"{SARMAE_CHECKPOINT_SIZE_BYTES}; expected {SARMAE_FILENAME}"
        )
    digest = _sha256_file(path)
    if digest != SARMAE_CHECKPOINT_SHA256:
        raise ValueError("Official SARMAE ViT-L checkpoint SHA-256 mismatch")
    if expected_checkpoint_sha256 is not None and digest != expected_checkpoint_sha256:
        raise ValueError("SARMAE checkpoint SHA-256 differs from the expected artifact")
    return {
        **_base_metadata(), **_runtime_source_metadata(),
        "official_repository": SARMAE_REPOSITORY,
        "official_filename": SARMAE_FILENAME,
        "checkpoint_path": str(path),
        "checkpoint_sha256": digest,
        "checkpoint_size_bytes": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
        "checkpoint_sha256_verified": True,
    }


def sarmae_repa_artifact_contract(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Strict resume identity, independent of where the artifacts are stored."""
    return {key: metadata[key] for key in _CONTRACT_KEYS}


class _OfficialSARMAEEncoder(nn.Module):
    """The official SARMAE encoder namespace, with ordered dense forwarding."""
    def __init__(self, *, embed_dim: int = 1024, depth: int = 24, num_heads: int = 16):
        super().__init__()
        from timm.models.vision_transformer import Block
        from timm.layers import PatchEmbed
        norm = partial(nn.LayerNorm, eps=1e-6)
        self.patch_embed = PatchEmbed(224, 16, 3, embed_dim, strict_img_size=False)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, 197, embed_dim), requires_grad=False)
        self.blocks = nn.ModuleList([
            Block(embed_dim, num_heads, mlp_ratio=4., qkv_bias=True, norm_layer=norm)
            for _ in range(depth)
        ])
        self.norm = norm(embed_dim)

    def forward(self, sar: Tensor) -> Tensor:
        height, width = sar.shape[-2:]
        grid = (height // 16, width // 16)
        patch_position = self.pos_embed[:, 1:]
        if grid != (14, 14):
            patch_position = patch_position.reshape(1, 14, 14, -1).permute(0, 3, 1, 2)
            patch_position = F.interpolate(
                patch_position.float(), size=grid, mode="bicubic", align_corners=False,
            ).flatten(2).transpose(1, 2)
        patches = self.patch_embed(sar) + patch_position
        cls = (self.cls_token + self.pos_embed[:, :1]).expand(sar.shape[0], -1, -1)
        tokens = torch.cat((cls, patches), dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return self.norm(tokens)[:, 1:]


def _build_encoder() -> nn.Module:
    # Parameters are replaced by real checkpoint tensors; avoid allocating or
    # initializing a second 300M-parameter model before that strict assignment.
    with torch.device("meta"):
        return _OfficialSARMAEEncoder()


def _load_encoder_state(encoder: nn.Module, path: Path) -> dict[str, Any]:
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:
        raise ValueError("Could not safely read official SARMAE weights; no unsafe pickle fallback is supported") from error
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model"), Mapping):
        raise ValueError("SARMAE checkpoint must contain an official 'model' state dictionary")
    args = checkpoint.get("args")
    arg = lambda name: args.get(name) if isinstance(args, Mapping) else getattr(args, name, None)
    if arg("model") != "mae_vit_large_patch16" or arg("input_size") != 224:
        raise ValueError("SARMAE requires the official ViT-L/16 checkpoint pretrained at 224 pixels")
    if arg("enable_sar_noise") is not True:
        raise ValueError("SARMAE checkpoint preprocessing does not match the pinned [-1,1] input contract")
    source = checkpoint["model"]
    if not all(isinstance(key, str) and isinstance(value, Tensor) for key, value in source.items()):
        raise ValueError("SARMAE model state must contain named tensors")
    prefixes = {key.startswith("module.") for key in source}
    if len(prefixes) > 1:
        raise ValueError("SARMAE checkpoint mixes module-prefixed and plain tensor names")
    state, excluded = {}, []
    for original_key, value in source.items():
        key = original_key.removeprefix("module.")
        root, _, local_key = key.partition(".")
        if root == "sar_encoder":
            namespace = local_key.split(".", 1)[0]
            if namespace in _ENCODER_ROOTS:
                state[local_key] = value
                continue
            if namespace not in _DECODER_ROOTS:
                raise ValueError(f"Unexpected SARMAE encoder checkpoint namespace: {key}")
        elif root not in _AUXILIARY_ROOTS:
            raise ValueError(f"Unexpected SARMAE checkpoint namespace: {key}")
        excluded.append(key)
    expected = encoder.state_dict()
    if set(state) != set(expected):
        raise ValueError(
            f"SARMAE encoder state mismatch: missing={sorted(set(expected)-set(state))[:8]}, "
            f"unexpected={sorted(set(state)-set(expected))[:8]}"
        )
    for key, value in state.items():
        if value.shape != expected[key].shape:
            raise ValueError(f"SARMAE encoder tensor shape mismatch: {key}")
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"SARMAE encoder tensor is not finite floating-point data: {key}")
    encoder.load_state_dict(state, strict=True, assign=True)
    return {
        "checkpoint_epoch": checkpoint.get("epoch"),
        "encoder_tensor_count": len(state),
        "excluded_checkpoint_keys": sorted(excluded),
    }


class FrozenSARMAEREPATeacher(nn.Module):
    """FP32, final-layer, ordered patch tokens from clean RGB SAR in [-1,1]."""
    feature_dim = 1024
    patch_size = 16

    def __init__(
        self,
        checkpoint_path: str | Path,
        *,
        artifact_metadata: Mapping[str, Any] | None = None,
        microbatch_size: int = 1,
    ) -> None:
        super().__init__()
        if isinstance(microbatch_size, bool) or int(microbatch_size) != microbatch_size or microbatch_size <= 0:
            raise ValueError("SARMAE microbatch_size must be a positive integer")
        self.microbatch_size = int(microbatch_size)
        path = Path(checkpoint_path).expanduser().resolve()
        if artifact_metadata is None:
            self.metadata = inspect_sarmae_repa_artifacts(path)
        else:
            self.metadata = dict(artifact_metadata)
            stat = path.stat()
            current_base = _base_metadata()
            if (
                self.metadata.get("checkpoint_path") != str(path)
                or self.metadata.get("checkpoint_size_bytes") != stat.st_size
                or self.metadata.get("checkpoint_mtime_ns") != stat.st_mtime_ns
                or self.metadata.get("checkpoint_sha256") != SARMAE_CHECKPOINT_SHA256
                or self.metadata.get("source_sha256") != _runtime_source_metadata()["source_sha256"]
                or any(self.metadata.get(key) != value for key, value in current_base.items())
            ):
                raise ValueError("SARMAE artifacts changed since preflight")
            sarmae_repa_artifact_contract(self.metadata)
        self.encoder = _build_encoder()
        self.metadata.update(_load_encoder_state(self.encoder, path))
        self.encoder.float()
        self.feature_dim = int(self.metadata["feature_dim"])
        self.checkpoint_sha256 = self.metadata["checkpoint_sha256"]
        self.source_sha256 = self.metadata["source_sha256"]
        self.source_revision = self.metadata["source_revision"]
        self.requires_grad_(False)
        self.train(False)

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def requires_grad_(self, requires_grad: bool = True):
        return super().requires_grad_(False)

    @torch.no_grad()
    def forward(self, sar: Tensor) -> Tensor:
        if sar.ndim != 4 or sar.shape[0] == 0 or sar.shape[1] != 3:
            raise ValueError("SARMAE expects nonempty [B,3,H,W] RGB SAR")
        height, width = sar.shape[-2:]
        if height == 0 or width == 0 or height % 16 or width % 16:
            raise ValueError("SARMAE image dimensions must be positive multiples of 16")
        if not sar.is_floating_point() or not torch.isfinite(sar).all():
            raise ValueError("SARMAE input must contain finite floating-point values in [-1,1]")
        if sar.amin() < -1.0001 or sar.amax() > 1.0001:
            raise ValueError("SARMAE input values must be in [-1,1]")
        reference = next(self.encoder.parameters())
        if reference.device != sar.device or reference.dtype != torch.float32:
            raise ValueError("SARMAE teacher must share the input device and retain FP32 parameters")
        self.eval()
        outputs = []
        # The actual checkpoint used Normalize([.5]*3,[.5]*3). The student's
        # clean SAR is already in that [-1,1] range: pass it through unchanged.
        with torch.autocast(device_type=sar.device.type, enabled=False):
            for chunk in sar.detach().float().split(self.microbatch_size, dim=0):
                tokens = self.encoder(chunk)
                expected = (chunk.shape[0], (height // 16) * (width // 16), self.feature_dim)
                if not isinstance(tokens, Tensor) or tuple(tokens.shape) != expected:
                    raise ValueError(f"SARMAE dense encoder must return {expected}, got {getattr(tokens, 'shape', type(tokens))}")
                if not torch.isfinite(tokens).all():
                    raise ValueError("SARMAE encoder returned nonfinite tokens")
                outputs.append(tokens.detach())
        return torch.cat(outputs, dim=0)
