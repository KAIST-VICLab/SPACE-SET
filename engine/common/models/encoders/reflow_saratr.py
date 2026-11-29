"""Frozen SARATR-X-v2 iTPN Base/Large teachers and spatial SAR alignment.

The default target is the main v2 pretrained encoder. ``decoder_content_sum``
also uses the trained FPN and all three decoder input projections, packed and
summed without decoder positional embeddings or decoder blocks. Both modes run
unmasked ``forward_features``; MAE ``mask_ratio=0`` still shuffles patch tokens.
Source is pinned, and every used tensor must exist in the supplied checkpoint.
There is no download of restricted weights or random fallback.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import math
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

SARATR_REPOSITORY = "waterdisappear/SARATR-X-v2"
SARATR_REVISION = "264d6b56b5c4dd9f3de7bf554c7ba1f048d4ec46"
SARATR_SOURCE_RELATIVE = "pre-training/models/models_itpn.py"
SARATR_SOURCE_SHA256 = "06b2eb4039601310ba5d0bf0e414af2ea6bff83f2dee23ffb877d6752405c604"
SARATR_LICENSE_SHA256 = "fc5ff2d5f94cc1e32bfbbad50fb4f1e065ebd5a4658ba93395aa677e06811ea6"
SARATR_MODEL_ID = "saratr_x_v2_itpn_base_jiaquan_simple"
# Official pre-training/models/models_itpn_mim.py constructors at the pinned
# revision. Large changes bridge depth as well as encoder width/depth.
_VARIANTS = {
    "base": {"feature_dim": 512, "mlp_depth": 3, "depth": 24, "num_heads": 8},
    "large": {"feature_dim": 768, "mlp_depth": 2, "depth": 40, "num_heads": 12},
}
SARATR_FEATURE_MODES = ("encoder", "decoder_content_sum")
# Unused checkpoint roots may be omitted only when not required by the selected
# model. Expected encoder/FPN/decoder projection keys always load strictly first.
_EXCLUDED_ROOTS = frozenset({
    "mask_token", "decoder_embed", "decoder_pos_embed", "decoder_blocks",
    "decoder_norm", "decoder_pred", "hogs", "align_dim_16tofpn",
    "align_dim_16to8", "split_16to8", "block_16to8", "align_dim_8to4",
    "split_8to4", "block_8to4", "fpn_modules", "head", "fc_norm",
})
_CONTRACT_KEYS = (
    "model_id", "source_revision", "source_sha256", "checkpoint_sha256",
    "feature_dim", "patch_size", "pretrained_input_size", "normalization_mean",
    "normalization_std", "feature_path",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _variant_spec(variant: str) -> dict[str, int]:
    if not isinstance(variant, str) or variant not in _VARIANTS:
        raise ValueError(f"SARATR variant must be 'base' or 'large', got {variant!r}")
    return _VARIANTS[variant]


def _base_metadata(*, variant: str = "base", feature_mode: str = "encoder") -> dict[str, Any]:
    spec = _variant_spec(variant)
    if feature_mode not in SARATR_FEATURE_MODES:
        raise ValueError(f"SARATR feature_mode must be one of {SARATR_FEATURE_MODES}, got {feature_mode!r}")
    feature_path = "forward_features(ids_keep=None,mask=None),num_outs=1,rpe=False"
    if feature_mode == "decoder_content_sum":
        feature_path = (
            "forward_features(ids_keep=None,mask=None),num_outs=3,rpe=False;"
            "sum_s16_s8_s4(decoder_embed(LN256,Linear).reshape(B,N,C));"
            "decoder_pos_excluded,decoder_blocks_excluded"
        )
    return {
        "model_id": f"saratr_x_v2_itpn_{variant}_jiaquan_simple",
        "source_revision": SARATR_REVISION,
        "feature_dim": spec["feature_dim"],
        "patch_size": 16,
        "pretrained_input_size": 224,
        "normalization_mean": 0.2109,
        "normalization_std": 0.2178,
        "feature_path": feature_path,
    }


def inspect_saratr_artifacts(
    repo_path: str | Path,
    checkpoint_path: str | Path,
    *,
    expected_checkpoint_sha256: str | None = None,
    variant: str = "base",
    feature_mode: str = "encoder",
) -> dict[str, Any]:
    """Fingerprint required local files without allocating a teacher.

    The digest identifies the checkpoint; it does not certify its provenance.
    The first authorized official download should be pinned via
    ``expected_checkpoint_sha256`` or a saved experiment contract thereafter.
    """
    metadata = _base_metadata(variant=variant, feature_mode=feature_mode)
    if not repo_path:
        raise ValueError("SARATR requires --saratr_repo_path (pinned official encoder source)")
    if not checkpoint_path:
        raise ValueError("SARATR requires --saratr_checkpoint (official v2 pretrained weights)")
    repo = Path(repo_path).expanduser().resolve()
    source = repo / SARATR_SOURCE_RELATIVE
    if not source.is_file():
        raise FileNotFoundError(
            f"SARATR encoder source is missing: {source}. Run prepare_saratr_source.py "
            f"--output-dir {repo} to fetch the pinned public source."
        )
    source_hash = _sha256_file(source)
    if source_hash != SARATR_SOURCE_SHA256:
        raise ValueError(
            f"SARATR source SHA-256 mismatch: {source_hash}; expected "
            f"{SARATR_SOURCE_SHA256} from revision {SARATR_REVISION}"
        )
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"SARATR checkpoint is missing: {checkpoint}. Obtain the authorized main "
            f"v2 {variant}/jiaquan_simple/checkpoint-1200.pth checkpoint from "
            "https://huggingface.co/waterdisappear/SARATR-X-v2; weights are gated. "
            "A randomly initialized or v1 teacher is not supported."
        )
    checkpoint_hash = _sha256_file(checkpoint)
    if expected_checkpoint_sha256 is not None and checkpoint_hash != expected_checkpoint_sha256:
        raise ValueError("SARATR checkpoint SHA-256 differs from the expected artifact")
    stat = checkpoint.stat()
    return {
        **metadata,
        "repo_path": str(repo),
        "source_path": str(source),
        "source_sha256": source_hash,
        "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": checkpoint_hash,
        "checkpoint_size_bytes": stat.st_size,
        "checkpoint_mtime_ns": stat.st_mtime_ns,
    }


def saratr_artifact_contract(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Stable resume contract, independent of filesystem relocation."""
    return {key: metadata[key] for key in _CONTRACT_KEYS}


def _build_official_encoder(
    repo_path: str | Path, *, variant: str = "base", feature_mode: str = "encoder",
) -> nn.Module:
    _base_metadata(variant=variant, feature_mode=feature_mode)
    variant_spec = _variant_spec(variant)
    source = Path(repo_path).expanduser().resolve() / SARATR_SOURCE_RELATIVE
    # Check again at import: preflight may have happened substantially earlier.
    if _sha256_file(source) != SARATR_SOURCE_SHA256:
        raise ValueError("SARATR encoder source changed since preflight")
    spec = importlib.util.spec_from_file_location("_saratr_v2_pinned_itpn", source)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import SARATR encoder source: {source}")
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except ImportError as error:
        raise ImportError(
            "SARATR encoder needs the project PyTorch/timm environment; the source "
            "uses timm.models.vision_transformer and timm.models.layers."
        ) from error
    encoder = module.iTPN(
        img_size=224, patch_size=16, in_chans=3, num_classes=0,
        embed_dim=variant_spec["feature_dim"], mlp_depth=variant_spec["mlp_depth"],
        depth=variant_spec["depth"], num_heads=variant_spec["num_heads"],
        bridge_mlp_ratio=3., mlp_ratio=4., rpe=False,
        num_outs=3 if feature_mode == "decoder_content_sum" else 1,
        drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    )
    # forward_features does not use these, and MAE never pretrained fc_norm.
    encoder.fc_norm = nn.Identity()
    encoder.head = nn.Identity()
    return encoder


def _load_checkpoint(path: Path) -> Mapping[str, Any]:
    try:
        with torch.serialization.safe_globals([argparse.Namespace]):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(
            "Could not safely read the SARATR checkpoint. Expected an official "
            "PyTorch mapping with a 'model' state dictionary; no unsafe pickle "
            "or random-initialization fallback is used."
        ) from error
    if not isinstance(checkpoint, Mapping) or not isinstance(checkpoint.get("model"), Mapping):
        raise ValueError("SARATR checkpoint must contain its official 'model' state dictionary")
    return checkpoint


def _load_encoder_state(encoder: nn.Module, checkpoint: Mapping[str, Any]) -> list[str]:
    state: dict[str, Tensor] = {}
    excluded: list[str] = []
    expected = encoder.state_dict()
    required_roots = {key.split(".", 1)[0] for key in expected}
    for original_key, value in checkpoint["model"].items():
        if not isinstance(original_key, str) or not isinstance(value, Tensor):
            raise ValueError("SARATR checkpoint model entries must be named tensors")
        key = original_key.removeprefix("module.")
        if key in state:
            raise ValueError(f"Duplicate canonical SARATR checkpoint key: {key}")
        if key in expected:
            if value.shape != expected[key].shape:
                raise ValueError(
                    f"SARATR encoder shape mismatch for {key}: "
                    f"{tuple(value.shape)} != {tuple(expected[key].shape)}"
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"Nonfinite SARATR checkpoint tensor: {key}")
            state[key] = value
        elif key.split(".", 1)[0] in _EXCLUDED_ROOTS - required_roots:
            excluded.append(key)
        else:
            raise ValueError(f"Unexpected SARATR checkpoint key (wrong variant/source?): {key}")
    missing = sorted(set(expected) - set(state))
    if missing:
        raise ValueError(f"SARATR checkpoint is missing encoder tensors: {', '.join(missing[:12])}")
    if not expected:
        raise ValueError("SARATR encoder has no checkpoint parameters")
    encoder.load_state_dict(state, strict=True)
    return sorted(excluded)


def _build_decoder_embed(feature_dim: int) -> nn.ModuleList:
    """Exact official models_itpn_mim decoder input modules, not decoder blocks.

    Each inner subpatch is projected before flattening, so the three scales pack
    to the same coarse 16px token width. Parameters must subsequently strict-load.
    """
    return nn.ModuleList([
        nn.Sequential(nn.LayerNorm(256, eps=1e-6), nn.Linear(256, feature_dim // divisor))
        for divisor in (1, 4, 16)
    ])


class FrozenSARATRTeacher(nn.Module):
    """Ordered iTPN Base/Large dense tokens from SAR in [-1,1], no resizing.

    ``decoder_content_sum`` returns the content-only sum of all three trained FPN
    decoder input projections. Decoder positional embeddings are excluded, while
    the encoder retains its pretrained (resolution-interpolated) positions.

    ``encoder`` is explicit dependency injection for offline tests. A checkpoint
    is still mandatory and strict-loaded in that case; production never falls
    back to an injected or randomly initialized encoder.
    """
    feature_dim = 512
    patch_size = 16

    def __init__(
        self,
        repo_path: str | Path | None,
        checkpoint_path: str | Path,
        *,
        microbatch_size: int = 1,
        artifact_metadata: Mapping[str, Any] | None = None,
        encoder: nn.Module | None = None,
        variant: str = "base",
        feature_mode: str = "encoder",
    ) -> None:
        super().__init__()
        expected_metadata = _base_metadata(variant=variant, feature_mode=feature_mode)
        self.variant = variant
        self.feature_mode = feature_mode
        self.feature_dim = expected_metadata["feature_dim"]
        if isinstance(microbatch_size, bool) or int(microbatch_size) != microbatch_size or microbatch_size <= 0:
            raise ValueError("SARATR microbatch_size must be a positive integer")
        self.microbatch_size = int(microbatch_size)
        path = Path(checkpoint_path).expanduser().resolve()
        if encoder is not None:
            if artifact_metadata is not None:
                raise ValueError("Injected test encoders cannot use production artifact metadata")
            if not path.is_file():
                raise FileNotFoundError(f"SARATR test checkpoint is missing: {path}")
            self.metadata = {
                **expected_metadata, "source_revision": "injected_test_encoder",
                "source_sha256": None, "checkpoint_path": str(path),
                "checkpoint_sha256": _sha256_file(path),
                "checkpoint_size_bytes": path.stat().st_size,
                "injected_test_encoder": True,
            }
        else:
            if not repo_path:
                raise ValueError("SARATR requires --saratr_repo_path")
            if artifact_metadata is None:
                self.metadata = inspect_saratr_artifacts(
                    repo_path, path, variant=variant, feature_mode=feature_mode,
                )
            else:
                self.metadata = dict(artifact_metadata)
                if any(self.metadata.get(key) != value for key, value in expected_metadata.items()):
                    raise ValueError(
                        f"SARATR artifact metadata does not match requested {variant} variant "
                        f"and {feature_mode} feature mode"
                    )
                stat = path.stat()
                if (
                    self.metadata.get("checkpoint_path") != str(path)
                    or self.metadata.get("repo_path") != str(Path(repo_path).expanduser().resolve())
                    or self.metadata.get("checkpoint_size_bytes") != stat.st_size
                    or self.metadata.get("checkpoint_mtime_ns") != stat.st_mtime_ns
                    or self.metadata.get("source_sha256") != SARATR_SOURCE_SHA256
                ):
                    raise ValueError("SARATR artifacts changed since preflight")
                saratr_artifact_contract(self.metadata)  # Validate required metadata.
            encoder = _build_official_encoder(repo_path, variant=variant, feature_mode=feature_mode)
        if not callable(getattr(encoder, "forward_features", None)):
            raise TypeError("SARATR encoder must implement ordered forward_features")
        if feature_mode == "decoder_content_sum":
            # Register under the official checkpoint names before strict loading.
            # Never retain randomly initialized or optional projection tensors.
            encoder.decoder_embed = _build_decoder_embed(self.feature_dim)
        checkpoint = _load_checkpoint(path)
        args = checkpoint.get("args")
        model_name = args.get("model") if isinstance(args, Mapping) else getattr(args, "model", None)
        target_mode = args.get("target_mode") if isinstance(args, Mapping) else getattr(args, "target_mode", None)
        if model_name is not None and model_name != f"itpn_{variant}_dec512d8b":
            raise ValueError(f"SARATR checkpoint is not the main v2 iTPN-{variant.title()} model: {model_name}")
        if target_mode is not None and target_mode != "multi":
            raise ValueError(f"SARATR checkpoint is a target ablation, not the main model: {target_mode}")
        self.metadata["excluded_checkpoint_keys"] = _load_encoder_state(encoder, checkpoint)
        self.metadata["checkpoint_epoch"] = checkpoint.get("epoch")
        self.metadata["encoder_tensor_count"] = len(encoder.state_dict())
        self.encoder = encoder.requires_grad_(False).float().eval()
        self.checkpoint_sha256 = self.metadata["checkpoint_sha256"]
        self.source_sha256 = self.metadata["source_sha256"]
        self.source_revision = self.metadata["source_revision"]
        self.train(False)

    def train(self, mode: bool = True) -> FrozenSARATRTeacher:
        super().train(False)
        self.encoder.eval()
        return self

    def _decoder_content_sum(self, latents: Any, *, batch_size: int, token_count: int) -> Tensor:
        if not isinstance(latents, (tuple, list)) or len(latents) != 3:
            raise ValueError("SARATR decoder content sum requires exactly three FPN latents")
        projected = []
        for index, (latent, projection, inner) in enumerate(zip(
            latents, self.encoder.decoder_embed, (1, 2, 4),
        )):
            expected = (batch_size, token_count, inner, inner, 256)
            if not isinstance(latent, Tensor) or tuple(latent.shape) != expected:
                raise ValueError(
                    f"SARATR FPN scale {index} must return {expected}, "
                    f"got {getattr(latent, 'shape', type(latent))}"
                )
            # Official forward_decoder uses layer(feat).reshape(B,N,-1).
            # Keeping the inner row/column/channel order packs the scale-8/4
            # information into each original 16px token, not separate tokens.
            projected.append(projection(latent).reshape(batch_size, token_count, self.feature_dim))
        return projected[0] + projected[1] + projected[2]

    @torch.no_grad()
    def forward(self, sar: Tensor) -> Tensor:
        if sar.ndim != 4 or sar.shape[0] == 0 or sar.shape[1] != 3:
            raise ValueError("SARATR expects nonempty [B,3,H,W] RGB-repeated SAR")
        height, width = sar.shape[-2:]
        if height == 0 or width == 0 or height % 16 or width % 16:
            raise ValueError("SARATR image dimensions must be positive multiples of 16")
        if not sar.is_floating_point() or not torch.isfinite(sar).all():
            raise ValueError("SARATR input must contain finite floating-point values in [-1,1]")
        if sar.amin() < -1.0001 or sar.amax() > 1.0001:
            raise ValueError("SARATR input values must be in [-1,1]")
        self.encoder.eval()
        pixels = ((sar.detach().float() + 1.) * 0.5 - 0.2109) / 0.2178
        outputs = []
        # Official attention explicitly computes float32 attention probabilities;
        # keep this frozen teacher in float32 even under the student's BF16 AMP.
        with torch.autocast(device_type=sar.device.type, enabled=False):
            for chunk in pixels.split(self.microbatch_size, dim=0):
                tokens = self.encoder.forward_features(chunk, ids_keep=None, mask=None)
                expected_shape = (chunk.shape[0], (height // 16) * (width // 16), self.feature_dim)
                if self.feature_mode == "decoder_content_sum":
                    tokens = self._decoder_content_sum(
                        tokens, batch_size=chunk.shape[0], token_count=expected_shape[1],
                    )
                if not isinstance(tokens, Tensor) or tuple(tokens.shape) != expected_shape:
                    raise ValueError(f"SARATR dense encoder must return {expected_shape}, got {getattr(tokens, 'shape', type(tokens))}")
                if not torch.isfinite(tokens).all():
                    raise ValueError("SARATR encoder returned nonfinite tokens")
                outputs.append(tokens.detach())
        return torch.cat(outputs, dim=0)


def _resolve_grid(token_count: int, grid: tuple[int, int] | None, label: str) -> tuple[int, int]:
    if grid is None:
        side = math.isqrt(token_count)
        if side * side != token_count:
            raise ValueError(f"{label} requires an explicit grid for non-square token counts")
        grid = (side, side)
    if len(grid) != 2 or any(int(v) != v or v <= 0 for v in grid) or math.prod(grid) != token_count:
        raise ValueError(f"{label} grid does not match token count {token_count}: {grid}")
    return int(grid[0]), int(grid[1])


def saratr_alignment_loss(
    student_projected_tokens: Tensor,
    teacher_tokens: Tensor,
    keep_mask: Tensor | None = None,
    *,
    student_grid: tuple[int, int] | None = None,
    teacher_grid: tuple[int, int] | None = None,
) -> Tensor:
    """Cosine alignment, spatial teacher resampling, fixed-batch CFG reduction.

    The teacher is detached even when supplied precomputed tokens. Dropped CFG
    samples contribute zero with the original batch size as denominator. The
    all-dropped result remains connected to every student's projected token.
    """
    student, target = student_projected_tokens, teacher_tokens
    if student.ndim != 3 or target.ndim != 3:
        raise ValueError("SARATR alignment expects [B,N,C] student and teacher tokens")
    if student.shape[0] == 0 or min(student.shape[1:]) == 0 or min(target.shape[1:]) == 0:
        raise ValueError("SARATR alignment requires nonempty token tensors")
    if student.shape[0] != target.shape[0] or student.shape[2] != target.shape[2]:
        raise ValueError("SARATR student/teacher batch sizes and channel dimensions must match")
    if student.device != target.device:
        raise ValueError("SARATR student/teacher tokens must be on the same device")
    sgrid = _resolve_grid(student.shape[1], student_grid, "student")
    tgrid = _resolve_grid(target.shape[1], teacher_grid, "teacher")
    target = target.detach().float()
    if sgrid != tgrid:
        target = target.transpose(1, 2).reshape(target.shape[0], target.shape[2], *tgrid)
        target = F.interpolate(target, size=sgrid, mode="bilinear", align_corners=False)
        target = target.flatten(2).transpose(1, 2)
    per_sample = (1. - F.cosine_similarity(student.float(), target, dim=-1, eps=1e-8)).mean(dim=1)
    if keep_mask is not None:
        if keep_mask.ndim != 1 or keep_mask.shape[0] != student.shape[0]:
            raise ValueError("SARATR CFG keep_mask must have shape [B]")
        mask = keep_mask.detach().to(device=student.device)
        if not torch.all((mask == 0) | (mask == 1)):
            raise ValueError("SARATR CFG keep_mask must contain only 0/1 or boolean values")
        per_sample = per_sample * mask.to(dtype=per_sample.dtype)
    return per_sample.mean()


def main(argv=None):
    """Strict-load a real pretrained teacher and check dense output before training."""
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-path", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--checkpoint-sha256")
    parser.add_argument("--variant", choices=tuple(_VARIANTS), default="base")
    parser.add_argument("--feature-mode", choices=SARATR_FEATURE_MODES, default="encoder")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--microbatch-size", type=int, default=1)
    args = parser.parse_args(argv)
    if args.input_size < 16 or args.input_size % 16:
        parser.error("input-size must be a positive multiple of 16")
    assets = inspect_saratr_artifacts(args.repo_path, args.checkpoint,
                                    expected_checkpoint_sha256=args.checkpoint_sha256,
                                    variant=args.variant, feature_mode=args.feature_mode)
    teacher = FrozenSARATRTeacher(args.repo_path, args.checkpoint, artifact_metadata=assets,
                                  microbatch_size=args.microbatch_size,
                                  variant=args.variant, feature_mode=args.feature_mode).to(args.device).eval()
    sample = torch.zeros(1, 3, args.input_size, args.input_size, device=args.device)
    first, second = teacher(sample), teacher(sample)
    if not torch.equal(first, second):
        raise RuntimeError("SARATR repeated frozen encoder outputs differ")
    if any(p.requires_grad or p.grad is not None for p in teacher.parameters()):
        raise RuntimeError("SARATR teacher is not frozen")
    print(json.dumps({"artifacts": saratr_artifact_contract(assets),
                      "output_shape": list(first.shape), "finite": bool(torch.isfinite(first).all()),
                      "deterministic": True, "input": "synthetic zero SAR in [-1,1]",
                      "check": "pretrained loading and encoder execution; not a generation-quality evaluation"},
                     indent=2))


if __name__ == "__main__":
    main()
