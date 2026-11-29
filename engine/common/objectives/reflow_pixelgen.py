"""PixelGen image-space LPIPS/P-DINO guidance with correct samplewise gating.

The original recipe uses frozen DINOv2 ViT-B/14 final normalized patch tokens.
DINOv3 ViT/16 is also supported at native resolution, excluding CLS/registers.
Prediction features retain their input gradient; only target features are
detached.  Loss weights and distributed/global reductions belong to the caller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from reflow_dino_normalization import dino_image_normalization


@dataclass
class PixelGenPerceptualOutput:
    lpips_per_sample: torch.Tensor
    dino_per_sample: torch.Tensor
    selected_mask: torch.Tensor
    selected_count: torch.Tensor


def reduce_pixelgen_per_sample(
    per_sample: torch.Tensor, denominator: float | torch.Tensor
) -> torch.Tensor:
    """Sum gated losses using a positive, caller-defined fixed denominator.

    This deliberately does not normalize by the number selected on this rank.
    The caller controls the DDP/global-batch reduction convention.
    """
    if per_sample.ndim != 1:
        raise ValueError("per_sample must have shape [B]")
    denominator = torch.as_tensor(
        denominator, device=per_sample.device, dtype=torch.float32
    ).detach()
    if denominator.numel() != 1 or not torch.isfinite(denominator).all():
        raise ValueError("denominator must be a finite positive scalar")
    if denominator.item() <= 0:
        raise ValueError("denominator must be a finite positive scalar")
    return per_sample.float().sum() / denominator.reshape(())


class PixelGenPerceptualLoss(nn.Module):
    """Frozen LPIPS-VGG and DINO with differentiable prediction branches.

    Inject networks for offline tests, or use :meth:`from_pretrained`.  A missing
    network disables its loss.  ``feature_checkpointing`` checkpoints the
    differentiable teacher forwards, not the detached ground-truth DINO pass.
    """

    def __init__(
        self,
        lpips_network: nn.Module | None = None,
        dino_teacher: nn.Module | None = None,
        *,
        microbatch_size: int = 1,
        feature_checkpointing: bool = True,
        base_patch_size: int = 16,
    ) -> None:
        super().__init__()
        if (
            isinstance(microbatch_size, bool)
            or int(microbatch_size) != microbatch_size
            or microbatch_size < 1
        ):
            raise ValueError("microbatch_size must be a positive integer")
        if (
            isinstance(base_patch_size, bool)
            or int(base_patch_size) != base_patch_size
            or base_patch_size < 1
        ):
            raise ValueError("base_patch_size must be a positive integer")
        self.lpips_network = lpips_network
        self.dino_teacher = dino_teacher
        self.microbatch_size = int(microbatch_size)
        self.feature_checkpointing = bool(feature_checkpointing)
        self.base_patch_size = int(base_patch_size)
        config = getattr(dino_teacher, "config", None)
        self.dino_model_type = getattr(config, "model_type", "dinov2")
        self.dino_patch_size = int(getattr(config, "patch_size", 14))
        self.dino_num_register_tokens = int(getattr(config, "num_register_tokens", 0))
        if self.dino_model_type not in ("dinov2", "dinov3_vit"):
            raise ValueError("P-DINO supports DINOv2 ViT-B/14 or DINOv3 ViT/16")
        expected_patch = 16 if self.dino_model_type == "dinov3_vit" else 14
        if self.dino_patch_size != expected_patch or self.dino_num_register_tokens < 0:
            raise ValueError("P-DINO teacher has an unsupported patch/register configuration")
        self.dino_shared_with_repa = False
        self.dino_model_name_or_path = None
        self.dino_requested_revision = None
        self.dino_resolved_revision = None
        for network in (lpips_network, dino_teacher):
            if network is not None:
                network.eval().requires_grad_(False)
        self.image_normalization = dino_image_normalization(dino_teacher)
        self.register_buffer(
            "image_mean",
            torch.tensor(self.image_normalization.mean).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(self.image_normalization.std).view(1, 3, 1, 1),
            persistent=False,
        )
        self.train(False)

    @classmethod
    def from_pretrained(
        cls,
        *,
        enable_lpips: bool = True,
        enable_dino: bool = True,
        dino_model_name_or_path: str = "facebook/dinov2-base",
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        torch_dtype: torch.dtype | None = None,
        dino_teacher: nn.Module | None = None,
        **kwargs,
    ) -> PixelGenPerceptualLoss:
        """Load LPIPS 0.1 VGG and a Hugging Face DINOv2-B/14 or DINOv3 ViT.

        ``local_files_only`` applies to the Hugging Face teacher. LPIPS uses its
        packaged calibrated weights and torchvision's standard VGG cache.
        An injected frozen teacher avoids a duplicate REPA teacher allocation;
        its existing dtype is preserved, even when ``torch_dtype`` is supplied.
        """
        lpips_network = None
        if enable_lpips:
            import lpips

            lpips_network = lpips.LPIPS(net="vgg", version="0.1", verbose=False)
        if not enable_dino:
            dino_teacher = None
        if enable_dino:
            if dino_teacher is None:
                from transformers import AutoModel

                load_kwargs = {
                    "revision": revision,
                    "cache_dir": cache_dir,
                    "local_files_only": local_files_only,
                    "trust_remote_code": False,
                }
                if torch_dtype is not None:
                    load_kwargs["torch_dtype"] = torch_dtype
                dino_teacher = AutoModel.from_pretrained(
                    dino_model_name_or_path, **load_kwargs
                )
            config = dino_teacher.config
            is_dinov2 = (
                getattr(config, "model_type", None) == "dinov2"
                and getattr(config, "patch_size", None) == 14
                and getattr(config, "hidden_size", None) == 768
                and getattr(config, "num_hidden_layers", None) == 12
            )
            is_dinov3 = (
                getattr(config, "model_type", None) == "dinov3_vit"
                and getattr(config, "patch_size", None) == 16
            )
            if not (is_dinov2 or is_dinov3):
                raise ValueError("PixelGen P-DINO requires DINOv2 ViT-B/14 or DINOv3 ViT/16")
            dino_image_normalization(
                dino_teacher, model_name_or_path=dino_model_name_or_path,
                revision=revision, cache_dir=cache_dir,
            )
        instance = cls(lpips_network, dino_teacher, **kwargs)
        instance.dino_model_name_or_path = (
            dino_model_name_or_path if enable_dino else None
        )
        instance.dino_requested_revision = revision if enable_dino else None
        instance.dino_resolved_revision = (
            getattr(dino_teacher.config, "_commit_hash", None)
            if dino_teacher is not None
            else None
        )
        return instance

    def metadata(self) -> dict:
        metadata = {
            "lpips_enabled": self.lpips_network is not None,
            "lpips_network": "vgg" if self.lpips_network is not None else None,
            "lpips_version": "0.1" if self.lpips_network is not None else None,
            "dino_enabled": self.dino_teacher is not None,
            "dino_model_name_or_path": self.dino_model_name_or_path,
            "dino_requested_revision": self.dino_requested_revision,
            "dino_resolved_revision": self.dino_resolved_revision,
            "dino_features": "final_normalized_patch_tokens_no_cls",
            "dino_resize": "imagenet_normalize_then_bicubic_align_corners_false_antialias_false",
            "dino_patch_size": self.dino_patch_size,
            "base_patch_size": self.base_patch_size,
            "prediction_clamped": False,
            "teacher_frozen": True,
            "target_detached": True,
            "feature_checkpointing": self.feature_checkpointing,
            "microbatch_size": self.microbatch_size,
            "reduction": "gated_per_sample_vectors_caller_controls_denominator",
        }
        if self.dino_model_type == "dinov3_vit":
            parameter = next(self.dino_teacher.parameters(), None)
            metadata.update({
                "dino_model_type": "dinov3_vit",
                "dino_features": "final_normalized_patch_tokens_no_cls_or_registers",
                "dino_resize": "native_resolution_imagenet_normalize",
                "dino_num_register_tokens": self.dino_num_register_tokens,
                "dino_teacher_dtype": str(parameter.dtype).removeprefix("torch.") if parameter is not None else None,
                "dino_shared_with_repa": self.dino_shared_with_repa,
            })
        if self.image_normalization.profile != "imagenet":
            metadata.update({
                "dino_resize": "native_resolution_" + self.image_normalization.profile + "_normalize",
                "dino_image_normalization": self.image_normalization.profile,
                "dino_image_mean": list(self.image_normalization.mean),
                "dino_image_std": list(self.image_normalization.std),
            })
        return metadata

    def train(self, mode: bool = True):
        super().train(False)
        return self

    def _preprocess_dino(self, images: torch.Tensor) -> torch.Tensor:
        height, width = images.shape[-2:]
        images = (images.float() + 1.0) * 0.5
        images = (images - self.image_mean.float()) / self.image_std.float()
        if self.dino_model_type == "dinov3_vit":
            return images
        return F.interpolate(
            images,
            size=(
                height // self.base_patch_size * self.dino_patch_size,
                width // self.base_patch_size * self.dino_patch_size,
            ),
            mode="bicubic",
            align_corners=False,
            antialias=False,
        )

    def _dino_features(self, images: torch.Tensor) -> torch.Tensor:
        pixels = self._preprocess_dino(images)
        parameter = next(self.dino_teacher.parameters(), None)
        if parameter is not None:
            pixels = pixels.to(dtype=parameter.dtype)
        output = self.dino_teacher(pixel_values=pixels)
        tokens = getattr(output, "last_hidden_state", None)
        if tokens is None and isinstance(output, dict):
            tokens = output.get("last_hidden_state")
        expected_tokens = (
            (pixels.shape[-2] // self.dino_patch_size)
            * (pixels.shape[-1] // self.dino_patch_size)
        )
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3:
            raise RuntimeError("DINO teacher must return last_hidden_state [B,N,D]")
        if tokens.shape[0] != images.shape[0] or tokens.shape[1] < expected_tokens:
            raise RuntimeError("DINO teacher returned an unexpected patch-token shape")
        if self.dino_model_type == "dinov3_vit" and (
            tokens.shape[1] != expected_tokens + 1 + self.dino_num_register_tokens
        ):
            raise RuntimeError("DINOv3 must return CLS, register tokens, then patch tokens")
        # Both HF teachers already apply final LayerNorm. Tail extraction drops
        # DINOv2's CLS, or DINOv3's CLS plus its register tokens.
        return tokens[:, -expected_tokens:, :].float()

    def _lpips_values(
        self, prediction: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        values = self.lpips_network(prediction.float(), target.float())
        if (
            not isinstance(values, torch.Tensor)
            or values.ndim < 1
            or values.shape[0] != prediction.shape[0]
        ):
            raise RuntimeError("LPIPS network must return one value per sample")
        return values.float().reshape(prediction.shape[0], -1).mean(dim=1)

    def _prediction_forward(self, function, *inputs):
        if (
            self.feature_checkpointing
            and torch.is_grad_enabled()
            and any(value.requires_grad for value in inputs)
        ):
            return checkpoint(function, *inputs, use_reentrant=False)
        return function(*inputs)

    def forward(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        timesteps: torch.Tensor,
        threshold: float = 0.3,
    ) -> PixelGenPerceptualOutput:
        if prediction.ndim != 4 or prediction.shape[1] != 3:
            raise ValueError("prediction must have shape [B,3,H,W]")
        if target.shape != prediction.shape:
            raise ValueError("target and prediction shapes must match")
        if not torch.is_floating_point(prediction) or not torch.is_floating_point(
            target
        ):
            raise TypeError("prediction and target must be floating point")
        batch_size, _, height, width = prediction.shape
        if batch_size < 1 or height < 1 or width < 1:
            raise ValueError("images must have nonempty batch and spatial dimensions")
        spatial_multiple = (
            self.dino_patch_size if self.dino_model_type == "dinov3_vit" else self.base_patch_size
        )
        if self.dino_teacher is not None and (
            height % spatial_multiple or width % spatial_multiple
        ):
            raise ValueError(f"image dimensions must be divisible by {spatial_multiple}")
        if timesteps.shape != (batch_size,):
            raise ValueError("timesteps must have shape [B]")
        if target.device != prediction.device or timesteps.device != prediction.device:
            raise ValueError("prediction, target and timesteps must share a device")
        if not torch.isfinite(timesteps).all() or torch.any(
            (timesteps < 0) | (timesteps > 1)
        ):
            raise ValueError("timesteps must be finite and lie in [0,1]")
        threshold = float(threshold)
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be finite and lie in [0,1]")
        selected_mask = timesteps >= threshold
        indices = selected_mask.nonzero(as_tuple=False).flatten()
        zeros = prediction.float().flatten(1).mean(dim=1) * 0.0
        lpips_per_sample = zeros
        dino_per_sample = zeros
        if indices.numel() and (
            self.lpips_network is not None or self.dino_teacher is not None
        ):
            selected_prediction = prediction.index_select(0, indices)
            selected_target = target.detach().index_select(0, indices)
            lpips_chunks = []
            dino_chunks = []
            for pred_chunk, target_chunk in zip(
                selected_prediction.split(self.microbatch_size),
                selected_target.split(self.microbatch_size),
            ):
                if self.lpips_network is not None:
                    lpips_chunks.append(
                        self._prediction_forward(
                            self._lpips_values, pred_chunk, target_chunk
                        )
                    )
                if self.dino_teacher is not None:
                    with torch.no_grad():
                        target_features = self._dino_features(target_chunk)
                    predicted_features = self._prediction_forward(
                        self._dino_features, pred_chunk
                    )
                    dino_chunks.append(
                        (
                            1.0
                            - F.cosine_similarity(
                                predicted_features, target_features, dim=-1, eps=1e-8
                            )
                        ).mean(dim=1)
                    )
            if lpips_chunks:
                lpips_per_sample = zeros.index_copy(0, indices, torch.cat(lpips_chunks))
            if dino_chunks:
                dino_per_sample = zeros.index_copy(0, indices, torch.cat(dino_chunks))
        return PixelGenPerceptualOutput(
            lpips_per_sample=lpips_per_sample,
            dino_per_sample=dino_per_sample,
            selected_mask=selected_mask,
            selected_count=selected_mask.sum(),
        )
