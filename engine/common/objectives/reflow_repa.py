"""Native ReFlowSET representation alignment for an intermediate DiT stream.

The trainable projector belongs to :mod:`reflow_pixel_model`, next
to the DiT activation that it projects.  This module owns only the frozen
DINOv3 target encoder and the REPA reduction used by the released ReFlowSET
training recipe::

    mean_b [ w(t_b) * mean_p (1 - cos(projected[b, p], target[b, p])) ]

There is no predicted-image teacher branch. Only the clean ground-truth
optical image is encoded, always under ``torch.no_grad()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F
from torch import nn

from reflow_dino_normalization import (
    IMAGENET_MEAN, IMAGENET_STD, dino_image_normalization,
)

DINOV3_LVD_VITL16 = "facebook/dinov3-vitl16-pretrain-lvd1689m"


def _as_pair(value: int | Sequence[int]) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    else:
        pair = tuple(int(item) for item in value)
        if len(pair) != 2:
            raise ValueError(f"Expected one or two spatial values, got {value}")
    if pair[0] < 1 or pair[1] < 1:
        raise ValueError(f"Spatial values must be positive, got {pair}")
    return pair


def _teacher_patch_size(teacher: nn.Module, explicit: int | None) -> int:
    if explicit is not None:
        if explicit < 1:
            raise ValueError("teacher_patch_size must be positive")
        return int(explicit)

    config = getattr(teacher, "config", None)
    patch_size = getattr(config, "patch_size", None)
    if patch_size is None:
        raise ValueError(
            "The REPA teacher does not expose config.patch_size; set "
            "teacher_patch_size explicitly"
        )
    if isinstance(patch_size, (tuple, list)):
        pair = _as_pair(patch_size)
        if pair[0] != pair[1]:
            raise ValueError(
                f"Only square teacher patches are supported, got {pair}"
            )
        patch_size = pair[0]
    if int(patch_size) < 1:
        raise ValueError(f"Teacher patch size must be positive, got {patch_size}")
    return int(patch_size)


@dataclass
class ReFlowREPAOutput:
    """Native intermediate-token REPA values before and after time weighting."""

    loss: torch.Tensor
    unweighted_loss: torch.Tensor
    per_sample: torch.Tensor
    timestep_weights: torch.Tensor


class ReFlowIntermediateRepresentationAlignmentLoss(nn.Module):
    """Align projected intermediate DiT tokens with frozen GT-OPT DINO tokens.

    ``projected_tokens`` must already have passed through the trainable
    projector and have shape ``[B, P, D]``. ``target_opt`` follows
    this project's RGB ``[-1, 1]`` image convention.  The target image can be
    resized to ``input_size``; when it is ``None``, its native spatial size is
    used.  CLS and register tokens are excluded by taking the tail ``P`` patch
    tokens from Hugging Face DINO-style outputs.  Setting
    ``student_patch_size=32`` with a P16 teacher explicitly enables the
    larger-patch adaptation path: average each spatial 2x2 group of raw
    teacher features before cosine normalization.  The shared teacher itself
    retains its native patch size and full-resolution image input.

    ``repa_mode="irepa"`` spatially normalizes the detached teacher features
    across patch positions, independently for each sample and channel, before
    cosine alignment. It leaves encoded/cached teacher features unchanged and
    does not spatially normalize the student. The matching convolutional
    projector is configured on the student model.

    The default ``linear_t`` weighting is the released implementation's exact
    sample-wise gate: compute each sample's patch-mean cosine distance first,
    multiply it by that sample's ``t``, then reduce across the batch.
    """

    def __init__(
        self,
        teacher: nn.Module,
        *,
        input_size: int | Sequence[int] | None = 512,
        teacher_patch_size: int | None = None,
        student_patch_size: int | None = None,
        timestep_weighting: str = "linear_t",
        microbatch_size: int = 1,
        cosine_eps: float = 1e-6,
        repa_mode: str = "repa",
        irepa_spatial_norm_alpha: float = 0.8,
    ) -> None:
        super().__init__()
        if repa_mode not in {"repa", "irepa"}:
            raise ValueError(
                f"repa_mode must be 'repa' or 'irepa', got {repa_mode!r}"
            )
        try:
            irepa_spatial_norm_alpha = float(irepa_spatial_norm_alpha)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "irepa_spatial_norm_alpha must be finite and in [0, 1]"
            ) from exc
        if not math.isfinite(irepa_spatial_norm_alpha) or not (
            0.0 <= irepa_spatial_norm_alpha <= 1.0
        ):
            raise ValueError(
                "irepa_spatial_norm_alpha must be finite and in [0, 1]"
            )
        if timestep_weighting not in {"none", "linear_t"}:
            raise ValueError(
                "timestep_weighting must be 'none' or 'linear_t', got "
                f"{timestep_weighting!r}"
            )
        if microbatch_size < 1:
            raise ValueError("microbatch_size must be positive")
        if cosine_eps <= 0:
            raise ValueError("cosine_eps must be positive")

        self.teacher = teacher.eval().requires_grad_(False)
        self.input_size = None if input_size is None else _as_pair(input_size)
        self.patch_size = _teacher_patch_size(teacher, teacher_patch_size)
        if student_patch_size is not None and (
            not isinstance(student_patch_size, int)
            or isinstance(student_patch_size, bool)
            or student_patch_size < 1
        ):
            raise ValueError("student_patch_size must be a positive integer")
        self.student_patch_size = (
            self.patch_size if student_patch_size is None else student_patch_size
        )
        if self.student_patch_size != self.patch_size and (
            self.patch_size, self.student_patch_size
        ) != (16, 32):
            raise ValueError(
                "REPA patch adaptation only supports teacher P16 to student "
                f"P32, got P{self.patch_size} to P{self.student_patch_size}"
            )
        if self.input_size is not None and (
            self.input_size[0] % self.patch_size
            or self.input_size[1] % self.patch_size
        ):
            raise ValueError(
                f"REPA input size {self.input_size} must be divisible by "
                f"teacher patch size {self.patch_size}"
            )
        if self.input_size is not None and (
            self.input_size[0] % self.student_patch_size
            or self.input_size[1] % self.student_patch_size
        ):
            raise ValueError(
                f"REPA input size {self.input_size} must be divisible by "
                f"student patch size {self.student_patch_size}"
            )
        self.timestep_weighting = timestep_weighting
        self.microbatch_size = int(microbatch_size)
        self.cosine_eps = float(cosine_eps)
        self.repa_mode = repa_mode
        self.irepa_spatial_norm_alpha = irepa_spatial_norm_alpha
        self.image_normalization = dino_image_normalization(teacher)
        self.register_buffer(
            "image_mean",
            torch.tensor(self.image_normalization.mean, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(self.image_normalization.std, dtype=torch.float32).view(1, 3, 1, 1),
            persistent=False,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str = DINOV3_LVD_VITL16,
        *,
        revision: str | None = None,
        cache_dir: str | None = None,
        torch_dtype: torch.dtype | None = None,
        local_files_only: bool = False,
        trust_remote_code: bool = False,
        **kwargs,
    ) -> ReFlowIntermediateRepresentationAlignmentLoss:
        """Load a Hugging Face DINOv3 teacher and construct the target loss."""
        from transformers import AutoModel

        teacher = AutoModel.from_pretrained(
            model_name_or_path,
            revision=revision,
            cache_dir=cache_dir,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
        )
        dino_image_normalization(
            teacher, model_name_or_path=model_name_or_path,
            revision=revision, cache_dir=cache_dir,
        )
        return cls(teacher, **kwargs)

    def train(self, mode: bool = True):
        """Keep the frozen teacher deterministic when its parent is trained."""
        super().train(False)
        self.teacher.eval()
        return self

    def _preprocess(self, images: torch.Tensor) -> tuple[torch.Tensor, int]:
        if images.ndim != 4:
            raise ValueError(
                "Native ReFlow REPA expects GT OPT images in BCHW format, got "
                f"{tuple(images.shape)}"
            )
        if images.shape[1] != 3:
            raise ValueError(
                "Native ReFlow REPA expects three-channel GT OPT images, got "
                f"{images.shape[1]} channels"
            )
        if images.shape[0] < 1:
            raise ValueError("Native ReFlow REPA requires a non-empty batch")
        if not torch.is_floating_point(images):
            raise TypeError("Native ReFlow REPA expects floating-point GT OPT")

        images = (images.float().clamp(-1.0, 1.0) * 0.5) + 0.5
        output_size = self.input_size or tuple(images.shape[-2:])
        if output_size[0] % self.patch_size or output_size[1] % self.patch_size:
            raise ValueError(
                f"GT OPT size {output_size} must be divisible by teacher patch "
                f"size {self.patch_size}"
            )
        if (
            output_size[0] % self.student_patch_size
            or output_size[1] % self.student_patch_size
        ):
            raise ValueError(
                f"GT OPT size {output_size} must be divisible by student patch "
                f"size {self.student_patch_size}"
            )
        if images.shape[-2:] != output_size:
            images = F.interpolate(
                images,
                size=output_size,
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        expected_tokens = (
            output_size[0] // self.patch_size
        ) * (output_size[1] // self.patch_size)
        return (images - self.image_mean) / self.image_std, expected_tokens

    @staticmethod
    def _tokens_from_output(output, expected_tokens: int) -> torch.Tensor:
        tokens = getattr(output, "last_hidden_state", None)
        if tokens is None and isinstance(output, dict):
            for key in (
                "x_norm_patchtokens",
                "patch_tokens",
                "last_hidden_state",
                "tokens",
            ):
                candidate = output.get(key)
                if isinstance(candidate, torch.Tensor):
                    tokens = candidate
                    break
        if tokens is None and isinstance(output, (tuple, list)) and output:
            tokens = output[0]
        if not isinstance(tokens, torch.Tensor):
            raise TypeError(
                "The REPA teacher did not return a tensor token representation"
            )
        if tokens.ndim == 4:
            tokens = tokens.flatten(2).transpose(1, 2)
        if tokens.ndim != 3:
            raise RuntimeError(
                "The REPA teacher representation must be [B,N,D] or [B,D,H,W], "
                f"got {tuple(tokens.shape)}"
            )
        if tokens.shape[1] < expected_tokens:
            raise RuntimeError(
                f"The REPA teacher returned {tokens.shape[1]} tokens, fewer than "
                f"the expected {expected_tokens} patch tokens"
            )
        return tokens[:, -expected_tokens:, :]

    def _teacher_dtype(self) -> torch.dtype:
        parameter = next(self.teacher.parameters(), None)
        return parameter.dtype if parameter is not None else torch.float32

    @torch.no_grad()
    def encode_target(self, target_opt: torch.Tensor) -> torch.Tensor:
        """Return detached float32 targets aligned to the student's patch grid.

        Only REPA targets are pooled for P32 adaptation.  The teacher module,
        its native P16 output, and callers sharing it for image DINO losses are
        unchanged. Pooling precedes the loss's optional iREPA spatial
        normalization and cosine normalization. Returned targets are never
        spatially normalized, so cached tokens can be shared across losses.
        """
        self.teacher.eval()
        pixels, expected_tokens = self._preprocess(target_opt)
        teacher_dtype = self._teacher_dtype()
        chunks = []
        for chunk in pixels.split(self.microbatch_size, dim=0):
            chunk = chunk.to(dtype=teacher_dtype)
            # The supported Hugging Face DINOv3 contract names this argument.
            # Avoid a broad TypeError fallback, which could hide an exception
            # raised inside the teacher itself.
            output = self.teacher(pixel_values=chunk)
            chunks.append(
                self._tokens_from_output(output, expected_tokens).float()
            )
        tokens = torch.cat(chunks, dim=0)
        if self.student_patch_size != self.patch_size:
            grid_h = pixels.shape[-2] // self.patch_size
            grid_w = pixels.shape[-1] // self.patch_size
            features = tokens.transpose(1, 2).reshape(
                tokens.shape[0], tokens.shape[-1], grid_h, grid_w
            )
            tokens = F.avg_pool2d(features, kernel_size=2, stride=2).flatten(
                2
            ).transpose(1, 2)
        return tokens.detach()

    def forward(
        self,
        projected_tokens: torch.Tensor,
        target_opt: torch.Tensor,
        flow_timesteps: torch.Tensor | None = None,
    ) -> ReFlowREPAOutput:
        if not isinstance(projected_tokens, torch.Tensor):
            raise TypeError("projected_tokens must be a torch.Tensor")
        if projected_tokens.ndim != 3:
            raise ValueError(
                "projected_tokens must have shape [B,P,D], got "
                f"{tuple(projected_tokens.shape)}"
            )
        if not torch.is_floating_point(projected_tokens):
            raise TypeError("projected_tokens must be floating point")
        if not isinstance(target_opt, torch.Tensor):
            raise TypeError("target_opt must be a torch.Tensor")
        if target_opt.ndim != 4:
            raise ValueError(
                "Native ReFlow REPA expects GT OPT images in BCHW format, got "
                f"{tuple(target_opt.shape)}"
            )
        if not torch.is_floating_point(target_opt):
            raise TypeError("target_opt must be floating point")
        if target_opt.shape[0] != projected_tokens.shape[0]:
            raise ValueError(
                "projected token and GT OPT batch sizes differ: "
                f"{projected_tokens.shape[0]} vs {target_opt.shape[0]}"
            )

        target_tokens = self.encode_target(target_opt)
        return self.align_projected_tokens(
            projected_tokens,
            target_tokens,
            flow_timesteps,
        )

    def align_projected_tokens(
        self,
        projected_tokens: torch.Tensor,
        target_tokens: torch.Tensor,
        flow_timesteps: torch.Tensor | None = None,
    ) -> ReFlowREPAOutput:
        """Reduce REPA against precomputed frozen GT-OPT patch tokens.

        Training can call :meth:`encode_target` before the differentiable DiT
        forward, matching ReFlowSET's original execution order and avoiding an
        overlap between frozen-teacher temporaries and retained DiT activations.
        The target is detached here as an additional stop-gradient guarantee.
        """

        if not isinstance(projected_tokens, torch.Tensor):
            raise TypeError("projected_tokens must be a torch.Tensor")
        if not isinstance(target_tokens, torch.Tensor):
            raise TypeError("target_tokens must be a torch.Tensor")
        if projected_tokens.ndim != 3:
            raise ValueError(
                "projected_tokens must have shape [B,P,D], got "
                f"{tuple(projected_tokens.shape)}"
            )
        if target_tokens.ndim != 3:
            raise ValueError(
                "target_tokens must have shape [B,P,D], got "
                f"{tuple(target_tokens.shape)}"
            )
        if not torch.is_floating_point(projected_tokens):
            raise TypeError("projected_tokens must be floating point")
        if not torch.is_floating_point(target_tokens):
            raise TypeError("target_tokens must be floating point")
        if projected_tokens.shape != target_tokens.shape:
            raise ValueError(
                "REPA token mismatch: projected intermediate tokens have shape "
                f"{tuple(projected_tokens.shape)}, while the GT OPT teacher gives "
                f"{tuple(target_tokens.shape)}"
            )
        if projected_tokens.device != target_tokens.device:
            raise ValueError(
                "projected and target REPA tokens must be on the same device, "
                f"got {projected_tokens.device} and {target_tokens.device}"
            )

        target_tokens = target_tokens.detach().float()
        if self.repa_mode == "irepa":
            if target_tokens.shape[1] < 2:
                raise ValueError(
                    "iREPA spatial normalization requires at least two patch tokens"
                )
            # Official iREPA spatial_zscore: sample standard deviation over
            # patch positions, with a fixed 1e-6 stabilizer, all in float32.
            mean = target_tokens.mean(dim=1, keepdim=True)
            std = target_tokens.std(dim=1, keepdim=True, correction=1)
            target_tokens = (
                target_tokens - self.irepa_spatial_norm_alpha * mean
            ) / (std + 1e-6)

        per_patch = 1.0 - F.cosine_similarity(
            projected_tokens.float(),
            target_tokens,
            dim=-1,
            eps=self.cosine_eps,
        )
        per_sample = per_patch.mean(dim=1)
        unweighted_loss = per_sample.mean()

        if self.timestep_weighting == "linear_t":
            if flow_timesteps is None:
                raise ValueError(
                    "timestep_weighting='linear_t' requires flow_timesteps"
                )
            if not isinstance(flow_timesteps, torch.Tensor):
                raise TypeError("flow_timesteps must be a torch.Tensor")
            if (
                flow_timesteps.ndim != 1
                or flow_timesteps.shape[0] != per_sample.shape[0]
            ):
                raise ValueError(
                    "flow_timesteps must have shape [B], got "
                    f"{tuple(flow_timesteps.shape)} for batch {per_sample.shape[0]}"
                )
            timestep_weights = flow_timesteps.to(
                device=per_sample.device, dtype=per_sample.dtype
            )
            if not torch.isfinite(timestep_weights).all() or torch.any(
                (timestep_weights < 0) | (timestep_weights > 1)
            ):
                raise ValueError("flow_timesteps must contain values in [0, 1]")
        else:
            timestep_weights = torch.ones_like(per_sample)

        loss = (timestep_weights * per_sample).mean()
        return ReFlowREPAOutput(
            loss=loss,
            unweighted_loss=unweighted_loss,
            per_sample=per_sample,
            timestep_weights=timestep_weights,
        )


__all__ = [
    "DINOV3_LVD_VITL16",
    "ReFlowIntermediateRepresentationAlignmentLoss",
    "ReFlowREPAOutput",
]
