"""Frozen original 90K SAR teacher and differentiable image anchor losses.

The teacher is an external inference helper: it is never a member of the
student, its optimizer, DDP, or its checkpoint. Targets use the student's SAR
packet and initial noise, with the original teacher's four-step sampler.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file

from reflow_pixel_model import _load_reflowset_transformer_class
from reflow_pixel_train import euler_sample_x0
from reflow_sar_nokd_model import ReFlowSARNoKDStudent


TEACHER_SAMPLING = {
    "num_inference_steps": 4,
    "gamma": 1.0,
    "timestep_eps": 0.05,
    "guidance_scale": 2.5,
    "guidance_interval_min": 0.1,
    "guidance_interval_max": 0.7,
    "sway_sampling_coef": 0.0,
    "flow_time_convention": "unscaled",
}
_TRANSFORMER_FIELDS = (
    "in_channels", "out_channels", "hidden_size", "depth", "num_heads",
    "mlp_ratio", "axes_dim", "theta", "sample_size", "double_blocks", "double_merge",
)


class FrozenSAR90KTeacher(nn.Module):
    """Frozen raw generator, FP32 storage with the caller's autocast policy."""

    def __init__(
        self, model: nn.Module, *, microbatch_size: int = 1,
        checkpoint: str | Path | None = None,
    ) -> None:
        super().__init__()
        if type(microbatch_size) is not int or microbatch_size < 1:
            raise ValueError("teacher microbatch_size must be a positive integer")
        self.model = model.float()
        self.microbatch_size = microbatch_size
        self.checkpoint = str(Path(checkpoint).resolve()) if checkpoint is not None else None
        self.requires_grad_(False)
        self.train(False)

    @classmethod
    def from_checkpoint(
        cls, checkpoint: str | Path, *, device: str | torch.device = "cpu",
        microbatch_size: int = 1,
    ) -> "FrozenSAR90KTeacher":
        """Build only the saved generator, without pretrained downloads.

        Strict loading includes the original internal REPA projector; no
        external REPA/DINO teacher or VAE is created. Initial random weights
        are overwritten and must not advance the training RNG stream.
        """
        checkpoint = Path(checkpoint).expanduser().resolve()
        metadata = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
        state = json.loads((checkpoint / "training_state.json").read_text())
        if metadata.get("architecture") != "ReFlowSARNoKDStudent" or state.get("global_step") != 90000:
            raise ValueError("Teacher requires the original ReFlowSARNoKDStudent checkpoint at 90000")
        backbone = metadata.get("reflow_backbone_config")
        if not isinstance(backbone, dict):
            raise ValueError("Teacher checkpoint is missing reflow_backbone_config")
        if backbone.get("repa_projector_checkpoint") is not None:
            raise ValueError("Teacher must restore its internal REPA projector from model.safetensors")
        source_sampling = {"inference_sampler": "euler", **TEACHER_SAMPLING}
        source_sampling["flow_timestep_eps"] = source_sampling.pop("timestep_eps")
        for name, expected in source_sampling.items():
            if metadata.get(name) != expected:
                raise ValueError(f"Teacher checkpoint requires {name}={expected!r}")
        try:
            transformer_args = {name: backbone[name] for name in _TRANSFORMER_FIELDS}
            # The pixel constructor replaces the old latent projection with
            # RGB output. Preserve the recorded source projection provenance.
            transformer_args["out_channels"] = backbone["pretrained_output_channels"]
            model_args = {
                "patch_size": metadata["patch_size"],
                "opt_token_dim": backbone["opt_token_dim"],
                "opt_patch_embed_bottleneck_dim": backbone["opt_patch_embed_bottleneck_dim"],
                "opt_patch_embed_type": backbone["opt_patch_embed_type"],
                "repa_block": backbone["repa_block"],
                "repa_dim": backbone["repa_dim"],
                "train_repa": backbone["train_repa_projector"],
            }
        except KeyError as error:
            raise ValueError(f"Teacher checkpoint is missing architecture field {error.args[0]}") from error
        # Initialization is CPU-only and device transfers do not draw random
        # numbers. Avoid touching other visible GPUs' RNG generators/contexts
        # when this helper is constructed independently by each DDP rank.
        with torch.random.fork_rng(devices=[]):
            transformer = _load_reflowset_transformer_class()(**transformer_args)
            model = ReFlowSARNoKDStudent(
                transformer, zero_init_prediction_head=False,
                repa_projector_checkpoint=None, **model_args,
            ).float()
            if model.backbone_config() != backbone:
                raise ValueError("Teacher reconstructed architecture differs from saved backbone metadata")
            weights = load_file(str(checkpoint / "model.safetensors"), device="cpu")
            model.load_state_dict(weights, strict=True)
            del weights
            teacher = cls(model, microbatch_size=microbatch_size, checkpoint=checkpoint)
            teacher.to(device=device, dtype=torch.float32)
        return teacher

    def train(self, mode: bool = True):
        # Calling train() on a containing object must never enable dropout or
        # make teacher targets depend on training-mode normalization.
        super().train(False)
        return self

    def requires_grad_(self, requires_grad: bool = False):
        super().requires_grad_(False)
        return self

    def forward(self, *args, **kwargs):
        # The original validation model is wrapped by Accelerate, which casts
        # its autocast output to FP32 before CFG and Euler integration. Match
        # that behavior even though this frozen helper is outside Accelerate.
        return self.model(*args, **kwargs).float()

    @torch.no_grad()
    def generate(self, sar_tokens: torch.Tensor, initial_noise: torch.Tensor) -> torch.Tensor:
        """Generate detached RGB targets using exactly the supplied condition/noise.

        ``no_grad`` deliberately creates ordinary tensors, so the returned
        target may safely be saved by a subsequent student backward operation.
        The caller supplies BF16 autocast, just as for ordinary validation.
        """
        if sar_tokens.ndim != 4 or sar_tokens.shape[1] != 4:
            raise ValueError("Teacher SAR condition must have shape [B,4,H,W]")
        if initial_noise.ndim != 4 or initial_noise.shape[1] != 3:
            raise ValueError("Teacher initial_noise must have shape [B,3,H,W]")
        if sar_tokens.shape[0] < 1 or sar_tokens.shape[0] != initial_noise.shape[0] or sar_tokens.shape[2:] != initial_noise.shape[2:]:
            raise ValueError("Teacher SAR and noise batch/spatial shapes must match and be nonempty")
        if not sar_tokens.is_floating_point() or not initial_noise.is_floating_point():
            raise TypeError("Teacher SAR and initial noise must be floating point")
        if sar_tokens.device != initial_noise.device:
            raise ValueError("Teacher SAR and noise must be on the same device")
        self.train(False)
        self.requires_grad_(False)
        height, width = initial_noise.shape[2:]
        outputs = []
        for start in range(0, initial_noise.shape[0], self.microbatch_size):
            stop = start + self.microbatch_size
            prediction = euler_sample_x0(
                self, sar_tokens[start:stop].detach(),
                height=height, width=width,
                initial_noise=initial_noise[start:stop].detach(), **TEACHER_SAMPLING,
            )
            outputs.append(prediction.detach().float().clamp(-1.0, 1.0))
        return torch.cat(outputs, dim=0)


def compute_teacher_anchor_loss(
    prediction: torch.Tensor, target: torch.Tensor, perceptual_loss,
    *, l1_weight: float = 0.5, lpips_weight: float = 0.5,
) -> dict[str, torch.Tensor]:
    """Anchor raw student RGB to detached, clamped teacher RGB.

    Call only the original PixelGen LPIPS methods: forwarding a GAN wrapper
    here would overwrite the features cached for its discriminator update.
    Each component averages over the full batch, including a short last
    microbatch, with no timestep/VAPA weight on this auxiliary objective.
    """
    for name, weight in (("l1_weight", l1_weight), ("lpips_weight", lpips_weight)):
        if isinstance(weight, bool) or not math.isfinite(float(weight)) or float(weight) < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if prediction.ndim != 4 or prediction.shape[1] != 3 or prediction.shape[0] < 1:
        raise ValueError("Student prediction must have nonempty shape [B,3,H,W]")
    if target.shape != prediction.shape or target.device != prediction.device:
        raise ValueError("Teacher target and student prediction shapes/devices must match")
    prediction = prediction.float()
    target = target.detach().float().clamp(-1.0, 1.0)
    l1 = (prediction - target).abs().mean()
    lpips = prediction.sum() * 0.0
    if lpips_weight > 0:
        if perceptual_loss is None or perceptual_loss.lpips_network is None:
            raise ValueError("Teacher LPIPS anchor requires the original frozen LPIPS network")
        microbatch = perceptual_loss.microbatch_size
        if type(microbatch) is not int or microbatch < 1:
            raise ValueError("LPIPS microbatch_size must be a positive integer")
        values = []
        for start in range(0, prediction.shape[0], microbatch):
            stop = start + microbatch
            values.append(perceptual_loss._prediction_forward(
                perceptual_loss._lpips_values, prediction[start:stop], target[start:stop],
            ))
        lpips = torch.cat(values, dim=0).mean()
    weighted_l1 = float(l1_weight) * l1
    weighted_lpips = float(lpips_weight) * lpips
    return {
        "l1": l1, "lpips": lpips,
        "weighted_l1": weighted_l1, "weighted_lpips": weighted_lpips,
        "total": weighted_l1 + weighted_lpips,
    }


__all__ = ["FrozenSAR90KTeacher", "TEACHER_SAMPLING", "compute_teacher_anchor_loss"]
