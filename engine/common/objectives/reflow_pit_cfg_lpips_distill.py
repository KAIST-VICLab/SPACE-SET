"""Frozen native PiT CFG endpoints and LPIPS supervision for the t=0 student.

Teacher weights are external to the student, optimizer, Accelerate and saved
training state. Both supported teachers restore their exact saved topology;
their saved validation step count does not control distillation sampling.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from safetensors.torch import load_model

from reflow_final_pit_frozen_dual_lpips_cfgdistill_norm100k_contract import SAMPLING
from reflow_pixel_model import _load_reflowset_transformer_class
from reflow_pixel_train import euler_sample_x0
from reflow_pit_model import PiTFullModel, PiTSARModel
from reflow_pit_frozen_dual_model import original_full_backbone_config
from reflow_teacher90k_aux import FrozenSAR90KTeacher, compute_teacher_anchor_loss


PIT_TEACHER_SAMPLING = dict(SAMPLING)
_TRANSFORMER_FIELDS = (
    "in_channels", "out_channels", "hidden_size", "depth", "num_heads",
    "mlp_ratio", "axes_dim", "theta", "sample_size", "double_blocks", "double_merge",
)


def _teacher_metadata(checkpoint: Path):
    """Reject incompatible teacher metadata before allocating any weights."""
    metadata = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
    state = json.loads((checkpoint / "training_state.json").read_text())
    if not isinstance(metadata, dict) or not isinstance(state, dict):
        raise ValueError("Teacher metadata and training state must be objects")
    identity = (metadata.get("architecture"), metadata.get("final_phase"), state.get("global_step"))
    if (type(state.get("global_step")) is not int
            or identity not in (("PiTFullModel", "full", 100000), ("PiTSARModel", "sar", 90000))
            or metadata.get("output_head") != "pit"
            or metadata.get("prediction_type") != "x0"
            or metadata.get("weights_variant", "raw") != "raw"):
        raise ValueError("Teacher requires raw PiTFullModel FULL100000 or PiTSARModel SAR90000")
    curriculum = metadata.get("final_curriculum")
    recipe = curriculum.get("recipe") if isinstance(curriculum, dict) else None
    backbone, pit = metadata.get("reflow_backbone_config"), metadata.get("pit_config")
    if not all(isinstance(value, dict) for value in (recipe, backbone, pit)):
        raise ValueError("Teacher requires saved recipe, backbone and PiT configuration")
    if metadata.get("pixel_detailer", False) or recipe.get("pixel_detailer", False):
        raise ValueError("Teacher endpoint contract excludes residual postprocessing")
    # Sampling steps and CFG deliberately come from the new KD contract. The
    # original FULL100k checkpoint validated with one step and no guidance.
    required_sampling = {
        "inference_sampler": "euler", "gamma": 1.0, "flow_timestep_eps": .05,
        "sway_sampling_coef": 0.0, "flow_time_convention": "unscaled",
    }
    for name, expected in required_sampling.items():
        values = [container[name] for container in (metadata, recipe) if name in container]
        if not values or any(isinstance(value, bool) or value != expected for value in values):
            raise ValueError(f"Teacher checkpoint requires {name}={expected!r}")
    if (metadata.get("sampling") != "euler_with_terminal_x0"
            or metadata.get("sampling_time_grid") != "linspace_0_1_num_steps_plus_one"):
        raise ValueError("Teacher must use the native terminal-x0 Euler sampling grid")
    if (backbone.get("repa_projector_checkpoint") is not None
            or backbone.get("long_skip_config") is not None
            or backbone.get("sar_repa_config") is not None
            or metadata.get("repa_alignment") is not None):
        raise ValueError("Teacher requires the original PiT topology and internal REPA projector")
    for name in ("patch_size", "opt_token_dim", "opt_patch_embed_type",
                 "opt_patch_embed_bottleneck_dim", "repa_block", "repa_dim"):
        saved = backbone.get("sar_patch_size") if name == "patch_size" else backbone.get(name)
        if name not in recipe or recipe[name] != saved:
            raise ValueError(f"Teacher recipe/backbone differ for {name}")
    frozen_eo = metadata["final_phase"] == "sar"
    if (metadata.get("freeze_eo_branch") is not frozen_eo
            or backbone.get("freeze_eo") is not frozen_eo
            or metadata.get("freeze_sar_branch", False) is not False):
        raise ValueError("Teacher must retain its original saved branch policy")
    if not (checkpoint / "model.safetensors").is_file():
        raise ValueError("Teacher checkpoint is missing raw model.safetensors")
    return metadata, recipe, backbone, pit


class FrozenPiTCFGTeacher(FrozenSAR90KTeacher):
    """Strict PiT teacher with native Euler4 CFG [1, 2.5, 2.5, 1]."""

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cpu", microbatch_size=1):
        if type(microbatch_size) is not int or microbatch_size < 1:
            raise ValueError("teacher microbatch_size must be a positive integer")
        checkpoint = Path(checkpoint).expanduser().resolve()
        metadata, recipe, backbone, pit = _teacher_metadata(checkpoint)
        try:
            transformer_args = {name: backbone[name] for name in _TRANSFORMER_FIELDS}
            transformer_args["out_channels"] = backbone["pretrained_output_channels"]
            model_args = {name: recipe[name] for name in (
                "patch_size", "opt_token_dim", "opt_patch_embed_type",
                "opt_patch_embed_bottleneck_dim", "repa_block", "repa_dim",
            )}
            model_args.update(train_repa=backbone["train_repa_projector"],
                              freeze_eo=backbone["freeze_eo"])
        except KeyError as error:
            raise ValueError(f"Teacher checkpoint is missing architecture field {error.args[0]}") from error
        pit = copy.deepcopy(pit)
        pit["gradient_checkpointing"] = False
        model_class = PiTFullModel if metadata["final_phase"] == "full" else PiTSARModel
        # CPU construction must not change training's data/noise RNG, or
        # inspect another distributed rank's CUDA RNG/context.
        with torch.random.fork_rng(devices=[]):
            transformer = _load_reflowset_transformer_class()(**transformer_args)
            model = model_class(
                transformer, zero_init_prediction_head=False, pit_config=pit,
                repa_projector_checkpoint=None, **model_args,
            ).float()
            # The historical FULL100k trainer serialized its branch policy by
            # opening a frozen-EO baseline. Reproduce that exact ordering and
            # provenance, including the three explicit EO policy fields.
            reconstructed = (original_full_backbone_config(model)
                             if metadata["final_phase"] == "full"
                             and "freeze_eo_dual_towers" in backbone
                             else model.backbone_config())
            if reconstructed != backbone:
                raise ValueError("Reconstructed PiT teacher differs from saved backbone metadata")
            load_model(model, str(checkpoint / "model.safetensors"), strict=True, device="cpu")
            teacher = cls(model, microbatch_size=microbatch_size, checkpoint=checkpoint)
            teacher.to(device=device, dtype=torch.float32)
        return teacher

    @torch.no_grad()
    def generate(self, sar_tokens: torch.Tensor, initial_noise: torch.Tensor) -> torch.Tensor:
        """Use the student's augmented SAR and initial noise without mutation.

        Caller-owned autocast and inherited FP32 forward output reproduce the
        validation integration. ``no_grad`` returns ordinary detached tensors
        that remain safe to use in the student's autograd graph.
        """
        if sar_tokens.ndim != 4 or sar_tokens.shape[1] != 4:
            raise ValueError("Teacher SAR condition must have shape [B,4,H,W]")
        if initial_noise.ndim != 4 or initial_noise.shape[1] != 3:
            raise ValueError("Teacher initial_noise must have shape [B,3,H,W]")
        if (sar_tokens.shape[0] < 1 or sar_tokens.shape[0] != initial_noise.shape[0]
                or sar_tokens.shape[2:] != initial_noise.shape[2:]
                or min(initial_noise.shape[2:]) < 1):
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
                self, sar_tokens[start:stop].detach(), height=height, width=width,
                initial_noise=initial_noise[start:stop].detach(), **PIT_TEACHER_SAMPLING,
            )
            outputs.append(prediction.detach().float().clamp(-1.0, 1.0))
        return torch.cat(outputs, dim=0)


def compute_teacher_lpips_endpoint_loss(
    prediction: torch.Tensor, target: torch.Tensor, lpips_model,
    *, l1_weight: float, lpips_weight: float, dino_weight: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Compare raw student RGB with detached/clamped teacher RGB.

    ``lpips_model`` is the trainer's existing ``pixelgen_loss_fn`` wrapper,
    including the curriculum's ``FinalMultilayerPerceptualLoss`` outer wrapper.
    LPIPS preserves its original native RGB path. Optional DINO reuses the
    outer wrapper's frozen, selected-layer extractor and averages patch cosine
    error over patches, layers and the original batch. Neither path changes
    GT/GAN caches or applies resizing, timestep gating or VAPA weighting.
    Zero DINO weight retains the original return keys and exact LPIPS path.
    """
    for name, value in (("l1_weight", l1_weight), ("lpips_weight", lpips_weight),
                        ("dino_weight", dino_weight)):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be finite and nonnegative")
        try:
            value = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} must be finite and nonnegative") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    if (not isinstance(prediction, torch.Tensor) or not isinstance(target, torch.Tensor)
            or prediction.ndim != 4 or prediction.shape[0] < 1 or prediction.shape[1] != 3
            or min(prediction.shape[2:]) < 1 or prediction.shape != target.shape
            or prediction.device != target.device
            or not prediction.is_floating_point() or not target.is_floating_point()):
        raise ValueError("Teacher/student endpoints must be matching nonempty floating RGB BCHW tensors")
    # Preserve the outer multilayer wrapper before unwrapping LPIPS. Its
    # extractor is shared with the existing GT objective and has no cache.
    features = None
    if float(dino_weight) > 0:
        from reflow_dino_gan import FrozenDinoIntermediateFeatures
        features = getattr(lpips_model, "features", None)
        if not isinstance(features, FrozenDinoIntermediateFeatures):
            raise ValueError("Teacher DINO loss requires the existing frozen multilayer DINO extractor")
        features.eval().requires_grad_(False)
    if float(lpips_weight) > 0:
        lpips_model = getattr(lpips_model, "original", lpips_model)
        if lpips_model is None or getattr(lpips_model, "lpips_network", None) is None:
            raise ValueError("Teacher LPIPS loss requires the existing frozen PixelGen LPIPS network")
        lpips_model.lpips_network.eval().requires_grad_(False)
    terms = compute_teacher_anchor_loss(
        prediction, target, lpips_model,
        l1_weight=float(l1_weight), lpips_weight=float(lpips_weight),
    )
    if features is not None:
        dino_values = []
        # Match the existing anchor's detached/clamped endpoint. The teacher
        # sampler already returns this range; student RGB remains unrestricted.
        target = target.detach().float().clamp(-1.0, 1.0)
        for pred_chunk, target_chunk in zip(
            prediction.float().split(features.microbatch_size),
            target.split(features.microbatch_size),
        ):
            target_features = features.encode_target(target_chunk)
            predicted_features = features.extract(pred_chunk)
            dino_values.append((1.0 - F.cosine_similarity(
                predicted_features, target_features, dim=-1, eps=1e-8,
            )).mean(dim=(1, 2)))
        dino = torch.cat(dino_values).mean()
        weighted_dino = float(dino_weight) * dino
        terms.update(dino=dino, weighted_dino=weighted_dino,
                     total=terms["total"] + weighted_dino)
    return terms


__all__ = ["PIT_TEACHER_SAMPLING", "FrozenPiTCFGTeacher", "compute_teacher_lpips_endpoint_loss"]
