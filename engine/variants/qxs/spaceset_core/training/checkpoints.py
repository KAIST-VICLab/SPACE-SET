"""Save, validate and resume the pixel trainer and its optimizer state."""

from __future__ import annotations

import json
import math
import re
import shutil
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_model as load_safetensors_model

from reflow_checkpoint_storage import (
    checkpoint_save_lock,
    fixmod_joint_checkpoint_files,
    cdiff_checkpoint_files,
)
from reflow_pixel_model import validate_flow_time_convention
MODEL_CONFIG_NAME = "reflow_pixel_model_config.json"
TRAINING_STATE_NAME = "training_state.json"
MODEL_STATE_NAME = "model.safetensors"
PATCHGAN_ACCELERATE_STATE_NAME = "model_1.safetensors"
NUMBERED_CHECKPOINT_PATTERN = re.compile(r"^checkpoint-(\d+)$")
CHECKPOINT_COMPLETION_FILES = (
    MODEL_STATE_NAME,
    MODEL_CONFIG_NAME,
    TRAINING_STATE_NAME,
)
ARCHITECTURE_REVISION = (
    "sarmae4_p16_pointdit_opt_bottleneck_x0_native_repa_v4"
)
ACTIVE_TOPOLOGY = "8_reflow_eo_prefix_plus_16_single"
INPUT_FUSION = (
    "concat_4_sarmae_intermediate_tokens_then_opt_p16_bottleneck_token_"
    "followed_by_one_linear_projection"
)


def resume_batch_topology(
    state, metadata, *, source_num_processes, num_processes,
    batch_size, accumulation_steps, batches_per_epoch,
):
    """Map a completed rank-local batch cursor when splitting a DDP run.

    Legacy checkpoints lack loader geometry: the explicit source world size
    supplies it, with an unchanged per-device batch size. New checkpoints carry
    their geometry, which takes precedence when reusing a continuation config.
    """
    old_cursor = state.get("step_in_epoch", batches_per_epoch)
    if isinstance(old_cursor, bool) or not isinstance(old_cursor, int):
        raise ValueError("Checkpoint step_in_epoch must be an integer batch cursor")
    saved_world = state.get("num_processes")
    if source_num_processes is None:
        if saved_world is not None and int(saved_world) != num_processes:
            raise ValueError("Changing checkpoint process count requires --resume-source-num-processes")
        return old_cursor, None
    old_world = int(saved_world if saved_world is not None else source_num_processes)
    recipe = metadata.get("training_recipe", {})
    old_accum = int(state.get("gradient_accumulation_steps", recipe.get("gradient_accumulation_steps", 0)))
    old_batch = int(state.get("batch_size", batch_size))
    if min(old_world, num_processes, old_accum, accumulation_steps, old_batch, batch_size) <= 0:
        raise ValueError("Resume batch geometry must contain positive process, batch and accumulation counts")
    if old_batch != batch_size:
        raise ValueError("Process-count resume requires unchanged per-device batch_size")
    if old_world * old_batch * old_accum != num_processes * batch_size * accumulation_steps:
        raise ValueError("Process-count resume must preserve the effective batch size")
    if old_world == num_processes and old_accum == accumulation_steps:
        return old_cursor, None
    if num_processes == 2 and old_world == 1:
        from reflow_sar_distill_distributed import sar_distill_resume_topology
        return sar_distill_resume_topology(
            state, metadata, num_processes=num_processes, batch_size=batch_size,
            accumulation_steps=accumulation_steps, batches_per_epoch=batches_per_epoch,
            allow_transition=True,
        )
    if num_processes != 1:
        raise ValueError("Process-count transitions currently support a single-GPU destination only")
    old_batches = int(state.get("batches_per_epoch", batches_per_epoch * num_processes // old_world))
    if not 0 <= old_cursor <= old_batches:
        raise ValueError("Source checkpoint batch cursor is outside its train loader")
    if old_cursor == old_batches:
        cursor = batches_per_epoch
    else:
        consumed_batches = old_cursor * old_world
        if consumed_batches % num_processes:
            raise ValueError("Source batch cursor cannot be mapped to the target loader")
        cursor = consumed_batches // num_processes
        if cursor > batches_per_epoch or cursor % accumulation_steps:
            raise ValueError("Mapped batch cursor must be a target optimizer-step boundary")
    return cursor, {
        "global_step": int(state["global_step"]),
        "source_num_processes": old_world, "num_processes": num_processes,
        "source_gradient_accumulation_steps": old_accum,
        "gradient_accumulation_steps": accumulation_steps,
        "batch_size": batch_size, "effective_batch_size": batch_size * accumulation_steps * num_processes,
        "source_step_in_epoch": old_cursor, "step_in_epoch": cursor,
        "legacy_batch_size_assumed_unchanged": "batch_size" not in state,
        "cuda_rng_policy": "source_rank0_device0_to_local_device0",
    }


@contextmanager
def _single_device_resume_rng(enabled):
    """Map legacy multi-device CUDA RNG arrays without modifying source files."""
    if not enabled:
        yield
        return
    original = torch.cuda.set_rng_state_all
    def restore_first_device(states):
        if len(states) == 0:
            raise ValueError("Source checkpoint has no CUDA RNG state")
        original(states[:1])
    torch.cuda.set_rng_state_all = restore_first_device
    try:
        yield
    finally:
        torch.cuda.set_rng_state_all = original


def _resolve_model_state(checkpoint_path) -> Path:
    path = Path(checkpoint_path).expanduser()
    if path.is_file():
        return path
    candidate = path / MODEL_STATE_NAME
    if candidate.is_file():
        return candidate
    raise FileNotFoundError(
        f"Expected {MODEL_STATE_NAME} or a checkpoint directory, got "
        f"{checkpoint_path}"
    )


class PixelCheckpointMixin:
    """Save, validate and resume the pixel trainer and its optimizer state."""

    def _ema_enabled(self):
        return bool(getattr(self.args, "use_ema", False))

    def _initialize_ema(self, checkpoint=None):
        """Start only after model-only initialization or full-state resume."""
        self.ema = None
        if not self._ema_enabled():
            if getattr(self.args, "eval_weights", "auto") == "ema":
                raise ValueError("Training with --eval-weights ema requires --use-ema")
            return
        from reflow_ema import GeneratorEMA

        model = self.accelerator.unwrap_model(self.model)
        self.ema = GeneratorEMA(model, decay=getattr(self.args, "ema_decay", 0.9999))
        self.ema.start_step = int(self.resume_global_step)
        if checkpoint is not None:
            directory = Path(checkpoint)
            files = (directory / "ema.safetensors", directory / "ema_state.json")
            metadata = json.loads((directory / MODEL_CONFIG_NAME).read_text())
            if all(path.is_file() for path in files):
                self.ema.load(directory, model)
                for name, value in (
                    ("ema_start_step", self.ema.start_step),
                    ("ema_num_updates", self.ema.num_updates),
                ):
                    if name in metadata and metadata[name] != value:
                        raise ValueError(f"Checkpoint {name} does not match its EMA state")
                if (
                    self.ema.start_step > self.resume_global_step
                    or self.ema.num_updates > self.resume_global_step - self.ema.start_step
                ):
                    raise ValueError("EMA update history is inconsistent with resumed global step")
            elif any(path.exists() for path in files) or metadata.get("ema_enabled", False):
                raise ValueError("EMA resume requires both ema.safetensors and ema_state.json")
            else:
                # The old optimizer/RNG remain intact. Historical EMA cannot
                # be reconstructed from a checkpoint that never recorded it.
                self.accelerator.print(
                    f"Starting new EMA history from resumed raw step {self.resume_global_step}"
                )
            if metadata.get("ema_validation_weights", "raw") != self._evaluation_weights_variant():
                self.best_psnr, self.best_epoch = float("-inf"), 0
        self.accelerator.print(
            f"Generator EMA: decay={self.ema.decay:g}, FP32, "
            f"updates={self.ema.num_updates}, start_step={self.ema.start_step}, "
            f"validation={self._evaluation_weights_variant()}"
        )

    def _evaluation_weights_variant(self):
        if getattr(self.args, "phase", "train") == "test":
            return getattr(self, "loaded_weights_variant", "raw")
        requested = getattr(self.args, "eval_weights", "auto")
        available = getattr(self, "ema", None) is not None
        if requested == "ema" and not available:
            raise ValueError("EMA evaluation requested but no EMA weights are available")
        return "ema" if available and requested != "raw" else "raw"

    @contextmanager
    def _ema_scope(self):
        """Temporarily use the same selected weights for validation and best."""
        ema = getattr(self, "ema", None)
        if ema is not None and self._evaluation_weights_variant() == "ema":
            with ema.average_parameters(self.accelerator.unwrap_model(self.model)):
                yield
        else:
            yield

    @staticmethod
    def _select_checkpoint_weights(checkpoint, metadata, *, requested="raw"):
        if requested not in ("auto", "raw", "ema"):
            raise ValueError(f"Unknown checkpoint weight selection: {requested!r}")
        directory = Path(checkpoint)
        exported = metadata.get("weights_variant", "raw")
        if exported not in ("raw", "ema"):
            raise ValueError(f"Unknown checkpoint weights_variant: {exported!r}")
        if exported == "ema":
            if requested == "raw":
                raise ValueError("This EMA export contains no raw weights; use a full checkpoint")
            return _resolve_model_state(checkpoint), "ema"
        if metadata.get("checkpoint_scope") == "model_only":
            if requested == "ema":
                raise ValueError("This raw export contains no EMA weights; use a full EMA checkpoint")
            return _resolve_model_state(checkpoint), "raw"
        ema_weights = directory / "ema.safetensors"
        ema_state = directory / "ema_state.json"
        select_ema = requested == "ema" or (
            requested == "auto" and (metadata.get("ema_enabled", False) or ema_weights.exists())
        )
        if select_ema:
            if not ema_weights.is_file() or not ema_state.is_file():
                raise ValueError("EMA selection requires both ema.safetensors and ema_state.json")
            return ema_weights, "ema"
        return _resolve_model_state(checkpoint), "raw"

    def _ema_metadata(self):
        if not self._ema_enabled():
            return {}
        ema = getattr(self, "ema", None)
        return {
            "ema_enabled": True,
            "ema_decay": float(getattr(self.args, "ema_decay", 0.9999)),
            "ema_dtype": "float32",
            "ema_update_unit": "successful_optimizer_step",
            "ema_start_step": getattr(ema, "start_step", 0),
            "ema_num_updates": getattr(ema, "num_updates", 0),
            "ema_validation_weights": self._evaluation_weights_variant(),
            "weights_variant": "raw",
        }

    def _validate_ema_checkpoint_metadata(self, metadata, *, for_resume):
        if not for_resume:
            return
        if metadata.get("weights_variant", "raw") != "raw":
            raise ValueError("Full resume requires raw model weights paired with optimizer state")
        if metadata.get("ema_enabled", False):
            if not self._ema_enabled():
                raise ValueError("Resuming an EMA run requires --use-ema; use model-only init to drop EMA")
            expected = float(getattr(self.args, "ema_decay", 0.9999))
            if metadata.get("ema_decay") != expected:
                raise ValueError("Checkpoint ema_decay differs from configured EMA decay")

    def _training_recipe(self) -> dict[str, object]:
        """Record optimization, schedule horizon, and the t=0 sampling mixture."""
        recipe = {
            "optimizer": "AdamW",
            "learning_rate": float(self.args.learning_rate),
            "backbone_lr_scale": float(self.args.backbone_lr_scale),
            "weight_decay": float(self.args.weight_decay),
            "lr_scheduler": self.args.lr_scheduler,
            "num_iter": int(self.args.num_iter),
            "num_warmup": int(self.args.num_warmup),
            "gradient_accumulation_steps": int(self.args.gradient_accumulation_steps),
            "max_grad_norm": float(self.args.max_grad_norm),
            "mixed_precision": self.args.mixed_precision,
            "force_zero_t_ratio": float(getattr(self.args, "force_zero_t_ratio", 0.0)),
        }
        if getattr(self.args, "lr_scheduler_num_steps", None) is not None:
            recipe["lr_scheduler_num_steps"] = self._lr_scheduler_num_steps()
        return recipe

    @staticmethod
    def _normalized_training_recipe(recipe):
        """Fill defaults for recipes predating explicit horizons and t=0 mixing."""
        if not isinstance(recipe, dict):
            return recipe
        normalized = dict(recipe)
        normalized.setdefault("force_zero_t_ratio", 0.0)
        if "num_iter" in normalized:
            normalized.setdefault("lr_scheduler_num_steps", normalized["num_iter"])
        return normalized

    def _training_recipe_for_resume_validation(self, recipe):
        recipe = self._normalized_training_recipe(recipe)
        if isinstance(recipe, dict) and getattr(
            self.args, "resume_override_learning_rates", False
        ):
            # Only the LR bases may change; schedule and optimizer settings
            # must still match before their saved state is loaded.
            recipe.pop("learning_rate", None)
            recipe.pop("backbone_lr_scale", None)
        return recipe

    def _model_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        backbone_config = getattr(model, "backbone_config", None)
        if callable(backbone_config):
            backbone_config = backbone_config()
        elif backbone_config is None:
            backbone_config = {}
        sarmae_provenance = self.sarmae_encoder.provenance()
        return {
            "architecture": "ReFlowPixelDiT",
            **self._ema_metadata(),
            "architecture_revision": ARCHITECTURE_REVISION,
            "objective": (
                "pixel_x0_parameterized_flow_velocity_mse_plus_"
                "intermediate_fused_stream_repa"
                + (
                    "_plus_dists_vapa"
                    if getattr(self.args, "dists_loss_weight", 0.0) > 0
                    else ""
                )
                + ("_plus_pixelgen_perceptual" if self._pixelgen_enabled() else "")
                + (
                    self._patchgan_objective_suffix()
                    if getattr(self.args, "patchgan_loss_weight", 0.0) > 0
                    else ""
                )
            ),
            "prediction_type": "x0",
            "reflow_model_name_or_path": self.args.reflow_model_name_or_path,
            "reflow_subfolder": self.args.reflow_subfolder,
            "reflow_revision": self.args.reflow_revision,
            "reflow_backbone_config": dict(backbone_config),
            # Fused checkpoints historically omitted the training recipe.
            # Record the recipe when a horizon, t=0 mixture, or LR override is used.
            **(
                {"training_recipe": self._training_recipe()}
                if (
                    getattr(self.args, "lr_scheduler_num_steps", None) is not None
                    or getattr(self.args, "force_zero_t_ratio", 0.0) > 0.0
                    or getattr(self.args, "resume_override_learning_rates", False)
                )
                else {}
            ),
            "active_topology": ACTIVE_TOPOLOGY,
            "input_fusion": INPUT_FUSION,
            "transferred_components": [
                "time_in",
                "double_stream[*].eo",
                "blocks",
                "final_layer.norm",
                "final_layer.adaLN",
            ],
            "randomly_initialized_components": [
                "opt_patch_embed",
                "joint_input_proj",
                "prediction_head",
                *(
                    ["repa_projector"]
                    if self.args.repa_projector_checkpoint is None
                    else []
                ),
            ],
            "patch_size": self.args.patch_size,
            "opt_patch_embed_type": getattr(
                model, "opt_patch_embed_type", "conv_patch_bottleneck"
            ),
            "opt_patch_embed_bottleneck_dim": (
                model.opt_patch_embed_bottleneck_dim
            ),
            "opt_token_dim": model.opt_token_dim,
            "sarmae_feature_dim": model.sarmae_feature_dim,
            "joint_input_dim": model.joint_input_dim,
            "pixel_patch_dimension": 3 * self.args.patch_size**2,
            "pixel_head": "layer_norm_adaln_plus_linear_patch_projection",
            "detail_head": False,
            "vae": None,
            "text_conditioning": None,
            "sar_encoder_type": "SARMAEViTIntermediate",
            "sarmae_checkpoint_path": sarmae_provenance["checkpoint_path"],
            "sarmae_variant": self.sarmae_encoder.variant,
            "sarmae_input_size": self.sarmae_encoder.input_size,
            "sarmae_patch_size": self.sarmae_encoder.patch_size,
            "sarmae_num_intermediate_layers": (
                self.sarmae_encoder.layer_count
            ),
            "sarmae_layer_indices": list(self.sarmae_encoder.layer_indices),
            "sarmae_single_layer_dim": self.sarmae_encoder.feature_dim,
            "sarmae_dtype": sarmae_provenance["dtype"],
            "sarmae_microbatch_size": self.args.sarmae_microbatch_size,
            "sarmae_encoder_provenance": sarmae_provenance,
            "sarmae_encoder_external": True,
            "sarmae_encoder_frozen": True,
            "sarmae_uses_semantic_projector": False,
            "freeze_backbone": bool(
                self.args.freeze_backbone or self.args.backbone_lr_scale == 0
            ),
            "flow_path": "x_t=t*x0+(1-t)*gamma*epsilon",
            "gamma": self.args.gamma,
            "flow_timestep_sampling": self.args.flow_timestep_sampling,
            "flow_timestep_eps": self.args.flow_timestep_eps,
            **self._flow_time_metadata(),
            "logit_normal_mean": self.args.logit_normal_mean,
            "logit_normal_std": self.args.logit_normal_std,
            "condition_drop_prob": self.args.condition_drop_prob,
            "data_seed": self.args.seed,
            "train_sampler": "accelerate_seedable_random_sampler",
            "flow_loss": "mse((x0_hat-x_t)/(1-t), (x0-x_t)/(1-t))",
            "stage_initialization_checkpoint": (
                getattr(self, "stage_initialization_checkpoint", None)
            ),
            "stage_initialization_weights": getattr(self, "stage_initialization_weights", "raw"),
            "stage_initialization_mode": (
                "strict_model_weights_only"
                if getattr(self, "stage_initialization_checkpoint", None)
                else None
            ),
            "optimizer_state_reused_from_stage_initialization": (
                False
                if getattr(self, "stage_initialization_checkpoint", None)
                else None
            ),
            **self._dists_metadata(),
            **self._pixelgen_metadata(),
            **self._perceptual_time_metadata(),
            **self._patchgan_metadata(),
            "repa_variant": (
                "intermediate_fused_hidden_vs_gt_eo_teacher_tokens"
            ),
            "repa_loss_weight": self.args.repa_loss_weight,
            "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim,
            "repa_projector_architecture": (
                "linear_silu_linear_silu_linear"
            ),
            "repa_projector_checkpoint": self.args.repa_projector_checkpoint,
            "repa_projector_released_with_reflowset": False,
            "repa_model_name_or_path": self.args.repa_model_name_or_path,
            "repa_revision": self.args.repa_revision,
            "repa_input_size": self.args.repa_input_size,
            "repa_teacher_dtype": self.args.repa_teacher_dtype,
            "repa_microbatch_size": self.args.repa_microbatch_size,
            "repa_timestep_weighting": self.args.repa_timestep_weighting,
            "repa_teacher_frozen": True,
            "repa_teacher_target_no_grad": True,
            "repa_uses_predicted_x0": False,
            **self._inference_metadata(),
            "sway_sampling_coef": getattr(
                self.args, "sway_sampling_coef", None
            ),
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": getattr(self.args, "guidance_interval_min", 0.0),
            "guidance_interval_max": getattr(self.args, "guidance_interval_max", 1.0),
            "guidance_interval_bounds": "inclusive",
        }

    def _write_model_config(self, directory=None, *, weights_variant=None):
        if not self.accelerator.is_main_process:
            return
        destination = Path(directory or self.args.work_dir)
        destination.mkdir(parents=True, exist_ok=True)
        metadata = self._model_metadata()
        if weights_variant is not None:
            metadata["weights_variant"] = weights_variant
            metadata["checkpoint_scope"] = "model_only"
        elif getattr(self.args, "phase", "train") == "test":
            metadata["weights_variant"] = getattr(self, "loaded_weights_variant", "raw")
        with (destination / MODEL_CONFIG_NAME).open("w") as file:
            json.dump(metadata, file, indent=2)

    def _validate_checkpoint_metadata(
        self,
        checkpoint_path,
        *,
        for_resume=False,
    ):
        path = Path(checkpoint_path).expanduser()
        config_path = path / MODEL_CONFIG_NAME if path.is_dir() else None
        if config_path is None or not config_path.is_file():
            raise ValueError(
                "A ReFlow pixel checkpoint directory must include "
                f"{MODEL_CONFIG_NAME}"
            )
        with config_path.open("r") as file:
            metadata = json.load(file)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if metadata.get("architecture") != "ReFlowPixelDiT":
            raise ValueError("Checkpoint is not a ReFlowPixelDiT model")
        model = self.accelerator.unwrap_model(self.model)
        expected = {
            "architecture_revision": ARCHITECTURE_REVISION,
            "prediction_type": "x0",
            "patch_size": self.args.patch_size,
            "active_topology": ACTIVE_TOPOLOGY,
            "input_fusion": INPUT_FUSION,
            # RoPE axes/theta and the active block geometry are not all encoded
            # by parameter shapes, so strict state loading alone is insufficient.
            "reflow_backbone_config": model.backbone_config(),
            "opt_patch_embed_type": getattr(
                model, "opt_patch_embed_type", "conv_patch_bottleneck"
            ),
            "opt_patch_embed_bottleneck_dim": (
                model.opt_patch_embed_bottleneck_dim
            ),
            "opt_token_dim": model.opt_token_dim,
            "sarmae_feature_dim": self.sarmae_encoder.concatenated_dim,
            "joint_input_dim": (
                self.sarmae_encoder.concatenated_dim
                + model.opt_token_dim
            ),
            "sarmae_layer_indices": list(self.sarmae_encoder.layer_indices),
            "sarmae_num_intermediate_layers": self.sarmae_encoder.layer_count,
            "sarmae_encoder_provenance": self.sarmae_encoder.provenance(),
            # Both values define the trained pixel bridge and must also match
            # during inference.
            "gamma": self.args.gamma,
            "flow_timestep_eps": self.args.flow_timestep_eps,
            "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim,
        }
        if for_resume:
            # These fields change the auxiliary training objective even though
            # they do not alter the inference-time tensor shapes.
            self._validate_perceptual_time_resume(metadata)
            expected.update({
                "repa_loss_weight": self.args.repa_loss_weight,
                "repa_model_name_or_path": self.args.repa_model_name_or_path,
                "repa_revision": self.args.repa_revision,
                "repa_input_size": self.args.repa_input_size,
                "repa_teacher_dtype": self.args.repa_teacher_dtype,
                "repa_timestep_weighting": self.args.repa_timestep_weighting,
                "flow_timestep_sampling": self.args.flow_timestep_sampling,
                "logit_normal_mean": self.args.logit_normal_mean,
                "logit_normal_std": self.args.logit_normal_std,
                "condition_drop_prob": self.args.condition_drop_prob,
                "data_seed": self.args.seed,
                "freeze_backbone": bool(
                    self.args.freeze_backbone
                    or self.args.backbone_lr_scale == 0
                ),
            })
            if (
                "training_recipe" in metadata
                or getattr(self.args, "lr_scheduler_num_steps", None) is not None
                or getattr(self.args, "force_zero_t_ratio", 0.0) > 0.0
                or getattr(self.args, "resume_override_learning_rates", False)
            ):
                expected["training_recipe"] = self._training_recipe()
            dists_expected = self._dists_metadata()
            # Stage-1 checkpoints predate DISTS metadata. They remain valid
            # full-state resumes only while the auxiliary loss stays disabled;
            # enabling it must happen through a fresh model-only stage.
            if (
                "dists_loss_weight" in metadata
                or dists_expected["dists_loss_weight"] > 0
            ):
                expected.update(dists_expected)
            expected.update(self._pixelgen_resume_metadata(metadata))
            patchgan_expected = self._patchgan_metadata()
            if (
                "patchgan_loss_weight" in metadata
                or patchgan_expected["patchgan_loss_weight"] > 0
            ):
                expected.update(patchgan_expected)
        for key, value in expected.items():
            saved_value = metadata.get(key)
            if key == "training_recipe":
                saved_value = self._training_recipe_for_resume_validation(saved_value)
                value = self._training_recipe_for_resume_validation(value)
            if saved_value != value:
                raise ValueError(
                    f"Checkpoint {key}={metadata.get(key)!r} differs from "
                    f"configured {value!r}"
                )
        return metadata

    def _initialize_from_pixel_checkpoint(self, checkpoint_path):
        """Strict-load model tensors for a fresh second optimization stage."""

        checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
        metadata = self._validate_checkpoint_metadata(checkpoint_path, for_resume=False)
        model_state, variant = self._select_checkpoint_weights(
            checkpoint_path, metadata, requested=getattr(self.args, "init_weights", "raw")
        )
        load_safetensors_model(
            self.model,
            str(model_state),
            strict=True,
            device="cpu",
        )
        self.stage_initialization_checkpoint = checkpoint_path
        self.stage_initialization_weights = variant
        self.warm_start_summary = (
            "Model-only warm start: "
            f"{checkpoint_path} ({variant})\toptimizer/scheduler/RNG/global step reset"
        )

    def _inference_metadata(self):
        sampler = getattr(self.args, "inference_sampler", "heun")
        return {
            "sampling": f"{sampler}_with_terminal_x0",
            "inference_sampler": sampler,
            "num_inference_steps": getattr(self.args, "num_inference_steps", 50),
        }

    def _flow_time_metadata(self):
        convention = validate_flow_time_convention(
            getattr(self.args, "flow_time_convention", "unscaled")
        )
        legacy = convention == "legacy_eps_scaled"
        return {
            "flow_time_convention": convention,
            "flow_timestep_eps_role": (
                "velocity_denominator_floor_and_time_scale" if legacy
                else "velocity_denominator_floor_only"
            ),
            "sampling_time_grid": (
                "linspace_0_1_minus_eps_num_steps" if legacy
                else "linspace_0_1_num_steps_plus_one"
            ),
        }

    def _resume_batch_topology(self, state, metadata):
        return resume_batch_topology(
            state, metadata,
            source_num_processes=getattr(self.args, "resume_source_num_processes", None),
            num_processes=int(getattr(self.accelerator, "num_processes", 1)),
            batch_size=int(getattr(self.args, "batch_size", 1)),
            accumulation_steps=int(getattr(self.args, "gradient_accumulation_steps", 1)),
            batches_per_epoch=len(self.train_data_loader),
        )

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        # Rank/device RNG remapping for an old multi-GPU -> one-GPU run stays
        # unchanged. A newly introduced rank instead needs an explicit stream.
        one_device_transition = topology_transition is not None and self.accelerator.num_processes == 1
        with _single_device_resume_rng(one_device_transition):
            self.accelerator.load_state(checkpoint_path)
        if self.accelerator.num_processes == 2 and (
            getattr(self.args, "resume_source_num_processes", None) is not None
            or getattr(self.args, "sar_distill_num_processes", 1) == 2
        ):
            from reflow_sar_distill_distributed import restore_sar_distill_rng
            restore_sar_distill_rng(
                checkpoint_path, self.accelerator,
                source_num_processes=state.get(
                    "num_processes", getattr(self.args, "resume_source_num_processes", None)
                ),
            )

    def _resume(self, checkpoint_path):
        metadata = self._validate_checkpoint_metadata(
            checkpoint_path, for_resume=True
        )
        previous_convention = metadata.get("flow_time_convention")
        if previous_convention is None:
            previous_convention = (
                "unscaled"
                if metadata.get("flow_timestep_eps_role") == "velocity_denominator_floor_only"
                else "legacy_eps_scaled"
            )
        current_convention = self._flow_time_metadata()["flow_time_convention"]
        time_convention_changed = previous_convention != current_convention
        if time_convention_changed:
            self.accelerator.print(
                f"Flow-time convention changed on resume: {previous_convention} -> "
                f"{current_convention}; previous validation scores use a different sampler."
            )
        self.stage_initialization_checkpoint = metadata.get(
            "stage_initialization_checkpoint"
        )
        self.stage_initialization_weights = metadata.get("stage_initialization_weights", "raw")
        state_path = Path(checkpoint_path) / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError(
                "Resume requires a full training state containing "
                f"{TRAINING_STATE_NAME}; model-only best/ is test-only"
            )
        with state_path.open("r") as file:
            state = json.load(file)
        batches_per_epoch = len(self.train_data_loader)
        step_in_epoch, topology_transition = self._resume_batch_topology(state, metadata)
        self._load_resume_state(checkpoint_path, state, topology_transition)
        self.batch_topology_transitions = list(state.get("batch_topology_transitions", []))
        if topology_transition is not None:
            self.batch_topology_transitions.append(topology_transition)
            self.accelerator.print(
                f"Resume batch topology: {topology_transition}; optimizer retained; "
                "random streams and epoch-tail sampling follow the new process topology."
            )
        self.resume_global_step = int(state["global_step"])
        saved_epoch = int(state["epoch"])
        if not 0 <= step_in_epoch <= batches_per_epoch:
            raise ValueError(
                "Checkpoint step_in_epoch must lie within the prepared train "
                f"loader, got {step_in_epoch} for {batches_per_epoch} batches"
            )
        if step_in_epoch < batches_per_epoch:
            self.resume_epoch = max(0, saved_epoch - 1)
            self.resume_step_in_epoch = step_in_epoch
        else:
            self.resume_epoch = saved_epoch
            self.resume_step_in_epoch = 0
        saved_best = state.get("best_psnr")
        self.best_psnr = (
            float("-inf") if saved_best is None else float(saved_best)
        )
        self.best_epoch = int(state.get("best_epoch", 0))
        if time_convention_changed:
            self.best_psnr, self.best_epoch = float("-inf"), 0
        if getattr(self.args, "resume_override_learning_rates", False):
            self._override_resumed_learning_rates()
        # Guidance/schedule changes are valid at inference, but their scores
        # should start a new best-model comparison when training resumes.
        sampling_defaults = {
            "inference_sampler": "heun",
            # Older checkpoints did not record the step count. Reset their
            # best scores when the new count cannot be established as equal.
            "num_inference_steps": None,
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": 0.0,
            "guidance_interval_max": 1.0,
            "sway_sampling_coef": None,
        }
        for key, default in sampling_defaults.items():
            previous = metadata.get(key, default)
            current = getattr(
                self.args, key, previous if key == "num_inference_steps" else default
            )
            if key == "sway_sampling_coef":
                previous, current = previous or 0.0, current or 0.0
            if previous != current:
                self.best_psnr, self.best_epoch = float("-inf"), 0
                self.accelerator.print("Validation sampling changed; resetting best metric history")
                break

    def _override_resumed_learning_rates(self):
        """Rebase the restored schedule without taking a step or resetting Adam."""
        scheduler = self.lr_scheduler
        if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            raise ValueError("Resume LR override requires a LambdaLR schedule")
        groups = self.optimizer.param_groups
        if not (len(groups) == len(scheduler.base_lrs) == len(scheduler.lr_lambdas)):
            raise ValueError("Restored optimizer and scheduler LR groups do not match")
        configured_bases = {
            "pixel_adapters": float(self.args.learning_rate),
            "reflow_backbone": float(self.args.learning_rate * self.args.backbone_lr_scale),
            "native_repa_projector": float(self.args.learning_rate),
        }
        new_bases, new_lrs = [], []
        for group, lr_lambda in zip(groups, scheduler.lr_lambdas):
            name = group.get("name")
            if name not in configured_bases:
                raise ValueError(f"Unknown restored optimizer LR group: {name!r}")
            base = configured_bases[name]
            lr = base * lr_lambda(scheduler.last_epoch)
            if not math.isfinite(base) or base <= 0 or not math.isfinite(lr) or lr < 0:
                raise ValueError(f"Invalid resumed learning rate for {name}: base={base}, lr={lr}")
            new_bases.append(base)
            new_lrs.append(lr)
        changes = [
            f"{group['name']}={group['lr']:.9g}->{lr:.9g}"
            for group, lr in zip(groups, new_lrs)
        ]
        for group, base, lr in zip(groups, new_bases, new_lrs):
            group["initial_lr"] = base
            group["lr"] = lr
        scheduler.base_lrs = new_bases
        scheduler._last_lr = new_lrs
        self.accelerator.print(
            f"Resume learning-rate override at scheduler step {scheduler.last_epoch}: "
            + ", ".join(changes)
            + "; optimizer moments and schedule progress retained"
        )

    def _write_training_metadata(
        self, directory, global_step, epoch, *, step_in_epoch=None
    ):
        if not self.accelerator.is_main_process:
            return
        if step_in_epoch is None:
            step_in_epoch = len(self.train_data_loader)
        with (Path(directory) / TRAINING_STATE_NAME).open("w") as file:
            json.dump(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    "step_in_epoch": step_in_epoch,
                    "num_processes": int(getattr(self.accelerator, "num_processes", 1)),
                    "batch_size": int(getattr(self.args, "batch_size", 1)),
                    "gradient_accumulation_steps": int(getattr(self.args, "gradient_accumulation_steps", 1)),
                    "batches_per_epoch": len(self.train_data_loader),
                    "batch_topology_transitions": getattr(self, "batch_topology_transitions", []),
                    "best_psnr": (
                        self.best_psnr
                        if math.isfinite(self.best_psnr)
                        else None
                    ),
                    "best_epoch": self.best_epoch,
                },
                file,
                indent=2,
            )

    def save_training_state(
        self, directory, global_step, epoch, *, step_in_epoch=None
    ):
        lock_path = getattr(getattr(self, "args", None), "checkpoint_save_lock", None)
        lock = checkpoint_save_lock(lock_path) if self.accelerator.is_main_process else nullcontext()
        with lock:
            self._save_training_state_unlocked(
                directory, global_step, epoch, step_in_epoch=step_in_epoch
            )

    def _save_training_state_unlocked(
        self, directory, global_step, epoch, *, step_in_epoch=None
    ):
        self.accelerator.wait_for_everyone()
        self.accelerator.save_state(directory, safe_serialization=True)
        if self.accelerator.is_main_process:
            if getattr(self, "ema", None) is not None:
                self.ema.save(directory)
            self._write_training_metadata(
                directory,
                global_step,
                epoch,
                step_in_epoch=step_in_epoch,
            )
            self._write_model_config(directory)
        # Every rank must finish writing its optimizer/RNG state before rank 0
        # can remove any older checkpoint directory.
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            if (
                global_step in getattr(getattr(self, "args", None), "checkpoint_milestone_steps", [])
                and Path(directory).expanduser().parent.resolve()
                == Path(self.args.work_dir).expanduser().resolve()
            ):
                # The outer save lock is already held. Preserve an independent
                # full-state snapshot before rolling retention can remove it.
                # Nested best-metric saves may precede the numbered save at the
                # same step. Archive only the direct-child checkpoint/latest;
                # the archive helper intentionally rejects nested sources.
                from preserve_reflow_checkpoint import archive_checkpoint
                archive = archive_checkpoint(self.args.work_dir, global_step, source_directory=directory)
                if archive is None:
                    raise RuntimeError(f"Saved milestone checkpoint is incomplete: {directory}")
                self.accelerator.print(f"Preserved milestone checkpoint: {archive}")
            self._prune_numbered_checkpoints(directory)
        self.accelerator.wait_for_everyone()

    def _prune_numbered_checkpoints(self, saved_directory):
        """Retain only the newest configured ``checkpoint-<step>`` dirs."""

        configured_limit = getattr(
            self.args, "checkpoints_total_limit", None
        )
        if configured_limit is None:
            return []
        total_limit = int(configured_limit)

        work_dir = Path(self.args.work_dir).expanduser().resolve()
        saved_path = Path(saved_directory).expanduser().resolve()
        completion_files = list(CHECKPOINT_COMPLETION_FILES)
        if getattr(self.args, "fixmod_joint", False):
            completion_files.extend(fixmod_joint_checkpoint_files(self._model_metadata()))
        if getattr(self.args, "cdiff_loss", False):
            completion_files.extend(cdiff_checkpoint_files(self._model_metadata()))
        if float(getattr(self.args, "patchgan_loss_weight", 0.0)) > 0:
            completion_files.append(PATCHGAN_ACCELERATE_STATE_NAME)
        if self._ema_enabled():
            completion_files.extend(("ema.safetensors", "ema_state.json"))
        include_latest = bool(getattr(self.args, "checkpoints_limit_include_latest", False))
        if include_latest:
            completion_files.extend(("optimizer.bin", "custom_checkpoint_0.pkl", "random_states_0.pkl"))
        if (
            saved_path.parent != work_dir
            or (NUMBERED_CHECKPOINT_PATTERN.fullmatch(saved_path.name) is None
                and not (include_latest and saved_path.name == "latest"))
        ):
            return []
        if not all(
            (saved_path / filename).is_file()
            for filename in completion_files
        ):
            self.accelerator.print(
                "Skipping retention because the newly saved checkpoint is "
                f"incomplete: {saved_path}"
            )
            return []

        checkpoints = []
        for path in work_dir.iterdir():
            match = NUMBERED_CHECKPOINT_PATTERN.fullmatch(path.name)
            # Never follow or recursively remove a checkpoint-shaped symlink.
            if (match is None and not (include_latest and path.name == "latest")) or path.is_symlink() or not path.is_dir():
                continue
            # Only complete saves participate in retention. A partial high-step
            # directory from an interrupted write must not evict healthy state.
            if not all(
                (path / filename).is_file()
                for filename in completion_files
            ):
                self.accelerator.print(
                    "Ignoring incomplete numbered checkpoint during "
                    f"retention: {path}"
                )
                continue
            if match is None:
                try:
                    checkpoint_step = int(json.loads((path / TRAINING_STATE_NAME).read_text())["global_step"])
                except (OSError, ValueError, KeyError, TypeError):
                    continue
            else:
                checkpoint_step = int(match.group(1))
            checkpoints.append((checkpoint_step, path.resolve()))

        checkpoints.sort(key=lambda item: (item[0], item[1].name))
        remove_count = len(checkpoints) - total_limit
        if remove_count <= 0:
            return []

        to_remove = checkpoints[:remove_count]
        # Saving into an older-step work directory should not immediately erase
        # the state that just completed successfully. Normal monotonic training
        # never needs this guard, but it makes retention safe after a rewind.
        if any(path == saved_path for _step, path in to_remove):
            to_remove = [
                item for item in to_remove if item[1] != saved_path
            ]
            for item in checkpoints[remove_count:]:
                if item[1] != saved_path:
                    to_remove.append(item)
                    break

        removed = []
        for _step, path in to_remove:
            try:
                shutil.rmtree(path)
            except OSError as error:
                # Do not strand non-main DDP ranks at the following barrier
                # after a valid new checkpoint has already been written.
                warnings.warn(
                    f"Could not remove old checkpoint {path}: {error}",
                    RuntimeWarning,
                )
            else:
                removed.append(path)
                self.accelerator.print(
                    f"Removed old numbered checkpoint: {path}"
                )
        return removed

    def save_best_model(self, epoch, global_step, psnr):
        self.best_psnr, self.best_epoch = float(psnr), int(epoch)
        if not getattr(self.args, "save_best_model", True):
            if self.accelerator.is_main_process:
                self._tensorboard_add_scalars(
                    {
                        "validation/best_psnr": psnr,
                        "validation/best_epoch": epoch,
                    },
                    global_step,
                )
            return
        directory = Path(self.args.work_dir) / "best"
        self.accelerator.wait_for_everyone()
        variant = self._evaluation_weights_variant()
        with self._ema_scope():
            self.accelerator.save_model(
                self.model, str(directory), safe_serialization=True
            )
        if self.accelerator.is_main_process:
            with (directory / "best_metric.json").open("w") as file:
                json.dump(
                    {
                        "epoch": epoch,
                        "global_step": global_step,
                        "psnr": psnr,
                    },
                    file,
                    indent=2,
                )
            if self._ema_enabled():
                self._write_model_config(directory, weights_variant=variant)
            else:
                self._write_model_config(directory)
            self._tensorboard_add_scalars(
                {
                    "validation/best_psnr": psnr,
                    "validation/best_epoch": epoch,
                },
                global_step,
            )
        self.accelerator.wait_for_everyone()
