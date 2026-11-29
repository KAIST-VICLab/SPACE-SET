"""Pixel-space EO training with the released, frozen ReFlowSET SAR VAE.

The SAR tower may be unfrozen on a full-state resume. Its dedicated AdamW
group is present from the first step, including while every SAR parameter is
frozen, so restoring the optimizer never remaps the EO moments to another
parameter. The external VAE remains frozen in both stages.
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file as load_safetensors_file

from reflow_patch_adaptation import convert_eo_patch_adaptation_state_dict

from reflow_dual_stream_pixel_train import (
    ACTIVE_TOPOLOGY,
    REPA_CAPTURE,
    REPA_TEACHER_TARGET,
    REPA_VARIANT,
    ReFlowDualStreamPixelTrainer,
)
from reflow_pixel_train import MODEL_CONFIG_NAME, TRAINING_STATE_NAME, clean_side_selection_probability
from reflow_vae_encoder import FrozenReFlowVAEEncoder
from reflow_vae_pixel_model import ReFlowVAEPixelDiT
from reflow_joint_fixmod import ReFlowJointFixModMixin
from reflow_cdiff_training import ReFlowCDiffMixin
from reflow_wrapup import validate_wrapup_checkpoint, new_wrapup_contract, WRAPUP_KEY


ARCHITECTURE = "ReFlowVAEPixelDiT"
ARCHITECTURE_REVISION = "released_sar_vae_dual_stream_pixel_eo_stable_sar_optimizer_v1"
INPUT_FUSION = "separate_reflow_vae_sar_and_pixel_opt_streams_then_token_axis_merge"
SAR_OPTIMIZER_GROUP = "reflow_sar_branch"
TRANSFERRED_COMPONENTS = [
    "sar_input_proj", "time_in", "double_stream[*].eo", "double_stream[*].sar",
    "blocks", "final_layer.norm", "final_layer.adaLN",
]

PIXELGEN_STAGE_FIELDS = (
    "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_start_step",
    "pixelgen_variant", "pixelgen_teacher_frozen", "pixelgen_prediction_branch_requires_grad",
    "pixelgen_teacher_provenance", "pixelgen_dino_shared_with_repa",
)


class ReFlowVAEPixelTrainer(ReFlowCDiffMixin, ReFlowJointFixModMixin, ReFlowDualStreamPixelTrainer):
    MODEL_CLASS = ReFlowVAEPixelDiT

    def _eo_patch_adaptation_enabled(self):
        return bool(getattr(self.args, "eo_patch_adaptation", False))

    def _model_extra_kwargs(self):
        return {"eo_patch_adaptation": True} if self._eo_patch_adaptation_enabled() else {}

    def _repa_extra_kwargs(self):
        return {"student_patch_size": 32} if self._eo_patch_adaptation_enabled() else {}

    def _build_lr_scheduler(self):
        if not self._eo_patch_adaptation_enabled():
            return super()._build_lr_scheduler()
        if (self.args.learning_rate != 5e-5 or self.args.backbone_lr_scale != 1.0
                or self.args.num_warmup != 5000 or self.args.lr_scheduler != "constant"):
            raise ValueError("EO patch adaptation requires target LR 5e-5, 5000-step transferred warmup, then constant LR")
        if [g["name"] for g in self.optimizer.param_groups] != ["eo_patch_input", "eo_transferred"]:
            raise ValueError("EO patch adaptation optimizer group order is incompatible")
        return torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=[lambda _step: 1.0, lambda step: min(max(step, 0) / 5000.0, 1.0)],
        )

    def _validate_eo_patch_source(self, checkpoint_path, metadata):
        """Permit only the spatial conversion, preserving the trained objective."""
        if metadata.get("architecture") != ARCHITECTURE or metadata.get("patch_size") != 16:
            raise ValueError("EO patch adaptation initialization requires a P16 ReFlowVAEPixelDiT checkpoint; use full resume for P32")
        if metadata.get("eo_patch_adaptation"):
            raise ValueError("The source has already undergone EO patch adaptation")
        if not self.args.freeze_sar_branch or self.args.patch_size != 32:
            raise ValueError("EO patch adaptation requires EO P32 with SAR branch frozen at P16")
        current = self._model_metadata()
        keys = (
            "architecture_revision", "objective", "prediction_type", "active_topology", "input_fusion",
            "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim", "opt_token_dim",
            "sar_input_projection", "sar_input_projection_in_dim", "sar_input_projection_out_dim",
            "stream_token_dim", "sar_vae_encoder_provenance", "sar_encoder_type",
            "sar_latent_token_dim", "training_input_contract", "gamma", "flow_timestep_eps",
            "flow_time_convention", "flow_timestep_sampling", "logit_normal_mean", "logit_normal_std",
            "condition_drop_prob", "repa_block", "repa_dim", "repa_loss_weight",
            "repa_model_name_or_path", "repa_revision", "repa_input_size", "repa_timestep_weighting",
            "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_t_min",
            "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "patchgan_loss_weight", "dists_loss_weight",
        )
        for key in keys:
            if metadata.get(key) != current.get(key):
                raise ValueError(f"EO patch source {key}={metadata.get(key)!r} differs from configured {current.get(key)!r}")
        source_recipe = metadata.get("training_recipe") or {}
        if source_recipe.get("force_zero_t_ratio", 0.0) != float(getattr(self.args, "force_zero_t_ratio", 0.0)):
            raise ValueError("EO patch adaptation preserves the source force_zero_t_ratio")
        if float(metadata.get("dists_loss_weight", 0.0)) > 0:
            for key, value in self._dists_metadata().items():
                if metadata.get(key) != value:
                    raise ValueError(f"EO patch source DISTS setting {key} differs from configured value")
        self._validate_perceptual_time_resume(metadata, allow_override=False)
        source_config = dict(metadata.get("reflow_backbone_config") or {})
        target_config = dict(current["reflow_backbone_config"])
        for key in ("eo_patch_adaptation", "eo_patch_size", "sar_patch_size", "rope_coordinate_policy"):
            target_config.pop(key, None)
        target_config["out_channels"] = 3 * 16 * 16
        if source_config != target_config:
            raise ValueError("EO patch adaptation requires identical source/target backbone configuration except RGB output width")
        state_path = Path(checkpoint_path) / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("EO patch adaptation requires a source checkpoint with training_state.json")
        step = json.loads(state_path.read_text()).get("global_step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("EO patch source global_step must be a nonnegative integer")
        if self._pixelgen_enabled() and step < metadata.get("pixelgen_start_step", 0) + metadata.get("pixelgen_warmup_steps", 0):
            raise ValueError("Source perceptual warmup must be complete before EO patch adaptation")
        return step

    def _initialize_from_pixel_checkpoint(self, checkpoint_path):
        if not self._eo_patch_adaptation_enabled():
            return super()._initialize_from_pixel_checkpoint(checkpoint_path)
        checkpoint_path = str(Path(checkpoint_path).expanduser().resolve())
        path = Path(checkpoint_path)
        config_path = path / MODEL_CONFIG_NAME
        if not config_path.is_file():
            raise ValueError(f"EO patch source checkpoint is unavailable: {config_path}; wait for the requested milestone or specify an existing P16 checkpoint")
        metadata = json.loads(config_path.read_text())
        source_step = self._validate_eo_patch_source(path, metadata)
        model_state, variant = self._select_checkpoint_weights(
            checkpoint_path, metadata, requested=getattr(self.args, "init_weights", "raw")
        )
        source_state = load_safetensors_file(str(model_state), device="cpu")
        converted = convert_eo_patch_adaptation_state_dict(source_state, self.model.state_dict())
        self.model.load_state_dict(converted, strict=True)
        self.stage_initialization_checkpoint = checkpoint_path
        self.stage_initialization_weights = variant
        self.eo_patch_source_global_step = source_step
        self.warm_start_summary = (
            f"EO P16->P32 adaptation from {checkpoint_path} ({variant}, source step {source_step}); "
            "SAR P16 weights retained/frozen; EO input spatial replication x0.5; RGB head spatial tiling x1; "
            "fresh optimizer/scheduler at stage step 0; input LR=5e-5, transferred LR warmup=5000"
        )

    def _pixelgen_stage_transition(self, checkpoint_path, metadata):
        """Opt in to adding output losses while retaining the complete G state."""
        if not getattr(self.args, "resume_add_pixelgen", False):
            return None
        if (
            getattr(self.args, "phase", "train") != "train"
            or not getattr(self.args, "resume_from_checkpoint", None)
            or not self._pixelgen_enabled()
            or float(getattr(self.args, "patchgan_loss_weight", 0.0)) != 0.0
            or float(metadata.get("patchgan_loss_weight", 0.0)) != 0.0
        ):
            raise ValueError("--resume-add-pixelgen requires a full training resume with output perceptual losses enabled and source/current PatchGAN disabled")
        weights = [metadata.get(name, 0.0) for name in
                   ("pixelgen_lpips_weight", "pixelgen_dino_weight")]
        if any(isinstance(value, bool) or not isinstance(value, (int, float))
               or not math.isfinite(value) or value < 0 for value in weights):
            raise ValueError("Checkpoint PixelGen weights must be finite nonnegative numbers")
        if any(value > 0 for value in weights):
            # A later resume may keep the launch flag, but gets no objective
            # exceptions and never restarts the perceptual warmup/history.
            return None
        state_path = Path(checkpoint_path).expanduser() / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("Adding PixelGen requires a full checkpoint containing training_state.json")
        saved_step = json.loads(state_path.read_text()).get("global_step")
        start = getattr(self.args, "pixelgen_start_step", 0)
        if (isinstance(saved_step, bool) or not isinstance(saved_step, int) or saved_step < 0
                or isinstance(start, bool) or not isinstance(start, int) or start != saved_step):
            raise ValueError("Adding PixelGen requires pixelgen_start_step to equal the checkpoint global_step, "
                             f"got {start!r} and {saved_step!r}")
        current = self._pixelgen_metadata()
        previous = {key: metadata.get(key) for key in PIXELGEN_STAGE_FIELDS}
        for key in ("pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_start_step"):
            previous[key] = metadata.get(key, 0)
        return {"from": previous, "to": {key: current.get(key) for key in PIXELGEN_STAGE_FIELDS}}

    def _should_defer_patchgan_preparation(self):
        """Restore a pre-GAN checkpoint before registering the new optimizer.

        Accelerate matches prepared models and optimizers to numbered state
        files. A generator-only checkpoint therefore must be restored while
        only the generator is registered; the shared constructor prepares the
        fresh discriminator immediately after the full-state resume.
        """
        checkpoint = getattr(self.args, "resume_from_checkpoint", None)
        if not (
            getattr(self.args, "phase", "train") == "train"
            and getattr(self.args, "resume_add_patchgan", False)
            and float(getattr(self.args, "patchgan_loss_weight", 0.0)) > 0
            and checkpoint
        ):
            return False
        metadata = json.loads((Path(checkpoint).expanduser() / MODEL_CONFIG_NAME).read_text())
        return float(metadata.get("patchgan_loss_weight", 0.0)) == 0.0

    def _validate_patchgan_stage_transition(self, checkpoint_path, metadata):
        """Allow only the explicit addition of a fresh conditional discriminator."""
        current_enabled = float(getattr(self.args, "patchgan_loss_weight", 0.0)) > 0
        previous_enabled = float(metadata.get("patchgan_loss_weight", 0.0)) > 0
        adding = current_enabled and not previous_enabled
        if not adding:
            # Keeping the flag on in a later stage checkpoint is harmless:
            # normal strict metadata validation and full D-state loading apply.
            return False
        if not getattr(self.args, "resume_add_patchgan", False):
            raise ValueError("Adding PatchGAN on full resume requires --resume-add-patchgan")
        if getattr(self.args, "patchgan_discriminator_type", "sdxl_optical") != "sar_conditional":
            raise ValueError("--resume-add-patchgan requires a SAR-conditional discriminator")
        state_path = Path(checkpoint_path).expanduser() / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("Adding PatchGAN requires a full checkpoint containing training_state.json")
        state = json.loads(state_path.read_text())
        start = getattr(self.args, "patchgan_start_step", 0)
        saved_step = state.get("global_step")
        if (
            isinstance(saved_step, bool)
            or not isinstance(saved_step, int)
            or saved_step < 0
            or isinstance(start, bool)
            or not isinstance(start, int)
            or start != saved_step
        ):
            raise ValueError(
                "Adding PatchGAN requires patchgan_start_step to equal the "
                f"checkpoint global_step, got {start!r} and {saved_step!r}"
            )
        return True

    def _validate_patchgan_disable_transition(self, checkpoint_path, metadata):
        """Opt in to removing GAN while restoring every generator training state.

        Accelerate loads numbered files for registered objects only. With GAN
        disabled, G/Adam remain object zero; the original D/Adam files are left
        untouched and are neither loaded nor carried into the new checkpoints.
        """
        previous_weight = metadata.get("patchgan_loss_weight", 0.0)
        if (isinstance(previous_weight, bool) or not isinstance(previous_weight, (int, float))
                or not math.isfinite(previous_weight) or previous_weight < 0):
            raise ValueError("Checkpoint patchgan_loss_weight must be finite and nonnegative")
        requested = getattr(self.args, "resume_disable_patchgan", False)
        if not isinstance(requested, bool):
            raise ValueError("--resume-disable-patchgan must be a boolean")
        current_weight = getattr(self.args, "patchgan_loss_weight", 0.0)
        if requested and (
            getattr(self.args, "phase", "train") != "train"
            or not getattr(self.args, "resume_from_checkpoint", None)
            or current_weight != 0
            or getattr(self.args, "patchgan_randpad_size", 0) != 0
            or getattr(self.args, "resume_add_patchgan", False)
            or self._eo_patch_adaptation_enabled()
        ):
            raise ValueError("--resume-disable-patchgan requires a train-phase full resume with "
                             "PatchGAN weight 0, RandPad size 0, no --resume-add-patchgan, "
                             "and no EO patch adaptation")
        disabling = previous_weight > 0 and current_weight == 0
        if not disabling:
            return False
        if not requested:
            raise ValueError("Disabling PatchGAN on full resume requires --resume-disable-patchgan")
        if (metadata.get("patchgan_discriminator_type") != "sar_conditional"
                or getattr(self.args, "patchgan_discriminator_type", None) != "sar_conditional"):
            raise ValueError("--resume-disable-patchgan requires a SAR-conditional source discriminator")
        state_path = Path(checkpoint_path).expanduser() / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("Disabling PatchGAN requires a full checkpoint containing training_state.json")
        step = json.loads(state_path.read_text()).get("global_step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError("Disabling PatchGAN requires a nonnegative integer checkpoint global_step")
        for name in ("model_1.safetensors", "optimizer_1.bin"):
            source_file = state_path.parent / name
            if not source_file.is_file() or source_file.stat().st_size == 0:
                raise ValueError(f"Disabling PatchGAN requires a complete source checkpoint containing {name}")
        # Compare the source recipe as though only weight and RandPad had not
        # been switched off. Avoid exempting unrelated GAN settings silently.
        source_recipe = copy.copy(self)
        source_recipe.args = copy.copy(self.args)
        source_recipe.args.patchgan_loss_weight = previous_weight
        source_recipe.args.patchgan_randpad_size = metadata.get("patchgan_randpad_size", 0)
        for key, value in source_recipe._patchgan_resume_metadata(metadata).items():
            if metadata.get(key) != value:
                raise ValueError(f"Checkpoint {key}={metadata.get(key)!r} differs from configured {value!r}")
        return True

    def _validate_seam_stage_transition(self, checkpoint_path, metadata):
        """Add only the boundary objective; retain all state and pre-existing losses."""
        previous_weight = metadata.get("seam_loss_weight", 0.0)
        if (isinstance(previous_weight, bool) or not isinstance(previous_weight, (int, float))
                or not math.isfinite(previous_weight) or previous_weight < 0):
            raise ValueError("Checkpoint seam_loss_weight must be finite and nonnegative")
        adding = self._seam_enabled() and previous_weight == 0
        if not adding:
            if self._seam_enabled() or previous_weight > 0:
                for key, value in self._seam_metadata().items():
                    saved = metadata.get(key)
                    invalid_type = (
                        isinstance(saved, bool) != isinstance(value, bool)
                        or isinstance(value, int) and not isinstance(value, bool) and type(saved) is not int
                    )
                    if invalid_type or saved != value:
                        raise ValueError(f"Checkpoint {key}={saved!r} differs from configured {value!r}")
            return False
        if not getattr(self.args, "resume_add_seam", False):
            raise ValueError("Adding seam loss on full resume requires --resume-add-seam")
        if (getattr(self.args, "phase", "train") != "train"
                or not getattr(self.args, "resume_from_checkpoint", None)):
            raise ValueError("--resume-add-seam requires a train-phase full resume")
        if self._eo_patch_adaptation_enabled():
            raise ValueError("EO patch adaptation cannot be combined with --resume-add-seam")
        for flag in ("resume_add_patchgan", "resume_disable_patchgan", "resume_add_pixelgen",
                     "resume_add_fixmod", "resume_add_mfs", "resume_add_peak", "resume_add_cdiff",
                     "resume_replace_cdiff_head", "resume_one_step_finetuning",
                     "resume_override_learning_rates", "resume_constant_learning_rate",
                     "resume_cosine_learning_rate", "resume_override_timestep_sampling",
                     "resume_override_perceptual_weighting", "resume_extend_training_horizon"):
            if getattr(self.args, flag, False):
                raise ValueError(f"Adding seam loss preserves the source recipe; disable {flag}")
        if bool(getattr(self.args, "freeze_sar_branch", True)) != bool(metadata.get("freeze_sar_branch", True)):
            raise ValueError("Adding seam loss preserves the source SAR freezing policy")
        checkpoint = Path(checkpoint_path).expanduser()
        for name in ("model.safetensors", "optimizer.bin", "custom_checkpoint_0.pkl",
                     "random_states_0.pkl", TRAINING_STATE_NAME, MODEL_CONFIG_NAME):
            path = checkpoint / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Adding seam loss requires a complete source checkpoint containing {name}")
        step = json.loads((checkpoint / TRAINING_STATE_NAME).read_text()).get("global_step")
        start = getattr(self.args, "seam_start_step", 0)
        if (type(step) is not int or step < 0 or type(start) is not int or start != step):
            raise ValueError("Adding seam loss requires seam_start_step to equal the checkpoint global_step, "
                             f"got {start!r} and {step!r}")
        return True

    def _validate_mfs_stage_transition(self, checkpoint_path, metadata):
        """MFS may be added explicitly; later resumes preserve its exact recipe."""
        previous_weight = metadata.get("mfs_loss_weight", 0.0)
        if (isinstance(previous_weight, bool) or not isinstance(previous_weight, (int, float))
                or not math.isfinite(previous_weight) or previous_weight < 0):
            raise ValueError("Checkpoint mfs_loss_weight must be finite and nonnegative")
        adding = self._mfs_enabled() and previous_weight == 0
        if not adding:
            if self._mfs_enabled() or previous_weight > 0:
                for key, value in self._mfs_metadata().items():
                    if metadata.get(key) != value:
                        raise ValueError(f"Checkpoint {key}={metadata.get(key)!r} differs from configured {value!r}")
            return False
        if not getattr(self.args, "resume_add_mfs", False):
            raise ValueError("Adding MFS on full resume requires --resume-add-mfs")
        if (getattr(self.args, "phase", "train") != "train"
                or not getattr(self.args, "resume_from_checkpoint", None)):
            raise ValueError("--resume-add-mfs requires a train-phase full resume")
        state_path = Path(checkpoint_path).expanduser() / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("Adding MFS requires a full checkpoint containing training_state.json")
        step = json.loads(state_path.read_text()).get("global_step")
        start = getattr(self.args, "mfs_start_step", 0)
        if (isinstance(step, bool) or not isinstance(step, int) or step < 0
                or isinstance(start, bool) or not isinstance(start, int) or start != step):
            raise ValueError("Adding MFS requires mfs_start_step to equal the checkpoint global_step, "
                             f"got {start!r} and {step!r}")
        return True

    def _validate_peak_stage_transition(self, checkpoint_path, metadata):
        """Adding peak suppression is explicit; subsequent resumes retain its recipe."""
        previous_weight = metadata.get("peak_loss_weight", 0.0)
        if (isinstance(previous_weight, bool) or not isinstance(previous_weight, (int, float))
                or not math.isfinite(previous_weight) or previous_weight < 0):
            raise ValueError("Checkpoint peak_loss_weight must be finite and nonnegative")
        adding = self._peak_enabled() and previous_weight == 0
        if not adding:
            if self._peak_enabled() or previous_weight > 0:
                for key, value in self._peak_metadata().items():
                    saved = metadata.get(key)
                    invalid_type = (
                        isinstance(saved, bool) != isinstance(value, bool)
                        or isinstance(value, int) and not isinstance(value, bool) and type(saved) is not int
                    )
                    if invalid_type or saved != value:
                        raise ValueError(f"Checkpoint {key}={saved!r} differs from configured {value!r}")
            return False
        if not getattr(self.args, "resume_add_peak", False):
            raise ValueError("Adding peak suppression on full resume requires --resume-add-peak")
        if (getattr(self.args, "phase", "train") != "train"
                or not getattr(self.args, "resume_from_checkpoint", None)):
            raise ValueError("--resume-add-peak requires a train-phase full resume")
        if self._eo_patch_adaptation_enabled():
            raise ValueError("EO patch adaptation cannot use --resume-add-peak")
        state_path = Path(checkpoint_path).expanduser() / TRAINING_STATE_NAME
        if not state_path.is_file():
            raise ValueError("Adding peak suppression requires a full checkpoint containing training_state.json")
        step = json.loads(state_path.read_text()).get("global_step")
        start = getattr(self.args, "peak_start_step", 0)
        if (isinstance(step, bool) or not isinstance(step, int) or step < 0
                or isinstance(start, bool) or not isinstance(start, int) or start != step):
            raise ValueError("Adding peak suppression requires peak_start_step to equal the checkpoint global_step, "
                             f"got {start!r} and {step!r}")
        return True

    def _one_step_finetuning_transition(self, metadata):
        """Validate the narrow GAN-to-GAN change from sampled times to t=0."""
        if not getattr(self.args, "resume_one_step_finetuning", False):
            return None
        if (
            getattr(self.args, "phase", "train") != "train"
            or not getattr(self.args, "resume_from_checkpoint", None)
            or isinstance(getattr(self.args, "force_zero_t_ratio", 0.0), bool)
            or getattr(self.args, "force_zero_t_ratio", 0.0) != 1.0
            or getattr(self.args, "patchgan_clean_t_min", 0.8) != 0.0
            or getattr(self.args, "pixelgen_t_min", 0.3) != 0.0
            or getattr(self.args, "patchgan_discriminator_type", "sdxl_optical") != "sar_conditional"
            or float(getattr(self.args, "patchgan_loss_weight", 0.0)) <= 0
        ):
            raise ValueError("One-step fine-tuning requires a full training resume at t=0 with both loss gates zero and an enabled SAR-conditional PatchGAN")
        if (
            metadata.get("patchgan_discriminator_type") != "sar_conditional"
            or float(metadata.get("patchgan_loss_weight", 0.0)) <= 0
        ):
            raise ValueError("One-step fine-tuning requires a checkpoint with an existing SAR-conditional PatchGAN")
        recipe = self._normalized_training_recipe(metadata.get("training_recipe"))
        if not isinstance(recipe, dict):
            raise ValueError("One-step fine-tuning requires checkpoint training_recipe metadata")
        previous = {
            "force_zero_t_ratio": recipe["force_zero_t_ratio"],
            "pixelgen_t_min": metadata.get("pixelgen_t_min", 0.3),
            "patchgan_clean_t_min": metadata.get("patchgan_clean_t_min", 0.8),
            "patchgan_clean_selection_probability": metadata.get("patchgan_clean_selection_probability"),
        }
        for name in ("force_zero_t_ratio", "pixelgen_t_min", "patchgan_clean_t_min"):
            value = previous[name]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0
                    or (value > 1 if name == "force_zero_t_ratio" else value >= 1)):
                raise ValueError(f"Invalid checkpoint one-step transition field {name}={value!r}")
        source_probability = clean_side_selection_probability(
            sampling=metadata.get("flow_timestep_sampling", "uniform"),
            clean_t_min=previous["patchgan_clean_t_min"],
            terminal_eps=metadata.get("flow_timestep_eps", 0.05),
            logit_mean=metadata.get("logit_normal_mean", 0.0),
            logit_std=metadata.get("logit_normal_std", 1.0),
            force_zero_t_ratio=previous["force_zero_t_ratio"],
            flow_time_convention=metadata.get("flow_time_convention", "unscaled"),
        )
        if previous["patchgan_clean_selection_probability"] != source_probability:
            raise ValueError("Checkpoint PatchGAN selection probability disagrees with its timestep recipe")
        current = {
            "force_zero_t_ratio": 1.0,
            "pixelgen_t_min": 0.0,
            "patchgan_clean_t_min": 0.0,
            "patchgan_clean_selection_probability": 1.0,
        }
        return {"from": previous, "to": current} if previous != current else None

    def _build_sarmae_encoder(self, sarmae_dtype):
        # The inherited loop's internal alias is retained; the artifact,
        # preprocessing, public summary and checkpoint manifest all say VAE.
        return FrozenReFlowVAEEncoder(
            self.args.sar_vae_model_name_or_path,
            subfolder=self.args.sar_vae_subfolder,
            revision=self.args.sar_vae_revision,
            dtype=self.args.sar_vae_dtype,
            input_size=self.args.sar_vae_input_size,
            encoder_microbatch_size=self.args.sar_vae_microbatch_size,
            cache_dir=self.args.cache_dir,
            local_files_only=self.args.local_files_only,
        )

    def _configure_trainable_parameters(self):
        if self.args.freeze_backbone or self.args.backbone_lr_scale <= 0:
            raise ValueError("The VAE pixel route requires trainable EO/shared backbone parameters")
        scale = float(self.args.sar_branch_lr_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("sar_branch_lr_scale must be finite and positive; use freeze_sar_branch to freeze SAR")
        super()._configure_trainable_parameters()
        for parameter in self.model.sar_branch_parameters():
            parameter.requires_grad_(not self.args.freeze_sar_branch)
            parameter.grad = None
        self.sarmae_encoder.requires_grad_(False).eval()

    def _optimizer_parameter_groups(self):
        model = self.accelerator.unwrap_model(self.model)
        sar = list(model.sar_branch_parameters())
        sar_ids = {id(parameter) for parameter in sar}
        if not sar or len(sar_ids) != len(sar):
            raise RuntimeError("SAR branch must contain nonempty, unique parameters")
        if self._eo_patch_adaptation_enabled():
            if not self.args.freeze_sar_branch or any(p.requires_grad for p in sar):
                raise ValueError("EO-only adaptation must keep every SAR-specific parameter frozen")
            inputs = [p for p in model.opt_patch_embed.parameters() if p.requires_grad]
            input_ids = {id(p) for p in inputs}
            transferred = [p for p in model.parameters() if p.requires_grad and id(p) not in input_ids]
            if not inputs or not transferred or input_ids & sar_ids:
                raise RuntimeError("EO patch adaptation has invalid trainable parameter groups")
            return [
                {"params": inputs, "lr": self.args.learning_rate, "name": "eo_patch_input"},
                {"params": transferred, "lr": self.args.learning_rate, "name": "eo_transferred"},
            ]
        groups = []
        for name, parameters, scale in (
            ("pixel_adapters", model.adapter_parameters(), 1.0),
            ("reflow_backbone", model.backbone_parameters(), self.args.backbone_lr_scale),
            ("native_repa_projector", model.repa_projector_parameters(), 1.0),
        ):
            selected = [p for p in parameters if p.requires_grad and id(p) not in sar_ids]
            if selected:
                groups.append({"params": selected, "lr": self.args.learning_rate * scale, "name": name})
        # Never filter this group by requires_grad. AdamW skips parameters
        # whose grad is None, including its decoupled weight decay.
        groups.append({"params": sar, "lr": self.args.learning_rate * self.args.sar_branch_lr_scale,
                       "name": SAR_OPTIMIZER_GROUP})
        ids = [id(p) for group in groups for p in group["params"]]
        expected = {id(p) for p in model.parameters() if p.requires_grad} | sar_ids
        if len(ids) != len(set(ids)) or set(ids) != expected:
            raise RuntimeError("VAE pixel optimizer groups must partition trainable parameters plus the reserved SAR branch")
        return groups

    def _training_recipe(self):
        recipe = {**super()._training_recipe(),
                  "sar_branch_lr_scale": float(self.args.sar_branch_lr_scale),
                  "sar_optimizer_group_policy": "reserved_even_when_frozen_v1"}
        start = getattr(self.args, "lr_scheduler_start_step", 0)
        if start:
            recipe["lr_scheduler_start_step"] = start
        if self._eo_patch_adaptation_enabled():
            recipe.update(eo_patch_adaptation=True,
                          sar_optimizer_group_policy="frozen_sar_excluded_v1",
                          lr_group_policy="eo_input_full_lr_transferred_linear_5000_then_constant_v1")
        return recipe

    def _training_recipe_for_resume_validation(self, recipe):
        recipe = super()._training_recipe_for_resume_validation(recipe)
        if isinstance(recipe, dict):
            recipe.setdefault("lr_scheduler_start_step", 0)
            if getattr(self.args, "resume_source_num_processes", None) is not None:
                # The shared resume path verifies source/target effective batch
                # sizes before loading state and converts the data cursor.
                recipe.pop("gradient_accumulation_steps", None)
            if getattr(self.args, "resume_one_step_finetuning", False):
                # The full metadata validator independently restricts this
                # opt-in to a valid existing GAN and the exact t=0 target.
                recipe.pop("force_zero_t_ratio", None)
        if isinstance(recipe, dict) and getattr(self.args, "resume_override_learning_rates", False):
            recipe.pop("sar_branch_lr_scale", None)
        if isinstance(recipe, dict) and getattr(self.args, "resume_constant_learning_rate", False):
            if self.args.lr_scheduler != "constant" or self.args.num_warmup != 0:
                raise ValueError("Constant-LR resume requires lr_scheduler=constant and num_warmup=0")
            if recipe.get("lr_scheduler") not in {"cosine", "constant"}:
                raise ValueError("Constant-LR resume requires a known cosine/constant source schedule")
            # Keep the optimizer, LR bases, schedule horizon, and absolute
            # training endpoint strict; this opt-in changes only the LR law.
            recipe.pop("lr_scheduler", None)
            recipe.pop("num_warmup", None)
            recipe.pop("lr_scheduler_start_step", None)
        if isinstance(recipe, dict) and getattr(self.args, "resume_cosine_learning_rate", False):
            if self.args.lr_scheduler != "cosine":
                raise ValueError("Cosine-LR resume requires lr_scheduler=cosine")
            if recipe.get("lr_scheduler") not in {"cosine", "constant"}:
                raise ValueError("Cosine-LR resume requires a known cosine/constant source schedule")
            # This flag changes only the LR law, warmup and origin. LR bases
            # and endpoints each require their own separate explicit override.
            recipe.pop("lr_scheduler", None)
            recipe.pop("num_warmup", None)
            recipe.pop("lr_scheduler_start_step", None)
        if isinstance(recipe, dict) and getattr(self.args, "resume_extend_training_horizon", False):
            cosine_override = getattr(self.args, "resume_cosine_learning_rate", False) and self.args.lr_scheduler == "cosine"
            constant_override = (getattr(self.args, "resume_constant_learning_rate", False)
                                 and self.args.lr_scheduler == "constant" and self.args.num_warmup == 0)
            if not (cosine_override or constant_override):
                raise ValueError("Training horizon extension requires an explicit constant or cosine resume override")
            for key, configured in (("num_iter", self.args.num_iter),
                                    ("lr_scheduler_num_steps", self._lr_scheduler_num_steps())):
                saved = recipe.get(key)
                if isinstance(saved, bool) or not isinstance(saved, int) or saved < 1 or configured < saved:
                    raise ValueError(f"Checkpoint {key}={saved!r}: resume may only extend the training horizon, got {configured}")
                recipe.pop(key)
        return recipe

    def _override_resumed_learning_rates(self):
        scheduler = self.lr_scheduler
        if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            raise ValueError("Resume LR override requires a LambdaLR schedule")
        groups = self.optimizer.param_groups
        if not (len(groups) == len(scheduler.base_lrs) == len(scheduler.lr_lambdas)):
            raise ValueError("Restored optimizer and scheduler LR groups do not match")
        bases = {
            "pixel_adapters": float(self.args.learning_rate),
            "reflow_backbone": float(self.args.learning_rate * self.args.backbone_lr_scale),
            "native_repa_projector": float(self.args.learning_rate),
            SAR_OPTIMIZER_GROUP: float(self.args.learning_rate * self.args.sar_branch_lr_scale),
        }
        new_bases, new_lrs = [], []
        for group, lr_lambda in zip(groups, scheduler.lr_lambdas):
            name = group.get("name")
            if name not in bases:
                raise ValueError(f"Unknown restored optimizer LR group: {name!r}")
            base = bases[name]
            lr = base * lr_lambda(scheduler.last_epoch)
            if not math.isfinite(base) or base <= 0 or not math.isfinite(lr) or lr < 0:
                raise ValueError(f"Invalid resumed learning rate for {name}: base={base}, lr={lr}")
            new_bases.append(base)
            new_lrs.append(lr)
        for group, base, lr in zip(groups, new_bases, new_lrs):
            group["initial_lr"], group["lr"] = base, lr
        scheduler.base_lrs, scheduler._last_lr = new_bases, new_lrs
        self.accelerator.print(
            f"Resume learning-rate override at scheduler step {scheduler.last_epoch}; "
            "EO/SAR optimizer moments and schedule progress retained"
        )

    def _randomly_initialized_components(self):
        if self._eo_patch_adaptation_enabled():
            return []
        components = ["opt_patch_embed", "prediction_head"]
        if self.args.repa_projector_checkpoint is None:
            components.append("repa_projector")
        return components

    def _resume(self, checkpoint_path):
        super()._resume(checkpoint_path)
        metadata = json.loads((Path(checkpoint_path).expanduser() / MODEL_CONFIG_NAME).read_text())
        if getattr(self.args, "resume_wrapup_cdiff_fixmod", False):
            self.accelerator.print(
                "Wrapup 60000 -> 80000: restored generator/discriminator Adam, scheduler, RNG and data cursor; "
                "appended identity-initialized residual U-Net and U-Know Conv variance head. "
                "Raw velocity uses beta-NLL; refined RGB uses existing perceptual/GAN losses."
            )
        self.seam_transitions = list(metadata.get("seam_transitions", []))
        if self._validate_seam_stage_transition(checkpoint_path, metadata):
            self.seam_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from_weight": float(metadata.get("seam_loss_weight", 0.0)),
                "to": self._seam_metadata(),
                "state_policy": "restore_generator_optimizer_scheduler_rng_cursor",
            })
            self.accelerator.print(
                f"Seam loss added at step {self.resume_global_step}: P={self.args.patch_size}, "
                f"eta={self.args.seam_eta:g}, weight={self.args.seam_loss_weight:g}, "
                f"warmup={self.args.seam_warmup_steps}, gate t>={self.args.seam_t_min:g}; "
                "FIT GT-gradient L1 + boundary jump on raw RGB01, no VAPA/confidence weighting"
            )
        self.patchgan_disable_transitions = list(metadata.get("patchgan_disable_transitions", []))
        if self._validate_patchgan_disable_transition(checkpoint_path, metadata):
            self.patchgan_disable_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from_weight": float(metadata["patchgan_loss_weight"]),
                "to_weight": 0.0,
                "from_randpad_size": int(metadata.get("patchgan_randpad_size", 0)),
                "to_randpad_size": 0,
                "state_policy": "restore_generator_optimizer_scheduler_rng_cursor_skip_discriminator_state",
            })
            self.accelerator.print(
                f"PatchGAN disabled at step {self.resume_global_step}: no D/G adversarial forwards or D updates; "
                "generator optimizer, scheduler, RNG and progress restored; original discriminator files untouched"
            )
        self.peak_transitions = list(metadata.get("peak_transitions", []))
        if self._validate_peak_stage_transition(checkpoint_path, metadata):
            self.peak_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from_weight": float(metadata.get("peak_loss_weight", 0.0)),
                "to": self._peak_metadata(),
            })
            self.accelerator.print(
                f"Peak suppression added at step {self.resume_global_step}: period={self.args.peak_period}, "
                f"crop={self.args.peak_crop_size}, weight={self.args.peak_loss_weight:g}, "
                f"warmup={self.args.peak_warmup_steps}, gate t>={self.args.peak_t_min:g}; "
                "GT-excess local Fourier log-power, no VAPA; generator optimizer state retained"
            )
        self.mfs_transitions = list(metadata.get("mfs_transitions", []))
        if self._validate_mfs_stage_transition(checkpoint_path, metadata):
            self.mfs_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from_weight": float(metadata.get("mfs_loss_weight", 0.0)),
                "to": self._mfs_metadata(),
            })
            self.accelerator.print(
                f"MFS added at step {self.resume_global_step}: period={self.args.mfs_period}, "
                f"weight={self.args.mfs_loss_weight:g}, warmup={self.args.mfs_warmup_steps}, "
                f"gate t>={self.args.mfs_t_min:g}; orthonormal fp32 FFT, no VAPA"
            )
        if self._eo_patch_adaptation_enabled():
            self.eo_patch_source_global_step = metadata.get("eo_patch_source_global_step")
        self.lr_scheduler_transitions = list(metadata.get("lr_scheduler_transitions", []))
        start = getattr(self.args, "lr_scheduler_start_step", 0)
        if self.args.lr_scheduler == "cosine" and (
            start > 0 or getattr(self.args, "resume_cosine_learning_rate", False)
        ):
            self._restore_resumed_cosine(checkpoint_path, metadata, start)
        if getattr(self.args, "resume_constant_learning_rate", False):
            if not isinstance(self.lr_scheduler, torch.optim.lr_scheduler.LambdaLR):
                raise ValueError("Constant-LR resume requires a LambdaLR schedule")
            # Accelerate restores the old LR scalars and scheduler counters.
            # Explicitly replace the LR law, then update every optimizer group
            # immediately; the first resumed update must already use the new LR.
            self.lr_scheduler.lr_lambdas = [lambda _step: 1.0] * len(self.optimizer.param_groups)
            self._override_resumed_learning_rates()
            previous_recipe = metadata["training_recipe"]
            previous_end = previous_recipe.get("lr_scheduler_num_steps", previous_recipe["num_iter"])
            if (previous_recipe["lr_scheduler"] != "constant" or previous_recipe["num_warmup"] != 0
                    or previous_recipe["num_iter"] != self.args.num_iter
                    or previous_end != self._lr_scheduler_num_steps()):
                self.lr_scheduler_transitions.append({
                    "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                    "global_step": self.resume_global_step,
                    "from": previous_recipe["lr_scheduler"], "to": "constant",
                    "from_num_warmup": previous_recipe["num_warmup"], "to_num_warmup": 0,
                    "from_num_iter": previous_recipe["num_iter"], "to_num_iter": self.args.num_iter,
                    "from_scheduler_num_steps": previous_end, "to_scheduler_num_steps": self._lr_scheduler_num_steps(),
                    "learning_rates": {group["name"]: float(group["lr"]) for group in self.optimizer.param_groups},
                })
            self.accelerator.print(
                f"Constant learning rates applied at step {self.resume_global_step}: "
                f"{self.lr_scheduler.get_last_lr()}; optimizer moments, RNG, data cursor and scheduler counters retained"
            )
        self.pixelgen_transitions = list(metadata.get("pixelgen_transitions", []))
        pixelgen_transition = self._pixelgen_stage_transition(checkpoint_path, metadata)
        if pixelgen_transition is not None:
            self.pixelgen_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step, **pixelgen_transition,
            })
            self.accelerator.print(
                f"Output perceptual losses added at step {self.resume_global_step}; "
                "generator weights, Adam moments and global step restored; "
                f"local perceptual warmup={getattr(self.args, 'pixelgen_warmup_steps', 500)}"
            )
        self.perceptual_weighting_transitions = list(metadata.get("perceptual_weighting_transitions", []))
        previous_weighting = {
            "repa_time_gamma": metadata.get("repa_time_gamma", 0.0),
            "pixelgen_time_gamma": metadata.get("pixelgen_time_gamma", 0.0),
            "perceptual_time_eps": metadata.get("perceptual_time_eps", 0.05),
            "perceptual_time_weighting": metadata.get("perceptual_time_weighting", "clamped_inverse_one_minus_t"),
        }
        current_weighting = self._perceptual_time_metadata()
        if previous_weighting != current_weighting:
            self.perceptual_weighting_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from": previous_weighting, "to": current_weighting,
            })
            self.accelerator.print(
                f"Perceptual timestep weighting changed at step {self.resume_global_step}: "
                f"{previous_weighting} -> {current_weighting}"
            )
        self.timestep_sampling_transitions = list(metadata.get("timestep_sampling_transitions", []))
        previous = metadata["flow_timestep_sampling"]
        current = self.args.flow_timestep_sampling
        if previous != current:
            self.timestep_sampling_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from": previous,
                "to": current,
            })
            self.accelerator.print(
                f"Training timestep sampling changed at step {self.resume_global_step}: "
                f"{previous} -> {current}; optimizer, scheduler and data cursor restored"
            )
        self.one_step_finetuning_transitions = list(metadata.get("one_step_finetuning_transitions", []))
        transition = self._one_step_finetuning_transition(metadata)
        if transition is not None:
            self.one_step_finetuning_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                **transition,
            })
            self.accelerator.print(
                f"One-step fine-tuning started at step {self.resume_global_step}: "
                "all training times are t=0 and PatchGAN/output perceptual gates are open; "
                "generator, discriminator, both optimizers, RNG and data cursor restored"
            )

    def _restore_resumed_cosine(self, checkpoint_path, metadata, start):
        scheduler = self.lr_scheduler
        if not isinstance(scheduler, torch.optim.lr_scheduler.LambdaLR):
            raise ValueError("Cosine-LR resume requires a LambdaLR schedule")
        end = self._lr_scheduler_num_steps()
        warmup = self.args.num_warmup
        if not 0 <= start <= self.resume_global_step or start >= end:
            raise ValueError("Cosine start step must be at or before the resumed global step and before the endpoint")
        if isinstance(warmup, bool) or not isinstance(warmup, int) or not 0 <= warmup < end - start:
            raise ValueError("Cosine warmup must be a nonnegative integer smaller than the resumed schedule duration")
        if scheduler.last_epoch != self.resume_global_step:
            raise ValueError("Cosine resume requires scheduler and global step counters to agree")

        # LambdaLR checkpoints restore counters/scalars, not function closures.
        # Rebuild on EVERY resume from the fixed recipe origin, including when
        # the transition flag is off. Never use the latest checkpoint as origin.
        def cosine_factor(step):
            local_step = max(0, step - start)
            if local_step < warmup:
                return local_step / warmup
            progress = min(1.0, (local_step - warmup) / (end - start - warmup))
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler.lr_lambdas = [cosine_factor] * len(self.optimizer.param_groups)
        self._override_resumed_learning_rates()
        previous = metadata["training_recipe"]
        previous_end = previous.get("lr_scheduler_num_steps", previous["num_iter"])
        if (previous["lr_scheduler"], previous["num_warmup"], previous.get("lr_scheduler_start_step", 0),
            previous_end, previous["num_iter"], previous["learning_rate"]) != (
            "cosine", warmup, start, end, self.args.num_iter, self.args.learning_rate
        ):
            self.lr_scheduler_transitions.append({
                "checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                "global_step": self.resume_global_step,
                "from": previous["lr_scheduler"], "to": "cosine",
                "from_num_warmup": previous["num_warmup"], "to_num_warmup": warmup,
                "from_start_step": previous.get("lr_scheduler_start_step", 0), "to_start_step": start,
                "from_end_step": previous_end, "end_step": end,
                "from_num_iter": previous["num_iter"], "to_num_iter": self.args.num_iter,
                "from_learning_rate": previous["learning_rate"], "to_learning_rate": self.args.learning_rate,
                "learning_rates": {group["name"]: float(group["lr"]) for group in self.optimizer.param_groups},
            })
        self.accelerator.print(
            f"Cosine learning rates applied at step {self.resume_global_step}: {scheduler.get_last_lr()}; "
            f"fixed origin {start}, local warmup {warmup}, decay endpoint {end}; "
            "optimizer moments and scheduler counters retained"
        )

    def _component_initialization(self):
        if self._eo_patch_adaptation_enabled():
            return {"sar_input_proj": "p16_pixel_checkpoint_unchanged",
                    "opt_patch_embed": "p16_spatial_kernel_replication_x0.5_proj2_unchanged",
                    "prediction_head": "p16_rgb_spatial_2x2_tiling_x1",
                    "repa_projector": "p16_pixel_checkpoint_unchanged"}
        return {"sar_input_proj": "released_reflowset_checkpoint",
                "opt_patch_embed": "fresh", "prediction_head": "fresh",
                "repa_projector": "fresh" if self.args.repa_projector_checkpoint is None else "external_checkpoint"}

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        sar_trainable = sum(p.numel() for p in model.sar_branch_parameters() if p.requires_grad)
        vae_total = sum(p.numel() for p in self.sarmae_encoder.parameters())
        mfs_summary = (
            f"\tMFS period={self.args.mfs_period}, band +/-{self.args.mfs_band_half_width}, "
            f"weight={self.args.mfs_loss_weight:g}, t>={self.args.mfs_t_min:g}, "
            f"warmup={self.args.mfs_warmup_steps} from {self.args.mfs_start_step} (no VAPA)"
            if self._mfs_enabled() else ""
        )
        peak_summary = (
            f"\tPeak GT-excess log-power, crop={self.args.peak_crop_size}, period={self.args.peak_period}, "
            f"band +/-{self.args.peak_band_half_width}, weight={self.args.peak_loss_weight:g}, "
            f"margin={self.args.peak_margin:g}, t>={self.args.peak_t_min:g}, "
            f"warmup={self.args.peak_warmup_steps} from {self.args.peak_start_step} (no VAPA)"
            if self._peak_enabled() else ""
        )
        randpad_summary = (
            f"\tpaired RandPad={self.args.patchgan_randpad_size} in D/G"
            if getattr(self.args, "patchgan_randpad_size", 0) else ""
        )
        seam_summary = (
            f"\tSeam P={self.args.patch_size}, eta={self.args.seam_eta:g}, "
            f"weight={self.args.seam_loss_weight:g}, t>={self.args.seam_t_min:g}, "
            f"warmup={self.args.seam_warmup_steps} from {self.args.seam_start_step} (RGB01, no VAPA)"
            if self._seam_enabled() else ""
        )
        return (f"{ARCHITECTURE} params: {total / 1e6:.2f}M\ttrainable: {trainable / 1e6:.2f}M\t"
                f"SAR branch trainable: {sar_trainable / 1e6:.2f}M\texternal frozen SAR VAE: {vae_total / 1e6:.2f}M\t"
                f"OPT embedding: {model.opt_patch_embed_type}\tOPT bottleneck dim: {model.opt_patch_embed_bottleneck_dim}\t"
                f"SAR latent token dim: {self.sarmae_encoder.concatenated_dim}"
                + self.patchgan_summary + mfs_summary + peak_summary + randpad_summary + seam_summary)

    def _model_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        provenance = self.sarmae_encoder.provenance()
        objective = "pixel_x0_parameterized_flow_velocity_mse_plus_intermediate_eo_stream_repa"
        cdiff = self._cdiff_metadata()
        if cdiff is not None:
            objective = objective.replace(
                "flow_velocity_mse", "flow_velocity_uknow_beta_nll"
                if cdiff["variant"] == "uknow_beta_nll" else "flow_velocity_cdiff_literal",
            )
        if getattr(self.args, "dists_loss_weight", 0.0) > 0:
            objective += "_plus_dists_vapa"
        if self._pixelgen_enabled():
            objective += "_plus_pixelgen_perceptual"
        if getattr(self.args, "patchgan_loss_weight", 0.0) > 0:
            objective += (
                "_plus_sar_conditional_patchgan_clean_t"
                if getattr(self.args, "patchgan_discriminator_type", "sdxl_optical") == "sar_conditional"
                else "_plus_optical_sdxl_patchgan_clean_t"
            )
        if self._mfs_enabled():
            objective += "_plus_mfs_clean_t"
        if self._peak_enabled():
            objective += "_plus_peak_clean_t"
        if self._seam_enabled():
            objective += "_plus_seam_clean_t"
        sar_ids = {id(p) for p in model.sar_branch_parameters()}
        metadata = {
            "architecture": ARCHITECTURE, "architecture_revision": ARCHITECTURE_REVISION,
            "objective": objective, "prediction_type": "x0", **self._ema_metadata(),
            "reflow_model_name_or_path": self.args.reflow_model_name_or_path,
            "reflow_subfolder": self.args.reflow_subfolder, "reflow_revision": self.args.reflow_revision,
            "reflow_backbone_config": model.backbone_config(), "active_topology": ACTIVE_TOPOLOGY,
            "input_fusion": INPUT_FUSION, "dual_stream_towers_retained": True,
            "source_sar_towers_pruned": False, "transferred_components": list(TRANSFERRED_COMPONENTS),
            "randomly_initialized_components": self._randomly_initialized_components(),
            "component_initialization": self._component_initialization(),
            "patch_size": self.args.patch_size, "opt_patch_embed_type": model.opt_patch_embed_type,
            "opt_patch_embed_bottleneck_dim": model.opt_patch_embed_bottleneck_dim,
            "opt_token_dim": model.opt_token_dim, "sar_input_projection": "released_linear_vae_latents_to_hidden",
            "sar_input_projection_in_dim": model.sar_input_proj.in_features,
            "sar_input_projection_out_dim": model.sar_input_proj.out_features,
            "stream_token_dim": model.hidden_size, "stream_merge": "token_axis_after_double_stream_blocks",
            "joint_sequence_tokens_per_spatial_token": 2, "pixel_patch_dimension": 3 * self.args.patch_size**2,
            "pixel_head": "layer_norm_adaln_plus_linear_patch_projection", "detail_head": False,
            "eo_vae": None, "text_conditioning": None,
            "sar_encoder_type": "FrozenReFlowVAEEncoder", "sar_vae_encoder_provenance": provenance,
            "sar_vae_encoder_external": True, "sar_vae_encoder_frozen": True,
            "sar_vae_model_name_or_path": self.args.sar_vae_model_name_or_path,
            "sar_vae_subfolder": self.args.sar_vae_subfolder, "sar_vae_revision": self.args.sar_vae_revision,
            "sar_vae_dtype": self.args.sar_vae_dtype, "sar_vae_microbatch_size": self.args.sar_vae_microbatch_size,
            "sar_vae_input_size": self.sarmae_encoder.input_size,
            "sar_latent_token_dim": self.sarmae_encoder.concatenated_dim,
            "sar_branch_parameter_names": [name for name, p in model.named_parameters() if id(p) in sar_ids],
            "freeze_sar_branch": bool(self.args.freeze_sar_branch),
            "sar_branch_freeze_scope": "sar_input_proj_and_double_stream_sar_towers",
            "sar_optimizer_group_policy": "reserved_even_when_frozen_v1",
            "sar_branch_policy_change_on_full_resume": True,
            "freeze_backbone": bool(self.args.freeze_backbone or self.args.backbone_lr_scale == 0),
            "training_recipe": self._training_recipe(),
            "lr_scheduler_transitions": getattr(self, "lr_scheduler_transitions", []),
            **self._perceptual_time_metadata(),
            "perceptual_weighting_transitions": getattr(self, "perceptual_weighting_transitions", []),
            "pixelgen_transitions": getattr(self, "pixelgen_transitions", []),
            "training_input_contract": self._input_contract("train"),
            "configured_test_input_contract": self._input_contract("test"),
            "flow_path": "x_t=t*x0+(1-t)*gamma*epsilon", "gamma": self.args.gamma,
            "flow_timestep_sampling": self.args.flow_timestep_sampling,
            "timestep_sampling_transitions": getattr(self, "timestep_sampling_transitions", []),
            "one_step_finetuning_transitions": getattr(self, "one_step_finetuning_transitions", []),
            "flow_timestep_eps": self.args.flow_timestep_eps, **self._flow_time_metadata(),
            "logit_normal_mean": self.args.logit_normal_mean, "logit_normal_std": self.args.logit_normal_std,
            "condition_drop_prob": self.args.condition_drop_prob, "data_seed": self.args.seed,
            "train_sampler": "accelerate_seedable_random_sampler",
            "flow_loss": "mse((x0_hat-x_t)/(1-t), (x0-x_t)/(1-t))",
            "stage_initialization_checkpoint": getattr(self, "stage_initialization_checkpoint", None),
            "stage_initialization_weights": getattr(self, "stage_initialization_weights", "raw"),
            **self._dists_metadata(), **self._pixelgen_metadata(), **self._patchgan_metadata(),
            "patchgan_disable_transitions": getattr(self, "patchgan_disable_transitions", []),
            **self._mfs_metadata(), "mfs_transitions": getattr(self, "mfs_transitions", []),
            **self._peak_metadata(), "peak_transitions": getattr(self, "peak_transitions", []),
            **self._seam_metadata(), "seam_transitions": getattr(self, "seam_transitions", []),
            "repa_variant": REPA_VARIANT, "repa_capture": REPA_CAPTURE, "repa_teacher_target": REPA_TEACHER_TARGET,
            "repa_loss_weight": self.args.repa_loss_weight, "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim, "repa_projector_architecture": "linear_silu_linear_silu_linear",
            "repa_projector_checkpoint": self.args.repa_projector_checkpoint,
            "repa_projector_released_with_reflowset": False,
            "repa_model_name_or_path": self.args.repa_model_name_or_path, "repa_revision": self.args.repa_revision,
            "repa_input_size": self.args.repa_input_size, "repa_teacher_dtype": self.args.repa_teacher_dtype,
            "repa_microbatch_size": self.args.repa_microbatch_size,
            "repa_timestep_weighting": self.args.repa_timestep_weighting,
            "repa_teacher_frozen": True, "repa_teacher_target_no_grad": True, "repa_uses_predicted_x0": False,
            **self._inference_metadata(), "sway_sampling_coef": getattr(self.args, "sway_sampling_coef", None),
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": getattr(self.args, "guidance_interval_min", 0.0),
            "guidance_interval_max": getattr(self.args, "guidance_interval_max", 1.0),
            "guidance_interval_bounds": "inclusive",
        }

        if self._eo_patch_adaptation_enabled():
            metadata.update(
                eo_patch_adaptation=True, sar_patch_size=16,
                joint_sequence_tokens_per_spatial_token=5,
                joint_sequence_reference="eo_grid",
                sar_optimizer_group_policy="frozen_sar_excluded_v1",
                repa_teacher_target="clean_gt_eo_dinov3_patch_tokens_avgpool2",
                eo_patch_adaptation_recipe={
                    "source_eo_patch_size": 16, "target_eo_patch_size": 32,
                    "sar_patch_size": 16, "sar_branch_frozen": True,
                    "input_kernel_initialization": "spatial_2x2_replication_x0.5",
                    "input_bias_initialization": "copy",
                    "rgb_head_initialization": "spatial_2x2_replication_x1",
                    "repa_target_alignment": "2x2_average_pool_before_cosine",
                    "rope_coordinate_policy": "native_p16_centers_eo32_stride2",
                    "input_warmup_steps": 0, "transferred_warmup_steps": 5000,
                    "target_learning_rate": 5e-5,
                },
                eo_patch_source_global_step=getattr(self, "eo_patch_source_global_step", None),
                stage_initialization_mode="p16_to_eo32_weights_only_new_optimizer",
                optimizer_state_reused_from_stage_initialization=False,
            )
        joint_fixmod = self._joint_fixmod_metadata()
        if joint_fixmod is not None:
            metadata["fixmod_joint"] = joint_fixmod
        if cdiff is not None:
            metadata["cdiff"] = cdiff
            if hasattr(self, "cdiff_head_transition"):
                metadata["cdiff_head_transition"] = self.cdiff_head_transition
            metadata["flow_loss"] = (
                "mean(0.5*sg(q^beta)*((v_pred-v_target)^2/q+log(q)))"
                if cdiff["variant"] == "uknow_beta_nll"
                else "cdiff_literal((v_target-v_pred)*c^beta-log(c^beta)+tau)"
            )
        if hasattr(self, "wrapup_cdiff_fixmod_contract"):
            metadata[WRAPUP_KEY] = copy.deepcopy(self.wrapup_cdiff_fixmod_contract)
        return metadata

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path).expanduser()
        config_path = path / MODEL_CONFIG_NAME
        if not path.is_dir() or not config_path.is_file():
            raise ValueError(f"A VAE pixel checkpoint directory must include {MODEL_CONFIG_NAME}")
        metadata = json.loads(config_path.read_text())
        adding_wrapup = validate_wrapup_checkpoint(self.args, path, metadata, for_resume=for_resume)
        if adding_wrapup:
            self.wrapup_cdiff_fixmod_contract = new_wrapup_contract(path)
        elif WRAPUP_KEY in metadata:
            self.wrapup_cdiff_fixmod_contract = copy.deepcopy(metadata[WRAPUP_KEY])
        self._validate_joint_fixmod_checkpoint(path, metadata, for_resume=for_resume)
        adding_cdiff = self._validate_cdiff_checkpoint(path, metadata, for_resume=for_resume)
        if metadata.get("architecture") != ARCHITECTURE:
            raise ValueError(f"Checkpoint is not a {ARCHITECTURE} model; SARMAE pixel checkpoints are incompatible")
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        current = self._model_metadata()
        structural_keys = (
            "architecture_revision", "prediction_type", "reflow_backbone_config", "active_topology",
            "input_fusion", "dual_stream_towers_retained", "source_sar_towers_pruned", "transferred_components",
            "randomly_initialized_components", "component_initialization", "patch_size", "opt_patch_embed_type",
            "opt_patch_embed_bottleneck_dim", "opt_token_dim", "sar_input_projection", "sar_input_projection_in_dim",
            "sar_input_projection_out_dim", "stream_token_dim", "stream_merge", "joint_sequence_tokens_per_spatial_token",
            "sar_encoder_type", "sar_vae_encoder_provenance", "sar_vae_encoder_external", "sar_vae_encoder_frozen",
            "sar_vae_input_size", "sar_latent_token_dim", "sar_branch_parameter_names", "sar_branch_freeze_scope",
            "sar_optimizer_group_policy", "gamma", "flow_timestep_eps", "repa_variant", "repa_capture",
            "repa_teacher_target", "repa_block", "repa_dim",
        )
        expected = {key: current[key] for key in structural_keys}
        if self._eo_patch_adaptation_enabled():
            for key in ("eo_patch_adaptation", "sar_patch_size", "eo_patch_adaptation_recipe", "joint_sequence_reference"):
                expected[key] = current[key]
            if for_resume:
                expected["freeze_sar_branch"] = True
        expected["training_input_contract"] = self._input_contract("train" if for_resume else "test")
        if for_resume:
            pixelgen_transition = self._pixelgen_stage_transition(path, metadata)
            one_step_transition = self._one_step_finetuning_transition(metadata)
            adding_patchgan = self._validate_patchgan_stage_transition(path, metadata)
            disabling_patchgan = self._validate_patchgan_disable_transition(path, metadata)
            adding_mfs = self._validate_mfs_stage_transition(path, metadata)
            adding_peak = self._validate_peak_stage_transition(path, metadata)
            adding_seam = self._validate_seam_stage_transition(path, metadata)
            # SAR freezing may change at a stage transition. LR bases and the
            # training timestep sampler each have their own explicit override;
            # the remaining architecture, schedule and loss settings must match.
            resume_keys = (
                "objective", "repa_loss_weight", "repa_model_name_or_path", "repa_revision", "repa_input_size",
                "repa_teacher_dtype", "repa_timestep_weighting", "flow_timestep_sampling", "flow_time_convention",
                "flow_timestep_eps_role", "sampling_time_grid", "logit_normal_mean", "logit_normal_std",
                "condition_drop_prob", "data_seed", "freeze_backbone", "training_recipe",
            )
            expected.update({key: current[key] for key in resume_keys})
            if adding_cdiff and metadata.get("cdiff") is None:
                expected["objective"] = expected["objective"].replace(
                    "flow_velocity_cdiff_literal", "flow_velocity_mse", 1
                ).replace(
                    "flow_velocity_uknow_beta_nll", "flow_velocity_mse", 1
                )
            if adding_peak:
                expected["objective"] = expected["objective"].replace("_plus_peak_clean_t", "", 1)
            if adding_seam:
                expected["objective"] = expected["objective"].replace("_plus_seam_clean_t", "", 1)
            if adding_mfs:
                expected["objective"] = expected["objective"].replace("_plus_mfs_clean_t", "", 1)
            if adding_patchgan:
                # Preserve every pre-existing objective term; only this new
                # discriminator/loss is exempted from equality at the transition.
                expected["objective"] = expected["objective"].replace(
                    "_plus_sar_conditional_patchgan_clean_t", "", 1
                )
            if pixelgen_transition is not None:
                expected["objective"] = expected["objective"].replace("_plus_pixelgen_perceptual", "", 1)
            if getattr(self.args, "resume_override_timestep_sampling", False):
                for value in (metadata.get("flow_timestep_sampling"), self.args.flow_timestep_sampling):
                    if value not in ("uniform", "logit_normal"):
                        raise ValueError("Checkpoint timestep sampling override requires a known uniform/logit_normal sampler")
                expected.pop("flow_timestep_sampling")
            expected.update(self._dists_metadata())
            expected.update(self._pixelgen_resume_metadata(metadata))
            if pixelgen_transition is not None:
                for key in PIXELGEN_STAGE_FIELDS:
                    expected.pop(key, None)
            perceptual_override = getattr(self.args, "resume_override_perceptual_weighting", False)
            self._validate_perceptual_time_resume(metadata, allow_override=perceptual_override)
            if perceptual_override:
                expected.pop("pixelgen_vapa_weighting", None)
            if not adding_patchgan and not disabling_patchgan:
                expected.update(self._patchgan_resume_metadata(metadata))
            if one_step_transition is not None:
                for key in ("pixelgen_t_min", "patchgan_clean_t_min", "patchgan_clean_selection_probability"):
                    expected.pop(key, None)
        for key, value in expected.items():
            saved = metadata.get(key)
            if for_resume and key == "objective" and disabling_patchgan and isinstance(saved, str):
                saved = saved.replace("_plus_sar_conditional_patchgan_clean_t", "", 1)
            if key == "training_recipe":
                saved = self._training_recipe_for_resume_validation(saved)
                value = self._training_recipe_for_resume_validation(value)
            if saved != value:
                raise ValueError(f"Checkpoint {key}={metadata.get(key)!r} differs from configured {value!r}")
        if self._eo_patch_adaptation_enabled():
            self.eo_patch_source_global_step = metadata.get("eo_patch_source_global_step")
        return metadata


__all__ = ["ReFlowVAEPixelTrainer"]
