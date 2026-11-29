"""Optional uncertainty-weighted flow training with resumable auxiliary heads.

The generator's architecture and optimizer groups stay unchanged.  The first
confidence stage restores the existing full checkpoint before registering the
new head; later resumes restore both modules and both optimizers.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from reflow_cdiff import SpatialConfidenceHead, reflow_cdiff_literal_loss
from reflow_checkpoint_storage import cdiff_checkpoint_files, fixmod_joint_checkpoint_files
from reflow_uknow import PixelVarianceHead, VARIANCE_EPS, uknow_beta_nll_loss
from reflow_uknow_conv import FrozenRGBConvVarianceHead


MODEL_CONFIG_NAME = "reflow_pixel_model_config.json"


class ReFlowCDiffMixin:
    def _cdiff_enabled(self):
        return bool(getattr(getattr(self, "args", None), "cdiff_loss", False))

    def _uknow_enabled(self):
        return self._cdiff_enabled() and getattr(self.args, "cdiff_variant", "literal") == "uknow_beta_nll"

    def _conv_variance_enabled(self):
        return self._uknow_enabled() and getattr(self.args, "cdiff_head", "linear_patch") == "frozen_rgb_conv"

    def _cdiff_model_index(self):
        # Keep every existing training layout unchanged. The dedicated wrapup
        # registers its new FixMod before the new Conv variance head.
        return (3 if self._conv_variance_enabled()
                and float(getattr(self.args, "patchgan_loss_weight", 0.0)) > 0
                and bool(getattr(self.args, "fixmod_joint", False)) else 1)

    def _cdiff_metadata(self):
        if (getattr(getattr(self, "args", None), "phase", None) != "train"
                and hasattr(self, "_loaded_cdiff_contract")):
            return self._loaded_cdiff_contract
        if not self._cdiff_enabled():
            return None
        if self._uknow_enabled():
            metadata = {
                "enabled": True, "format_version": 2, "variant": "uknow_beta_nll",
                "beta": float(self.args.cdiff_beta),
                "loss_weight": float(getattr(self.args, "cdiff_loss_weight", 1.0)),
                "head": "linear_patch_variance_rgb", "context": "final_rgb_preprojection",
                "detach_context": False, "detach_multiplier": True,
                "head_initialization": "copy_rgb_projection_weight_and_bias",
                "variance_activation": "softplus_fp32", "min_variance": VARIANCE_EPS,
                "variance_domain": "flow_velocity",
                "gradient_clip": "joint_generator_and_variance",
                "model_index": self._cdiff_model_index(), "optimizer_index": self._cdiff_model_index(),
                "learning_rate": float(self.args.learning_rate),
                "weight_decay": float(self.args.weight_decay), "inference_application": "unused",
            }
            if self._conv_variance_enabled():
                metadata.update(
                    format_version=3, head="frozen_rgb_projection_time_conv",
                    head_initialization="copy_rgb_projection_frozen_constant_variance_conv",
                    projection_frozen=True, conv_layers=3, kernel_size=3,
                    padding_mode="replicate", timestep_conditioning="concat_physical_t",
                    conv_hidden_channels=int(getattr(self.args, "cdiff_conv_hidden_channels", 32)),
                    initial_variance=float(getattr(self.args, "cdiff_conv_initial_variance", 0.05)),
                )
            return metadata
        return {
            "enabled": True,
            "format_version": 1,
            "variant": "signed_velocity_residual_confidence_log_inside_norm",
            "residual_order": "target_minus_prediction",
            "beta": float(getattr(self.args, "cdiff_beta", 1.0)),
            "tau": float(getattr(self.args, "cdiff_tau", 0.0)),
            "reduction": getattr(self.args, "cdiff_reduction", "rms"),
            "loss_weight": float(getattr(self.args, "cdiff_loss_weight", 1.0)),
            "min_confidence": float(getattr(self.args, "cdiff_min_confidence", 1.0e-3)),
            "max_confidence": float(getattr(self.args, "cdiff_max_confidence", 10.0)),
            "initial_confidence": float(getattr(self.args, "cdiff_initial_confidence", 1.0)),
            "detach_context": bool(getattr(self.args, "cdiff_detach_context", True)),
            "detach_multiplier": bool(getattr(self.args, "cdiff_detach_multiplier", False)),
            "head": "spatial_conv3_bilinear_rgb_shared",
            "context": getattr(self.args, "cdiff_context", "final_eo_tokens"),
            "model_index": 1,
            "optimizer_index": 1,
            "learning_rate": float(self.args.learning_rate),
            "weight_decay": float(self.args.weight_decay),
            "inference_application": "unused",
        }

    @staticmethod
    def _validate_cdiff_contract(saved, *, model_index=1):
        if not isinstance(saved, dict) or saved.get("enabled") is not True:
            raise ValueError("C-Diff checkpoint contract must be an enabled object")
        if type(model_index) is not int or model_index not in (1, 3):
            raise ValueError("Unsupported C-Diff model index; expected standalone 1 or wrapup 3")
        if model_index == 3 and not (
                saved.get("variant") == "uknow_beta_nll"
                and saved.get("head") == "frozen_rgb_projection_time_conv"):
            raise ValueError("C-Diff wrapup index 3 requires the U-Know Conv variance head")
        if saved.get("variant") == "uknow_beta_nll":
            convolutional = saved.get("head") == "frozen_rgb_projection_time_conv"
            expected = {
                "format_version": 2, "head": "linear_patch_variance_rgb",
                "context": "final_rgb_preprojection", "detach_context": False,
                "detach_multiplier": True,
                "head_initialization": "copy_rgb_projection_weight_and_bias",
                "variance_activation": "softplus_fp32", "min_variance": VARIANCE_EPS,
                "variance_domain": "flow_velocity", "gradient_clip": "joint_generator_and_variance",
                "model_index": model_index, "optimizer_index": model_index, "inference_application": "unused",
            }
            if convolutional:
                expected.update(
                    format_version=3, head="frozen_rgb_projection_time_conv",
                    head_initialization="copy_rgb_projection_frozen_constant_variance_conv",
                    projection_frozen=True, conv_layers=3, kernel_size=3,
                    padding_mode="replicate", timestep_conditioning="concat_physical_t",
                )
                width, initial = saved.get("conv_hidden_channels"), saved.get("initial_variance")
                if type(width) is not int or width < 1:
                    raise ValueError("U-Know Conv hidden channels must be a positive integer")
                if (isinstance(initial, bool) or not isinstance(initial, (int, float))
                        or not math.isfinite(initial) or initial <= VARIANCE_EPS):
                    raise ValueError("U-Know Conv initial variance must be finite and greater than its floor")
            for name, value in expected.items():
                if type(saved.get(name)) is not type(value) or saved[name] != value:
                    raise ValueError(f"Unsupported U-Know checkpoint {name}: {saved.get(name)!r}")
            for name in ("beta", "loss_weight", "learning_rate", "weight_decay"):
                value = saved.get(name)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                    raise ValueError(f"U-Know checkpoint {name} must be finite")
            if (saved["beta"] < 0 or saved["loss_weight"] <= 0
                    or saved["learning_rate"] <= 0 or saved["weight_decay"] < 0):
                raise ValueError("Invalid U-Know beta, loss weight or optimizer settings")
            return
        if type(saved.get("format_version")) is not int or saved["format_version"] != 1:
            raise ValueError("Unsupported C-Diff checkpoint format")
        for name in ("model_index", "optimizer_index"):
            if type(saved.get(name)) is not int or saved[name] != 1:
                raise ValueError(f"C-Diff {name} must be 1, after the generator")
        for name in ("beta", "tau", "loss_weight", "min_confidence", "max_confidence",
                     "initial_confidence", "learning_rate", "weight_decay"):
            value = saved.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"C-Diff checkpoint {name} must be finite")
        if (saved["beta"] <= 0 or saved["loss_weight"] <= 0 or saved["learning_rate"] <= 0
                or saved["weight_decay"] < 0
                or not 0 < saved["min_confidence"] < saved["initial_confidence"] < saved["max_confidence"]):
            raise ValueError("Invalid C-Diff confidence bounds, beta, weight or optimizer settings")
        for name in ("detach_context", "detach_multiplier"):
            if type(saved.get(name)) is not bool:
                raise ValueError(f"C-Diff checkpoint {name} must be a boolean")
        if saved.get("reduction") not in ("rms", "l2"):
            raise ValueError("C-Diff checkpoint reduction must be rms or l2")
        if saved.get("context") not in ("final_eo_tokens", "final_rgb_preprojection"):
            raise ValueError(f"Unsupported C-Diff checkpoint context: {saved.get('context')!r}")
        expected = {
            "variant": "signed_velocity_residual_confidence_log_inside_norm",
            "residual_order": "target_minus_prediction",
            "head": "spatial_conv3_bilinear_rgb_shared",
            "inference_application": "unused",
        }
        for name, value in expected.items():
            if saved.get(name) != value:
                raise ValueError(f"Unsupported C-Diff checkpoint {name}: {saved.get(name)!r}")

    def _validate_cdiff_checkpoint(self, checkpoint_path, metadata, *, for_resume=False):
        wrapup = False
        if (getattr(self.args, "resume_wrapup_cdiff_fixmod", False)
                or metadata.get("wrapup_cdiff_fixmod") is not None):
            from reflow_wrapup import validate_wrapup_checkpoint

            first_wrapup = validate_wrapup_checkpoint(
                self.args, checkpoint_path, metadata, for_resume=for_resume,
            )
            marker = metadata.get("wrapup_cdiff_fixmod")
            wrapup = first_wrapup or (isinstance(marker, dict) and marker.get("enabled") is True)
        saved = metadata.get("cdiff")
        if saved is not None:
            cdiff_checkpoint_files(metadata)
            self._validate_cdiff_contract(saved, model_index=3 if wrapup else 1)
        # Confidence is a training-only head. Inference loads the unmodified G
        # and does not require the independent head/optimizer artifacts.
        if not for_resume:
            self._loaded_cdiff_contract = saved
            return False
        current = self._cdiff_enabled()
        if saved is not None and not current:
            raise ValueError("Resuming a C-Diff checkpoint requires --cdiff-loss")
        if not current:
            return False
        requested = self._cdiff_metadata()
        self._validate_cdiff_contract(requested, model_index=3 if wrapup else 1)
        if getattr(self.args, "phase", None) != "train" or not getattr(self.args, "resume_from_checkpoint", None):
            raise ValueError("C-Diff training requires a full --resume-from-checkpoint")
        if ((not wrapup and (float(getattr(self.args, "patchgan_loss_weight", 0.0)) > 0
                or float(metadata.get("patchgan_loss_weight", 0.0)) > 0
                or getattr(self.args, "fixmod_joint", False) or metadata.get("fixmod_joint")))
                or getattr(self.args, "eo_patch_adaptation", False)
                or metadata.get("eo_patch_adaptation", False)
                or getattr(self.args, "use_ema", False) or metadata.get("ema_enabled", False)):
            raise ValueError("C-Diff currently requires the non-GAN, non-FixMod, non-EMA P16 recipe")
        if (getattr(self.args, "patch_size", None) != 16
                or metadata.get("patch_size") != 16
                or self.args.lr_scheduler != "constant" or self.args.num_warmup != 0
                or getattr(self.args, "mixed_precision", "no") == "fp16"):
            raise ValueError("C-Diff requires P16, constant LR without warmup, and bf16 or no mixed precision")
        if saved is not None:
            if saved["variant"] != requested["variant"]:
                raise ValueError(
                    "Cannot change uncertainty loss/head variant on full resume; "
                    "initialize U-Know from the original perceptual checkpoint-40000 instead"
                )
            if saved["context"] != requested["context"]:
                raise ValueError(
                    f"C-Diff confidence context cannot change on full resume: {saved['context']} -> "
                    f"{requested['context']}. The saved confidence head and Adam state were trained "
                    "on different features; resume the original checkpoint-40000 without C-Diff "
                    "and add a fresh confidence head instead. No automatic migration is performed."
                )
            if (saved.get("head") == "linear_patch_variance_rgb"
                    and requested.get("head") == "frozen_rgb_projection_time_conv"):
                return self._validate_cdiff_head_replacement(checkpoint_path, saved, requested)
            if saved != requested:
                raise ValueError("C-Diff full resume must retain the confidence architecture, loss and optimizer recipe")
            for name in (*cdiff_checkpoint_files(metadata), *fixmod_joint_checkpoint_files(metadata)):
                path = Path(checkpoint_path) / name
                if not path.is_file() or path.stat().st_size == 0:
                    raise ValueError(f"Incomplete C-Diff checkpoint: missing {name}")
            return False
        if getattr(self.args, "resume_replace_cdiff_head", False):
            raise ValueError("Replacing a confidence head requires a saved linear U-Know head; use --resume-add-cdiff for a generator-only source")
        if not getattr(self.args, "resume_add_cdiff", False):
            raise ValueError("Adding C-Diff on full resume requires --resume-add-cdiff")
        wrapup_flags = {"resume_add_fixmod", "resume_constant_learning_rate", "resume_extend_training_horizon"}
        for name in ("resume_add_patchgan", "resume_disable_patchgan", "resume_add_fixmod",
                     "resume_add_pixelgen", "resume_add_mfs", "resume_add_peak",
                     "resume_one_step_finetuning", "resume_override_learning_rates",
                     "resume_constant_learning_rate", "resume_cosine_learning_rate",
                     "resume_override_timestep_sampling", "resume_override_perceptual_weighting",
                     "resume_extend_training_horizon"):
            if getattr(self.args, name, False) and not (wrapup and name in wrapup_flags):
                raise ValueError(f"Adding C-Diff preserves the source recipe; disable {name}")
        state_path = Path(checkpoint_path) / "training_state.json"
        if not state_path.is_file():
            raise ValueError("Adding C-Diff requires a complete training_state.json")
        state = json.loads(state_path.read_text())
        step = state.get("global_step")
        if type(step) is not int or step < 0:
            raise ValueError("Adding C-Diff requires a nonnegative checkpoint global_step")
        return True

    def _validate_cdiff_head_replacement(self, checkpoint_path, saved, requested):
        """Opt in to replacing only the auxiliary head and its Adam state.

        The old head is not registered at load_state. The generator, its Adam,
        scheduler, RNG and data cursor are restored before creating the Conv.
        """
        if not getattr(self.args, "resume_replace_cdiff_head", False):
            raise ValueError("Replacing the U-Know linear head requires --resume-replace-cdiff-head")
        if saved.get("format_version") != 2 or requested.get("format_version") != 3:
            raise ValueError("Confidence replacement only supports linear U-Know v2 to Conv U-Know v3")
        architecture = {"format_version", "head", "head_initialization", "projection_frozen",
                        "conv_layers", "kernel_size", "padding_mode", "timestep_conditioning",
                        "conv_hidden_channels", "initial_variance"}
        if ({k: v for k, v in saved.items() if k not in architecture}
                != {k: v for k, v in requested.items() if k not in architecture}):
            raise ValueError("Confidence head replacement preserves the loss, beta, context and optimizer recipe")
        for flag in ("resume_add_cdiff", "resume_add_patchgan", "resume_disable_patchgan",
                     "resume_add_fixmod", "resume_add_pixelgen", "resume_add_mfs", "resume_add_peak",
                     "resume_one_step_finetuning", "resume_override_learning_rates",
                     "resume_constant_learning_rate", "resume_cosine_learning_rate",
                     "resume_override_timestep_sampling", "resume_override_perceptual_weighting",
                     "resume_extend_training_horizon"):
            if getattr(self.args, flag, False):
                raise ValueError(f"Confidence head replacement preserves the source recipe; disable {flag}")
        checkpoint = Path(checkpoint_path)
        for name in ("model.safetensors", "optimizer.bin", "model_1.safetensors", "optimizer_1.bin",
                     "custom_checkpoint_0.pkl", "random_states_0.pkl", "training_state.json"):
            path = checkpoint / name
            if not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"Incomplete U-Know source checkpoint: missing {name}")
        step = json.loads((checkpoint / "training_state.json").read_text()).get("global_step")
        if type(step) is not int or step < 0:
            raise ValueError("Confidence head replacement requires a nonnegative source global_step")
        self.cdiff_head_transition = {
            "source_checkpoint": str(checkpoint.expanduser().resolve()), "global_step": step,
            "source_head": saved["head"], "target_head": requested["head"],
            "generator_optimizer_scheduler_rng_cursor": "restored",
            "previous_variance_head_and_optimizer": "not_loaded",
            "projection_initialization": "copy_restored_generator_rgb_projection_and_freeze",
        }
        return True

    def _prepare_cdiff(self):
        if self._cdiff_model_index() == 3:
            if (len(self.accelerator._models) != 3 or len(self.accelerator._optimizers) != 3):
                raise RuntimeError("Wrapup confidence must be registered after generator, SAR discriminator and FixMod")
        devices = []
        if self.accelerator.device.type == "cuda":
            index = self.accelerator.device.index
            devices = [torch.cuda.current_device() if index is None else index]
        model = self.accelerator.unwrap_model(self.model)
        with torch.random.fork_rng(devices=devices):
            if self._conv_variance_enabled():
                # A fixed copy of restored RGB weights still transmits input
                # gradients. The old variance projection is never copied here.
                head = FrozenRGBConvVarianceHead.from_prediction_projection(
                    model.prediction_head, patch_size=self.args.patch_size, channels=3,
                    hidden_channels=int(getattr(self.args, "cdiff_conv_hidden_channels", 32)),
                    initial_variance=float(getattr(self.args, "cdiff_conv_initial_variance", 0.05)),
                )
            elif self._uknow_enabled():
                # On the first stage transition this runs AFTER load_state, so
                # these are the mature EO x0 projection weights, not fresh G.
                head = PixelVarianceHead.from_prediction_projection(
                    model.prediction_head, patch_size=self.args.patch_size, channels=3,
                )
            else:
                head = SpatialConfidenceHead(
                    model.hidden_size,
                    min_confidence=float(getattr(self.args, "cdiff_min_confidence", 1.0e-3)),
                    max_confidence=float(getattr(self.args, "cdiff_max_confidence", 10.0)),
                    initial_confidence=float(getattr(self.args, "cdiff_initial_confidence", 1.0)),
                    detach_context=bool(getattr(self.args, "cdiff_detach_context", True)),
                )
            optimizer = torch.optim.AdamW(
                (p for p in head.parameters() if p.requires_grad),
                lr=self.args.learning_rate, weight_decay=self.args.weight_decay,
            )
            self.confidence_head, self.confidence_optimizer = self.accelerator.prepare(head, optimizer)
        self._cdiff_stats_sum = torch.zeros(8, device=self.accelerator.device, dtype=torch.float64)
        self._cdiff_stats_count = torch.zeros((), device=self.accelerator.device, dtype=torch.float64)
        self._cdiff_last_gradient_norm = None
        if self._uknow_enabled():
            if self._conv_variance_enabled():
                trainable = sum(p.numel() for p in head.parameters() if p.requires_grad)
                frozen = sum(p.numel() for p in head.parameters() if not p.requires_grad)
                self.accelerator.print(
                    f"U-Know Conv variance: {trainable:,} trainable Conv parameters; {frozen:,} frozen "
                    "copied RGB projection parameters; native RGB+t -> 3x Conv3 -> softplus. "
                    f"Initial variance={getattr(self.args, 'cdiff_conv_initial_variance', 0.05):g}; "
                    f"beta-NLL={self.args.cdiff_beta:g}, LR={self.args.learning_rate:g}. "
                    "Shared features remain differentiable; actual RGB output head stays trainable."
                )
                return
            self.accelerator.print(
                f"U-Know variance Linear: {sum(p.numel() for p in head.parameters()):,} parameters, "
                f"copied EO RGB projection; beta-NLL={self.args.cdiff_beta:g}, "
                f"constant LR={self.args.learning_rate:g}; full-resolution RGB variance; "
                "shared LayerNorm/AdaLN input without detach; joint G/head gradient clipping; "
                "variance does not alter inference RGB"
            )
            return
        self.accelerator.print(
            f"C-Diff confidence head: {sum(p.numel() for p in head.parameters()):,} parameters, "
            f"constant LR={self.args.learning_rate:g}; beta={getattr(self.args, 'cdiff_beta', 1.0):g}, "
            f"tau={getattr(self.args, 'cdiff_tau', 0.0):g}, reduction={getattr(self.args, 'cdiff_reduction', 'rms')}; "
            f"context={getattr(self.args, 'cdiff_context', 'final_eo_tokens')}; "
            "signed target-minus-prediction velocity residual; confidence does not alter inference RGB"
        )

    def _initialize_cdiff(self):
        self.confidence_head = None
        self.confidence_optimizer = None
        self._defer_cdiff = False
        if self.args.phase != "train" and getattr(self.args, "validation_uncertainty", False):
            self._load_cdiff_visualization_head()
            return
        if self.args.phase != "train" or not self._cdiff_enabled():
            return
        checkpoint = getattr(self.args, "resume_from_checkpoint", None)
        if not checkpoint:
            raise ValueError("C-Diff training requires a full --resume-from-checkpoint")
        metadata = json.loads((Path(checkpoint).expanduser() / MODEL_CONFIG_NAME).read_text())
        self._defer_cdiff = self._validate_cdiff_checkpoint(checkpoint, metadata, for_resume=True)
        if not self._defer_cdiff:
            self._prepare_cdiff()

    def _load_cdiff_visualization_head(self):
        """Load a saved diagnostic head without changing RGB inference or Adam."""
        from safetensors.torch import load_model

        contract = getattr(self, "_loaded_cdiff_contract", None)
        if contract is None:
            raise ValueError("Uncertainty visualization requires a checkpoint with a trained uncertainty head")
        self._validate_cdiff_contract(contract, model_index=contract.get("model_index", 1))
        checkpoint = Path(self.args.checkpoint).expanduser()
        head_path = checkpoint / f"model_{contract['model_index']}.safetensors"
        if not head_path.is_file():
            raise FileNotFoundError(f"Uncertainty visualization requires {head_path}; disable --validation-uncertainty for RGB-only evaluation")
        model = self.accelerator.unwrap_model(self.model)
        # Constructors initialize CPU parameters. Preserve the caller's RNG;
        # the saved head replaces every initial value before it is evaluated.
        with torch.random.fork_rng(devices=[]):
            if contract["variant"] == "uknow_beta_nll":
                cls = (FrozenRGBConvVarianceHead if contract["head"] == "frozen_rgb_projection_time_conv"
                       else PixelVarianceHead)
                extra = ({"hidden_channels": contract["conv_hidden_channels"],
                          "initial_variance": contract["initial_variance"]}
                         if cls is FrozenRGBConvVarianceHead else {})
                head = cls(
                    model.prediction_head.in_features, patch_size=self.args.patch_size,
                    channels=3, bias=model.prediction_head.bias is not None,
                    **extra,
                )
            else:
                head = SpatialConfidenceHead(
                    model.hidden_size, min_confidence=contract["min_confidence"],
                    max_confidence=contract["max_confidence"],
                    initial_confidence=contract["initial_confidence"],
                    detach_context=contract["detach_context"],
                )
            load_model(head, str(head_path), strict=True, device="cpu")
        self.confidence_head = head.to(self.accelerator.device).requires_grad_(False).eval()
        self.accelerator.print(f"Loaded uncertainty head for validation panels: {head_path}")

    def _validation_uncertainty_capture(self, sar_tokens):
        from reflow_uncertainty_validation import ConditionalUncertaintyCapture

        contract = self._cdiff_metadata()
        if self.confidence_head is None or contract is None:
            raise ValueError("Uncertainty visualization requires a trained confidence/variance head")
        return ConditionalUncertaintyCapture(
            self.model, self.accelerator.unwrap_model(self.confidence_head), sar_tokens,
            patch_size=self.args.patch_size, context_mode=contract["context"],
            num_inference_steps=self.args.num_inference_steps,
        )

    def _save_uncertainty_images(self, sar, generated, gt, index, record):
        from reflow_uncertainty_validation import save_uncertainty_batch

        contract = self._cdiff_metadata()
        return save_uncertainty_batch(
            Path(self.args.work_dir) / "reflow_pixel_results" / "uncertainty",
            sar, generated, gt, record,
            variant="uknow" if contract["variant"] == "uknow_beta_nll" else "cdiff",
            beta=contract["beta"],
            global_batch_index=index * self.accelerator.num_processes + self.accelerator.process_index,
            global_step=int(self.current_global_step), configured_guidance_scale=float(self.args.guidance_scale),
        )

    def _tensorboard_add_uncertainty_images(self, images, minmax_images=None):
        writer = getattr(self, "tensorboard_writer", None)
        if writer is None or not getattr(self.args, "tensorboard_log_images", True):
            return
        step = int(self.current_global_step)
        previous = getattr(self, "_last_tensorboard_uncertainty_step", None)
        if previous is not None and step - previous < int(getattr(self.args, "tensorboard_image_interval", 500)):
            return
        writer.add_images(
            "validation/sar__gt__generated__confidence__variance",
            images[:int(getattr(self.args, "tensorboard_max_images", 1))], step,
        )
        if minmax_images is not None:
            writer.add_images(
                "validation/sar__gt__generated__confidence__variance__minmax",
                minmax_images[:int(getattr(self.args, "tensorboard_max_images", 1))], step,
            )
        self._last_tensorboard_uncertainty_step = step

    def _resume(self, checkpoint_path):
        super()._resume(checkpoint_path)
        if not hasattr(self, "cdiff_head_transition"):
            saved = json.loads((Path(checkpoint_path) / MODEL_CONFIG_NAME).read_text())
            if "cdiff_head_transition" in saved:
                self.cdiff_head_transition = saved["cdiff_head_transition"]
        if getattr(self, "_defer_cdiff", False):
            self._prepare_cdiff()
            self._defer_cdiff = False
            self.accelerator.print(
                f"Confidence {'replaced' if hasattr(self, 'cdiff_head_transition') else 'added'} at step "
                f"{self.resume_global_step}; generator Adam, scheduler, RNG and cursor restored"
            )

    def _set_training_mode(self):
        super()._set_training_mode()
        if self._cdiff_enabled() and getattr(self, "confidence_head", None) is not None:
            self.confidence_head.train()

    def _cdiff_flow_loss(self, predicted_velocity, target_velocity, context, grid_size, *, timestep=None):
        if self.confidence_head is None or self.confidence_optimizer is None:
            raise RuntimeError("C-Diff confidence head was not prepared")
        if context is None:
            raise RuntimeError(
                f"C-Diff requires {getattr(self.args, 'cdiff_context', 'final_eo_tokens')} "
                "confidence context from the training forward"
            )
        if self._uknow_enabled():
            return self._uknow_flow_loss(predicted_velocity, target_velocity, context, grid_size, timestep=timestep)
        confidence = self.confidence_head(context, grid_size=grid_size, output_size=predicted_velocity.shape[-2:])
        unweighted = reflow_cdiff_literal_loss(
            predicted_velocity, target_velocity, confidence,
            beta=float(getattr(self.args, "cdiff_beta", 1.0)),
            tau=float(getattr(self.args, "cdiff_tau", 0.0)),
            reduction=getattr(self.args, "cdiff_reduction", "rms"),
            detach_multiplier=bool(getattr(self.args, "cdiff_detach_multiplier", False)),
        )
        weighted = float(getattr(self.args, "cdiff_loss_weight", 1.0)) * unweighted
        values = confidence.detach().float()
        stats = torch.stack((
            unweighted.detach(), weighted.detach(), values.mean(),
            values.std(unbiased=False), (values < 0.5).float().mean(),
            (values > 2.0).float().mean(),
            values.pow(float(getattr(self.args, "cdiff_beta", 1.0))).mean(),
            (predicted_velocity.detach().float() - target_velocity.detach().float()).square().mean(),
        ))
        count = int(predicted_velocity.shape[0])
        self._cdiff_stats_sum += stats.to(self._cdiff_stats_sum) * count
        self._cdiff_stats_count += count
        return weighted

    def _uknow_flow_loss(self, predicted_velocity, target_velocity, context, grid_size, *, timestep=None):
        options = {"timestep": timestep} if self._conv_variance_enabled() else {}
        variance = self.confidence_head(
            context, grid_size=grid_size, output_size=predicted_velocity.shape[-2:], **options,
        )
        beta = float(self.args.cdiff_beta)
        unweighted = uknow_beta_nll_loss(predicted_velocity, target_velocity, variance, beta=beta)
        weighted = float(getattr(self.args, "cdiff_loss_weight", 1.0)) * unweighted
        q = variance.detach().float()
        stats = torch.stack((
            unweighted.detach(), weighted.detach(), q.mean(), q.std(unbiased=False),
            q.rsqrt().mean(), q.pow(beta - 1).mean(), (q <= VARIANCE_EPS).float().mean(),
            (predicted_velocity.detach().float() - target_velocity.detach().float()).square().mean(),
        ))
        count = int(predicted_velocity.shape[0])
        self._cdiff_stats_sum += stats.to(self._cdiff_stats_sum) * count
        self._cdiff_stats_count += count
        return weighted

    def _clip_cdiff_gradients(self):
        """Clip G and variance together, as one joint network, for U-Know.

        The separate Adam object is only for restoring existing G checkpoints
        unchanged. Equal Adam settings and a single global clip give the same
        per-parameter update as putting the fresh head in another Adam group.
        """
        if not self._uknow_enabled():
            return self.accelerator.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)
        head_parameters = list(self.confidence_head.parameters())
        norms = [p.grad.detach().float().norm(2) for p in head_parameters if p.grad is not None]
        self._cdiff_last_gradient_norm = (
            torch.stack(norms).norm(2) if norms else torch.zeros((), device=self.accelerator.device)
        )
        return self.accelerator.clip_grad_norm_(
            [*self.model.parameters(), *head_parameters], self.args.max_grad_norm,
        )

    def _step_cdiff(self):
        if self.confidence_optimizer is None or not self.accelerator.sync_gradients:
            return
        if not getattr(self.optimizer, "step_was_skipped", False):
            if self.args.max_grad_norm > 0 and not self._uknow_enabled():
                norm = self.accelerator.clip_grad_norm_(self.confidence_head.parameters(), self.args.max_grad_norm)
                self._cdiff_last_gradient_norm = norm.detach()
            self.confidence_optimizer.step()
        self.confidence_optimizer.zero_grad(set_to_none=True)

    def _cdiff_log_scalars(self, *, reset=True):
        """All ranks call this together; return means since the previous log."""
        if getattr(self, "confidence_optimizer", None) is None:
            return {}
        sums = self.accelerator.reduce(self._cdiff_stats_sum, reduction="sum")
        count = self.accelerator.reduce(self._cdiff_stats_count, reduction="sum")
        names = (
            "train/uknow_beta_nll", "train/uknow_beta_nll_weighted", "train/uknow_variance_mean",
            "train/uknow_variance_std", "train/uknow_inverse_std_mean", "train/uknow_mean_gradient_weight",
            "train/uknow_variance_floor_fraction", "train/loss_flow_matching_mse",
        ) if self._uknow_enabled() else (
            "train/cdiff_unweighted", "train/cdiff_weighted", "train/cdiff_confidence_mean",
            "train/cdiff_confidence_std", "train/cdiff_confidence_below_0_5_fraction",
            "train/cdiff_confidence_above_2_fraction", "train/cdiff_multiplier_mean",
            "train/loss_flow_matching_mse",
        )
        scalars = {name: float(value) for name, value in zip(names, sums / count.clamp_min(1))}
        label = "variance" if self._uknow_enabled() else "confidence"
        scalars[f"optimizer/{label}_learning_rate"] = self.confidence_optimizer.param_groups[0]["lr"]
        if self._cdiff_last_gradient_norm is not None:
            norm = self.accelerator.reduce(self._cdiff_last_gradient_norm, reduction="mean")
            scalars[f"optimizer/{label}_gradient_norm_before_clip"] = float(norm)
        if reset:
            self._cdiff_stats_sum.zero_()
            self._cdiff_stats_count.zero_()
        return scalars
