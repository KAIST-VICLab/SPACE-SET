"""Joint output-space FixMod training without changing the denoising flow.

G/D optimizers retain their original parameter groups and numbered files. A
small third optimizer is appended for FixMod after an initial full-state resume.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from reflow_fixmod import TinyEOFixMod, TinyEOResidualUNet, FIXMOD_CONFIG_NAME, FIXMOD_WEIGHTS_NAME
from reflow_checkpoint_storage import fixmod_joint_checkpoint_files
from reflow_wrapup import validate_wrapup_checkpoint

MODEL_CONFIG = "reflow_pixel_model_config.json"


class ReFlowJointFixModMixin:
    def _joint_fixmod_enabled(self):
        return bool(getattr(self.args, "fixmod_joint", False))

    def _joint_fixmod_metadata(self):
        if not self._joint_fixmod_enabled():
            return getattr(self, "_loaded_joint_fixmod_contract", None)
        index = 2 if float(getattr(self.args, "patchgan_loss_weight", 0)) > 0 else 1
        metadata = {
            "enabled": True, "format_version": 1,
            "width": int(getattr(self.args, "fixmod_width", 32)),
            "num_blocks": int(getattr(self.args, "fixmod_blocks", 4)),
            "model_index": index, "optimizer_index": index,
            "learning_rate": float(self.args.learning_rate),
            "weight_decay": float(self.args.weight_decay),
            "training_application": "output_losses_after_x0",
            "inference_application": "once_after_complete_sampler",
        }
        architecture = getattr(self.args, "fixmod_architecture", "residual_cnn")
        if architecture == "residual_unet":
            metadata.update(format_version=2, architecture="residual_unet")
        elif architecture != "residual_cnn":
            raise ValueError(f"Unsupported joint FixMod architecture: {architecture}")
        return metadata

    def _validate_joint_fixmod_checkpoint(self, checkpoint_path, metadata, *, for_resume=False):
        adding_wrapup = validate_wrapup_checkpoint(self.args, checkpoint_path, metadata, for_resume=for_resume)
        saved = metadata.get("fixmod_joint")
        enabled = bool(saved and isinstance(saved, dict) and saved.get("enabled"))
        if saved is not None:
            files = fixmod_joint_checkpoint_files(metadata)
            if enabled:
                required = files if for_resume else (FIXMOD_CONFIG_NAME, FIXMOD_WEIGHTS_NAME)
                for name in required:
                    if not (Path(checkpoint_path) / name).is_file():
                        raise ValueError(f"Joint FixMod checkpoint is incomplete: missing {name}")
                with torch.random.fork_rng(devices=[]):
                    exported = TinyEOFixMod.from_pretrained(checkpoint_path)
                if (exported.width != saved["width"] or exported.num_blocks != saved["num_blocks"]
                        or exported.checkpoint_metadata.get("joint_training") != saved
                        or isinstance(exported, TinyEOResidualUNet) != (saved.get("architecture") == "residual_unet")):
                    raise ValueError("Joint FixMod export does not match generator checkpoint metadata")
        if not for_resume:
            if enabled and getattr(self.args, "fixmod_checkpoint", None):
                requested = Path(self.args.fixmod_checkpoint).expanduser().resolve()
                if requested != Path(checkpoint_path).expanduser().resolve():
                    raise ValueError("A joint checkpoint already includes FixMod; do not attach a different --fixmod-checkpoint")
            return False
        current = self._joint_fixmod_enabled()
        if enabled and not current:
            raise ValueError("Resuming a joint FixMod checkpoint requires --fixmod-joint")
        if current and enabled:
            if saved != self._joint_fixmod_metadata():
                raise ValueError("Joint FixMod resume architecture/optimizer/application differs from the checkpoint")
            return False
        if not current:
            return False
        if not getattr(self.args, "resume_add_fixmod", False):
            raise ValueError("Adding FixMod on full resume requires --resume-add-fixmod")
        if getattr(self.args, "phase", None) != "train" or not getattr(self.args, "resume_from_checkpoint", None):
            raise ValueError("Adding joint FixMod requires a full training resume")
        for name in ("freeze_sar_branch", "freeze_backbone", "inference_sampler", "num_inference_steps",
                     "guidance_scale", "guidance_interval_min", "guidance_interval_max", "sway_sampling_coef"):
            if name in metadata and metadata[name] != getattr(self.args, name, metadata[name]):
                raise ValueError(f"Joint FixMod addition must preserve {name}")
        # This transition adds only F. Existing objectives and schedulers are
        # checked by the normal VAE validator; do not stack other transitions.
        for name in ("resume_add_patchgan", "resume_disable_patchgan", "resume_add_pixelgen",
                     "resume_add_mfs", "resume_add_peak", "resume_one_step_finetuning",
                     "resume_override_learning_rates", "resume_constant_learning_rate",
                     "resume_cosine_learning_rate", "resume_override_timestep_sampling",
                     "resume_override_perceptual_weighting", "resume_extend_training_horizon"):
            if adding_wrapup and name in ("resume_constant_learning_rate", "resume_extend_training_horizon"):
                continue
            if getattr(self.args, name, False):
                raise ValueError(f"Joint FixMod addition preserves existing settings; disable {name}")
        return True

    def _prepare_joint_fixmod(self):
        # New module initialization and Accelerate preparation must preserve the
        # restored G/D RNG stream, including CUDA, before the next training batch.
        devices = []
        if self.accelerator.device.type == "cuda":
            index = self.accelerator.device.index
            devices = [torch.cuda.current_device() if index is None else index]
        with torch.random.fork_rng(devices=devices):
            model_class = TinyEOResidualUNet if getattr(self.args, "fixmod_architecture", "residual_cnn") == "residual_unet" else TinyEOFixMod
            model = model_class(
                width=int(getattr(self.args, "fixmod_width", 32)),
                num_blocks=int(getattr(self.args, "fixmod_blocks", 4)),
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=self.args.learning_rate,
                                           weight_decay=self.args.weight_decay)
            self.fixmod, self.fixmod_optimizer = self.accelerator.prepare(model, optimizer)
        self._fixmod_window_selected = torch.zeros((), device=self.accelerator.device)
        self._fixmod_last_stats = {}
        self.accelerator.print(
            f"Joint {type(model).__name__}: {sum(p.numel() for p in model.parameters()):,} parameters, "
            f"constant LR={self.args.learning_rate:g}; FM uses raw x0, output losses use corrected x0"
        )

    def _initialize_fixmod(self):
        self.fixmod_optimizer = None
        if self.args.phase == "train" and self._joint_fixmod_enabled():
            if self.args.lr_scheduler != "constant" or self.args.num_warmup != 0:
                raise ValueError("Joint FixMod currently requires constant LR without warmup")
            if getattr(self.args, "use_ema", False) or getattr(self.args, "eo_patch_adaptation", False):
                raise ValueError("Joint FixMod currently supports the existing non-EMA P16 recipe")
            if getattr(self.args, "mixed_precision", "no") == "fp16":
                raise ValueError("Joint FixMod supports bf16 or no mixed precision")
            checkpoint = getattr(self.args, "resume_from_checkpoint", None)
            if not checkpoint:
                raise ValueError("Joint FixMod requires --resume-from-checkpoint")
            metadata = json.loads((Path(checkpoint) / MODEL_CONFIG).read_text())
            self._defer_joint_fixmod = self._validate_joint_fixmod_checkpoint(checkpoint, metadata, for_resume=True)
            if not self._defer_joint_fixmod:
                self._prepare_joint_fixmod()
            return
        if self.args.phase == "test" and getattr(self.args, "checkpoint", None):
            source = Path(self.args.checkpoint).expanduser()
            metadata = json.loads((source / MODEL_CONFIG).read_text())
            contract = metadata.get("fixmod_joint")
            if contract and contract.get("enabled"):
                self._validate_joint_fixmod_checkpoint(source, metadata)
                self._loaded_joint_fixmod_contract = contract
                self.args.fixmod_checkpoint = str(source)
        super()._initialize_fixmod()

    def _resume(self, checkpoint_path):
        super()._resume(checkpoint_path)
        if getattr(self, "_defer_joint_fixmod", False):
            self._prepare_joint_fixmod()
            self._defer_joint_fixmod = False
        elif self._joint_fixmod_enabled():
            # Accelerate and the portable inference export must describe the
            # same postprocessor, not independently valid mixed snapshots.
            devices = []
            with torch.random.fork_rng(devices=devices):
                exported = TinyEOFixMod.from_pretrained(checkpoint_path)
            actual = self.accelerator.unwrap_model(self.fixmod).state_dict()
            if any(not torch.equal(value.detach().cpu(), exported.state_dict()[key]) for key, value in actual.items()):
                raise ValueError("Joint FixMod Accelerate state and inference export differ")

    def _set_training_mode(self):
        super()._set_training_mode()
        if self._joint_fixmod_enabled() and self.fixmod is not None:
            self.fixmod.train()

    def _joint_fixmod_training_prediction(self, prediction, flow_t, global_step):
        if not self._joint_fixmod_enabled():
            return prediction
        if self.fixmod is None or self.fixmod_optimizer is None:
            raise RuntimeError("Joint FixMod was not prepared")
        # Full differentiable graph through F into G. There is deliberately no
        # detach or inference @no_grad here. Accelerate retains the run's AMP.
        fixed = self.fixmod(prediction.float())
        selected = torch.zeros_like(flow_t, dtype=torch.bool)
        if float(getattr(self.args, "dists_loss_weight", 0)) > 0:
            selected |= True
        if (self._pixelgen_enabled() and global_step >= int(getattr(self.args, "pixelgen_start_step", 0))):
            selected |= flow_t >= float(getattr(self.args, "pixelgen_t_min", 0.3))
        for prefix, gate in (("patchgan", "clean_t_min"), ("mfs", "t_min"), ("peak", "t_min")):
            if (float(getattr(self.args, f"{prefix}_loss_weight", 0)) > 0
                    and global_step >= int(getattr(self.args, f"{prefix}_start_step", 0))):
                selected |= flow_t >= float(getattr(self.args, f"{prefix}_{gate}", 0.3))
        self._fixmod_window_selected += selected.sum().detach()
        self._fixmod_last_stats = {
            "train/fixmod_correction_abs_mean_last_microbatch": float((fixed.detach() - prediction.detach()).abs().mean()),
            "train/fixmod_selected_fraction_last_microbatch": float(selected.float().mean()),
        }
        return fixed

    def _step_joint_fixmod(self):
        if not self._joint_fixmod_enabled() or not self.accelerator.sync_gradients:
            return
        count = self.accelerator.reduce(self._fixmod_window_selected, reduction="sum")
        if count.item() > 0 and not getattr(self.optimizer, "step_was_skipped", False):
            norm = None
            if self.args.max_grad_norm > 0:
                norm = self.accelerator.clip_grad_norm_(self.fixmod.parameters(), self.args.max_grad_norm)
            self.fixmod_optimizer.step()
            if norm is not None:
                self._fixmod_last_stats["optimizer/fixmod_gradient_norm_before_clip"] = float(norm)
        # Entirely ineligible windows cannot move F through Adam momentum/decay.
        self.fixmod_optimizer.zero_grad(set_to_none=True)
        self._fixmod_window_selected.zero_()

    def _write_model_config(self, directory=None, *, weights_variant=None):
        super()._write_model_config(directory, weights_variant=weights_variant)
        if (not self._joint_fixmod_enabled() or self.args.phase != "train"
                or self.fixmod is None or not self.accelerator.is_main_process):
            return
        destination = Path(directory or self.args.work_dir)
        source_config = destination / MODEL_CONFIG
        model = self.accelerator.unwrap_model(self.fixmod)
        model.save_pretrained(destination, metadata={
            "joint_training": self._joint_fixmod_metadata(),
            "source_checkpoint": str(destination.resolve()),
            "source_model_config_sha256": hashlib.sha256(source_config.read_bytes()).hexdigest(),
            "source_weights_variant": "raw",
            "sampling": {
                "sampler": self.args.inference_sampler,
                **{key: getattr(self.args, key, None) for key in (
                    "num_inference_steps", "gamma", "flow_timestep_eps", "flow_time_convention",
                    "guidance_scale", "guidance_interval_min", "guidance_interval_max", "sway_sampling_coef",
                )},
            },
        })
