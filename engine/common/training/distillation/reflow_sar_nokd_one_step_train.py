"""One-step adversarial continuation of the completed VAE-free SAR student.

Only the training time distribution and loss eligibility change. The native
student/discriminator, their Adam states, and their trainability are retained.
The completed progressive schedule is history, not an active curriculum.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from reflow_pixel_train import MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_sar_nokd_train import ReFlowSARNoKDTrainer

SOURCE_STEP = 90_000


class ReFlowSARNoKDOneStepTrainer(ReFlowSARNoKDTrainer):
    def __init__(self, args, data_loader):
        if getattr(args, "sar_nokd_progressive", False):
            raise ValueError("One-step continuation requires the progressive curriculum to be disabled")
        if args.phase == "train" and not args.resume_from_checkpoint:
            raise ValueError("One-step training requires a full native SAR student checkpoint")
        checkpoint = args.resume_from_checkpoint if args.phase == "train" else args.checkpoint
        if not checkpoint:
            raise ValueError("A saved SAR student checkpoint is required")
        path = Path(checkpoint).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        self._one_step_marker = copy.deepcopy(metadata.get("sar_nokd_one_step"))
        if self._one_step_marker is None:
            self._one_step_marker = {
                "format_version": 1,
                "source_global_step": SOURCE_STEP,
                "source_checkpoint": str(path),
                "source_progressive_schedule": copy.deepcopy(metadata.get("sar_nokd_progressive_schedule")),
            }
        super().__init__(args, data_loader)

    def _training_recipe(self):
        recipe = super()._training_recipe()
        recipe.pop("sar_nokd_progressive_schedule", None)
        recipe["sar_nokd_one_step"] = True
        return recipe

    def _model_metadata(self):
        metadata = super()._model_metadata()
        metadata.pop("sar_nokd_progressive_schedule", None)
        metadata.pop("patchgan_inactive_before_start", None)
        metadata.update(
            objective="one_step_flow_repa_pixelgen_sar_patchgan_no_kd",
            sar_nokd_one_step=copy.deepcopy(self._one_step_marker),
            training_timestep_fixed=0.0,
            patchgan_active_timestep_sampling="fixed_zero",
        )
        return metadata

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        from reflow_sar_nokd_launch import is_student_metadata
        from reflow_sar_nokd_one_step_launch import validate_checkpoint_metadata

        checkpoint = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((checkpoint / MODEL_CONFIG_NAME).read_text())
        if not is_student_metadata(metadata):
            raise ValueError("One-step continuation requires a no-KD SAR pixel student")
        if metadata.get("reflow_backbone_config") != self.accelerator.unwrap_model(self.model).backbone_config():
            raise ValueError("No-KD one-step student architecture differs from the checkpoint")
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if for_resume:
            state = json.loads((checkpoint / TRAINING_STATE_NAME).read_text())
            validate_checkpoint_metadata(self.args, metadata, state)
            current = self._model_metadata()
            for name in ("training_input_contract", "configured_test_input_contract", "pixelgen_teacher_provenance"):
                if metadata.get(name) != current.get(name):
                    raise ValueError(f"Preserve saved no-KD one-step {name}")
        elif not metadata.get("sar_nokd_one_step"):
            raise ValueError("Use a one-step SAR student checkpoint for this inference entry")
        return metadata

    def _resume(self, checkpoint_path):
        # The parent takes its native branch because resume_from_checkpoint is
        # mandatory. No Stage3 conversion or bottleneck reinitialization occurs.
        super()._resume(checkpoint_path)
        self.accelerator.print(
            f"No-KD SAR one-step resume {self.resume_global_step}->{self.args.num_iter}: "
            "native G/D weights, Adam moments, scheduler and RNG restored; t=0 pure noise; "
            "FM + REPA + LPIPS/DINO + SAR PatchGAN, VAPA factor 1; "
            "EO input/towers frozen; validation Euler one-step with CFG=1."
        )

    def _training_extra_log_scalars(self, global_step):
        return {
            **super()._training_extra_log_scalars(global_step),
            "train/sar_one_step_finetuning": 1,
            "train/sar_one_step_update": global_step - SOURCE_STEP,
        }

    @property
    def model_summary(self):
        return "One-step (t=0): " + super().model_summary
