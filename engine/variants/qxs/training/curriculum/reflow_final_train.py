"""Final EO -> SAR -> one-step curriculum, sharing the established training loop.

Separate processes at 60K and 90K rebuild DDP for SAR replacement and full
generator fine-tuning. Both transitions preserve trained optimizer state and
the data-loader cursor.
"""
from __future__ import annotations

import copy
import json
import math
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, load_model

from reflow_dino_gan_pixrestore import (
    PixRestoreDinoMultiLayerDiscriminator, pixrestore_generator_loss,
    pixrestore_generator_loss_per_sample,
    pixrestore_discriminator_loss, REAL_TARGET, GENERATOR_TARGET, FAKE_TARGET,
    SN_POWER_ITERATIONS, SN_EPS,
)
from reflow_final_dino import FinalMultilayerPerceptualLoss
from reflow_final_schedule import (
    BOUNDARIES, STAGE_NAMES, MIXED_T0_PROBABILITY, CONTRACT_VERSION,
    DINO_GAN_PROFILE, ONE_STEP_LOSS_WEIGHTS, compatible_contract, stage_at,
)
from reflow_pixel_train import (MODEL_CONFIG_NAME, TRAINING_STATE_NAME,
                                ReFlowPixelTrainer, clean_side_selection_probability)
from reflow_pixrestore_cosine import PixRestoreCosineLR
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_sar_distill_model import pack_sar_condition
from reflow_sar_nokd_model import ReFlowSARNoKDStudent
from reflow_sar_nokd_one_step_full_model import ReFlowSARNoKDOneStepFullStudent
from reflow_sar_nokd_one_step_full_train import (
    migrate_eo_unfreeze_optimizer, expand_eo_unfreeze_scheduler,
)
from reflow_sar_nokd_train import RawSARCarrier, migrate_stage3_optimizer
from reflow_vae_pixel_train import ReFlowVAEPixelTrainer
from wavelet_loss import velocity_aware_timestep_weights


# Immutable across native resumes AND the EO -> SAR conversion. Runtime gates
# below are derived from the absolute update, never from mutable YAML defaults.
RECIPE_KEYS = (
    "seed", "learning_rate", "backbone_lr_scale", "sar_branch_lr_scale", "weight_decay",
    "max_grad_norm", "mixed_precision", "gamma", "flow_timestep_eps", "flow_time_convention",
    "logit_normal_mean", "logit_normal_std", "condition_drop_prob",
    "repa_loss_weight", "repa_block", "repa_dim", "repa_model_name_or_path", "repa_revision",
    "repa_input_size", "repa_time_gamma", "repa_timestep_weighting", "repa_teacher_dtype",
    "reflow_model_name_or_path", "reflow_revision", "reflow_subfolder",
    "sar_vae_model_name_or_path", "sar_vae_revision", "sar_vae_subfolder", "sar_vae_dtype",
    "patch_size", "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim", "opt_token_dim",
    "pixelgen_lpips_weight", "pixelgen_dino_weight", "pixelgen_dino_model_name_or_path",
    "pixelgen_dino_revision", "pixelgen_time_gamma", "pixelgen_warmup_steps", "perceptual_time_eps",
    "patchgan_loss_weight", "patchgan_learning_rate", "patchgan_weight_decay",
    "patchgan_max_grad_norm", "patchgan_warmup_steps", "cosine_min_ratio",
    "dino_layers", "dino_hidden_dim", "dino_feature_dim", "use_ema",
    "inference_sampler", "guidance_interval_min", "guidance_interval_max", "sway_sampling_coef",
    "sar_vae_input_size", "repa_microbatch_size", "pixelgen_microbatch_size",
    "pixelgen_feature_checkpointing", "gradient_checkpointing", "pixel_detailer",
    "train_feeder", "train_feeder_args", "test_feeder", "test_feeder_args",
)


class FinalCurriculumMixin:
    def __init__(self, args, data_loader):
        args.pixel_detailer = getattr(args, "pixel_detailer", False)
        if type(args.pixel_detailer) is not bool:
            raise TypeError("pixel_detailer must be a boolean")
        if args.pixel_detailer:
            from reflow_detailer_model import DetailerEOModel, DetailerSARModel, DetailerFullModel
            self.MODEL_CLASS = {"eo": DetailerEOModel, "sar": DetailerSARModel,
                                "full": DetailerFullModel}[args.final_phase]
        args.val_distribution_metrics = True
        args.resume_target_num_processes = getattr(args, "final_num_processes", 1)
        self._final_recipe = {key: copy.deepcopy(getattr(args, key, None)) for key in RECIPE_KEYS}
        self._final_contract = self._build_final_contract()
        self._active_final_stage = None
        self._best_dists_by_stage = {}
        self.optimizer_migration = None
        initial_conversion = bool(
            args.phase == "train" and getattr(args, "final_source_checkpoint", None)
            and not args.resume_from_checkpoint)
        self._initial_sar_conversion = initial_conversion and args.final_phase == "sar"
        self._initial_full_conversion = initial_conversion and args.final_phase == "full"
        if initial_conversion:
            args.resume_from_checkpoint = str(Path(args.final_source_checkpoint).resolve())
        # Keep the immutable base recipe identical across EO/SAR/full, while
        # constructing full-phase losses and initial metadata with their actual weights.
        if args.final_phase == "full":
            for name, value in self._full_loss_weights().items():
                setattr(args, name, value)
        super().__init__(args, data_loader)
        if args.phase == "train":
            if self.lr_scheduler.last_epoch != self.resume_global_step:
                raise ValueError("Saved scheduler and global update counters differ")
            self.lr_scheduler.bind_optimizers(
                self.discriminator_optimizer,
                [group["lr"] for group in self._optimizer_parameter_groups()],
            )
            self.current_step_in_epoch = self.resume_step_in_epoch
            self._restore_dists_records()
            self._apply_stage(self.resume_global_step)
        elif args.checkpoint:
            state = json.loads((Path(args.checkpoint) / TRAINING_STATE_NAME).read_text())
            self.resume_global_step = int(state["global_step"])
            self.current_global_step = self.resume_global_step

    def _full_loss_weights(self):
        return ONE_STEP_LOSS_WEIGHTS

    def _build_final_contract(self):
        return {
            "version": CONTRACT_VERSION, "boundaries": list(BOUNDARIES), "stages": list(STAGE_NAMES),
            "dino_gan_profile": DINO_GAN_PROFILE,
            "one_step_loss_weights": copy.deepcopy(self._full_loss_weights()),
            "full_finetune_start_step": 90000,
            "mixed_t0_probability": MIXED_T0_PROBABILITY, "cosine_start_step": 100000,
            "cosine_end_step": 150000, "recipe": self._final_recipe,
        }

    def _compatible_final_contract(self, saved, expected, *, phase, global_step):
        return compatible_contract(saved, expected, phase=phase, global_step=global_step)

    def _build_lr_scheduler(self):
        return PixRestoreCosineLR(
            self.optimizer, start_step=100000, end_step=150000,
            min_ratio=self.args.cosine_min_ratio,
            discriminator_base_lrs=[self.args.patchgan_learning_rate],
        )

    def _should_defer_patchgan_preparation(self):
        # D is registered from the start, but has no forward/Adam step in stage1/2.
        return False

    def _build_patchgan_discriminator(self):
        # Isolate head initialization from the stage1 generator RNG stream.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.args.seed + 401)
            return PixRestoreDinoMultiLayerDiscriminator(
                feature_dim=self.args.dino_feature_dim, layer_indices=self.args.dino_layers,
                hidden_dim=self.args.dino_hidden_dim,
            )

    def _discriminator_optimizer_parameter_groups(self):
        return self.accelerator.unwrap_model(self.discriminator).optimizer_parameter_groups(
            learning_rate=self.args.patchgan_learning_rate,
            weight_decay=self.args.patchgan_weight_decay,
        )

    def _configure_pixelgen_loss(self, network):
        wrapped = FinalMultilayerPerceptualLoss(network, self.args.dino_layers)
        if wrapped.features.feature_dim != self.args.dino_feature_dim:
            raise ValueError("DINO teacher and projection-head dimensions differ")
        return wrapped.to(self.accelerator.device).eval()

    def _patchgan_uses_condition(self):
        return False

    def _patchgan_generator_loss(self, fake_logits):
        return pixrestore_generator_loss(fake_logits)

    def _patchgan_generator_terms(self, fake_logits, timesteps, input_rows):
        gamma = getattr(self.args, "ept_gan_time_gamma", 0.0)
        if gamma == 0.0:
            return super()._patchgan_generator_terms(fake_logits, timesteps, input_rows)
        per_sample = pixrestore_generator_loss_per_sample(fake_logits)
        weights = velocity_aware_timestep_weights(
            timesteps[input_rows], gamma=gamma, eps=self.args.perceptual_time_eps,
            validate_values=False,
        )
        return per_sample.mean(), (per_sample * weights).mean()

    def _patchgan_discriminator_loss(self, real_logits, fake_logits):
        return pixrestore_discriminator_loss(real_logits, fake_logits)

    def _patchgan_discriminator_loss_weight(self, global_step):
        return 1.0

    def _patchgan_training_inputs(self, real, fake, sar):
        features = self.pixelgen_loss_fn.features
        return features.encode_target(real.detach()), features.extract(fake), sar

    def _apply_stage(self, completed_steps):
        stage = stage_at(completed_steps)
        if self._active_final_stage == stage["name"]:
            return stage
        self._active_final_stage = stage["name"]
        weights = self._full_loss_weights() if completed_steps >= 90000 else self._final_recipe
        for name in ONE_STEP_LOSS_WEIGHTS:
            setattr(self.args, name, weights[name])
        self.args.force_zero_t_ratio = stage["zero_probability"]
        self.args.pixelgen_t_min = self.args.patchgan_clean_t_min = stage["clean_t_min"]
        self.args.pixelgen_start_step = stage["pixelgen_start"]
        self.args.patchgan_start_step = stage["gan_start"]
        self.args.num_inference_steps = stage["inference_steps"]
        # CFG is unnecessary at t=0; condition dropout retains the established
        # recipe, and all other losses remain enabled throughout fine-tuning.
        self.args.guidance_scale = 1.0 if stage["inference_steps"] == 1 else 2.5
        self.patchgan_clean_selection_probability = clean_side_selection_probability(
            sampling=stage["sampling"], clean_t_min=stage["clean_t_min"],
            terminal_eps=self.args.flow_timestep_eps,
            logit_mean=self.args.logit_normal_mean, logit_std=self.args.logit_normal_std,
            force_zero_t_ratio=stage["zero_probability"],
            flow_time_convention=self.args.flow_time_convention,
        )
        self.accelerator.print(
            f"Final curriculum {stage['name']}: {stage['start']}->{stage['end']}; "
            f"t={stage['sampling']}, P(t=0)={stage['zero_probability']:g}; "
            f"multilayer DINO={stage['perceptual']}, frozen DINO GAN={stage['gan']}; "
            f"G weights FM=1 REPA={self.args.repa_loss_weight:g} "
            f"LPIPS={self.args.pixelgen_lpips_weight:g} DINO={self.args.pixelgen_dino_weight:g} "
            f"GAN={self.args.patchgan_loss_weight:g}"
        )
        return stage

    def _training_timestep_sampling(self, global_step):
        return self._apply_stage(global_step)["sampling"]

    def _training_patchgan_loss_weight(self, global_step):
        if not stage_at(global_step)["gan"]:
            return 0.0
        weights = self._full_loss_weights() if global_step >= 90000 else self._final_recipe
        return weights["patchgan_loss_weight"]

    def _pixelgen_loss(self, prediction, target, timesteps, global_step):
        if not self._apply_stage(global_step)["perceptual"]:
            zero = prediction.float().sum() * 0.0
            return dict.fromkeys(("lpips", "dino", "weighted_lpips", "weighted_dino",
                                  "selected_fraction", "warmup"), zero)
        return super()._pixelgen_loss(prediction, target, timesteps, global_step)

    def _training_extra_log_scalars(self, global_step):
        stage = stage_at(max(0, global_step - 1))
        return {
            "train/final_stage": stage["index"] + 1,
            "train/full_generator_finetuning": int(self.args.final_phase == "full"),
            "train/final_stage_updates": global_step - stage["start"],
            "train/force_zero_t_probability": stage["zero_probability"],
            "train/cosine_factor": self.lr_scheduler.factor(self.lr_scheduler.last_epoch),
        }

    def train(self, train_log, global_step, epoch):
        # Return at stage endpoints so main evaluates before resuming the exact
        # same epoch at current_step_in_epoch. Scheduler horizon stays fixed.
        low, phase_end = {"eo": (0, 60000), "sar": (60000, 90000), "full": (90000, 150000)}[self.args.final_phase]
        if not low <= global_step < phase_end:
            raise ValueError(f"Update {global_step} is outside the {self.args.final_phase} training phase")
        endpoint = self.args.num_iter
        self.args.num_iter = min(endpoint, phase_end, stage_at(global_step)["end"])
        try:
            return super().train(train_log, global_step, epoch)
        finally:
            self.args.num_iter = endpoint

    @property
    def patchgan_summary(self):
        return (f"\nFrozen DINO {self.args.dino_layers}; trainable per-layer "
                f"LayerNorm/SN Linear({self.args.dino_feature_dim},{self.args.dino_hidden_dim})/"
                "LeakyReLU(0.2)/SN Linear(1); layer-summed BCE, real/G=0.8 fake=0; "
                "head weights, SN buffers and Adam retained across EO/SAR/full")

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return f"Final {self.args.final_phase} curriculum: {trainable / 1e6:.2f}M trainable G parameters" + self.patchgan_summary

    def _training_recipe(self):
        return copy.deepcopy(self._final_contract)

    def _patchgan_metadata(self):
        return {
            "patchgan_discriminator_type": "dino_multilayer",
            "patchgan_loss_weight": self.args.patchgan_loss_weight,
            "patchgan_teacher_frozen": True,
            "patchgan_layers": list(self.args.dino_layers),
            "patchgan_hidden_dim": self.args.dino_hidden_dim,
            "patchgan_loss_type": "binary_cross_entropy_with_logits_soft_real_and_generator_targets",
            "patchgan_classifier": "per_layer_layernorm_spectralnorm_linear_leakyrelu02_spectralnorm_linear",
            "patchgan_layer_reduction": "sum_of_per_layer_bce_with_logits_losses",
            "patchgan_condition_source": None,
            "pixrestore_real_target": REAL_TARGET,
            "pixrestore_generator_target": GENERATOR_TARGET,
            "pixrestore_fake_target": FAKE_TARGET,
            "pixrestore_generator_loss_weight": self.args.patchgan_loss_weight,
            "pixrestore_discriminator_loss_weight": 1.0,
            "pixrestore_discriminator_terms": "sum_real_and_fake_no_half_average",
            "pixrestore_head_spectral_norm": True,
            "pixrestore_head_activation": "leaky_relu",
            "pixrestore_head_negative_slope": 0.2,
            "pixrestore_sn_power_iterations": SN_POWER_ITERATIONS,
            "pixrestore_sn_eps": SN_EPS,
            "pixrestore_sn_training_buffer_policy": "power_iteration_on_D_and_frozen_parameter_G_forwards",
            "patchgan_state_policy": "preserve_heads_sn_buffers_and_adam_across_eo_sar_full",
            "patchgan_timestep_gates": "final_curriculum_boundaries",
        }

    def _model_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        return {
            "architecture": type(model).__name__, "architecture_revision": f"final_curriculum_v{CONTRACT_VERSION}",
            "final_phase": self.args.final_phase, "final_curriculum": copy.deepcopy(self._final_contract),
            "training_recipe": self._training_recipe(), "reflow_backbone_config": model.backbone_config(),
            "prediction_type": "x0", "objective": "fm_repa_then_multilayer_dino_then_frozen_dino_projection_gan",
            "reflow_model_name_or_path": self.args.reflow_model_name_or_path,
            "reflow_revision": self.args.reflow_revision, "reflow_subfolder": self.args.reflow_subfolder,
            "eo_vae": None, "sar_vae": "frozen_encoder" if self.args.final_phase == "eo" else None,
            "sar_encoder_provenance": self.sarmae_encoder.provenance(),
            "freeze_eo_branch": self.args.final_phase == "sar",
            "full_generator_finetuning": self.args.final_phase == "full",
            "freeze_sar_branch": self.args.final_phase == "eo",
            "pixel_detailer": self.args.pixel_detailer,
            "raw_sar_detailer_trainable": self.args.pixel_detailer,
            "detailer_initialization": "joint_from_step_zero" if self.args.pixel_detailer else None,
            "training_input_contract": self._input_contract("train"),
            "configured_test_input_contract": self._input_contract("test"),
            "stage_initialization_checkpoint": self.stage_initialization_checkpoint,
            "stage_initialization_weights": "raw", "optimizer_migration": self.optimizer_migration,
            **self._ema_metadata(), **self._flow_time_metadata(),
            **self._pixelgen_metadata(), **self._patchgan_metadata(), **self._inference_metadata(),
            "guidance_scale": self.args.guidance_scale,
        }

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path)
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        expected_phase = ("eo" if self._initial_sar_conversion else
                          "sar" if self._initial_full_conversion else self.args.final_phase)
        if metadata.get("final_phase") != expected_phase:
            raise ValueError(f"Expected a final-curriculum {expected_phase} checkpoint")
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        if not self._compatible_final_contract(metadata.get("final_curriculum"), self._final_contract,
                                   phase=expected_phase, global_step=state["global_step"]):
            raise ValueError("Checkpoint curriculum or immutable training recipe differs; require native PixRestore GAN curriculum v3")
        saved_detailer = metadata.get("reflow_backbone_config", {}).get("pixel_detailer")
        current_detailer = self.accelerator.unwrap_model(self.model).backbone_config().get("pixel_detailer")
        if saved_detailer != current_detailer:
            raise ValueError("Checkpoint pixel detailer architecture differs")
        if not self._initial_sar_conversion:
            saved = copy.deepcopy(metadata.get("reflow_backbone_config", {}))
            current = copy.deepcopy(self.accelerator.unwrap_model(self.model).backbone_config())
            if self._initial_full_conversion:
                # Full tuning changes trainability only, with identical tensors.
                for key in ("student_trainability", "training_policy", "sar_optimizer_group_policy",
                            "trainable_components", "frozen_components"):
                    saved.pop(key, None)
                    current.pop(key, None)
            if saved != current:
                raise ValueError("Checkpoint generator architecture differs")
        if for_resume:
            step = state["global_step"]
            if self._initial_sar_conversion and step != 60000:
                raise ValueError("SAR VAE removal requires the completed new EO 60000 checkpoint")
            if self._initial_full_conversion and step != 90000:
                raise ValueError("Full one-step tuning requires the completed SAR 90000 checkpoint")
            low, high = {"eo": (0, 60000), "sar": (60000, 90000), "full": (90000, 150000)}[expected_phase]
            if not low <= step <= high:
                raise ValueError("Checkpoint update is outside the requested phase")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if topology_transition is not None:
            raise ValueError("Preserve process count, batch and accumulation on curriculum resume")
        path = Path(checkpoint_path)
        if self._initial_sar_conversion:
            model = self.accelerator.unwrap_model(self.model)
            # Copies every trained EO pixel-adapter tensor to the independent
            # SAR adapter; new SAR parameters begin their own Adam history.
            model.load_stage3_state_dict(load_file(str(path / "model.safetensors"), device="cpu"))
            self.optimizer_migration = migrate_stage3_optimizer(
                torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True),
                self.optimizer, model, source_repa=self.args.repa_loss_weight > 0,
            )
            load_model(self.accelerator.unwrap_model(self.discriminator),
                       str(path / "model_1.safetensors"), strict=True, device="cpu")
            self.discriminator_optimizer.load_state_dict(torch.load(
                path / "optimizer_1.bin", map_location="cpu", weights_only=True))
            scheduler_state = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
            rates = [g["lr"] for g in self.optimizer.param_groups]
            scheduler_state.update(base_lrs=rates, _last_lr=rates, lr_lambdas=[None] * len(rates))
            self.lr_scheduler.load_state_dict(scheduler_state)
        elif self._initial_full_conversion:
            # DDP was constructed with the EO paths trainable. Merely toggling
            # requires_grad on the old DDP wrapper would not register its hooks.
            model = self.accelerator.unwrap_model(self.model)
            load_model(model, str(path / "model.safetensors"), strict=True, device="cpu")
            saved_optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
            migrated = migrate_eo_unfreeze_optimizer(
                saved_optimizer, self.optimizer.state_dict(), self.optimizer.param_groups)
            self.optimizer.load_state_dict(migrated)
            load_model(self.accelerator.unwrap_model(self.discriminator),
                       str(path / "model_1.safetensors"), strict=True, device="cpu")
            self.discriminator_optimizer.load_state_dict(torch.load(
                path / "optimizer_1.bin", map_location="cpu", weights_only=True))
            scheduler_state = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
            self.lr_scheduler.load_state_dict(expand_eo_unfreeze_scheduler(
                scheduler_state, [group["lr"] for group in self.optimizer.param_groups], state["global_step"]))
            self.optimizer_migration = {
                "policy": "preserve_five_trained_groups_append_two_eo_groups",
                "source_checkpoint": str(path.resolve()), "source_global_step": 90000,
                "retained_groups": [group["name"] for group in self.optimizer.param_groups[:-2]],
                "fresh_groups": [group["name"] for group in self.optimizer.param_groups[-2:]],
            }
        else:
            self.accelerator.load_state(str(path))
            self._best_dists_by_stage = copy.deepcopy(state.get("best_dists_by_stage", {}))
            metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
            self.optimizer_migration = metadata.get("optimizer_migration")
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state.get("num_processes", 1))

    def _resume_batch_topology(self, state, metadata):
        expected = {
            "num_processes": self.accelerator.num_processes,
            "batch_size": self.args.batch_size,
            "gradient_accumulation_steps": self.args.gradient_accumulation_steps,
            "batches_per_epoch": len(self.train_data_loader),
        }
        for key, value in expected.items():
            if state.get(key) != value:
                raise ValueError(f"Preserve saved curriculum batch topology: {key}")
        return state["step_in_epoch"], None

    def _resume(self, checkpoint_path):
        # Avoid legacy 60K/90K experiment-specific stage validators.
        ReFlowPixelTrainer._resume(self, checkpoint_path)
        if self._initial_sar_conversion:
            self.stage_initialization_checkpoint = str(Path(checkpoint_path).resolve())
            self.accelerator.print(
                "Removed SAR VAE; copied the complete trained EO pixel adapter to SAR (fresh SAR Adam). "
                "Retained shared G Adam, GAN heads/SN buffers/D Adam, RNG and loader cursor; "
                "GAN pauses in SAR stage1/2 and resumes in stage3.")
        elif self._initial_full_conversion:
            self.stage_initialization_checkpoint = str(Path(checkpoint_path).resolve())
            self.accelerator.print(
                "Full generator fine-tuning from 90000: EO/SAR inputs and towers, shared backbone, "
                "time/RGB output and REPA train; DINO stays frozen. Existing G/D Adam, RNG and "
                "loader cursor retained; appended EO groups begin fresh Adam history.")

    def _restore_dists_records(self):
        # Rolling checkpoint saving precedes evaluation. Recover later bests
        # only when their updates are no newer than this resume checkpoint.
        for path in (Path(self.args.work_dir) / "best_dists").glob("*/best_metric.json"):
            record = json.loads(path.read_text())
            name = path.parent.name
            previous = self._best_dists_by_stage.get(name, {}).get("dists", math.inf)
            if (name in STAGE_NAMES and math.isfinite(record["dists"])
                    and record["global_step"] <= self.resume_global_step and record["dists"] < previous):
                self._best_dists_by_stage[name] = record

    def _write_training_metadata(self, directory, global_step, epoch, *, step_in_epoch=None):
        super()._write_training_metadata(directory, global_step, epoch, step_in_epoch=step_in_epoch)
        if self.accelerator.is_main_process:
            path = Path(directory) / TRAINING_STATE_NAME
            state = json.loads(path.read_text())
            state["best_dists_by_stage"] = self._best_dists_by_stage
            state["final_completed_stage"] = stage_at(max(0, global_step - 1))["name"]
            path.write_text(json.dumps(state, indent=2) + "\n")

    def val(self, test_log, epoch, val_len=100, *, global_step=None):
        # None/0 in the shared validator exhausts all local test batches; metric
        # gathering removes DDP padding, including for FID and DISTS.
        step = global_step if global_step is not None else self.resume_global_step
        stage = stage_at(max(0, step - 1))
        self.args.num_inference_steps = stage["inference_steps"]
        self.args.guidance_scale = 1.0 if stage["inference_steps"] == 1 else 2.5
        psnr = ReFlowPixelTrainer.val(self, test_log, epoch, 0, global_step=step)
        if self.args.phase == "train":
            self._save_best_dists(stage["name"], epoch, step, test_log)
        return psnr

    def _save_best_dists(self, name, epoch, global_step, test_log):
        metrics = self.last_validation_metrics
        fid = metrics.get("fid")
        if not isinstance(fid, (int, float)) or not math.isfinite(fid):
            raise RuntimeError("Full test evaluation did not produce a finite FID value")
        value = metrics.get("dists")
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise RuntimeError("Full test evaluation did not produce a finite DISTS value")
        if metrics.get("num_examples") != len(self.test_data_loader.dataset):
            raise RuntimeError("Best DISTS requires evaluation of the entire test set")
        previous = self._best_dists_by_stage.get(name)
        if previous is not None and value >= previous["dists"]:
            return
        record = dict(metric="dists", mode="min", dists=value, epoch=epoch,
                      global_step=global_step, num_examples=metrics["num_examples"], stage=name,
                      checkpoint_scope="full_training_state")
        self._best_dists_by_stage[name] = record
        root = Path(self.args.work_dir) / "best_dists"
        pending, destination, backup = root / f".{name}-pending", root / name, root / f".{name}-previous"
        try:
            self.save_training_state(pending, global_step, epoch, step_in_epoch=self.current_step_in_epoch)
            if self.accelerator.is_main_process:
                (pending / "best_metric.json").write_text(json.dumps(record, indent=2) + "\n")
                if backup.exists():
                    shutil.rmtree(backup)
                if destination.exists():
                    destination.rename(backup)
                try:
                    pending.rename(destination)
                except BaseException:
                    if backup.exists() and not destination.exists():
                        backup.rename(destination)
                    raise
                if backup.exists():
                    shutil.rmtree(backup)
            self.accelerator.wait_for_everyone()
        except BaseException:
            if previous is None:
                self._best_dists_by_stage.pop(name, None)
            else:
                self._best_dists_by_stage[name] = previous
            raise
        if self.accelerator.is_main_process:
            self._tensorboard_add_scalars({f"validation/best_dists/{name}": value}, global_step)
            if test_log is not None:
                test_log.write(f"Best DISTS ({name}): {value:.6f}, step {global_step}, {destination}")


class FinalEOTrainer(FinalCurriculumMixin, ReFlowVAEPixelTrainer):
    """EO VAE removal: frozen SAR VAE/towers, train EO/shared/output for 60K."""

    def _encode_sar_tokens(self, sar_images, *, target_height, target_width):
        latents = super()._encode_sar_tokens(
            sar_images, target_height=target_height, target_width=target_width)
        if not self.args.pixel_detailer:
            return latents
        if tuple(sar_images.shape[-2:]) != (target_height, target_width):
            raise ValueError("Detailer raw SAR and noisy EO must share pixel geometry")
        from reflow_detailer_model import pack_eo_detailer_condition
        return pack_eo_detailer_condition(latents, sar_images)


class FinalSARTrainer(FinalCurriculumMixin, ReFlowVAEPixelTrainer):
    """SAR VAE removal for 60K-90K, with the EO input/towers frozen."""
    MODEL_CLASS = ReFlowSARNoKDStudent

    def _build_sarmae_encoder(self, sarmae_dtype):
        return RawSARCarrier(self.args.sar_vae_input_size)

    def _encode_sar_tokens(self, sar_images, *, target_height, target_width):
        if tuple(sar_images.shape[-2:]) != (target_height, target_width):
            raise ValueError("SAR and EO image sizes differ")
        return pack_sar_condition(sar_images)

    def _configure_trainable_parameters(self):
        self.model.configure_no_kd_trainability(train_repa=self.args.repa_loss_weight > 0)

    def _optimizer_parameter_groups(self):
        return self.accelerator.unwrap_model(self.model).no_kd_parameter_groups(
            learning_rate=self.args.learning_rate, weight_decay=self.args.weight_decay)

    def _set_training_mode(self):
        ReFlowPixelTrainer._set_training_mode(self)
        model = self.accelerator.unwrap_model(self.model)
        model.opt_patch_embed.eval()
        for block in model.transformer.double_stream:
            block.eo.eval()


class FinalFullTrainer(FinalSARTrainer):
    """Full generator fine-tuning for BOTH mixed-t0 and fixed-t0 (90K-150K).

    All executed EO/SAR, shared, time/output and REPA parameters train. Frozen
    feature teachers and the unused legacy log-variance head remain excluded.
    """
    MODEL_CLASS = ReFlowSARNoKDOneStepFullStudent

    def _set_training_mode(self):
        ReFlowPixelTrainer._set_training_mode(self)
