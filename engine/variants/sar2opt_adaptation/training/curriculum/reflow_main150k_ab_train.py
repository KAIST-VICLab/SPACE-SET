"""Main DINOv3-SAT EO/SAR conversion with 20k stages and semantic SAR KD.

The numerical training loop is the established pixel trainer. Only the phase
clock, native-checkpoint lifecycle and training-only SAR semantic teacher differ.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, load_model

from reflow_final_train import FinalEOTrainer, FinalSARTrainer, FinalCurriculumMixin
from reflow_final_pit_contract import pit_config_from_args
from reflow_main150k_ab_contract import (
    MARKER, PROFILE, PHASE_LIMITS, LR_CLOCK_WINDOWS, STAGE_NAMES,
    EMA_POLICY, EMA_START_STEPS, stage_at, kd_contract, make_contract, validate_source,
    is_legacy_pre_gan, validate_ema_state,
    EO_STREAM_TRAINING_KEY, SPA_TIMESTEP_ABLATION_KEY, eo_stream_training_policy, eo_checkpointing_options,
)
from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME, clean_side_selection_probability
from reflow_pixel_model import _load_reflowset_transformer_class
from reflow_pit_model import PiTEOModel, PiTSARModel
from reflow_pixrestore_cosine import PixRestoreCosineLR
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_sar_nokd_train import migrate_stage3_optimizer
from reflow_vae_encoder import FrozenReFlowVAEEncoder
from reflow_sare import DISCRETE_ENERGY_VARIANT, SAREAugmenter, SAREStatistics
from reflow_main150k_sare_state import (
    config_from_args, baseline_contract, SARE_RNG_PATTERN, validate_sare_checkpoint,
    kd_enabled_from_args,
)
from reflow_sar_pixel_skip import config_from_args as pixel_skip_config_from_args
from reflow_pit_cdiff import config_from_args as pit_cdiff_config_from_args, pit_cdiff_rf_loss
from reflow_pit_cdiff_stats import PiTCdiffStatistics
from reflow_main150k_batch import (
    SAR2OPT_MATCHED_BATCH64_KEY, SAR2OPT_BATCH64_TRANSITION,
    sar2opt_matched_batch64_enabled,
)


def raw_sar_kd_loss(student, target, keep):
    """Keep dropped examples at zero, without renormalizing the batch."""
    if student.shape != target.shape or student.ndim != 3 or keep.shape != (student.shape[0],):
        raise ValueError("SAR KD requires identical [B,N,D] features and a [B] keep mask")
    per_sample = (student.float() - target.detach().float()).square().mean(dim=(1, 2))
    return (per_sample * keep.detach().float()).mean()


class Main150KSARModel(PiTSARModel):
    """Identical checkpoint tensors; KD is returned inside the student DDP forward."""

    def forward(self, *args, sar_kd_target=None, **kwargs):
        if sar_kd_target is None:
            return super().forward(*args, **kwargs)
        features = []
        handle = self.transformer.double_stream[-1].register_forward_hook(
            lambda _module, _inputs, output: features.append(output[1]))
        try:
            result = super().forward(*args, **kwargs)
        finally:
            handle.remove()
        if len(features) != 1:
            raise RuntimeError("SAR KD requires exactly one complete dual-stack student forward")
        packet = kwargs["sar_tokens"]
        keep = packet[:, 3, 0, 0]
        mask = kwargs.get("condition_keep_mask")
        if mask is not None:
            keep = keep * mask.to(keep)
        return result, raw_sar_kd_loss(features[0], sar_kd_target, keep)


class _StopAfterDual(Exception):
    def __init__(self, feature):
        self.feature = feature


@torch.no_grad()
def teacher_sar_features(model, noisy_eo, flow_t, sar_tokens, condition_keep_mask):
    """Use the exact EO teacher input/joint attention path, stopping before singles/PiT."""
    def capture(_module, _inputs, output):
        raise _StopAfterDual(output[1].detach())
    handle = model.transformer.double_stream[-1].register_forward_hook(capture)
    try:
        model(noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask)
    except _StopAfterDual as captured:
        return captured.feature
    finally:
        handle.remove()
    raise RuntimeError("EO teacher failed to reach the final dual block")


def build_eo_teacher(metadata):
    """Construct saved geometry locally, without redownloading a backbone."""
    if metadata.get("architecture") != "PiTEOModel" or metadata.get("output_head") != "pit":
        raise ValueError("SAR KD requires the native phase-A PiTEOModel")
    backbone = metadata["reflow_backbone_config"]
    pit = dict(backbone["pixel_pit"])
    for key in ("type", "version", "hidden_size", "patch_size"):
        pit.pop(key)
    options = {key: backbone[key] for key in (
        "in_channels", "out_channels", "hidden_size", "depth", "num_heads", "mlp_ratio",
        "axes_dim", "theta", "sample_size", "double_blocks", "double_merge")}
    options["out_channels"] = backbone["pretrained_output_channels"]
    model = PiTEOModel(
        _load_reflowset_transformer_class()(**options), patch_size=16,
        opt_token_dim=backbone["opt_token_dim"],
        opt_patch_embed_type=backbone["opt_patch_embed_type"],
        opt_patch_embed_bottleneck_dim=backbone["opt_patch_embed_bottleneck_dim"],
        repa_dim=backbone["repa_dim"], repa_block=backbone["repa_block"],
        pit_config=pit, zero_init_prediction_head=False,
    )
    if model.backbone_config() != backbone:
        raise ValueError("Reconstructed EO teacher architecture differs from its saved metadata")
    return model


class Main150KABMixin:
    def __init__(self, args, data_loader):
        self._main_args = args
        self._main_kd_enabled = kd_enabled_from_args(args)
        self._eo_stream_policy = eo_stream_training_policy(args)
        self._sare_config = config_from_args(args)
        self._sar_pixel_skip_config = pixel_skip_config_from_args(args)
        self._pit_cdiff_rf_config = pit_cdiff_config_from_args(args)
        self._pit_cdiff_variance = self._pit_cdiff_keep = self._pit_cdiff_stats = None
        self._sare = self._sare_stats = None
        self._sare_forward_global_step = None
        self._legacy_ema_reset = False
        self._pit_config = pit_config_from_args(args)
        self.MODEL_CLASS = PiTEOModel if args.final_phase == "eo" else Main150KSARModel
        self.semantic_teacher = None
        self.semantic_teacher_vae = None
        self._semantic_kd_loss = None
        self._semantic_teacher_path = getattr(args, "main_kd_teacher_checkpoint", None)
        checkpoint = args.resume_from_checkpoint or getattr(args, "final_source_checkpoint", None)
        if args.final_phase == "sar":
            if self._semantic_teacher_path is None and getattr(args, "final_source_checkpoint", None):
                self._semantic_teacher_path = str(Path(args.final_source_checkpoint).resolve())
            if self._semantic_teacher_path is None and checkpoint:
                metadata = json.loads((Path(checkpoint) / MODEL_CONFIG_NAME).read_text())
                self._semantic_teacher_path = metadata.get("sar_dual_kd_teacher_checkpoint")
            if self._semantic_teacher_path is None:
                raise ValueError("SAR conversion requires its phase-A EO60000 semantic teacher checkpoint")
        super().__init__(args, data_loader)
        self._configure_dual_stream_checkpointing(self.resume_global_step)
        self._ensure_sare()
        if self._pit_cdiff_rf_config is not None:
            self._pit_cdiff_stats = PiTCdiffStatistics(
                self.accelerator.device, variant=self._pit_cdiff_rf_config["variant"])
        if args.phase == "train" and args.final_phase == "sar" and self._main_kd_enabled:
            devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
            with torch.random.fork_rng(devices=devices):
                self.semantic_teacher, self.semantic_teacher_vae = self._build_semantic_teacher()
            self.semantic_teacher.requires_grad_(False).eval()
            self.semantic_teacher_vae.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _validation_uncertainty_enabled(self, batch_index):
        if not getattr(self.args, "pit_cdiff_uncertainty", False):
            return super()._validation_uncertainty_enabled(batch_index)
        limit = getattr(self.args, "pit_cdiff_uncertainty_max_images", 32)
        global_batch = batch_index * self.accelerator.num_processes + self.accelerator.process_index
        first_sample = global_batch * self.args.test_batch_size
        return limit == 0 or first_sample < limit

    def _validation_uncertainty_capture(self, sar_tokens):
        if not getattr(self.args, "pit_cdiff_uncertainty", False):
            return super()._validation_uncertainty_capture(sar_tokens)
        from reflow_pit_uncertainty_validation import PiTConditionalUncertaintyCapture
        return PiTConditionalUncertaintyCapture(
            self.model, sar_tokens, num_inference_steps=self.args.num_inference_steps)

    def _save_uncertainty_images(self, sar, generated, gt, index, record):
        if not getattr(self.args, "pit_cdiff_uncertainty", False):
            return super()._save_uncertainty_images(sar, generated, gt, index, record)
        from reflow_pit_uncertainty_visualization import save_pit_uncertainty_batch
        global_batch = index * self.accelerator.num_processes + self.accelerator.process_index
        limit = getattr(self.args, "pit_cdiff_uncertainty_max_images", 32)
        if limit:
            count = max(0, min(len(sar), limit - global_batch * self.args.test_batch_size))
            sar, generated, gt = sar[:count], generated[:count], gt[:count]
            record = {**record, "values": record["values"][:count]}
        return save_pit_uncertainty_batch(
            Path(self.args.work_dir) / "reflow_pixel_results" / "uncertainty",
            sar, generated, gt, record, global_batch_index=global_batch,
            global_step=int(self.current_global_step),
            configured_guidance_scale=float(self.args.guidance_scale))

    def _tensorboard_add_uncertainty_images(self, images, minmax_images=None):
        if not getattr(self.args, "pit_cdiff_uncertainty", False):
            return super()._tensorboard_add_uncertainty_images(images, minmax_images)
        writer = getattr(self, "tensorboard_writer", None)
        if writer is None or not getattr(self.args, "tensorboard_log_images", True):
            return
        step = int(self.current_global_step)
        previous = getattr(self, "_last_tensorboard_uncertainty_step", None)
        if previous is not None and step - previous < int(getattr(self.args, "tensorboard_image_interval", 500)):
            return
        count = int(getattr(self.args, "tensorboard_max_images", 1))
        writer.add_images("validation/pit_uncertainty_fixed_log", images[:count], step)
        if minmax_images is not None:
            writer.add_images("validation/pit_uncertainty_normalized", minmax_images[:count], step)
        self._last_tensorboard_uncertainty_step = step

    def _ensure_sare(self):
        if self._sare_config is not None and self._sare is None:
            self._sare = SAREAugmenter(
                seed=self.args.sar_speckle_seed, rank=self.accelerator.process_index,
                device=self.accelerator.device, variant=self._sare_config["variant"])
            self._sare_stats = SAREStatistics.zeros(
                self.accelerator.device, variant=self._sare_config["variant"])

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        # The inherited loop passes the completed optimizer-update counter for
        # every microbatch, including accumulation and resumed partial epochs.
        self._sare_forward_global_step = global_step
        return super()._training_auxiliary_model_kwargs(
            sar_images, global_step=global_step, clean_eo=clean_eo)

    def _model_extra_kwargs(self):
        result = {**super()._model_extra_kwargs(), "pit_config": copy.deepcopy(self._pit_config)}
        if self.args.final_phase == "sar":
            if self._eo_stream_policy is not None:
                result.update(train_eo=True, freeze_eo=False, eo_learning_rate_scale=1.0)
            else:
                result.update(train_eo=False, freeze_eo=True)
            if self._sar_pixel_skip_config is not None:
                result["sar_pixel_skip_config"] = copy.deepcopy(self._sar_pixel_skip_config)
            if self._pit_cdiff_rf_config is not None:
                result["pit_cdiff_rf_config"] = copy.deepcopy(self._pit_cdiff_rf_config)
        return result

    def _set_training_mode(self):
        if self._eo_stream_policy is not None:
            # FinalSARTrainer normally forces frozen EO towers to eval mode.
            # Joint training selects the live policy before model/DDP/Adam setup.
            ReFlowPixelTrainer._set_training_mode(self)
        else:
            super()._set_training_mode()

    def _build_final_contract(self):
        return make_contract(self._main_args, self._final_recipe)

    def _build_lr_scheduler(self):
        if self.args.cosine_min_ratio != 1.:
            raise ValueError("Main150k A/B requires constant LR: cosine_min_ratio must be1")
        start, end = LR_CLOCK_WINDOWS[self.args.final_phase]
        # min_ratio=1 makes the inherited clock's factor exactly one at every
        # step, while preserving G/D synchronization and native resume state.
        return PixRestoreCosineLR(
            self.optimizer, start_step=start, end_step=end, min_ratio=self.args.cosine_min_ratio,
            discriminator_base_lrs=[self.args.patchgan_learning_rate])

    _build_patchgan_discriminator = FinalCurriculumMixin._build_patchgan_discriminator

    def _patchgan_uses_condition(self):
        return False

    def _patchgan_training_inputs(self, real, fake, sar):
        # Only EO features reach D. SAR remains a generator/KD input, and is
        # deliberately not encoded by the frozen DINO GAN feature network.
        features = self.pixelgen_loss_fn.features
        return features.encode_target(real.detach()), features.extract(fake), None

    def _patchgan_metadata(self):
        return {**super()._patchgan_metadata(),
                "patchgan_discriminator_type": "dino_multilayer",
                "patchgan_discriminator_input": "frozen_dinov3_sat_eo_patch_features_only",
                "patchgan_condition_source": None,
                "patchgan_real_source": "clean_eo",
                "patchgan_fake_source": "predicted_x0",
                "patchgan_initialization": "fresh_unconditional_optical_heads",
                "patchgan_state_policy": "preserve_heads_sn_buffers_and_adam_across_eo_sar"}

    def _configure_dual_stream_checkpointing(self, completed_steps):
        eo_only = getattr(self.args, "main_eo_gradient_checkpointing", False)
        if not eo_only and not getattr(self.args, "main_dual_stream_gradient_checkpointing", False):
            return
        model = self.accelerator.unwrap_model(self.model)
        if eo_only:
            start = getattr(self.args, "main_eo_gradient_checkpointing_start_step", None)
            active = model.eo_stream_gradient_checkpointing
            enable = model.enable_eo_stream_gradient_checkpointing
            disable = model.disable_eo_stream_gradient_checkpointing
            name = "EO dual-tower"
        else:
            start = getattr(self.args, "main_dual_stream_checkpoint_start_step", None)
            active = model.dual_stream_gradient_checkpointing
            enable = model.enable_dual_stream_gradient_checkpointing
            disable = model.disable_dual_stream_gradient_checkpointing
            name = "EO/SAR dual DiT"
        enabled = start is None or completed_steps >= start
        if enabled != active:
            if enabled:
                enable()
            else:
                disable()
            self.accelerator.print(
                f"{name} gradient checkpointing {'ON' if enabled else 'OFF'} "
                f"at completed step {completed_steps}")

    def _stage_clean_t_min(self, stage):
        return stage["clean_t_min"]

    def _apply_stage(self, completed_steps):
        self._configure_dual_stream_checkpointing(completed_steps)
        mode = getattr(self.args, "main_spa_timestep_ablation", "canonical")
        stage = stage_at(completed_steps, spa_timestep_ablation=mode)
        stage["clean_t_min"] = self._stage_clean_t_min(stage)
        if self._active_final_stage == stage["name"]:
            return stage
        self._active_final_stage = stage["name"]
        for name in ("repa_loss_weight", "pixelgen_lpips_weight", "pixelgen_dino_weight", "patchgan_loss_weight"):
            setattr(self.args, name, self._final_recipe[name])
        self.args.force_zero_t_ratio = 0.
        self.args.pixelgen_t_min = self.args.patchgan_clean_t_min = stage["clean_t_min"]
        self.args.pixelgen_start_step = stage["pixelgen_start"]
        self.args.patchgan_start_step = stage["gan_start"]
        self.args.num_inference_steps, self.args.guidance_scale = 4, 2.5
        self.patchgan_clean_selection_probability = clean_side_selection_probability(
            sampling=stage["sampling"], clean_t_min=stage["clean_t_min"], terminal_eps=self.args.flow_timestep_eps,
            logit_mean=self.args.logit_normal_mean, logit_std=self.args.logit_normal_std,
            force_zero_t_ratio=0., flow_time_convention=self.args.flow_time_convention)
        self.accelerator.print(
            f"Main150k {stage['name']} {stage['start']}->{stage['end']}: "
            f"t={stage['sampling']}, perceptual={stage['perceptual']}, GAN={stage['gan']}; "
            f"SAR semantic KD={self.args.final_phase == 'sar' and self._main_kd_enabled}, EMA active={self._ema_enabled()}; "
            f"EMA starts before update {EMA_START_STEPS[self.args.final_phase] + 1}")
        if mode == "both-off":
            self.accelerator.print(
                f"SPA timestep ablation: perceptual t_min={self.args.pixelgen_t_min:g}, "
                f"time_gamma={self.args.pixelgen_time_gamma:g}; GAN t_min={self.args.patchgan_clean_t_min:g}, "
                f"selection probability={self.patchgan_clean_selection_probability:g}")
        return stage

    def _training_timestep_sampling(self, global_step):
        return self._apply_stage(global_step)["sampling"]

    def _training_patchgan_loss_weight(self, global_step):
        return self._final_recipe["patchgan_loss_weight"] if stage_at(global_step)["gan"] else 0.

    def _training_extra_log_scalars(self, global_step):
        stage = stage_at(max(0, global_step - 1))
        result = {"train/final_stage": stage["index"] + 1,
                "train/final_stage_updates": global_step - stage["start"],
                "train/ema_enabled": float(self._ema_enabled()),
                "train/lr_factor": self.lr_scheduler.factor(self.lr_scheduler.last_epoch)}
        if getattr(self.args, "main_dual_stream_gradient_checkpointing", False):
            result["train/dual_stream_gradient_checkpointing"] = float(
                self.accelerator.unwrap_model(self.model).dual_stream_gradient_checkpointing)
        if getattr(self.args, "main_eo_gradient_checkpointing", False):
            result["train/eo_stream_gradient_checkpointing"] = float(
                self.accelerator.unwrap_model(self.model).eo_stream_gradient_checkpointing)
        if self._sare_stats is not None and self.args.final_phase == "sar":
            # Sum counts and squared energy first, never average per-rank RMS.
            raw = self.accelerator.reduce(self._sare_stats.raw, reduction="sum")
            metrics = SAREStatistics.from_tensor(
                raw, variant=self._sare_config["variant"]).metrics()
            result.update({f"train/{name}": value for name, value in metrics.items()})
            self._sare_stats = SAREStatistics.zeros(
                self.accelerator.device, variant=self._sare_config["variant"])
        if self._pit_cdiff_stats is not None:
            raw = self.accelerator.reduce(self._pit_cdiff_stats.raw, reduction="sum")
            extra = self.accelerator.reduce(self._pit_cdiff_stats.extra, reduction="sum")
            result.update({f"train/pit_cdiff_rf/{key}": value
                           for key, value in PiTCdiffStatistics.metrics(raw, extra).items()})
            self._pit_cdiff_stats = PiTCdiffStatistics(
                self.accelerator.device, variant=self._pit_cdiff_rf_config["variant"])
        return result

    def train(self, train_log, global_step, epoch):
        low, high = PHASE_LIMITS[self.args.final_phase]
        if not low <= global_step < high:
            raise ValueError("Update is outside the requested main150k phase")
        self._activate_stage3_ema(global_step)
        endpoint = self.args.num_iter
        self.args.num_iter = min(endpoint, high, stage_at(global_step)["end"])
        try:
            return ReFlowPixelTrainer.train(self, train_log, global_step, epoch)
        finally:
            self.args.num_iter = endpoint

    def _ema_enabled(self):
        # use_ema is the immutable curriculum policy; actual tracking exists
        # only once the current phase has begun its adversarial updates.
        return getattr(self, "ema", None) is not None

    def _evaluation_weights_variant(self):
        if getattr(self.args, "phase", "train") == "test":
            return getattr(self, "loaded_weights_variant", "raw")
        return "ema" if self._ema_enabled() else "raw"

    def _initialize_ema(self, checkpoint=None):
        self.ema = None
        start = EMA_START_STEPS[self.args.final_phase]
        if self._initial_sar_conversion or self.resume_global_step <= start:
            if self._initial_sar_conversion or self._legacy_ema_reset:
                self.best_psnr, self.best_epoch = float("-inf"), 0
            self.accelerator.print(
                f"Generator EMA pending until GAN starts at {start}: "
                "Stage I/II track no EMA and validate raw weights.")
            return
        if checkpoint is None:
            raise ValueError("A resumed GAN stage requires its recorded stage-III EMA history")
        from reflow_ema import GeneratorEMA
        path = Path(checkpoint)
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        validate_ema_state(metadata, state)
        model = self.accelerator.unwrap_model(self.model)
        self.ema = GeneratorEMA(model, decay=self.args.ema_decay)
        self.ema.load(path, model)
        if (self.ema.start_step != start
                or self.ema.num_updates != metadata["ema_num_updates"]):
            raise ValueError("Stage-III EMA tensors/state do not match checkpoint metadata")
        self.accelerator.print(
            f"Restored generator EMA decay={self.ema.decay:g}, "
            f"start_step={start}, updates={self.ema.num_updates}; validation=ema")

    def _activate_stage3_ema(self, completed_steps):
        start = EMA_START_STEPS[self.args.final_phase]
        if completed_steps < start or self._ema_enabled():
            return
        if completed_steps != start:
            raise ValueError("Missing EMA history after the first GAN update")
        if not getattr(self.args, "use_ema", False):
            raise ValueError("Main150k Stage III requires scheduled generator EMA")
        from reflow_ema import GeneratorEMA
        self.ema = GeneratorEMA(self.accelerator.unwrap_model(self.model), decay=self.args.ema_decay)
        self.ema.start_step = start
        # Stage I/II raw and stage III EMA validation are separate histories.
        self.best_psnr, self.best_epoch = float("-inf"), 0
        self.accelerator.print(
            f"GAN stage starts: initialized EMA {self.ema.decay:g} from current raw G "
            f"at step {start}, before update {start + 1}; validation now uses EMA.")

    def _ema_metadata(self):
        ema = getattr(self, "ema", None)
        enabled = ema is not None
        return {"ema_enabled": enabled, "ema_pending": not enabled,
                "ema_policy": EMA_POLICY,
                "ema_scheduled_start_step": EMA_START_STEPS[self.args.final_phase],
                "ema_decay": float(self.args.ema_decay), "ema_dtype": "float32",
                "ema_update_unit": "successful_optimizer_step",
                "ema_start_step": ema.start_step if enabled else None,
                "ema_num_updates": ema.num_updates if enabled else 0,
                "ema_validation_weights": self._evaluation_weights_variant(),
                "weights_variant": "raw"}

    def _validate_ema_checkpoint_metadata(self, metadata, *, for_resume):
        if not for_resume:
            return
        if metadata.get("weights_variant", "raw") != "raw":
            raise ValueError("Full resume requires raw model weights paired with optimizer state")
        if metadata.get("ema_decay") != self.args.ema_decay or not self.args.use_ema:
            raise ValueError("Native main150k resume requires scheduled EMA decay 0.999")

    def _model_metadata(self):
        result = super()._model_metadata()
        result.update(architecture="PiTEOModel" if self.args.final_phase == "eo" else "PiTSARModel",
                      architecture_revision=PROFILE, output_head="pit", pit_config=copy.deepcopy(self._pit_config),
                      **{MARKER: copy.deepcopy(self._final_contract)})
        result["sar_dual_kd"] = (kd_contract(self.args) if self.args.final_phase == "sar"
                                 else {"enabled": False})
        result["sar_dual_kd_teacher_checkpoint"] = self._semantic_teacher_path
        result["sar_dual_kd_teacher_required_for_inference"] = False
        result["initialization"] = "released_reflow_backbone_fresh_pixel_adapters_and_pit_head"
        result.update(eo_checkpointing_options(self.args))
        if SPA_TIMESTEP_ABLATION_KEY in self._final_contract:
            result.update(self._perceptual_time_metadata())
            result.update(perceptual_time_weighting="none",
                          patchgan_clean_t_min=self.args.patchgan_clean_t_min,
                          patchgan_clean_selection_probability=self.patchgan_clean_selection_probability)
        if getattr(self.args, "main_dual_stream_gradient_checkpointing", False):
            result["dual_stream_gradient_checkpointing"] = True
            start = getattr(self.args, "main_dual_stream_checkpoint_start_step", None)
            if start is not None:
                result["dual_stream_checkpoint_start_step"] = start
        if self._eo_stream_policy is not None:
            result[EO_STREAM_TRAINING_KEY] = copy.deepcopy(self._eo_stream_policy)
            result["freeze_eo_branch"] = False
        if self._sare_config is not None:
            result["sar_speckle"] = copy.deepcopy(self._sare_config)
            result["sar_speckle_active_phase"] = "sar"
        if self._sar_pixel_skip_config is not None:
            result["sar_pixel_skip"] = copy.deepcopy(self._sar_pixel_skip_config)
        if self._pit_cdiff_rf_config is not None:
            result["pit_cdiff_rf"] = copy.deepcopy(self._pit_cdiff_rf_config)
        return result

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path)
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        validate_source(metadata, state, self._final_contract, phase=self.args.final_phase,
                        transition=self._initial_sar_conversion,
                        allow_baseline_source=getattr(self.args, "sar_speckle_allow_baseline_source", False),
                        checkpoint_path=path)
        if self._sare_config is not None and metadata.get("sar_speckle") is not None:
            validate_sare_checkpoint(path, self.args.sar_speckle_seed,
                                     num_processes=self.accelerator.num_processes,
                                     variant=self._sare_config["variant"])
        legacy_contract = (baseline_contract(self._final_contract)
                           if self._sare_config is not None and metadata.get("sar_speckle") is None
                           else self._final_contract)
        self._legacy_ema_reset = (not self._initial_sar_conversion and is_legacy_pre_gan(
            metadata, state, legacy_contract, phase=self.args.final_phase))
        if metadata.get("ema_pending", False) and any(
                (path / name).exists() for name in ("ema.safetensors", "ema_state.json")):
            raise ValueError("A pre-GAN native checkpoint must not contain stale EMA files")
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if not self._initial_sar_conversion:
            if metadata["reflow_backbone_config"] != self.accelerator.unwrap_model(self.model).backbone_config():
                raise ValueError("Native main150k checkpoint geometry/trainability differs")
            if self.args.final_phase == "sar" and metadata.get("sar_dual_kd_teacher_checkpoint") != self._semantic_teacher_path:
                raise ValueError("A native SAR resume must retain its exact semantic teacher")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if (topology_transition is not None
                and topology_transition.get("policy") == SAR2OPT_BATCH64_TRANSITION):
            if (not self._initial_sar_conversion or not sar2opt_matched_batch64_enabled(self.args)
                    or state.get("global_step") != 60000):
                raise ValueError("Matched-batch64 topology migration is restricted to original EO60000 conversion")
            # The loader, rank streams, parameter layout and shared Adam state
            # are unchanged. Only future accumulation windows become longer;
            # retain the established native EO->SAR weight/optimizer migration.
            topology_transition = None
        if (topology_transition is not None
                and topology_transition.get("policy")
                == "main150k_effective_batch16_accumulation_correction"):
            # Only the number of microbatches per optimizer update changed.
            # Parameter/Adam shapes, per-rank loader and random streams did not;
            # use the exact native state loader rather than rebuilding Adam.
            topology_transition = None
        if not self._initial_sar_conversion:
            return FinalCurriculumMixin._load_resume_state(self, checkpoint_path, state, topology_transition)
        if topology_transition is not None:
            raise ValueError("Preserve main150k process count, batch and accumulation across phases")
        path = Path(checkpoint_path)
        model = self.accelerator.unwrap_model(self.model)
        source_weights = load_file(str(path / "model.safetensors"), device="cpu")
        new_modules = {}
        if self._sar_pixel_skip_config is not None:
            new_modules["allow_new_sar_pixel_skip"] = True
        if self._pit_cdiff_rf_config is not None:
            new_modules["allow_new_pixel_variance_head"] = True
        model.load_stage3_state_dict(source_weights, **new_modules)
        self.optimizer_migration = migrate_stage3_optimizer(
            torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True),
            self.optimizer, model, source_repa=self.args.repa_loss_weight > 0)
        load_model(self.accelerator.unwrap_model(self.discriminator), str(path / "model_1.safetensors"), strict=True, device="cpu")
        self.discriminator_optimizer.load_state_dict(torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True))
        saved = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
        if saved["last_epoch"] != 60000 or saved["_step_count"] != 60001:
            raise ValueError("EO->SAR conversion requires a completed EO60000 scheduler")
        for key, expected in {"cosine_start_step": 40000, "cosine_end_step": 60000,
                              "cosine_min_ratio": self.args.cosine_min_ratio,
                              "cosine_discriminator_base_lrs": [self.args.patchgan_learning_rate]}.items():
            if saved.get(key) != expected:
                raise ValueError(f"Source EO scheduler differs: {key}")
        bases = [g["lr"] for g in self._optimizer_parameter_groups()]
        saved.update(base_lrs=bases, _last_lr=bases, lr_lambdas=[None] * len(bases))
        for key in self.lr_scheduler.CONTRACT_FIELDS:
            saved[key] = copy.deepcopy(getattr(self.lr_scheduler, key))
        self.lr_scheduler.load_state_dict(saved)
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state.get("num_processes", 1))

    def _resume_batch_topology(self, state, metadata):
        """Validate native cursors and the explicitly authorized accumulation changes.

        step_in_epoch stores consumed rank-local *microbatches*, not optimizer
        updates. With the same loader, world size and per-device batch, its
        value therefore stays unchanged when the effective batch is corrected.
        """
        expected = {
            "num_processes": self.accelerator.num_processes,
            "batch_size": self.args.batch_size,
            "batches_per_epoch": len(self.train_data_loader),
        }
        for key, value in expected.items():
            if type(state.get(key)) is not int or state[key] != value:
                raise ValueError(f"Preserve saved main150k loader geometry: {key}")
        cursor, total = state.get("step_in_epoch"), expected["batches_per_epoch"]
        old_accum = state.get("gradient_accumulation_steps")
        new_accum = self.args.gradient_accumulation_steps
        if (type(cursor) is not int or not 0 <= cursor <= total
                or type(old_accum) is not int or old_accum <= 0):
            raise ValueError("Saved main150k batch cursor/accumulation is invalid")
        if cursor != total and cursor % old_accum:
            raise ValueError("Saved main150k cursor must be an optimizer-step boundary")
        if old_accum == new_accum:
            return cursor, None
        matched64 = sar2opt_matched_batch64_enabled(self.args)
        is_matched64_transition = (
            matched64 and getattr(self, "_initial_sar_conversion", False)
            and metadata.get("final_phase") == "eo" and state.get("global_step") == 60000
            and SAR2OPT_MATCHED_BATCH64_KEY not in metadata.get(MARKER, {})
            and (old_accum, new_accum, expected["num_processes"], expected["batch_size"])
            == (1, 4, 2, 8))
        if is_matched64_transition and cursor != total and cursor % new_accum:
            raise ValueError("EO60000 cursor must align with the new accumulation4 window")
        if not is_matched64_transition and ((old_accum, new_accum) != (2, 1) or expected["batch_size"] != 8):
            raise ValueError("Only main150k A/B batch-8 accumulation 2 -> 1 correction is supported")
        world, batch = expected["num_processes"], expected["batch_size"]
        return cursor, {
            "policy": (SAR2OPT_BATCH64_TRANSITION if is_matched64_transition
                       else "main150k_effective_batch16_accumulation_correction"),
            "global_step": int(state["global_step"]),
            "source_num_processes": world, "num_processes": world,
            "source_gradient_accumulation_steps": old_accum,
            "gradient_accumulation_steps": new_accum,
            "batch_size": batch,
            "source_effective_batch_size": world * batch * old_accum,
            "effective_batch_size": world * batch * new_accum,
            "source_step_in_epoch": cursor, "step_in_epoch": cursor,
            "source_batches_per_epoch": total, "batches_per_epoch": total,
            "cuda_rng_policy": "preserve_each_rank",
        }

    def _resume(self, checkpoint_path):
        ReFlowPixelTrainer._resume(self, checkpoint_path)
        self._ensure_sare()
        if self._sare is not None:
            metadata = json.loads((Path(checkpoint_path) / MODEL_CONFIG_NAME).read_text())
            if metadata.get("sar_speckle") is not None:
                path = Path(checkpoint_path) / SARE_RNG_PATTERN.format(rank=self.accelerator.process_index)
                payload = torch.load(path, map_location="cpu", weights_only=True)
                self._sare.load_state_dict(payload["augmentation"])
        if self._legacy_ema_reset:
            self.best_psnr, self.best_epoch = float("-inf"), 0
            self._best_dists_by_stage = {}
            self.accelerator.print(
                "Corrected early EMA policy: retained raw G/D, Adam, RNG and data cursor; "
                "discarded the early EMA shadow and its best-metric history. "
                "Stage I/II validation now uses raw weights.")
        if self._initial_sar_conversion:
            self.stage_initialization_checkpoint = str(Path(checkpoint_path).resolve())
            self.accelerator.print(
                "Main150k EO60000->SAR: copied EO adapter to SAR; retained shared Adam, D, RNG and cursor; "
                "EMA disabled until SAR stage III at 100000. "
                + ("The semantic teacher retains EO60000 EMA." if self._main_kd_enabled
                   else "KD is disabled; EO60000 is retained as initialization provenance only."))

    def _save_training_state_unlocked(self, directory, global_step, epoch, *, step_in_epoch=None):
        if self._sare is not None:
            # Rank zero has acquired the outer checkpoint-save lock before
            # arriving here. Other ranks must wait before mutating sidecars.
            self.accelerator.wait_for_everyone()
            # Sidecars exist before the base saver archives a milestone or
            # marks the new metadata complete; every rank writes its own file.
            Path(directory).mkdir(parents=True, exist_ok=True)
            path = Path(directory) / SARE_RNG_PATTERN.format(rank=self.accelerator.process_index)
            temporary = path.with_suffix(".tmp")
            torch.save({"global_step": global_step, "num_processes": self.accelerator.num_processes,
                        "augmentation": self._sare.state_dict()}, temporary)
            temporary.replace(path)
            self.accelerator.wait_for_everyone()
        super()._save_training_state_unlocked(
            directory, global_step, epoch, step_in_epoch=step_in_epoch)

    def _restore_dists_records(self):
        for path in (Path(self.args.work_dir) / "best_dists").glob("*/best_metric.json"):
            record = json.loads(path.read_text())
            metadata_path = path.parent / MODEL_CONFIG_NAME
            if not metadata_path.is_file():
                continue
            metadata = json.loads(metadata_path.read_text())
            # Never re-import old EMA-scored Stage I/II records after the raw
            # correction, including on subsequent native resumes.
            if metadata.get("ema_policy") != EMA_POLICY:
                continue
            name = path.parent.name
            previous = self._best_dists_by_stage.get(name, {}).get("dists", math.inf)
            if (name in STAGE_NAMES and math.isfinite(record["dists"])
                    and record["global_step"] <= self.resume_global_step and record["dists"] < previous):
                self._best_dists_by_stage[name] = record

    def _write_training_metadata(self, directory, global_step, epoch, *, step_in_epoch=None):
        ReFlowPixelTrainer._write_training_metadata(self, directory, global_step, epoch, step_in_epoch=step_in_epoch)
        if self.accelerator.is_main_process:
            if not self._ema_enabled():
                # A rolling destination may still contain an early legacy
                # shadow. Its newly saved raw-state checkpoint must not expose
                # those stale weights to automatic inference selection.
                for name in ("ema.safetensors", "ema_state.json"):
                    (Path(directory) / name).unlink(missing_ok=True)
            path = Path(directory) / TRAINING_STATE_NAME
            state = json.loads(path.read_text())
            state.update(best_dists_by_stage=self._best_dists_by_stage,
                         final_completed_stage=stage_at(max(0, global_step - 1))["name"])
            path.write_text(json.dumps(state, indent=2) + "\n")

    def val(self, test_log, epoch, val_len=100, *, global_step=None):
        step = global_step if global_step is not None else self.resume_global_step
        self.args.num_inference_steps, self.args.guidance_scale = 4, 2.5
        psnr = ReFlowPixelTrainer.val(self, test_log, epoch, 0, global_step=step)
        if self.args.phase == "train":
            self._save_best_dists(stage_at(max(0, step - 1))["name"], epoch, step, test_log)
        return psnr

    def _build_semantic_teacher(self):
        path = Path(self._semantic_teacher_path)
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        validate_source(metadata, state, self._final_contract, phase="sar", transition=True,
                        allow_baseline_source=self._sare_config is not None, checkpoint_path=path)
        teacher = build_eo_teacher(metadata)
        weights, _ = self._select_checkpoint_weights(path, metadata, requested=self.args.main_kd_teacher_weights)
        load_model(teacher, str(weights), strict=True, device="cpu")
        teacher = teacher.to(self.accelerator.device).requires_grad_(False).eval()
        vae = FrozenReFlowVAEEncoder(
            self.args.sar_vae_model_name_or_path, subfolder=self.args.sar_vae_subfolder,
            revision=self.args.sar_vae_revision, dtype=self.args.sar_vae_dtype,
            local_files_only=self.args.local_files_only, input_size=self.args.sar_vae_input_size,
            encoder_microbatch_size=self.args.sar_vae_microbatch_size, cache_dir=self.args.cache_dir,
        ).to(self.accelerator.device).requires_grad_(False).eval()
        return teacher, vae

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, **kwargs):
        self._semantic_kd_loss = None
        if self._pit_cdiff_rf_config is not None:
            if self._pit_cdiff_variance is not None:
                raise RuntimeError("Previous PiT variance forward was not consumed by its FM loss")
            kwargs["return_pixel_variance"] = True
            presence = sar_tokens[:, 3, 0, 0]
            self._pit_cdiff_keep = (presence if condition_keep_mask is None
                                   else presence * condition_keep_mask.to(presence)).detach()
        targets = []
        if self.semantic_teacher is not None:
            microbatch = self.args.main_kd_microbatch_size
            with torch.no_grad():
                for start in range(0, noisy_eo.shape[0], microbatch):
                    stop = min(start + microbatch, noisy_eo.shape[0])
                    packet = sar_tokens[start:stop]
                    with torch.autocast(device_type=noisy_eo.device.type, enabled=False):
                        tokens, _ = self.semantic_teacher_vae(packet[:, :3].float())
                    presence = packet[:, 3, 0, 0]
                    keep = presence if condition_keep_mask is None else presence * condition_keep_mask[start:stop].to(presence)
                    targets.append(teacher_sar_features(self.semantic_teacher, noisy_eo[start:stop],
                        flow_t[start:stop], tokens, keep))
        student_sar = sar_tokens
        if self._sare is not None and self.args.final_phase == "sar" and self.args.phase == "train":
            if self._sare_forward_global_step is None:
                raise RuntimeError("SARE training forward requires the completed optimizer-update clock")
            # The probability schedule uses the exact flow timestep supplied
            # to both teacher and student. Legacy recipes never consumed t.
            timestep_kwargs = ({"flow_t": flow_t} if self._sare_config["variant"]
                               == DISCRETE_ENERGY_VARIANT else {})
            student_sar, stats = self._sare.augment(
                sar_tokens, global_step=self._sare_forward_global_step,
                keep_mask=condition_keep_mask, enabled=True, **timestep_kwargs)
            self._sare_stats.add_(stats)
        if not targets:
            output = super()._training_model_output(noisy_eo, flow_t, sar_tokens=student_sar,
                condition_keep_mask=condition_keep_mask, return_repa_projection=return_repa_projection, **kwargs)
        else:
            output, self._semantic_kd_loss = self.model(
                noisy_eo, flow_t, sar_tokens=student_sar, condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, sar_kd_target=torch.cat(targets).detach(), **kwargs)
        if self._pit_cdiff_rf_config is not None:
            prediction, repa, self._pit_cdiff_variance = output
            # q already crossed the prepared DDP forward output. Keep only this
            # microbatch's live reference until the inherited loop invokes FM.
            return (prediction, repa) if return_repa_projection else prediction
        return output

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        if self._pit_cdiff_rf_config is None:
            return super()._flow_matching_loss(prediction, clean, noisy, flow_t,
                                               predicted_velocity, target_velocity,
                                               global_step=global_step)
        variance, keep = self._pit_cdiff_variance, self._pit_cdiff_keep
        self._pit_cdiff_variance = self._pit_cdiff_keep = None
        if variance is None or keep is None:
            raise RuntimeError("PiT C-Diff RF requires variance from this student's DDP forward")
        loss = pit_cdiff_rf_loss(predicted_velocity, target_velocity, variance, flow_t,
                                 variant=self._pit_cdiff_rf_config["variant"])
        if self._pit_cdiff_stats is not None:
            self._pit_cdiff_stats.add(predicted_velocity, target_velocity, variance, flow_t, keep, loss)
        return loss

    def _record_generator_gradient_diagnostics(self, grad_norm):
        if self._pit_cdiff_stats is not None:
            self._pit_cdiff_stats.add_gradients(
                self.accelerator.unwrap_model(self.model), grad_norm, self.args.max_grad_norm)

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        if self.args.final_phase != "sar":
            return super()._generator_auxiliary_loss(prediction, target, global_step=global_step)
        model = self.accelerator.unwrap_model(self.model)
        skip = getattr(model, "sar_pixel_skip", None)
        diagnostics = ({f"sar_pixel_skip/{key}": value
                        for key, value in skip.last_metrics.items()} if skip is not None else {})
        if not self._main_kd_enabled:
            zero = prediction.detach().new_zeros(())
            return zero, {"sar_dual_kd_enabled": zero, "sar_dual_kd_weight": zero, **diagnostics}
        if self._semantic_kd_loss is None:
            raise RuntimeError("SAR training forward did not produce its semantic KD loss")
        warmup = self.args.main_kd_warmup_steps
        ramp = 1. if warmup == 0 else min(1., max(0., (global_step - 60000 + 1) / warmup))
        weight = self.args.main_kd_weight * ramp
        loss = self._semantic_kd_loss
        self._semantic_kd_loss = None
        return weight * loss, {"sar_dual_kd": loss.detach(), "weighted_sar_dual_kd": weight * loss.detach(),
                               "sar_dual_kd_weight": loss.detach().new_tensor(weight), **diagnostics}

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (f"Main150k {self.args.final_phase}: {count / 1e6:.2f}M trainable G; "
                "EO/SAR three 20k stages, frozen DINOv3-SAT teachers, PiT RGB output; "
                "unconditional EO-only GAN; constant G/D LR5e-5, D weight decay0.01; "
                f"Stage I/II raw validation; Stage III EMA decay={self.args.ema_decay:g} "
                "initialized at GAN start; "
                + ("phase-B raw post-dual SAR KD." if self._main_kd_enabled
                   else "phase-B KD ablation off (teacher and KD loss omitted).")
                + (" EO-LPA and all EO dual-DiT towers train at LR5e-5."
                   if self._eo_stream_policy is not None else "")
                + (f" EO dual-tower gradient checkpointing active={model.eo_stream_gradient_checkpointing}, "
                   f"configured start={getattr(self.args, 'main_eo_gradient_checkpointing_start_step', None)}."
                   if getattr(self.args, "main_eo_gradient_checkpointing", False) else "")
                + (f" FM replaced by shared-feature C-Diff RF NLL "
                   f"(beta={self._pit_cdiff_rf_config['exponent']}, "
                   f"kernel={self._pit_cdiff_rf_config['kernel_factor']:g})."
                   if self._pit_cdiff_rf_config is not None else "")
                + (" EO/SAR dual DiT gradient checkpointing "
                   + (f"starts at completed step {self.args.main_dual_stream_checkpoint_start_step}."
                      if getattr(self.args, "main_dual_stream_checkpoint_start_step", None) is not None
                      else "enabled throughout Phase B.")
                   if getattr(self.args, "main_dual_stream_gradient_checkpointing", False) else ""))


class Main150KEOTrainer(Main150KABMixin, FinalEOTrainer):
    pass


class Main150KSARTrainer(Main150KABMixin, FinalSARTrainer):
    pass
