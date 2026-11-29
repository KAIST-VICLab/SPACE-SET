"""QXS B120k -> C150k: single-call t=0 UFM with always-on perceptual/GAN losses."""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from safetensors.torch import load_model

import reflow_main150k_phase_c_train as legacy
from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_pixel_model import _load_reflowset_transformer_class
from reflow_pit_model import PiTSARModel
from reflow_pit_cfg_lpips_distill import (
    FrozenPiTCFGTeacher, PIT_TEACHER_SAMPLING, compute_teacher_lpips_endpoint_loss,
)
from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT, pit_cdiff_rf_config, pit_cdiff_rf_loss
from reflow_sar_pixel_skip import sar_pixel_skip_config
from reflow_sare import SAREConfig, SAREStatistics, GEOSET_GAMMA_L16_L8_VARIANT
from reflow_main150k_sare_state import validate_sare_checkpoint, SARE_RNG_PATTERN
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_qxs_ufm_1step_state import (
    PhaseCGammaAugmenter, phase_c_gamma_config, GENERATOR_GROUP_NAMES,
    carry_phase_b_generator_adam, initialize_phase_c_scheduler,
    validate_phase_c_gamma_checkpoint,
)

SOURCE_STEP, END_STEP = 120000, 150000
MARKER = "qxs_ufm_1step_phase_c"
REVISION = "qxs_ufm_1step_gamma16_8_joint_eo_ufmweight05_v2"
UFM_LOSS_WEIGHT = .5
REPA_LOSS_WEIGHTS = (.25, .5)
PHASE_C_OPTIONS = {
    **legacy.PHASE_C_OPTIONS,
    "batch_size": 16, "gradient_accumulation_steps": 2,
    "eo_stream_gradient_checkpointing": True,
    "sar_speckle": True, "sar_speckle_experiment": GEOSET_GAMMA_L16_L8_VARIANT,
    "sar_speckle_seed": 20261029,
    "flow_matching_loss_weight": UFM_LOSS_WEIGHT,
    "force_zero_t_ratio": 1., "second_step_condition_drop_prob": 0.,
    "unroll_inherited_grad_scale": 1.,
    "teacher_l1_weight": 1., "teacher_l1_final_scale": 1.,
    "teacher_lpips_weight": .5, "teacher_dino_weight": .5,
    "pixelgen_lpips_weight": 1., "pixelgen_dino_weight": 1.,
    "pixelgen_t_min": 0., "patchgan_clean_t_min": 0., "pixelgen_time_gamma": 0.,
    "num_inference_steps": 1, "guidance_scale": 1.,
    "guidance_interval_min": 0., "guidance_interval_max": 1.,
}
TRAINING_TIMESTEPS = {"type": "fixed", "timesteps": [0.], "student_calls": 1}
VALIDATION_SAMPLING = {"sampler": "euler", "num_inference_steps": 1,
                       "timesteps": [0.], "guidance_scale": 1., "nfe": 1}
FILES = ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
         "custom_checkpoint_0.pkl", "ema.safetensors", "ema_state.json")


def _require_checkpoint_files(path, state):
    for name in (*FILES, *(f"random_states_{i}.pkl" for i in range(state["num_processes"]))):
        if not (path / name).is_file():
            raise ValueError(f"Full training checkpoint is missing {path / name}")


def validate_phase_b_source(checkpoint):
    path, metadata, state = legacy.read_checkpoint(checkpoint)
    legacy._validate_main_curriculum(metadata)
    if (metadata.get("architecture") != "PiTSARModel"
            or metadata.get("final_phase") != "sar"
            or type(state.get("global_step")) is not int or state["global_step"] != SOURCE_STEP
            or metadata.get("weights_variant", "raw") != "raw"
            or metadata.get("prediction_type") != "x0" or metadata.get("output_head") != "pit"
            or metadata.get("flow_time_convention") != "unscaled"):
        raise ValueError("UFM Phase C requires the completed raw joint-EO Phase B120000 checkpoint")
    backbone = metadata["reflow_backbone_config"]
    if (metadata.get("pit_cdiff_rf") != pit_cdiff_rf_config(variant=PIT_CDIFF_RF_BETA1_VARIANT)
            or backbone.get("pit_cdiff_rf_config") != metadata["pit_cdiff_rf"]
            or backbone.get("sar_pixel_skip_config") != sar_pixel_skip_config()
            or backbone.get("train_eo") is not True
            or backbone.get("eo_learning_rate_scale") != 1.
            or backbone.get("train_repa_projector") is not True):
        raise ValueError("Source must preserve beta1/no-half UFM, SAR CNN/time gate and joint EO")
    if (metadata.get("patchgan_discriminator_type") != "dino_multilayer"
            or metadata.get("patchgan_condition_source") is not None
            or metadata["main150k_curriculum"].get("ab_gan", {}).get("input") != "eo_only"):
        raise ValueError("Source discriminator must be the trained unconditional DINO heads")
    if (state.get("num_processes") != 2
            or state.get("batch_size", 0) * state.get("gradient_accumulation_steps", 0) * 2 != 64):
        raise ValueError("Source must use the current two-rank effective batch64 recipe")
    seed = metadata.get("sar_speckle", {}).get("seed")
    validate_sare_checkpoint(path, seed, num_processes=2, variant=GEOSET_GAMMA_L16_L8_VARIANT)
    legacy.validate_ema_state(metadata, state)
    if metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999:
        raise ValueError("Phase B120k EMA0.999 is required for the endpoint teacher")
    _require_checkpoint_files(path, state)
    ema = json.loads((path / "ema_state.json").read_text())
    if (ema.get("decay") != .999 or ema.get("start_step") != metadata.get("ema_start_step")
            or ema.get("num_updates") != metadata.get("ema_num_updates")
            or ema.get("start_step") + ema.get("num_updates") != SOURCE_STEP):
        raise ValueError("Phase B EMA history must reach update120000")
    return metadata, state


def phase_c_contract(args):
    source = Path(args.source_checkpoint).resolve()
    keys = set(PHASE_C_OPTIONS) | {
        "seed", "final_num_processes", "gamma", "flow_timestep_eps", "flow_time_convention",
        "max_grad_norm", "patchgan_max_grad_norm", "repa_model_name_or_path", "repa_revision",
        "repa_block", "repa_dim", "repa_input_size", "repa_teacher_dtype",
        "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "dino_layers",
        "dino_feature_dim", "dino_hidden_dim", "train_feeder", "train_feeder_args",
        "test_feeder", "test_feeder_args",
    }
    # Smoke run limits and validation frequency do not change the trained objective.
    keys -= {"val_len", "eval_update_interval", "full_val_metrics", "val_distribution_metrics"}
    return {
        "version": 1, "revision": REVISION, "source_step": SOURCE_STEP, "end_step": END_STEP,
        "source_checkpoint": str(source),
        "source_model_config_sha256": hashlib.sha256((source / MODEL_CONFIG_NAME).read_bytes()).hexdigest(),
        "teacher_checkpoint": str(Path(args.teacher_checkpoint).resolve()), "teacher_weights": "ema",
        "recipe": {key: copy.deepcopy(getattr(args, key)) for key in sorted(keys)},
        "teacher_sampling": copy.deepcopy(PIT_TEACHER_SAMPLING),
        "teacher_sar": "unaugmented", "student_sar": "one_Gamma_draw_for_single_call_LPA_and_CNN",
        "gamma": phase_c_gamma_config(args.sar_speckle_seed),
        # Preserve the existing .5 contract byte-for-byte for native resumes.
        "objective": (".5*U(pred-GT,q0)+" + (".25" if args.repa_loss_weight == .25 else ".5")
                      + "*REPA+LPIPS_GT+DINO_GT+MAE_teacher+.5*LPIPS_teacher+.5*DINO_teacher+.6*GAN; beta1; no Gaussian half inside U"),
        "training_timesteps": copy.deepcopy(TRAINING_TIMESTEPS),
        "validation_sampling": copy.deepcopy(VALIDATION_SAMPLING),
        "optimizer_transition": "preserve_all_nine_G_roles_and_D_Adam; frozen_REPA_role_reserved",
        "ema_initialization": "fresh_from_raw_at_120000",
    }


def make_contract(args, *, num_processes=None):
    if num_processes is not None and num_processes != args.final_num_processes:
        raise ValueError("UFM process count differs from the requested recipe")
    return phase_c_contract(args)


def validate_native_checkpoint(checkpoint, expected=None):
    path, metadata, state = legacy.read_checkpoint(checkpoint)
    marker = metadata.get(MARKER, {})
    if (marker.get("version") != 1 or marker.get("revision") != REVISION
            or metadata.get("architecture_revision") != REVISION
            or metadata.get("final_phase") != "full"
            or type(state.get("global_step")) is not int
            or not SOURCE_STEP <= state["global_step"] <= END_STEP):
        raise ValueError("Expected a native QXS one-step UFM Phase C checkpoint")
    if expected is not None and marker != expected:
        raise ValueError("Native UFM source, batch or training recipe differs")
    recipe = marker["recipe"]
    if recipe.get("flow_matching_loss_weight") != UFM_LOSS_WEIGHT:
        raise ValueError("Native one-step UFM requires external loss weight0.5")
    if recipe.get("repa_loss_weight") not in REPA_LOSS_WEIGHTS:
        raise ValueError("Native one-step UFM requires REPA weight0.25 or0.5")
    if (state["num_processes"] != recipe["final_num_processes"]
            or state["batch_size"] != recipe["batch_size"]
            or state["gradient_accumulation_steps"] != recipe["gradient_accumulation_steps"]):
        raise ValueError("Native UFM batch topology differs; resume the recorded batch and accumulation")
    _require_checkpoint_files(path, state)
    config = phase_c_gamma_config(recipe["sar_speckle_seed"])
    if metadata.get("sar_speckle") != config or metadata.get("sar_speckle_enabled") is not True:
        raise ValueError("Native Phase C must retain its active Gamma16/8 recipe")
    validate_phase_c_gamma_checkpoint(path, recipe["sar_speckle_seed"],
                                      state["num_processes"], state["global_step"])
    ema = json.loads((path / "ema_state.json").read_text())
    if (metadata.get("weights_variant", "raw") != "raw"
            or metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999
            or ema.get("decay") != .999 or ema.get("start_step") != SOURCE_STEP
            or metadata.get("ema_start_step") != SOURCE_STEP
            or type(ema.get("num_updates")) is not int
            or not 0 <= ema["num_updates"] <= state["global_step"] - SOURCE_STEP
            or metadata.get("ema_num_updates") != ema["num_updates"]):
        raise ValueError("Native UFM EMA state/metadata differs from the fresh C evaluation history")
    return metadata, state


def build_model(metadata, *, model_class=PiTSARModel):
    """Reconstruct all source tensor names, including CNN/gate/q, without a download."""
    backbone = metadata["reflow_backbone_config"]
    pit = copy.deepcopy(backbone["pixel_pit"])
    for name in ("type", "version", "hidden_size", "patch_size"):
        pit.pop(name)
    with torch.random.fork_rng(devices=[]):
        options = {key: backbone[key] for key in (
            "in_channels", "hidden_size", "depth", "num_heads", "mlp_ratio", "axes_dim",
            "theta", "sample_size", "double_blocks", "double_merge")}
        options["out_channels"] = backbone["pretrained_output_channels"]
        model = model_class(
            _load_reflowset_transformer_class()(**options),
            patch_size=16, opt_token_dim=backbone["opt_token_dim"],
            opt_patch_embed_type=backbone["opt_patch_embed_type"],
            opt_patch_embed_bottleneck_dim=backbone["opt_patch_embed_bottleneck_dim"],
            repa_dim=backbone["repa_dim"], repa_block=backbone["repa_block"],
            train_repa=True, train_eo=True, freeze_eo=False, eo_learning_rate_scale=1.,
            pit_config=pit, sar_pixel_skip_config=backbone["sar_pixel_skip_config"],
            pit_cdiff_rf_config=backbone["pit_cdiff_rf_config"], zero_init_prediction_head=False,
        )
    if model.backbone_config() != backbone:
        raise ValueError("Reconstructed joint-EO source architecture differs from saved metadata")
    return model


class QXSUFMConstantLR(legacy.MainPhaseCConstantLR):
    def initialize_from_phase_b(self, saved, old_optimizer):
        initialize_phase_c_scheduler(self, saved, old_optimizer)


class QXSPhaseBEndpointTeacher(FrozenPiTCFGTeacher):
    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cpu", microbatch_size=1):
        metadata, _ = validate_phase_b_source(checkpoint)
        with torch.random.fork_rng(devices=[]):
            model = build_model(metadata, model_class=PiTSARModel)
            model.disable_gradient_checkpointing()
            model.disable_eo_gradient_checkpointing()
            model.pixel_pit.gradient_checkpointing = False
            load_model(model, str(Path(checkpoint) / "ema.safetensors"), strict=True, device="cpu")
            teacher = cls(model, microbatch_size=microbatch_size, checkpoint=checkpoint).to(device)
            teacher.weights_variant = "ema"
            return teacher


class QXSUFMOneStepTrainer(legacy.Main150KPhaseCTrainer):
    def _progress(self, message):
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [ufm-one-step] {message}", flush=True)

    def __init__(self, args, data_loader):
        self._source_metadata, _ = validate_phase_b_source(args.source_checkpoint)
        if Path(args.teacher_checkpoint).resolve() != Path(args.source_checkpoint).resolve():
            raise ValueError("Student raw and teacher EMA must come from the same Phase B120k")
        if self._source_metadata["sar_speckle"]["seed"] != args.sar_speckle_seed:
            raise ValueError("Phase C must retain the Phase B augmentation RNG seed")
        source_recipe = self._source_metadata["main150k_curriculum"]["recipe"]
        for key in ("repa_model_name_or_path", "repa_revision", "repa_block", "repa_dim",
                    "train_feeder", "train_feeder_args", "test_feeder", "test_feeder_args"):
            if key in source_recipe and source_recipe[key] != getattr(args, key):
                raise ValueError(f"Source and C data/representation setting differs: {key}")
        self._sare_config = phase_c_gamma_config(args.sar_speckle_seed)
        self._sare = self._sare_stats = None
        self._sare_forward_global_step = None
        self._experiment_marker = phase_c_contract(args)
        _, metadata, _ = legacy.read_checkpoint(args.resume_from_checkpoint)
        self._experiment_initial_transition = MARKER not in metadata
        self.teacher_endpoint = None
        self._teacher_endpoint_target = self._one_step_output = None
        self._teacher_gan_real_target = self._teacher_gan_prediction = None
        self._normalization_log_sum, self._normalization_log_count = None, 0
        self._one_step_loss_logs = {}
        self._best_metrics, self.source_best_dists = {}, {}
        self._scheduled_validation_enabled = False
        self._scheduled_validation_log = None
        self._progress_time = time.monotonic()
        self._first_training_forward = True
        args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
        ReFlowPixelTrainer.__init__(self, args, data_loader)
        if self.lr_scheduler.last_epoch != self.resume_global_step:
            raise ValueError("UFM scheduler and absolute update clock differ")
        self.lr_scheduler.bind_optimizers(
            self.discriminator_optimizer, [args.learning_rate] * len(self.optimizer.param_groups))
        self.current_step_in_epoch = self.resume_step_in_epoch
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _build_model(self):
        model = build_model(self._source_metadata)
        model.disable_gradient_checkpointing()
        model.enable_eo_gradient_checkpointing()
        model.pixel_pit.gradient_checkpointing = True
        model.sar_pixel_skip.cnn_gradient_checkpointing = True
        return model

    def _configure_trainable_parameters(self):
        # Reserve the source REPA Adam role before freezing its tensors.
        model = self.model
        model.configure_no_kd_trainability(train_repa=True, train_eo=True,
                                          freeze_eo=False, eo_learning_rate_scale=1.)
        self._source_optimizer_groups = model.no_kd_parameter_groups(
            self.args.learning_rate, self.args.weight_decay)
        if tuple(group["name"] for group in self._source_optimizer_groups) != GENERATOR_GROUP_NAMES:
            raise ValueError("Current UFM student must preserve all nine Phase B Adam roles")
        model.configure_no_kd_trainability(train_repa=False, train_eo=True,
                                          freeze_eo=False, eo_learning_rate_scale=1.)

    def _optimizer_parameter_groups(self):
        return self._source_optimizer_groups

    def _set_training_mode(self):
        ReFlowPixelTrainer._set_training_mode(self)
        if self.teacher_endpoint is not None:
            self.teacher_endpoint.eval()

    def _build_lr_scheduler(self):
        return QXSUFMConstantLR(self.optimizer, learning_rate=self.args.learning_rate,
                               discriminator_learning_rate=self.args.patchgan_learning_rate)

    def _build_endpoint_teacher(self):
        return QXSPhaseBEndpointTeacher.from_checkpoint(
            self.args.teacher_checkpoint, device=self.accelerator.device,
            microbatch_size=self.args.teacher_microbatch_size)

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path, metadata, _ = legacy.read_checkpoint(checkpoint_path)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if MARKER not in metadata:
            validate_phase_b_source(path)
            if path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata:
                raise ValueError("Student must restore the configured Phase B120k source")
        else:
            validate_native_checkpoint(path, self._experiment_marker)
            if metadata["reflow_backbone_config"] != self.accelerator.unwrap_model(self.model).backbone_config():
                raise ValueError("Native UFM architecture differs")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not self._experiment_initial_transition:
            ReFlowPixelTrainer._load_resume_state(self, checkpoint_path, state, topology_transition)
            self._best_metrics = copy.deepcopy(state.get("best_metrics", {}))
            self.source_best_dists = copy.deepcopy(state.get("source_best_dists", {}))
            return
        path = Path(checkpoint_path)
        old_adam = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
        old_schedule = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
        optimizer = self.optimizer
        while hasattr(optimizer, "optimizer"):
            optimizer = optimizer.optimizer
        carried = carry_phase_b_generator_adam(optimizer, old_adam)
        self.lr_scheduler.initialize_from_phase_b(old_schedule, old_adam)
        load_model(self.accelerator.unwrap_model(self.model), str(path / "model.safetensors"),
                   strict=True, device="cpu")
        optimizer.load_state_dict(carried)
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        d_optimizer = self.discriminator_optimizer
        while hasattr(d_optimizer, "optimizer"):
            d_optimizer = d_optimizer.optimizer
        saved_d = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True)
        carried_d = legacy.carry_phase_b_discriminator_adam(d_optimizer, saved_d, discriminator)
        load_model(discriminator, str(path / "model_1.safetensors"), strict=True, device="cpu")
        d_optimizer.load_state_dict(carried_d)
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state["num_processes"])
        self.accelerator.step = 0
        self.source_best_dists = copy.deepcopy(state.get("best_dists_by_stage", {}))
        self._best_metrics = {}

    def _resume(self, checkpoint_path):
        ReFlowPixelTrainer._resume(self, checkpoint_path)
        self._sare = PhaseCGammaAugmenter(seed=self.args.sar_speckle_seed,
            rank=self.accelerator.process_index, device=self.accelerator.device)
        self._sare_stats = SAREStatistics.zeros(self.accelerator.device, variant=GEOSET_GAMMA_L16_L8_VARIANT)
        saved = torch.load(Path(checkpoint_path) / SARE_RNG_PATTERN.format(rank=self.accelerator.process_index),
                           map_location="cpu", weights_only=True)
        if self._experiment_initial_transition:
            self._sare.load_phase_b_state(saved["augmentation"])
        else:
            self._sare.load_state_dict(saved["augmentation"])

    def _save_training_state_unlocked(self, directory, global_step, epoch, *, step_in_epoch=None):
        self.accelerator.wait_for_everyone()
        Path(directory).mkdir(parents=True, exist_ok=True)
        path = Path(directory) / SARE_RNG_PATTERN.format(rank=self.accelerator.process_index)
        temp = path.with_suffix(".tmp")
        torch.save({"global_step": global_step, "num_processes": self.accelerator.num_processes,
                    "augmentation": self._sare.state_dict()}, temp)
        temp.replace(path)
        self.accelerator.wait_for_everyone()
        super()._save_training_state_unlocked(directory, global_step, epoch, step_in_epoch=step_in_epoch)

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        self._sare_forward_global_step = global_step
        return {}  # Phase A semantic KD and adapter REL are disabled in C.

    def _sample_training_timesteps(self, batch_size, global_step):
        return torch.zeros(batch_size, device=self.accelerator.device)

    def _make_training_noisy_pixels(self, clean, noise, flow_t):
        return noise

    def _training_bridge_model_kwargs(self, noise, flow_t):
        return {"teacher_initial_noise": noise}

    def _training_patchgan_selection_probability(self):
        return 1.

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, teacher_initial_noise=None, **kwargs):
        if (kwargs or self.teacher_endpoint is None or teacher_initial_noise is not noisy_eo
                or flow_t.shape != (noisy_eo.shape[0],) or not bool((flow_t == 0).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("One-step UFM requires original noise, t=0 and fully conditioned SAR")
        if self._one_step_output is not None or self._teacher_endpoint_target is not None:
            raise RuntimeError("Previous one-step output was not consumed")
        self._one_step_loss_logs = {}
        try:
            # Teacher sees the original SAR and original noise, before augmentation.
            with torch.no_grad(), self.accelerator.autocast():
                self._teacher_endpoint_target = self.teacher_endpoint.generate(
                    sar_tokens, teacher_initial_noise).detach()
            student_sar, stats = self._sare.augment(
                sar_tokens, global_step=self._sare_forward_global_step,
                keep_mask=condition_keep_mask, enabled=True)
            self._sare_stats.add_(stats)
            prediction, projected, variance = self.model(
                noisy_eo, flow_t, sar_tokens=student_sar,
                condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, return_pixel_variance=True)
            # Keep integration/loss consumers in FP32, as in the established C path.
            prediction = prediction.float()
            self._one_step_output = (prediction, projected, variance)
            return (prediction, projected) if return_repa_projection else prediction
        except BaseException:
            self._one_step_output = self._teacher_endpoint_target = None
            self._one_step_loss_logs = {}
            raise

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        output = self._one_step_output
        if output is None or prediction is not output[0] or not bool((flow_t == 0).all()):
            raise RuntimeError("UFM must use this microbatch's single t=0 prediction and variance")
        raw_loss = pit_cdiff_rf_loss(
            prediction, clean, output[2], flow_t, variant=PIT_CDIFF_RF_BETA1_VARIANT)
        # External objective weight only; the beta1/no-half kernel stays intact.
        loss = self.args.flow_matching_loss_weight * raw_loss
        self._one_step_loss_logs.update({
            "train/ufm_t0": raw_loss.detach(), "train/ufm_total": loss.detach(),
            "train/ufm_loss_weight": self.args.flow_matching_loss_weight,
            "train/variance_t0": output[2].detach().mean(),
        })
        return loss

    def _training_repa_output(self, projected, target, flow_t):
        output = self._one_step_output
        if output is None or projected is not output[1] or not bool((flow_t == 0).all()):
            raise RuntimeError("REPA must use this microbatch's single t=0 feature projection")
        result = ReFlowPixelTrainer._training_repa_output(self, projected, target, flow_t)
        self._one_step_loss_logs["train/repa_t0"] = result.unweighted_loss.detach()
        return result

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        teacher, output = self._teacher_endpoint_target, self._one_step_output
        if teacher is None or output is None or prediction is not output[0]:
            raise RuntimeError("Teacher losses must consume this microbatch's single prediction")
        try:
            terms = compute_teacher_lpips_endpoint_loss(
                prediction, teacher, self.pixelgen_loss_fn,
                l1_weight=self.args.teacher_l1_weight,
                lpips_weight=self.args.teacher_lpips_weight,
                dino_weight=self.args.teacher_dino_weight)
            logs = {f"train/teacher_endpoint_{name}": value.detach()
                    for name, value in terms.items()}
            logs.update(self._one_step_loss_logs)
            logs.update({"train/relation_computed": 0., "train/teacher_endpoint_l1_t0": terms["l1"].detach()})
            return terms["total"], logs
        finally:
            self._teacher_endpoint_target = self._one_step_output = None
            self._one_step_loss_logs = {}

    def _training_extra_log_scalars(self, global_step):
        # Skip the unroll hooks so logs cannot silently describe a second call.
        from reflow_pit_frozen_dual_cfgdistill90k_train import FrozenDualCFGDistill90KTrainer
        result = FrozenDualCFGDistill90KTrainer._training_extra_log_scalars(self, global_step)
        result["train/lr_factor"] = result.pop("train/cosine_factor")
        result.update({
            "train/frozen_dual_branches": 0., "train/dual_branches_trainable": 1.,
            "train/repa_projector_trainable": 0., "train/relation_enabled": 0.,
            "train/student_inference_steps": 1., "train/student_calls_per_sample": 1.,
            "train/fixed_timestep": 0., "train/non_gan_normalization_enabled": 0.,
            "train/gan_weight": self.args.patchgan_loss_weight,
            "train/gan_final_selected_fraction": 1.,
            "train/discriminator_loss_weight": self._patchgan_discriminator_loss_weight(global_step),
            "train/discriminator_uses_sar": 0., "train/gan_real_is_teacher": 0.,
            "train/eo_stream_gradient_checkpointing": 1.,
            "train/pit_gradient_checkpointing": 1., "train/pixelgen_feature_checkpointing": 1.,
            "train/ema_enabled": float(self._ema_enabled()), "train/ema_decay": self.args.ema_decay,
        })
        raw = self.accelerator.reduce(self._sare_stats.raw, reduction="sum")
        result.update({f"phase_c_gamma/{key}": value for key, value in
            SAREStatistics.from_tensor(raw, variant=GEOSET_GAMMA_L16_L8_VARIANT).metrics().items()})
        self._sare_stats.raw.zero_()
        return result

    def _training_recipe(self):
        recipe = ReFlowPixelTrainer._training_recipe(self)
        recipe.update(num_iter=END_STEP, num_inference_steps=1,
                      flow_matching_loss_weight=self.args.flow_matching_loss_weight,
                      training_timestep_sampling=copy.deepcopy(TRAINING_TIMESTEPS))
        return recipe

    def _model_metadata(self):
        # Build explicit metadata: the legacy Phase-C builder hardcodes a two-step
        # validation contract and teacher-L1 aggregation and cannot describe this arm.
        from reflow_dino_normalization import dino_image_normalization
        model = self.accelerator.unwrap_model(self.model)
        normalization = dino_image_normalization(
            None, model_name_or_path=self.args.repa_model_name_or_path,
            revision=self.args.repa_revision, cache_dir=self.args.cache_dir)
        curriculum = copy.deepcopy(self._source_metadata["main150k_curriculum"])
        curriculum["sar_speckle"] = copy.deepcopy(self._sare_config)
        return {
            "architecture": "PiTSARModel", "architecture_revision": REVISION,
            "final_phase": "full", "prediction_type": "x0", "output_head": "pit", "weights_variant": "raw",
            MARKER: copy.deepcopy(self._experiment_marker),
            "objective": self._experiment_marker["objective"],
            "main150k_curriculum": curriculum,
            "reflow_backbone_config": model.backbone_config(),
            "pit_config": copy.deepcopy(self._source_metadata.get("pit_config")),
            "source_checkpoint": self.args.source_checkpoint, "teacher_checkpoint": self.args.teacher_checkpoint,
            "source_step": SOURCE_STEP, "source_global_step": SOURCE_STEP, "end_step": END_STEP,
            "remaining_updates": END_STEP - SOURCE_STEP,
            "training_recipe": self._training_recipe(),
            "training_timestep_sampling": copy.deepcopy(TRAINING_TIMESTEPS),
            "validation_sampling": copy.deepcopy(VALIDATION_SAMPLING),
            "teacher_sampling": copy.deepcopy(PIT_TEACHER_SAMPLING),
            "teacher_weights_variant": "ema", "teacher_initial_noise_source": "original_noise_before_student_forward",
            "teacher_losses_timestep_weighting": "none", "teacher_l1_weight": self.args.teacher_l1_weight,
            "teacher_l1_reduction": "single_output_mean_absolute_error",
            "teacher_lpips_weight": self.args.teacher_lpips_weight, "teacher_dino_weight": self.args.teacher_dino_weight,
            "teacher_auxiliary_loss_enabled": True, "teacher_dino_in_non_gan_sum": True,
            "flow_matching_target": "velocity_residual_t0=prediction-GT",
            "flow_matching_loss_weight": self.args.flow_matching_loss_weight,
            "repa_target": "paired_GT_EO", "pixelgen_target": "paired_GT_EO",
            "repa_loss_weight": self.args.repa_loss_weight, "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim, "repa_model_name_or_path": self.args.repa_model_name_or_path,
            "repa_revision": self.args.repa_revision, "repa_teacher_frozen": True,
            "dino_image_normalization": {"profile": normalization.profile,
                                         "mean": list(normalization.mean), "std": list(normalization.std)},
            "train_dual_branches": True, "train_repa_projector": False,
            "freeze_eo_branch": False, "freeze_sar_branch": False,
            "generator_optimizer_group_names": list(GENERATOR_GROUP_NAMES),
            "generator_trainable_parameter_prefixes": [
                "sar_patch_embed", "opt_patch_embed", "transformer.double_stream", "transformer.blocks",
                "transformer.time_in", "pixel_pit", "sar_pixel_skip", "pixel_variance_head"],
            "repa_optimizer_policy": "frozen_parameters_with_retained_source_Adam_slots",
            "relation_loss_weight": 0., "relation_enabled": False, "relation_computed": False,
            "sar_dual_kd": {"enabled": False, "source_only": True},
            "non_gan_normalization": False, "loss_normalization": {"enabled": False, "formula": "S+0.6*GAN"},
            "condition_drop_prob": 0., "force_zero_t_ratio": 1., "flow_timestep_sampling": "uniform",
            "student_calls_per_sample": 1, "patch_size": self.args.patch_size,
            "gamma": self.args.gamma, "flow_timestep_eps": self.args.flow_timestep_eps,
            "guidance_scale": 1., "guidance_interval_min": 0., "guidance_interval_max": 1., "sway_sampling_coef": 0.,
            "eval_update_interval": self.args.eval_update_interval,
            "gradient_checkpointing": False, "pit_gradient_checkpointing": True, "pixelgen_feature_checkpointing": True,
            "main_eo_gradient_checkpointing": True, "main_eo_gradient_checkpointing_start_step": SOURCE_STEP,
            "checkpointing_scope": "EO_dual_pre_and_post_single_student_call; PiT; SAR_CNN; perceptual",
            "sar_speckle": copy.deepcopy(self._sare_config), "sar_speckle_active_phase": "full",
            "sar_speckle_enabled": True, "teacher_sar_augmentation": False,
            "student_sar_augmentation_shared_between_LPA_and_CNN": True,
            "pit_cdiff_rf": copy.deepcopy(model.pit_cdiff_rf_config),
            "sar_pixel_skip": copy.deepcopy(model.sar_pixel_skip_config),
            "ema_initialization": "fresh_from_raw_phase_b120000",
            **self._ema_metadata(), **self._flow_time_metadata(), **self._inference_metadata(),
            **self._dists_metadata(), **self._pixelgen_metadata(), **self._perceptual_time_metadata(),
            **self._patchgan_metadata(), "pixrestore_discriminator_loss_weight": .6,
            "patchgan_real_source": "clean_eo",
        }

    def _val_with_current_weights(self, test_log, epoch, val_len=100, *, global_step=None):
        # Explicitly bypass CFGLastValidationMixin: Euler1/CFG1 performs one call.
        if self.args.num_inference_steps != 1 or self.args.guidance_scale != 1.:
            raise ValueError("One-step validation requires exactly one conditional call")
        result = ReFlowPixelTrainer._val_with_current_weights(
            self, test_log, epoch, val_len, global_step=global_step)
        self.last_validation_metrics.update(nfe=1, inference_steps=1, guidance_scale=1.)
        if self.accelerator.is_main_process:
            self._tensorboard_add_scalars({"validation/nfe": 1.}, self.current_global_step)
            if test_log is not None:
                test_log.write("One-step conditional inference: t=0, NFE=1.\n")
        return result

    def val(self, test_log, epoch, val_len=None, *, global_step=None):
        if self.args.ufm_smoke_steps:
            # Bypass legacy full-dataset/best-export wrapper for a bounded smoke.
            python_rng, numpy_rng = random.getstate(), np.random.get_state()
            devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
            try:
                with torch.random.fork_rng(devices=devices):
                    return ReFlowPixelTrainer.val(
                        self, test_log, epoch, self.args.val_len, global_step=global_step)
            finally:
                random.setstate(python_rng)
                np.random.set_state(numpy_rng)
        return super().val(test_log, epoch, val_len, global_step=global_step)

    def _after_training_update(self, global_step, epoch):
        if self.args.ufm_smoke_steps:
            self._progress(f"UFM smoke update {global_step} complete")
            return
        super()._after_training_update(global_step, epoch)

    @property
    def model_summary(self):
        return (
            "QXS UFM one-step C120k->150k: one fully SAR-conditioned student call at t=0; "
            "0.5*U(pred-GT,q0), beta1/no-half kernel. GT LPIPS/DINO1 each; teacher MAE1, LPIPS/DINO0.5 each; "
            f"REPA{self.args.repa_loss_weight:g}, unconditional GAN G/D0.6 real=GT; all losses enabled at t=0. "
            "Joint EO/SAR LR5e-5; CNN/time gate/q retained; REPA projector frozen with reserved Adam. "
            "Gamma16/8 p0.5 strength0.5; frozen B120k EMA teacher sees original SAR. "
            "EO dual/PiT/CNN/perceptual checkpointing ON; shared/SAR towers OFF. "
            "G/D Adam retained, fresh C EMA0.999 from raw; Euler1 CFG1 evaluation (1 NFE).")


def get_parser():
    from spaceset_core.config.arguments import add_main_lfa_endpoint
    parser = legacy.get_parser()
    add_main_lfa_endpoint(parser, END_STEP)
    parser.description = __doc__
    parser.add_argument("--eo-stream-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--ufm-smoke-steps", type=int, default=0)
    if "val_distribution_metrics" not in {action.dest for action in parser._actions}:
        parser.add_argument("--val-distribution-metrics", action=argparse.BooleanOptionalAction, default=True)
    parser.set_defaults(**{name: value for name, value in PHASE_C_OPTIONS.items()
                           if name in {action.dest for action in parser._actions}})
    return parser


def parse_training_args(argv=None):
    from reflow_pixel_main import merge_yaml_config
    from reflow_main150k_data import validate_geometry
    parser = get_parser()
    previous = sys.argv
    if argv is not None:
        sys.argv = [previous[0], *argv]
    try:
        args = merge_yaml_config(parser)
    finally:
        sys.argv = previous
    if not 0 <= args.ufm_smoke_steps <= 20:
        parser.error("--ufm-smoke-steps must be in [0,20]")
    flexible = {"batch_size", "gradient_accumulation_steps", "repa_loss_weight"}
    if args.repa_loss_weight not in REPA_LOSS_WEIGHTS:
        parser.error("One-step UFM supports only --repa-loss-weight 0.25 or 0.5")
    if args.ufm_smoke_steps:
        flexible |= {"val_len", "eval_update_interval", "full_val_metrics", "val_distribution_metrics"}
    for name, value in PHASE_C_OPTIONS.items():
        if name in flexible:
            continue
        if name != "save_best_model" and hasattr(args, name) and getattr(args, name) != value:
            parser.error(f"QXS one-step UFM fixes {name}={value!r}")
        setattr(args, name, copy.deepcopy(value))
    if (args.final_num_processes != 2
            or (args.batch_size, args.gradient_accumulation_steps) not in ((16, 2), (8, 4))):
        parser.error("Use two GPUs with batch16/accum2 or batch8/accum4 (effective64)")
    if (args.phase != "train" or not args.resume_from_checkpoint or args.init_from_pixel_checkpoint
            or getattr(args, "cdiff_loss", False) or getattr(args, "fixmod_joint", False)):
        parser.error("Use full Phase B120k/native UFM state without unrelated confidence/fixmod heads")
    if (args.prediction_type != "x0" or args.patch_size != 16 or args.gamma != 1.
            or args.flow_time_convention != "unscaled" or args.flow_timestep_eps != .05):
        parser.error("UFM requires native PiT x0/unscaled flow, gamma1 and denominator floor0.05")
    for name in ("source_checkpoint", "teacher_checkpoint", "resume_from_checkpoint"):
        setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    if args.source_checkpoint != args.teacher_checkpoint:
        parser.error("Source raw and EMA teacher must share the Phase B120000 checkpoint")
    validate_geometry(args)
    args.checkpoint_milestone_steps = [130000, 140000, END_STEP]
    args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
    return args


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = QXSUFMOneStepTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "qxs_ufm_1step_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = (
            Report(args.work_dir, "qxs_ufm_1step_val") if trainer.accelerator.is_main_process else None)
        trainer._scheduled_validation_enabled = not bool(args.ufm_smoke_steps)
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        stop = args.main_stop_at
        if step > stop:
            raise ValueError(f"Resume checkpoint {step} is beyond the requested LFA endpoint {stop}")
        if args.ufm_smoke_steps:
            stop = min(stop, step + args.ufm_smoke_steps)
            args.num_iter = stop
            if trainer.accelerator.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(trainer.accelerator.device)
        while step < stop:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("No optimizer update completed")
            if step >= stop:
                break
            if trainer.current_step_in_epoch == len(trainer.train_data_loader):
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
        if args.ufm_smoke_steps:
            trainer.val(trainer._scheduled_validation_log, epoch, global_step=step)
            args.num_iter = END_STEP
        trainer.save_training_state(Path(args.work_dir) / "latest", step, epoch,
                                    step_in_epoch=trainer.current_step_in_epoch)
        if args.ufm_smoke_steps:
            report = {"completed_updates": step - trainer.resume_global_step, "global_step": step,
                      "rank": trainer.accelerator.process_index, "validation": trainer.last_validation_metrics,
                      "eo_checkpointing": trainer.accelerator.unwrap_model(trainer.model).eo_gradient_checkpointing}
            if trainer.accelerator.device.type == "cuda":
                report.update(max_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                              max_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
            (Path(args.work_dir) / f"ufm_smoke_rank{trainer.accelerator.process_index}.json").write_text(
                json.dumps(report, indent=2, default=str) + "\n")
    finally:
        _finish_trainer(trainer)


if __name__ == "__main__":
    main()
