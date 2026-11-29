"""QXS B120k -> C150k: connected two-call UFM with retained SAR detail gating."""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import argparse
import copy
import hashlib
import json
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
from reflow_pit_cfg_lpips_distill import FrozenPiTCFGTeacher, PIT_TEACHER_SAMPLING
from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT, pit_cdiff_rf_config
from reflow_sar_pixel_skip import sar_pixel_skip_config
from reflow_sare import SAREConfig, SAREStatistics, GEOSET_GAMMA_L16_L8_VARIANT
from reflow_main150k_sare_state import validate_sare_checkpoint, SARE_RNG_PATTERN
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_qxs_ufm_2step_model import PiTQXSUFMTwoStepModel, two_step_ufm_loss
from reflow_qxs_ufm_2step_state import (
    PhaseCGammaAugmenter, phase_c_gamma_config, GENERATOR_GROUP_NAMES,
    carry_phase_b_generator_adam, initialize_phase_c_scheduler,
    validate_phase_c_gamma_checkpoint,
)

from reflow_spacenet6_protocol import (
    GEOSET64_QXS_CONTRACT, LFA_END, phase_batch_geometry, saved_space_batch_contract, space_batch_contract, validate_data_args,
    validate_saved_appearance)

SOURCE_STEP, END_STEP = 120000, 150000
MARKER = "qxs_ufm_2step_phase_c"
REVISION = "qxs_ufm_2step_gamma16_8_joint_eo_checkpoint_v1"
PHASE_C_OPTIONS = {
    **legacy.PHASE_C_OPTIONS,
    "batch_size": 16, "gradient_accumulation_steps": 2,
    "eo_stream_gradient_checkpointing": True,
    "sar_speckle": True, "sar_speckle_experiment": GEOSET_GAMMA_L16_L8_VARIANT,
    "sar_speckle_seed": 20261029,
}
FILES = ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
         "custom_checkpoint_0.pkl", "ema.safetensors", "ema_state.json")


def _end_step(args):
    return LFA_END if getattr(args, "spacenet6_space_set", False) else END_STEP


def validate_source_recipe(args, metadata):
    curriculum = metadata["main150k_curriculum"]
    space = bool(getattr(args, "spacenet6_space_set", False))
    if space != ("spacenet6_appearance" in curriculum):
        raise ValueError("Phase C must use its own dataset's SPA checkpoint")
    if space:
        validate_saved_appearance(curriculum)
    if space and saved_space_batch_contract(curriculum) != space_batch_contract(
            getattr(args, "spacenet6_effective_batch", 16), args.train_feeder,
            getattr(args, "spacenet6_microbatch", None), getattr(args, "spacenet6_qxs_profile", False)):
        raise ValueError("LFA must preserve the effective batch and physical topology of its SPA checkpoint")
    if metadata["sar_speckle"]["seed"] != args.sar_speckle_seed:
        raise ValueError("Phase C must retain the Phase B augmentation RNG seed")
    source_recipe = curriculum["recipe"]
    keys = ("repa_model_name_or_path", "repa_revision", "repa_block", "repa_dim",
            "train_feeder", "train_feeder_args", "test_feeder", "test_feeder_args")
    if space:
        keys += ("reflow_model_name_or_path", "reflow_subfolder", "reflow_revision")
    for key in keys:
        if (space or key in source_recipe) and source_recipe.get(key) != getattr(args, key):
            raise ValueError(f"Source and C data/representation setting differs: {key}")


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
    curriculum = metadata["main150k_curriculum"]
    if "spacenet6_appearance" in curriculum:
        validate_saved_appearance(curriculum)
        topology = saved_space_batch_contract(curriculum)
        if (state.get("num_processes") != 2
                or (state.get("batch_size"), state.get("gradient_accumulation_steps"))
                != phase_batch_geometry(topology, "sar")):
            raise ValueError("Source must use the native SpaceNet6 SPA appearance and batch recipe")
    elif (state.get("num_processes") != 2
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
    if getattr(args, "spacenet6_qxs_profile", False):
        keys.add("spacenet6_qxs_profile")
    return {
        "version": 1, "revision": REVISION, "source_step": SOURCE_STEP, "end_step": _end_step(args),
        "source_checkpoint": str(source),
        "source_model_config_sha256": hashlib.sha256((source / MODEL_CONFIG_NAME).read_bytes()).hexdigest(),
        "teacher_checkpoint": str(Path(args.teacher_checkpoint).resolve()), "teacher_weights": "ema",
        "recipe": {key: copy.deepcopy(getattr(args, key)) for key in sorted(keys)},
        "teacher_sampling": copy.deepcopy(PIT_TEACHER_SAMPLING),
        "teacher_sar": "unaugmented", "student_sar": "one_Gamma_draw_reused_for_both_calls",
        "gamma": phase_c_gamma_config(args.sar_speckle_seed, _end_step(args)),
        "objective": "0.5*(U(first-GT,q0)+U(2*(final-GT),q05)); beta1; no Gaussian half",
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
    space = "spacenet6_appearance" in metadata.get("main150k_curriculum", {})
    end_step = LFA_END if space else END_STEP
    if (marker.get("version") != 1 or marker.get("revision") != REVISION
            or metadata.get("architecture_revision") != REVISION
            or metadata.get("final_phase") != "full"
            or type(state.get("global_step")) is not int
            or marker.get("end_step") != end_step or not SOURCE_STEP <= state["global_step"] <= end_step):
        raise ValueError("Expected a native QXS two-step UFM Phase C checkpoint")
    if expected is not None and marker != expected:
        raise ValueError("Native UFM source, batch or training recipe differs")
    recipe = marker["recipe"]
    if space:
        validate_saved_appearance(metadata["main150k_curriculum"])
        topology = saved_space_batch_contract(metadata["main150k_curriculum"])
        qxs_profile = topology == GEOSET64_QXS_CONTRACT
        if (recipe.get("spacenet6_qxs_profile", False) is not qxs_profile
                or qxs_profile and (recipe.get("eo_stream_gradient_checkpointing") is not True
                                    or recipe.get("gradient_checkpointing") is not False)):
            raise ValueError("LFA QXS profile or activation checkpointing differs from its curriculum")
        if (recipe.get("final_num_processes"), recipe.get("batch_size"),
                recipe.get("gradient_accumulation_steps")) != (2, *phase_batch_geometry(topology, "full")):
            raise ValueError("LFA batch topology differs from its SPACE-SET curriculum")
    if (state["num_processes"] != recipe["final_num_processes"]
            or state["batch_size"] != recipe["batch_size"]
            or state["gradient_accumulation_steps"] != recipe["gradient_accumulation_steps"]):
        raise ValueError("Native UFM batch topology differs; resume the recorded batch and accumulation")
    _require_checkpoint_files(path, state)
    config = phase_c_gamma_config(recipe["sar_speckle_seed"], end_step)
    if metadata.get("sar_speckle") != config or metadata.get("sar_speckle_enabled") is not True:
        raise ValueError("Native Phase C must retain its active Gamma16/8 recipe")
    validate_phase_c_gamma_checkpoint(path, recipe["sar_speckle_seed"],
                                      state["num_processes"], state["global_step"], end_step)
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


def build_model(metadata, *, model_class=PiTQXSUFMTwoStepModel):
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


class QXSUFMTwoStepTrainer(legacy.Main150KPhaseCTrainer):
    def __init__(self, args, data_loader):
        self._source_metadata, _ = validate_phase_b_source(args.source_checkpoint)
        if Path(args.teacher_checkpoint).resolve() != Path(args.source_checkpoint).resolve():
            raise ValueError("Student raw and teacher EMA must come from the same Phase B120k")
        validate_source_recipe(args, self._source_metadata)
        self._sare_config = phase_c_gamma_config(args.sar_speckle_seed, _end_step(args))
        self._sare = self._sare_stats = None
        self._sare_forward_global_step = None
        self._experiment_marker = phase_c_contract(args)
        _, metadata, _ = legacy.read_checkpoint(args.resume_from_checkpoint)
        self._experiment_initial_transition = MARKER not in metadata
        self.teacher_endpoint = None
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._teacher_gan_real_target = self._teacher_gan_prediction = None
        self._normalization_log_sum, self._normalization_log_count = None, 0
        self._unroll_loss_logs = {}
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
        if self.args.gradient_checkpointing:
            model.disable_eo_gradient_checkpointing()
            model.enable_gradient_checkpointing()
        else:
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
            rank=self.accelerator.process_index, device=self.accelerator.device, end_step=_end_step(self.args))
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

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, teacher_initial_noise=None, **kwargs):
        if (kwargs or self.teacher_endpoint is None or teacher_initial_noise is not noisy_eo
                or not bool((flow_t == .5).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("Connected UFM starts from original noise and fully conditioned SAR at t=0")
        if self._unroll_output is not None:
            raise RuntimeError("Previous connected rollout was not consumed")
        self._unroll_loss_logs = {}
        # Teacher uses the unchanged SAR and the same original noise.
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(sar_tokens, teacher_initial_noise).detach()
        student_sar, stats = self._sare.augment(sar_tokens,
            global_step=self._sare_forward_global_step, keep_mask=condition_keep_mask, enabled=True)
        self._sare_stats.add_(stats)
        second_keep = self._sample_second_condition_keep_mask(noisy_eo.shape[0])
        try:
            rollout = self.model(noisy_eo, flow_t, sar_tokens=student_sar,
                condition_keep_mask=condition_keep_mask, second_condition_keep_mask=second_keep,
                return_repa_projection=return_repa_projection, unroll_two_step=True,
                unroll_inherited_grad_scale=self.args.unroll_inherited_grad_scale)
            self._unroll_output, self._relation_loss = rollout, rollout.relation
            self._unroll_loss_logs["train/second_step_sar_drop_fraction"] = (~second_keep.bool()).float().mean()
            return (rollout.final, rollout.final_repa) if return_repa_projection else rollout.final
        except BaseException:
            self._unroll_output = self._relation_loss = self._teacher_endpoint_target = None
            raise

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        rollout = self._unroll_output
        if rollout is None or prediction is not rollout.final:
            raise RuntimeError("UFM must use this microbatch's two connected predictions and variances")
        losses = two_step_ufm_loss(rollout, clean)
        self._unroll_loss_logs.update({
            "train/ufm_t0": losses.first.detach(), "train/ufm_t05": losses.final.detach(),
            "train/ufm_total": losses.total.detach(),
            "train/variance_t0": rollout.first_variance.detach().mean(),
            "train/variance_t05": rollout.final_variance.detach().mean(),
        })
        return losses.total

    def _training_extra_log_scalars(self, global_step):
        result = super()._training_extra_log_scalars(global_step)
        raw = self.accelerator.reduce(self._sare_stats.raw, reduction="sum")
        result.update({f"phase_c_gamma/{key}": value for key, value in
            SAREStatistics.from_tensor(raw, variant=GEOSET_GAMMA_L16_L8_VARIANT).metrics().items()})
        self._sare_stats.raw.zero_()
        return result

    def _training_recipe(self):
        recipe = ReFlowPixelTrainer._training_recipe(self)
        recipe["num_iter"] = _end_step(self.args)
        return recipe

    def _model_metadata(self):
        result = legacy.Main150KPhaseCTrainer._model_metadata(self)
        result.pop(legacy.MARKER, None)
        model = self.accelerator.unwrap_model(self.model)
        result.update({
            "architecture": "PiTSARModel", "architecture_revision": REVISION,
            MARKER: copy.deepcopy(self._experiment_marker),
            "objective": self._experiment_marker["objective"],
            "flow_matching_target": "velocity_residual_first=first-GT; velocity_residual_final=2*(final-GT)",
            "sar_speckle": copy.deepcopy(self._sare_config), "sar_speckle_active_phase": "full",
            "sar_speckle_enabled": True, "pit_cdiff_rf": copy.deepcopy(model.pit_cdiff_rf_config),
            "sar_pixel_skip": copy.deepcopy(model.sar_pixel_skip_config),
            "generator_optimizer_group_names": list(GENERATOR_GROUP_NAMES),
            "generator_trainable_parameter_prefixes": [
                "sar_patch_embed", "opt_patch_embed", "transformer.double_stream", "transformer.blocks",
                "transformer.time_in", "pixel_pit", "sar_pixel_skip", "pixel_variance_head"],
            "repa_optimizer_policy": "frozen_parameters_with_retained_source_Adam_slots",
            "main_eo_gradient_checkpointing": self.args.eo_stream_gradient_checkpointing,
            "main_eo_gradient_checkpointing_start_step": SOURCE_STEP,
            "checkpointing_scope": ("all_dual_and_shared_blocks_both_student_calls; PiT; SAR_CNN; perceptual"
                                    if self.args.gradient_checkpointing
                                    else "EO_dual_pre_and_post_both_student_calls; PiT; SAR_CNN; perceptual"),
            "teacher_sar_augmentation": False, "student_sar_augmentation_shared_between_calls": True,
        })
        if getattr(self.args, "spacenet6_space_set", False):
            result.update(end_step=LFA_END, remaining_updates=LFA_END - SOURCE_STEP)
            result["validation_sampling"]["primary"] = {"cfg": 1., "nfe": 2}
        result["main150k_curriculum"]["sar_speckle"] = copy.deepcopy(self._sare_config)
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
        value = super().val(test_log, epoch, val_len, global_step=global_step)
        if (getattr(self.args, "spacenet6_space_set", False) and global_step == LFA_END
                and self.accelerator.is_main_process):
            from reflow_spacenet6_protocol import data_protocol, write_validation
            write_validation(self.args.work_dir, global_step, self.last_cfg1_validation_metrics,
                             self.last_validation_metrics, steps=2, protocol=data_protocol(self.args))
        return value

    def _after_training_update(self, global_step, epoch):
        if self.args.ufm_smoke_steps:
            self._progress(f"UFM smoke update {global_step} complete")
            return
        if getattr(self.args, "spacenet6_space_set", False) and global_step == self.args.num_iter:
            # The main loop publishes the final state before expensive validation.
            return
        super()._after_training_update(global_step, epoch)

    @property
    def model_summary(self):
        dataset = "SpaceNet6" if getattr(self.args, "spacenet6_space_set", False) else "QXS"
        checkpointing = ("all dual and shared blocks" if self.args.gradient_checkpointing else "EO dual blocks")
        return (
            f"{dataset} UFM {SOURCE_STEP}->{_end_step(self.args)}: connected t=0/.5, midpoint inherited gradient0.1; "
            "0.5*(U(a-GT,q0)+U(2*(b-GT),q.5)), beta1/no-half. Joint EO/SAR LR5e-5; "
            "SAR CNN/time gate/q retained; REPA projector frozen with reserved Adam role. "
            "Gamma16/8 p0.5 strength0.5 sampled once/student trajectory; raw-SAR B120k EMA teacher. "
            f"Checkpointing on both student calls: {checkpointing}, PiT, SAR CNN and perceptual features. "
            "Source G/D Adam retained, C EMA freshly initialized from raw; GAN0.6 real=GT; "
            "Euler2 paired CFG1/2NFE and last-call CFG1.5/3NFE validation.")


def get_parser():
    parser = legacy.get_parser()
    parser.description = __doc__
    parser.add_argument("--eo-stream-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--spacenet6-space-set", action="store_true")
    parser.add_argument("--spacenet6-effective-batch", type=int, choices=(16, 64), default=16)
    parser.add_argument("--spacenet6-microbatch", type=int, choices=(32,))
    parser.add_argument("--spacenet6-qxs-profile", action="store_true",
                        help="Use the QXS-matched GeoSET256 curriculum and 16x2 per-rank LFA batch")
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
    if args.spacenet6_space_set:
        validate_data_args(args)
    elif args.spacenet6_effective_batch != 16 or args.spacenet6_microbatch is not None or args.spacenet6_qxs_profile:
        parser.error("--spacenet6-effective-batch requires --spacenet6-space-set")
    if not 0 <= args.ufm_smoke_steps <= 20:
        parser.error("--ufm-smoke-steps must be in [0,20]")
    flexible = {"batch_size", "gradient_accumulation_steps"}
    if args.ufm_smoke_steps:
        flexible |= {"val_len", "eval_update_interval", "full_val_metrics", "val_distribution_metrics"}
    options = dict(PHASE_C_OPTIONS)
    if args.spacenet6_space_set:
        options["eval_update_interval"] = LFA_END - SOURCE_STEP
        if args.spacenet6_microbatch == 32:
            if args.gradient_checkpointing == args.eo_stream_gradient_checkpointing:
                parser.error("Select either whole-backbone or EO-only gradient checkpointing for LFA microbatch32")
            options.update(gradient_checkpointing=args.gradient_checkpointing,
                           eo_stream_gradient_checkpointing=args.eo_stream_gradient_checkpointing)
    for name, value in options.items():
        if name in flexible:
            continue
        if name != "save_best_model" and hasattr(args, name) and getattr(args, name) != value:
            parser.error(f"QXS two-step UFM fixes {name}={value!r}")
        setattr(args, name, copy.deepcopy(value))
    allowed = ((16, 2), (8, 4))
    if args.spacenet6_space_set:
        topology = space_batch_contract(args.spacenet6_effective_batch, args.train_feeder,
                                        args.spacenet6_microbatch, args.spacenet6_qxs_profile)
        allowed = (phase_batch_geometry(topology, "full"),)
    if args.final_num_processes != 2 or (args.batch_size, args.gradient_accumulation_steps) not in allowed:
        parser.error(f"Use two GPUs and the dataset's per-rank (batch, accumulation) {allowed}")
    args.num_iter = _end_step(args)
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
    args.checkpoint_milestone_steps = [LFA_END] if args.spacenet6_space_set else [130000, 140000, END_STEP]
    args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
    return args


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = QXSUFMTwoStepTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "qxs_ufm_2step_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = (
            Report(args.work_dir, "qxs_ufm_2step_val") if trainer.accelerator.is_main_process else None)
        trainer._scheduled_validation_enabled = not bool(args.ufm_smoke_steps)
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        stop = _end_step(args)
        if args.spacenet6_space_set and step == stop:
            from reflow_spacenet6_terminal_eval import recover
            recover(args, trainer)
            return
        if args.ufm_smoke_steps:
            stop = min(stop, step + args.ufm_smoke_steps)
        if args.ufm_smoke_steps:
            args.num_iter = stop
            if trainer.accelerator.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(trainer.accelerator.device)
        while step < stop:
            previous = step
            boundary = None
            if args.spacenet6_space_set and not args.ufm_smoke_steps:
                from reflow_spacenet6_boundary_smoke import begin_boundary_memory, smoke_stop, write_boundary_memory
                boundary = smoke_stop(args, step)
            if boundary:
                begin_boundary_memory(args, trainer, step)
                args.num_iter = boundary
                try:
                    step = trainer.train(train_log, step, epoch)
                finally:
                    args.num_iter = stop
                if step == boundary:
                    write_boundary_memory(args, trainer, step)
                    return
            else:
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
            args.num_iter = _end_step(args)
        if args.spacenet6_space_set and not args.ufm_smoke_steps:
            # ReFlowPixelTrainer.train has just saved latest and its terminal milestone.
            trainer.val(trainer._scheduled_validation_log, epoch, global_step=step)
        else:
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
