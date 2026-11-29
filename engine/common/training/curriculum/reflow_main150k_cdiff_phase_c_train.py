"""Phase B120k -> C150k, preserving CNN SAR skip, EO training and C-Diff RF.

The established connected Euler2/last-CFG objective is retained, with its two
MSE velocity residuals replaced by the source beta1/full Gaussian objectives.
Phase-B perturbation and feature KD are provenance only, never run in Phase C.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import copy
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from safetensors.torch import load_model

import reflow_main150k_phase_c_train as legacy
from reflow_main150k_phase_c_train import (
    SOURCE_STEP, END_STEP, read_checkpoint,
    carry_phase_b_discriminator_adam,
)
from reflow_main150k_cdiff_phase_c_state import (
    carry_current_phase_b_adam, MainCDiffPhaseCConstantLR,
)
from reflow_pixel_train import ReFlowPixelTrainer
from reflow_pit_frozen_dual_cfgdistill90k_train import build_frozen_dual_model
from reflow_pit_frozen_dual_model import phase_c_group_names, ALL_DUAL_TRAINABLE_PREFIXES
from reflow_pit_frozen_dual_unroll_cfg_last_model import PiTFrozenDualUnrollCFGLastModel
from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_FULL_VARIANT, pit_cdiff_rf_loss
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_main150k_sare_state import validate_metadata as validate_sare_metadata
from reflow_main150k_sare_state import validate_sare_checkpoint
from reflow_main150k_batch import batch_sizes_from_contract, SAR2OPT_FEEDER
from spaceset_core.models.pit_checkpoint import optional_model_kwargs


MARKER = "main150k_cdiff_phase_c"
REVISION = "main150k_cdiff_beta1_full_connected_euler2_batch4_acc2_eogc_v4"
OPTIMIZER_TRANSITION = "preserve_all_nine_G_Adam_roles_and_D_Adam_freeze_REPA_in_place"
PHASE_C_OPTIONS = {**legacy.PHASE_C_OPTIONS, "batch_size": 4, "gradient_accumulation_steps": 2}
BATCH_POLICY = {"batch_size": 4, "gradient_accumulation_steps": 2,
                "num_processes": 2, "effective_batch_size": 16}


def validate_batch_recipe(args, *, validate_topology=True):
    if (type(args.batch_size) is not int or args.batch_size != 4
            or type(args.gradient_accumulation_steps) is not int
            or args.gradient_accumulation_steps != 2):
        raise ValueError("Current Phase C requires batch4 x2 GPUs xaccumulation2 = effective16")
    if validate_topology and (type(args.final_num_processes) is not int or args.final_num_processes != 2):
        raise ValueError("Current Phase C requires exactly two GPUs")
    if (args.train_feeder, args.test_feeder) != (SAR2OPT_FEEDER, SAR2OPT_FEEDER):
        raise ValueError("This Phase C batch recipe is specific to SAR2Opt")


def _validate_source_batch(args, curriculum):
    # Preserve Phase-B batch8/acc1 provenance and keep effective batch16 when
    # transitioning to the smaller Phase-C microbatch4/acc2.
    validate_batch_recipe(args, validate_topology=False)
    if batch_sizes_from_contract(curriculum)["sar"] != 8:
        raise ValueError("Phase C effective16 must follow the SAR batch8/effective16 curriculum")


def _architecture(metadata):
    optional = optional_model_kwargs(metadata)
    if (set(optional) != {"sar_pixel_skip_config", "pit_cdiff_rf_config"}
            or optional["pit_cdiff_rf_config"]["variant"] != PIT_CDIFF_RF_BETA1_FULL_VARIANT):
        raise ValueError("This Phase C requires the trained SAR CNN skip and beta1/full C-Diff RF head")
    return optional


def validate_phase_b_source(checkpoint):
    metadata, state = legacy.validate_phase_b_source(checkpoint)
    if state.get("batch_size") != 8 or state.get("gradient_accumulation_steps") != 1:
        raise ValueError("Use the current Phase B batch8/accumulation1 final checkpoint")
    _architecture(metadata)
    backbone = metadata["reflow_backbone_config"]
    if (backbone.get("train_eo") is not True or backbone.get("eo_learning_rate_scale") != 1.
            or metadata.get("freeze_eo_branch") is not False):
        raise ValueError("This handoff requires Phase B's already-trained EO stream at full LR")
    required = ("optimizer.bin", "custom_checkpoint_0.pkl",
                *(f"random_states_{rank}.pkl" for rank in range(state["num_processes"])))
    for name in required:
        if not (Path(checkpoint) / name).is_file():
            raise ValueError(f"Incomplete Phase B120000 checkpoint: missing {name}")
    return metadata, state


def make_contract(args, *, num_processes=None):
    if num_processes is not None and num_processes != args.final_num_processes:
        raise ValueError("Phase C process count differs from the requested recipe")
    source_path = Path(args.source_checkpoint).expanduser().resolve()
    source_bytes = (source_path / legacy.MODEL_CONFIG_NAME).read_bytes()
    source = json.loads(source_bytes)
    optional = _architecture(source)
    sare = source.get("sar_speckle")
    validate_sare_metadata(source, sare)
    _validate_source_batch(args, source["main150k_curriculum"])
    names = (*PHASE_C_OPTIONS, "seed", "final_num_processes", "gamma", "flow_timestep_eps",
             "max_grad_norm", "patchgan_max_grad_norm", "repa_block", "repa_dim",
             "repa_model_name_or_path", "repa_revision", "repa_input_size", "repa_teacher_dtype",
             "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "dino_layers",
             "dino_feature_dim", "dino_hidden_dim", "train_feeder", "train_feeder_args",
             "test_feeder", "test_feeder_args")
    result = {
        "version": 4, "source_step": SOURCE_STEP, "end_step": END_STEP,
        "source_checkpoint": str(source_path),
        "teacher_checkpoint": str(Path(args.teacher_checkpoint).resolve()),
        "source_model_config_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "teacher_sampling": copy.deepcopy(legacy.PIT_TEACHER_SAMPLING),
        "teacher_weights": getattr(args, "main_teacher_weights", "ema"),
        "ema_initialization": "fresh_from_raw_at_120000",
        "recipe": {name: copy.deepcopy(getattr(args, name, None)) for name in names},
        "discriminator_transition": legacy.DISCRIMINATOR_TRANSFER,
        "batch_policy": copy.deepcopy(BATCH_POLICY),
    }
    result.update(architecture_revision=REVISION,
                  optimizer_transition=OPTIMIZER_TRANSITION,
                  optional_modules=optional, sar_speckle_enabled=False, sar_dual_kd_enabled=False,
                  dual_stream_gradient_checkpointing=False,
                  eo_stream_gradient_checkpointing=True,
                  sar_cnn_gradient_checkpointing=True,
                  flow_matching_target="0.5*(C(a-y,s0)+C(2*(b-y),s05)); beta=1; kernel=1",
                  gradient_policy="all_second_call_paths_through_midpoint_scaled_0.1")
    return result


def validate_native_checkpoint(checkpoint, expected=None):
    path, metadata, state = read_checkpoint(checkpoint)
    legacy._validate_main_curriculum(metadata)
    _architecture(metadata)
    marker = metadata.get(MARKER)
    if (not isinstance(marker, dict) or marker.get("version") != 4
            or marker.get("batch_policy") != BATCH_POLICY
            or marker.get("architecture_revision") != REVISION
            or marker.get("optimizer_transition") != OPTIMIZER_TRANSITION
            or metadata.get("architecture_revision") != REVISION
            or marker.get("eo_stream_gradient_checkpointing") is not True
            or marker.get("dual_stream_gradient_checkpointing") is not False
            or metadata.get("eo_stream_gradient_checkpointing") is not True
            or metadata.get("dual_stream_gradient_checkpointing") is not False
            or metadata.get("final_phase") != "full"
            or metadata.get("weights_variant", "raw") != "raw"
            or metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999
            or type(state.get("global_step")) is not int
            or not SOURCE_STEP <= state["global_step"] <= END_STEP):
        raise ValueError("Expected a native CNN/C-Diff Phase C full-state checkpoint")
    if expected is not None and marker != expected:
        raise ValueError("Native CNN/C-Diff Phase C source or training recipe differs")
    recipe = marker["recipe"]
    _validate_source_batch(SimpleNamespace(**recipe), metadata["main150k_curriculum"])
    world = recipe["final_num_processes"]
    if state.get("num_processes") != world or any(
            state.get(key) != recipe.get(key) for key in ("batch_size", "gradient_accumulation_steps")):
        raise ValueError("Native Phase C rank/batch/accumulation differs")
    files = ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
             "custom_checkpoint_0.pkl", "ema.safetensors", "ema_state.json",
             *(f"random_states_{rank}.pkl" for rank in range(world)))
    for name in files:
        if not (path / name).is_file():
            raise ValueError(f"Native Phase C checkpoint is missing {name}")
    ema = json.loads((path / "ema_state.json").read_text())
    if (ema.get("version") != 1 or ema.get("decay") != .999
            or ema.get("start_step") != SOURCE_STEP
            or type(ema.get("num_updates")) is not int
            or not 0 <= ema["num_updates"] <= state["global_step"] - SOURCE_STEP
            or metadata.get("ema_start_step") != SOURCE_STEP
            or metadata.get("ema_num_updates") != ema["num_updates"]):
        raise ValueError("Phase C EMA must retain its fresh120k history")
    sare = metadata.get("sar_speckle")
    validate_sare_metadata(metadata, sare)
    if sare is not None:
        validate_sare_checkpoint(path, sare["seed"], world, variant=sare["variant"])
    return metadata, state


class CurrentPhaseBEndpointTeacher(legacy.MainPhaseBEndpointTeacher):
    @classmethod
    def from_checkpoint(cls, checkpoint, **kwargs):
        validate_phase_b_source(checkpoint)
        return super().from_checkpoint(checkpoint, **kwargs)


class MainCDiffPhaseCTrainer(legacy.Main150KPhaseCTrainer):
    def __init__(self, args, data_loader):
        self._source_metadata, _ = validate_phase_b_source(args.source_checkpoint)
        self._sare_config = copy.deepcopy(self._source_metadata.get("sar_speckle"))
        self._optional_modules = _architecture(self._source_metadata)
        recipe = self._source_metadata["main150k_curriculum"].get("recipe", {})
        for name in ("repa_model_name_or_path", "repa_revision", "repa_block", "repa_dim"):
            if recipe.get(name) != getattr(args, name):
                raise ValueError(f"Phase B/C DINOv3-SAT representation setting differs: {name}")
        if Path(args.teacher_checkpoint).resolve() != Path(args.source_checkpoint).resolve():
            raise ValueError("Teacher and student must start from the same Phase B120k checkpoint")
        self._experiment_marker = make_contract(args)
        _, metadata, _ = read_checkpoint(args.resume_from_checkpoint)
        self._experiment_initial_transition = MARKER not in metadata
        self.teacher_endpoint = None
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._teacher_gan_real_target = self._teacher_gan_prediction = None
        self._normalization_log_sum, self._normalization_log_count = None, 0
        self._unroll_loss_logs = {}
        self._best_metrics, self.source_best_dists = {}, {}
        self._scheduled_validation_enabled = False
        self._scheduled_validation_log = None
        self._progress_time, self._first_training_forward = time.monotonic(), True
        args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
        ReFlowPixelTrainer.__init__(self, args, data_loader)
        if self.lr_scheduler.last_epoch != self.resume_global_step:
            raise ValueError("Phase C scheduler and update counters differ")
        self.lr_scheduler.bind_optimizers(
            self.discriminator_optimizer, [args.learning_rate] * len(self.optimizer.param_groups))
        self.current_step_in_epoch = self.resume_step_in_epoch
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _build_model(self):
        model = super()._build_model()
        model.disable_dual_stream_gradient_checkpointing()
        model.enable_eo_stream_gradient_checkpointing()
        model.sar_pixel_skip.cnn_gradient_checkpointing = True
        return model

    def _build_endpoint_teacher(self):
        return CurrentPhaseBEndpointTeacher.from_checkpoint(
            self.args.teacher_checkpoint, device=self.accelerator.device,
            microbatch_size=self.args.teacher_microbatch_size, weights="ema")

    def _build_lr_scheduler(self):
        return MainCDiffPhaseCConstantLR(self.optimizer, learning_rate=self.args.learning_rate,
                                        discriminator_learning_rate=self.args.patchgan_learning_rate)

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not self._experiment_initial_transition:
            return super()._load_resume_state(checkpoint_path, state, topology_transition)
        path = Path(checkpoint_path)
        old_adam = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
        schedule = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
        optimizer = self.optimizer
        while hasattr(optimizer, "optimizer"):
            optimizer = optimizer.optimizer
        model = self.accelerator.unwrap_model(self.model)
        migrated = carry_current_phase_b_adam(optimizer, old_adam, model)
        self.lr_scheduler.initialize_from_phase_b(schedule, old_adam)
        load_model(model, str(path / "model.safetensors"), strict=True, device="cpu")
        optimizer.load_state_dict(migrated)
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        d_optimizer = self.discriminator_optimizer
        while hasattr(d_optimizer, "optimizer"):
            d_optimizer = d_optimizer.optimizer
        saved_d = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True)
        migrated_d = carry_phase_b_discriminator_adam(d_optimizer, saved_d, discriminator)
        load_model(discriminator, str(path / "model_1.safetensors"), strict=True, device="cpu")
        d_optimizer.load_state_dict(migrated_d)
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state["num_processes"])
        self.accelerator.step = 0
        self.source_best_dists = copy.deepcopy(state.get("best_dists_by_stage", {}))
        self._best_metrics = {}

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path, metadata, state = read_checkpoint(checkpoint_path)
        validate_sare_metadata(metadata, self._sare_config)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        model = self.accelerator.unwrap_model(self.model)
        if MARKER not in metadata:
            validate_phase_b_source(path)
            if (path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata
                    or metadata["reflow_backbone_config"] != model.source_backbone_config()):
                raise ValueError("Restore the exact current Phase B source, including both trained branches")
        else:
            validate_native_checkpoint(path, self._experiment_marker)
            if metadata["reflow_backbone_config"] != model.backbone_config():
                raise ValueError("Native CNN/C-Diff Phase C model topology differs")
        return metadata

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, teacher_initial_noise=None,
                               adapter_relation_target=None, **kwargs):
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._unroll_loss_logs = {}
        if (self.teacher_endpoint is None or kwargs or adapter_relation_target is not None
                or teacher_initial_noise is not noisy_eo
                or flow_t.shape != (noisy_eo.shape[0],) or not bool((flow_t == .5).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("Use original noise, retained first SAR, final t=.5 and no REL/KD target")
        if self._first_training_forward:
            self._progress("First microbatch: EMA teacher6NFE, then connected student2 calls with both variances.")
            self._first_training_forward = False
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(sar_tokens, noisy_eo).detach()
        keep = self._sample_second_condition_keep_mask(noisy_eo.shape[0])
        try:
            output = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                second_condition_keep_mask=keep, return_repa_projection=return_repa_projection,
                return_pixel_variance=True, unroll_two_step=True,
                unroll_inherited_grad_scale=self.args.unroll_inherited_grad_scale)
            self._unroll_output = output
            self._unroll_loss_logs["train/second_step_sar_drop_fraction"] = (~keep.bool()).float().mean()
            return (output.final, output.final_repa) if return_repa_projection else output.final
        except BaseException:
            self._teacher_endpoint_target = self._unroll_output = None
            raise

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        output = self._unroll_output
        if output is None or prediction is not output.final:
            raise RuntimeError("C-Diff must use the current connected rollout and both variance maps")
        variant = PIT_CDIFF_RF_BETA1_FULL_VARIANT
        first = pit_cdiff_rf_loss(output.first, clean, output.first_variance,
                                  torch.zeros_like(flow_t), variant=variant)
        # v_pred-v_target=2*(b-y). h cancels algebraically, keeping exactly the
        # b->h->a gradient path. Factor4 must NOT multiply the log-variance term.
        final = pit_cdiff_rf_loss(2. * prediction.float(), 2. * clean.float(),
                                  output.final_variance, flow_t, variant=variant)
        self._unroll_loss_logs.update({
            "train/fm_t0": first.detach(), "train/fm_t05": final.detach(),
            "train/cdiff/variance_t0": output.first_variance.detach().mean(),
            "train/cdiff/variance_t05": output.final_variance.detach().mean(),
            "train/cdiff/velocity_mse_t0": (output.first.detach().float() - clean.float()).square().mean(),
            "train/cdiff/velocity_mse_t05": 4. * (prediction.detach().float() - clean.float()).square().mean(),
        })
        return .5 * (first + final)

    def _training_recipe(self):
        return {**super()._training_recipe(), "dual_stream_gradient_checkpointing": False,
                "eo_stream_gradient_checkpointing": True,
                "sar_cnn_gradient_checkpointing": True, "sar_speckle_enabled": False,
                "sar_dual_kd_enabled": False,
                "pit_cdiff_rf": copy.deepcopy(self._optional_modules["pit_cdiff_rf_config"])}

    def _training_extra_log_scalars(self, global_step):
        return {**super()._training_extra_log_scalars(global_step),
                "train/dual_stream_gradient_checkpointing": 0.,
                "train/eo_stream_gradient_checkpointing": 1.,
                "train/sar_cnn_gradient_checkpointing": 1.,
                "train/sar_speckle_enabled": 0., "train/sar_dual_kd_enabled": 0.,
                "train/cdiff/beta": 1., "train/cdiff/kernel_factor": 1.}

    def _model_metadata(self):
        metadata = super()._model_metadata()
        metadata.pop(legacy.MARKER, None)
        model = self.accelerator.unwrap_model(self.model)
        metadata.update({MARKER: copy.deepcopy(self._experiment_marker),
                         "architecture_revision": REVISION,
                         "objective": "connected_euler2_beta1_full_CDiff_GT_teacher_L1final4_GAN_EMA999",
                         "flow_matching_target": self._experiment_marker["flow_matching_target"],
                         "generator_optimizer_group_names": list(phase_c_group_names(model)),
                         "generator_trainable_parameter_prefixes": list(ALL_DUAL_TRAINABLE_PREFIXES)
                             + ["sar_pixel_skip.", "pixel_variance_head."],
                         "dual_stream_gradient_checkpointing": False,
                         "eo_stream_gradient_checkpointing": True,
                         "sar_cnn_gradient_checkpointing": True,
                         "optimizer_transition": OPTIMIZER_TRANSITION,
                         "sar_pixel_skip": copy.deepcopy(self._optional_modules["sar_pixel_skip_config"]),
                         "pit_cdiff_rf": copy.deepcopy(self._optional_modules["pit_cdiff_rf_config"])})
        return metadata

    @property
    def model_summary(self):
        return (
            "Current CNN/C-Diff Phase C120000->150000: raw student, fixed EMA teacher4step/6NFE; "
            "connected student t0->t.5, last CFG1.5/3NFE validation. "
            "RF=.5*[C(a-y,s0)+C(2*(b-y),s05)], beta1/full; teacher L1=.25*(L1(a,q)+4*L1(b,q)); "
            "GT LPIPS+DINO plus teacher .5*(LPIPS+DINO), .5*mean(REPA), G/D GAN.6 with real GT. "
            "No REL, KD, speckle or normalization. All dual/shared/time/PiT/CNN/variance train; REPA frozen. "
            "All9 G Adam groups and D/SN/Adam retained; fresh EMA.999 at120k. "
            "G/D LR5e-5 WD.01; midpoint gradients.1; second SAR dropout.1 includes CNN skip. "
            f"{self.accelerator.num_processes}GPU x batch{self.args.batch_size} x acc{self.args.gradient_accumulation_steps}; "
            "EO pre/post/PiT/CNN/perceptual checkpointing; SAR dual/shared/joint attention OFF; "
            "whole test every180updates."
        )


def parse_training_args(argv=None):
    args = legacy.parse_training_args(argv, phase_c_options=PHASE_C_OPTIONS, main_lfa_endpoint=True,
                                      batch_validator=validate_batch_recipe)
    if args.sar_speckle or args.sar_speckle_experiment or args.sar_speckle_allow_baseline_source:
        raise ValueError("Phase C disables speckle and infers source augmentation provenance automatically")
    return args


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = MainCDiffPhaseCTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "main150k_cdiff_phase_c_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = Report(args.work_dir, "main150k_cdiff_phase_c_val") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_enabled = True
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        stop = args.main_stop_at
        if step > stop:
            raise ValueError(f"Resume checkpoint {step} is beyond the requested LFA endpoint {stop}")
        while step < stop:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("Training did not complete an optimizer update")
            if step == stop:
                break
            if trainer.current_step_in_epoch == len(trainer.train_data_loader):
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
        trainer.save_training_state(Path(args.work_dir) / "latest", step, epoch,
                                    step_in_epoch=trainer.current_step_in_epoch)
    finally:
        _finish_trainer(trainer)


if __name__ == "__main__":
    main()
