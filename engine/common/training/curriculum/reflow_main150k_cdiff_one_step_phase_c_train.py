"""SAR2Opt Phase B120k -> t=0-only full-objective adaptation through150k.

One student evaluation predicts the deployed EO endpoint. Its inherited
C-Diff/REPA coefficients stay .5/.25; teacher-L1 is .25 or 1. GT LPIPS/DINO=1/1,
teacher LPIPS/DINO=.5/.5, G/D adversarial=.6/.6 all act on that endpoint.
The source architecture, Adam states and frozen EMA teacher are unchanged.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import copy
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch

import reflow_main150k_cdiff_phase_c_train as connected
import reflow_main150k_phase_c_train as legacy
from reflow_main150k_phase_c_train import SOURCE_STEP, END_STEP, read_checkpoint
from reflow_pixel_train import ReFlowPixelTrainer
from reflow_pit_cfg_lpips_distill import compute_teacher_lpips_endpoint_loss
from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_FULL_VARIANT, pit_cdiff_rf_loss
from reflow_main150k_sare_state import (
    validate_metadata as validate_sare_metadata, validate_sare_checkpoint,
)


MARKER = "main150k_cdiff_one_step_phase_c"
REVISION = "main150k_cdiff_beta1_full_t0_full_objective_batch4_acc2_eogc_v1"
OPTIMIZER_TRANSITION = connected.OPTIMIZER_TRANSITION
BATCH_POLICY = copy.deepcopy(connected.BATCH_POLICY)
PHASE_C_OPTIONS = {
    **connected.PHASE_C_OPTIONS,
    "force_zero_t_ratio": 1., "second_step_condition_drop_prob": 0.,
    "unroll_inherited_grad_scale": 1., "teacher_l1_final_scale": 1.,
    "repa_loss_weight": .25, "teacher_l1_weight": .25,
    "pixelgen_lpips_weight": 1., "pixelgen_dino_weight": 1.,
    "pixelgen_t_min": 0., "pixelgen_time_gamma": 0., "patchgan_clean_t_min": 0.,
    "num_inference_steps": 1, "guidance_scale": 1.,
    "guidance_interval_min": 0., "guidance_interval_max": 1.,
}
OBJECTIVE_WEIGHTS = {
    "ufm": .5, "repa": .25, "teacher_l1": .25,
    "gt_lpips": 1., "gt_dino": 1., "teacher_lpips": .5, "teacher_dino": .5,
    "generator_gan": .6, "discriminator": .6,
}
TIMESTEP_SAMPLING = {"type": "fixed", "timesteps": [0.], "student_calls_per_sample": 1}
VALIDATION_SAMPLING = {
    "sampler": "euler", "steps": 1, "nfe": 1, "guidance_scale": 1.,
    "timesteps": [0.], "output": "first_predicted_clean_endpoint",
}
validate_phase_b_source = connected.validate_phase_b_source
validate_batch_recipe = connected.validate_batch_recipe


def objective_weights(teacher_l1_weight):
    if (isinstance(teacher_l1_weight, bool)
            or teacher_l1_weight not in (.25, 1.)):
        raise ValueError("One-step teacher MAE weight must be 0.25 or 1.0")
    return {**OBJECTIVE_WEIGHTS, "teacher_l1": float(teacher_l1_weight)}


def make_contract(args, *, num_processes=None):
    result = connected.make_contract(args, num_processes=num_processes)
    result.update(
        version=1, architecture_revision=REVISION,
        flow_matching_target="0.5*C(a-y,s0); beta=1; kernel=1; t=0",
        gradient_policy="single_call_direct_losses_no_inherited_gradient_scaling",
        training_timestep_sampling=copy.deepcopy(TIMESTEP_SAMPLING),
        validation_sampling=copy.deepcopy(VALIDATION_SAMPLING),
        objective_weights=objective_weights(args.teacher_l1_weight),
    )
    # These keys match the connected recipe, but their values describe this
    # distinct experiment. Never accept the connected checkpoint as a resume.
    result["recipe"].update({name: copy.deepcopy(getattr(args, name, None))
                             for name in PHASE_C_OPTIONS})
    return result


def validate_native_checkpoint(checkpoint, expected=None):
    path, metadata, state = read_checkpoint(checkpoint)
    legacy._validate_main_curriculum(metadata)
    connected._architecture(metadata)
    marker = metadata.get(MARKER)
    recipe = marker.get("recipe", {}) if isinstance(marker, dict) else {}
    weights = objective_weights(recipe.get("teacher_l1_weight"))
    if (not isinstance(marker, dict) or marker.get("version") != 1
            or marker.get("batch_policy") != BATCH_POLICY
            or marker.get("architecture_revision") != REVISION
            or marker.get("optimizer_transition") != OPTIMIZER_TRANSITION
            or marker.get("objective_weights") != weights
            or metadata.get("objective_weights") != weights
            or metadata.get("teacher_l1_weight") != weights["teacher_l1"]
            or marker.get("training_timestep_sampling") != TIMESTEP_SAMPLING
            or marker.get("validation_sampling") != VALIDATION_SAMPLING
            or metadata.get("architecture_revision") != REVISION
            or metadata.get("training_timestep_sampling") != TIMESTEP_SAMPLING
            or metadata.get("validation_sampling") != VALIDATION_SAMPLING
            or metadata.get("eo_stream_gradient_checkpointing") is not True
            or metadata.get("dual_stream_gradient_checkpointing") is not False
            or metadata.get("final_phase") != "full"
            or metadata.get("weights_variant", "raw") != "raw"
            or metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999
            or type(state.get("global_step")) is not int
            or not SOURCE_STEP <= state["global_step"] <= END_STEP):
        raise ValueError("Expected a native t0-only full-objective Phase C checkpoint")
    if expected is not None and marker != expected:
        raise ValueError("Native one-step Phase C source or training recipe differs")
    connected._validate_source_batch(SimpleNamespace(**recipe), metadata["main150k_curriculum"])
    world = recipe["final_num_processes"]
    if state.get("num_processes") != world or any(
            state.get(key) != recipe.get(key) for key in ("batch_size", "gradient_accumulation_steps")):
        raise ValueError("Native one-step rank/batch/accumulation differs")
    files = ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
             "custom_checkpoint_0.pkl", "ema.safetensors", "ema_state.json",
             *(f"random_states_{rank}.pkl" for rank in range(world)))
    for name in files:
        if not (path / name).is_file():
            raise ValueError(f"Native one-step checkpoint is missing {name}")
    ema = json.loads((path / "ema_state.json").read_text())
    if (ema.get("version") != 1 or ema.get("decay") != .999
            or ema.get("start_step") != SOURCE_STEP
            or type(ema.get("num_updates")) is not int
            or not 0 <= ema["num_updates"] <= state["global_step"] - SOURCE_STEP
            or metadata.get("ema_start_step") != SOURCE_STEP
            or metadata.get("ema_num_updates") != ema["num_updates"]):
        raise ValueError("One-step EMA must retain its fresh120k history")
    sare = metadata.get("sar_speckle")
    validate_sare_metadata(metadata, sare)
    if sare is not None:
        validate_sare_checkpoint(path, sare["seed"], world, variant=sare["variant"])
    return metadata, state


class MainCDiffOneStepPhaseCTrainer(connected.MainCDiffPhaseCTrainer):
    def __init__(self, args, data_loader):
        self._source_metadata, _ = validate_phase_b_source(args.source_checkpoint)
        self._sare_config = copy.deepcopy(self._source_metadata.get("sar_speckle"))
        self._optional_modules = connected._architecture(self._source_metadata)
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
        self._one_step_prediction = self._one_step_variance = None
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
            raise ValueError("One-step scheduler and update counters differ")
        self.lr_scheduler.bind_optimizers(
            self.discriminator_optimizer, [args.learning_rate] * len(self.optimizer.param_groups))
        self.current_step_in_epoch = self.resume_step_in_epoch
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path, metadata, _ = read_checkpoint(checkpoint_path)
        validate_sare_metadata(metadata, self._sare_config)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        model = self.accelerator.unwrap_model(self.model)
        if MARKER not in metadata:
            validate_phase_b_source(path)
            if (path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata
                    or metadata["reflow_backbone_config"] != model.source_backbone_config()):
                raise ValueError("Initialize one-step only from the exact configured Phase B120k source")
        else:
            validate_native_checkpoint(path, self._experiment_marker)
            if metadata["reflow_backbone_config"] != model.backbone_config():
                raise ValueError("Native one-step model topology differs")
        return metadata

    def _sample_training_timesteps(self, batch_size, global_step):
        return torch.zeros(batch_size, device=self.accelerator.device, dtype=torch.float32)

    def _training_patchgan_selection_probability(self):
        # Every t=0 endpoint participates; no inverse-selection rescaling.
        return 1.

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, teacher_initial_noise=None,
                               adapter_relation_target=None, **kwargs):
        self._teacher_endpoint_target = self._one_step_prediction = self._one_step_variance = None
        self._unroll_loss_logs = {}
        if (self.teacher_endpoint is None or kwargs or adapter_relation_target is not None
                or teacher_initial_noise is not noisy_eo
                or flow_t.shape != (noisy_eo.shape[0],) or not bool((flow_t == 0).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("Use original noise, fixed t=0, retained SAR and no REL/KD target")
        if self._first_training_forward:
            self._progress("First microbatch: fixed EMA teacher6NFE, then ONE student call at t=0; all endpoint losses enabled.")
            self._first_training_forward = False
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(sar_tokens, noisy_eo).detach()
        try:
            prediction, projected, variance = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, return_pixel_variance=True)
            self._one_step_prediction, self._one_step_variance = prediction, variance
            return (prediction, projected) if return_repa_projection else prediction
        except BaseException:
            self._teacher_endpoint_target = self._one_step_prediction = self._one_step_variance = None
            raise

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        if (prediction is not self._one_step_prediction or self._one_step_variance is None
                or not bool((flow_t == 0).all())):
            raise RuntimeError("One-step UFM must consume this t=0 endpoint and its live variance")
        raw = pit_cdiff_rf_loss(prediction, clean, self._one_step_variance, flow_t,
                               variant=PIT_CDIFF_RF_BETA1_FULL_VARIANT)
        self._unroll_loss_logs.update({
            "train/fm_t0": raw.detach(), "train/ufm_weighted": .5 * raw.detach(),
            "train/cdiff/variance_t0": self._one_step_variance.detach().mean(),
            "train/cdiff/velocity_mse_t0": (prediction.detach().float()-clean.float()).square().mean(),
        })
        return .5 * raw

    def _training_repa_output(self, projected, target, flow_t):
        # No averaging over absent calls; args.repa_loss_weight is already .25.
        return ReFlowPixelTrainer._training_repa_output(self, projected, target, flow_t)

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        if (prediction is not self._one_step_prediction or self._teacher_endpoint_target is None
                or self._relation_loss is not None or self._unroll_output is not None):
            raise RuntimeError("Teacher losses must consume this one-step endpoint, without rollout/REL")
        terms = compute_teacher_lpips_endpoint_loss(
            prediction, self._teacher_endpoint_target, self.pixelgen_loss_fn,
            l1_weight=self.args.teacher_l1_weight, lpips_weight=self.args.teacher_lpips_weight,
            dino_weight=self.args.teacher_dino_weight)
        logs = {f"train/teacher_endpoint_{name}": value.detach() for name, value in terms.items()}
        logs.update(self._unroll_loss_logs)
        logs.update({"train/teacher_endpoint_l1_t0": terms["l1"].detach(),
                     "train/relation_computed": 0.})
        self._teacher_endpoint_target = self._one_step_prediction = self._one_step_variance = None
        self._unroll_loss_logs = {}
        return terms["total"], logs

    def _training_recipe(self):
        recipe = super()._training_recipe()
        recipe.update(training_timestep_sampling=copy.deepcopy(TIMESTEP_SAMPLING),
                      force_zero_t_ratio=1., student_calls_per_sample=1,
                      unroll_two_step=False, unroll_inherited_grad_scale=1.,
                      teacher_l1_final_scale=1.,
                      objective_weights=objective_weights(self.args.teacher_l1_weight))
        return recipe

    def _training_extra_log_scalars(self, global_step):
        result = super()._training_extra_log_scalars(global_step)
        result.update({"train/student_inference_steps": 1., "train/student_calls_per_sample": 1.,
                       "train/fm_optimization_weight": .5, "train/connected_rollout_enabled": 0.,
                       "train/timestep": 0., "train/repa_weight": .25,
                       "train/unroll_inherited_grad_scale": 1.})
        result.pop("train/intermediate_state_detached", None)
        return result

    def _validation_sample(self, model, sar_tokens, *, batch_index, **kwargs):
        if kwargs.get("num_inference_steps") != 1 or kwargs.get("guidance_scale") != 1.:
            raise ValueError("One-step validation requires exactly one conditional call without CFG")
        return ReFlowPixelTrainer._validation_sample(self, model, sar_tokens,
                                                     batch_index=batch_index, **kwargs)

    def _val_with_current_weights(self, test_log, epoch, val_len=100, *, global_step=None):
        # Explicitly bypass CFGLastValidationMixin, which otherwise invokes two
        # calls regardless of args.num_inference_steps. Keep outer EMA/RNG/best hooks.
        result = ReFlowPixelTrainer._val_with_current_weights(
            self, test_log if test_log is not None else io.StringIO(), epoch, val_len,
            global_step=global_step)
        if self.accelerator.is_main_process:
            self._tensorboard_add_scalars({"validation/nfe": 1.}, self.current_global_step)
        return result

    def _validation_sampling_metadata(self):
        return copy.deepcopy(VALIDATION_SAMPLING)

    def _model_metadata(self):
        metadata = super()._model_metadata()
        metadata.pop(connected.MARKER, None)
        metadata.update({
            MARKER: copy.deepcopy(self._experiment_marker), "architecture_revision": REVISION,
            "objective": "t0_only_beta1_full_CDiff_GT_teacher_perceptual_unconditional_GAN_EMA999",
            "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
            "validation_sampling": copy.deepcopy(VALIDATION_SAMPLING),
            "objective_weights": objective_weights(self.args.teacher_l1_weight),
            "flow_matching_target": self._experiment_marker["flow_matching_target"],
            "flow_matching_loss_weight": .5,
            "teacher_l1_weight": self.args.teacher_l1_weight, "teacher_l1_final_scale": 1.,
            "force_zero_t_ratio": 1., "unroll_inherited_grad_scale": 1.,
            "unroll_two_step": False, "student_calls_per_sample": 1,
            "teacher_initial_noise_source": "same_original_noise_as_t0_student",
            "first_step_condition_drop_prob": 0., "second_step_condition_drop_prob": 0.,
        })
        return metadata

    @property
    def model_summary(self):
        return (
            "One-step Phase C120000->150000: t=0 only, raw student and fixed EMA teacher4step/6NFE. "
            f"G=.5*Cdiff(beta1/full)+.25*REPA+{self.args.teacher_l1_weight:g}*teacherL1+GTLPIPS+GTDINO "
            "+.5*teacherLPIPS+.5*teacherDINO+.6*GAN; D=.6*BCE, real=GT, EO-only. "
            "No second call, inherited scaling, SAR dropout, speckle, KD, REL or loss normalization. "
            "All dual/shared/time/PiT/CNN/variance train, REPA projector frozen. "
            "G/D Adam/SN retained; G/D LR5e-5 WD.01, fresh EMA.999 at120k. "
            f"GPU{self.accelerator.num_processes} x batch{self.args.batch_size} x acc{self.args.gradient_accumulation_steps}. "
            "EO-only dual checkpointing; PiT/CNN/features ON. Full-test EMA validation1NFE/CFG1 every180updates."
        )


def parse_training_args(argv=None):
    args = legacy.parse_training_args(argv, phase_c_options=PHASE_C_OPTIONS, main_lfa_endpoint=True,
                                      batch_validator=validate_batch_recipe,
                                      variable_options=("teacher_l1_weight",))
    objective_weights(args.teacher_l1_weight)
    if args.sar_speckle or args.sar_speckle_experiment or args.sar_speckle_allow_baseline_source:
        raise ValueError("One-step Phase C disables speckle; source provenance is inferred automatically")
    return args


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = MainCDiffOneStepPhaseCTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "main150k_cdiff_one_step_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = Report(args.work_dir, "main150k_cdiff_one_step_val") if trainer.accelerator.is_main_process else None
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
