"""SAR90k -> 120k connected Euler2, second-call dropout, last-call CFG evaluation.

Retains the supervised unroll objective and source G/D Adam state. This is not
the Turbo2 DDMD experiment. Training has two connected student calls; validation
uses three calls and reports paired CFG1 and configured last-call CFG endpoints.
Base generator and discriminator learning rates stay at5e-5 throughout;
an explicit multiplier can reduce both input adapters and dual towers.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import argparse
import copy
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_pit_frozen_dual_cfgdistill90k_train import (
    FrozenDualCFGDistill90KTrainer, GROUP_NAMES, SAR90KCosineLR, build_frozen_dual_model,
)
from reflow_pit_frozen_dual_unroll_train import FrozenDualUnrollTrainer, get_parser as unroll_parser
from reflow_pit_frozen_dual_unroll_cfg_last_model import PiTFrozenDualUnrollCFGLastModel
from reflow_pit_frozen_dual_unroll_cfg_last_eval import CFGLastValidationMixin
from reflow_pit_train_dual_resume import TrainDualSAR90KCosineLR, add_fresh_eo_optimizer_groups
from reflow_pit_dual_learning_rate import generator_group_base_lrs
import reflow_pit_frozen_dual_cfgdistill90k_contract as original_contract
from reflow_pit_frozen_dual_unroll_cfg_last_contract import (
    MARKER, SOURCE_CHECKPOINT, SOURCE_STEP, END_STEP, DEFAULT_OUTPUT_ROOT,
    TIMESTEP_SAMPLING, make_contract, validation_sampling, RAW_LOSS_NORMALIZATION,
    validate_native_checkpoint, validate_source_checkpoint,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_pit_frozen_dual_cfgdistill_unroll_cfg_last_from90000_to120000.yaml"


def _unconditional_gan(args):
    return bool(getattr(args, "teacher_gan_unconditional", False)
                or getattr(args, "gt_teacher_gan_unconditional", False))


def get_parser():
    parser = unroll_parser()
    parser.description = __doc__
    parser.set_defaults(
        config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_OUTPUT_ROOT),
        batch_size=4, gradient_accumulation_steps=2,
        gradient_checkpointing=False, pixelgen_feature_checkpointing=True,
        guidance_scale=2.5, guidance_interval_min=.25, guidance_interval_max=.75,
        lr_scheduler="constant", cosine_min_ratio=1.,
    )
    parser.add_argument("--second-step-condition-drop-prob", type=float, default=.1)
    parser.add_argument("--eval-update-interval", type=int, default=180)
    parser.add_argument("--pit-gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-validation-guidance-change", action="store_true",
                        help="Explicit CFG2.5 ->1.5 evaluation-only fork; reset best metric tracking")
    parser.add_argument("--non-gan-normalization", action=argparse.BooleanOptionalAction, default=True,
                        help="Normalize S with GAN0.5; disabling uses raw S with GAN0.6")
    parser.add_argument("--extend-to-step", type=int, choices=(150000,),
                        help="Continue the completed raw-S/CFG1.5 run in place through150000; preserve its LR clock")
    parser.add_argument("--pixrestore-stability", action=argparse.BooleanOptionalAction, default=False,
                        help="Explicit raw-S variant: D loss0.6, D weight decay0.01 and generator EMA0.9999")
    parser.add_argument("--allow-stability-change", action="store_true",
                        help="Fork a native raw checkpoint into a separate EMA/D0.6/WD0.01 run")
    parser.add_argument("--teacher-supervision", action=argparse.BooleanOptionalAction, default=False,
                        help="Use same-noise teacher targets for FM/LPIPS/DINO; omit REL and separate teacher auxiliary losses")
    parser.add_argument("--allow-teacher-supervision-change", action="store_true",
                        help="Explicit native checkpoint transition to teacher-target supervision")
    parser.add_argument("--teacher-gan-unconditional", action=argparse.BooleanOptionalAction, default=False,
                        help="Fresh unconditional D from SAR90000, teacher GAN real, D0.6/WD0.01 and generator EMA0.999")
    parser.add_argument("--gt-teacher-gan-unconditional", action=argparse.BooleanOptionalAction, default=False,
                        help="GT primary/GAN targets plus teacher auxiliaries, fresh unconditional D, D0.6/WD0.01 and EMA0.999")
    parser.add_argument("--teacher-l1-final-scale", type=float, default=1.,
                        help="Relative weight of the final endpoint inside the two-call teacher L1 term")
    parser.add_argument("--train-dual-branches", action=argparse.BooleanOptionalAction, default=False,
                        help="Train both SAR/EO dual towers and input adapters")
    parser.add_argument("--train-repa-projector", action=argparse.BooleanOptionalAction, default=False,
                        help="Also train the student REPA projector, preserving its existing Adam state")
    parser.add_argument("--dual-learning-rate-scale", type=float, default=1.,
                        help="Scale the LR of both SAR/EO input adapters and dual towers; other groups retain the base LR")
    parser.add_argument("--unroll-inherited-grad-scale", type=float, default=1.,
                        help="Scale every second-call loss gradient through the midpoint into the first endpoint")
    return parser


def parse_training_args(argv=None):
    from reflow_pixel_main import merge_yaml_config
    parser = get_parser()
    previous = sys.argv
    if argv is not None:
        sys.argv = [previous[0], *argv]
    try:
        args = merge_yaml_config(parser)
    finally:
        sys.argv = previous
    if args.extend_to_step is not None:
        if args.num_iter not in (END_STEP, args.extend_to_step):
            parser.error("The explicit extension permits only the original120000 or target150000 stop")
        args.num_iter = args.extend_to_step
    if args.phase != "train" or not args.resume_from_checkpoint or args.init_from_pixel_checkpoint:
        parser.error("Restore a full SAR-dual-KD90000 or native CFG-last checkpoint")
    if (args.prediction_type != "x0" or args.patch_size != 16 or args.gamma != 1.
            or args.flow_time_convention != "unscaled" or args.flow_timestep_eps != .05
            or args.force_zero_t_ratio != 0. or args.flow_timestep_sampling != "uniform"
            or args.condition_drop_prob != 0. or args.guidance_scale not in (1.5, 2.5)
            or args.num_inference_steps != 2 or args.inference_sampler != "euler"
            or (args.sway_sampling_coef or 0.) != 0):
        parser.error("Use connected Euler2 at0/.5, global dropout0 and last-call CFG1.5 or2.5")
    if (args.freeze_backbone or (args.use_ema and not (args.pixrestore_stability or _unconditional_gan(args))) or args.dists_loss_weight
            or getattr(args, "cdiff_loss", False) or getattr(args, "fixmod_joint", False)
            or getattr(args, "fixmod_checkpoint", None)
            or any(getattr(args, key, 0) for key in (
                "seam_loss_weight", "mfs_loss_weight", "peak_loss_weight", "patchgan_randpad_size"))):
        parser.error("Keep unrelated model/loss variants disabled; EMA requires an explicit EMA recipe")
    if (args.final_num_processes, args.batch_size, args.gradient_accumulation_steps) != (2, 4, 2):
        parser.error("Use two GPUs x per-rank batch4 x accumulation2 = effective batch16")
    for name in ("source_checkpoint", "teacher_checkpoint", "resume_from_checkpoint"):
        setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    args.final_phase = "full"
    args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
    args.val_distribution_metrics = args.full_val_metrics = args.val_dists = True
    args.eval_epoch, args.val_len, args.test_batch_size = 0, 1000000000, 1
    args.save_best_model = False
    args.checkpoint_milestone_steps = list(range(100000, args.num_iter + 1, 10000))
    marker = make_contract(args, num_processes=args.final_num_processes)
    if args.allow_teacher_supervision_change:
        if not args.teacher_supervision:
            parser.error("A teacher-supervision transition requires --teacher-supervision")
        validate_native_checkpoint(args.resume_from_checkpoint, marker, allow_teacher_supervision_change=True)
    elif args.allow_stability_change:
        if not args.pixrestore_stability:
            parser.error("A stability fork requires --pixrestore-stability")
        validate_native_checkpoint(args.resume_from_checkpoint, marker, allow_stability_change=True)
    elif args.extend_to_step is not None:
        validate_native_checkpoint(args.resume_from_checkpoint, marker, allow_training_extension=True)
    return args


class FrozenDualUnrollCFGLastTrainer(CFGLastValidationMixin, FrozenDualUnrollTrainer):
    def __init__(self, args, data_loader):
        self._progress("Preparing source model, frozen perceptual networks and G/D optimizers.")
        self._source_metadata = json.loads((Path(args.source_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._experiment_marker = make_contract(args, num_processes=args.final_num_processes)
        metadata = json.loads((Path(args.resume_from_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._stability_initialization_checkpoint = metadata.get("stability_initialization_checkpoint")
        self._teacher_supervision_initialization_checkpoint = metadata.get("teacher_supervision_initialization_checkpoint")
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
        args.val_distribution_metrics = True
        # Parent constructors bind the one-step/CFG1 contracts. Reuse their
        # concrete optimizer/loss hooks through the generic initialization.
        ReFlowPixelTrainer.__init__(self, args, data_loader)
        if getattr(args, "allow_teacher_supervision_change", False):
            self.best_psnr, self.best_epoch = float("-inf"), 0
        if self.lr_scheduler.last_epoch != self.resume_global_step:
            raise ValueError("Restored scheduler and global update counters differ")
        generator_rates = generator_group_base_lrs(
            [group["name"] for group in self.optimizer.param_groups], self.args.learning_rate,
            getattr(self.args, "dual_learning_rate_scale", 1.))
        self.lr_scheduler.bind_optimizers(self.discriminator_optimizer, generator_rates)
        self.current_step_in_epoch = self.resume_step_in_epoch
        self._progress("Restored source/native state. Loading frozen Euler4 CFG teacher.")
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)
        self._progress(f"Ready at update {self.resume_global_step}; PiT/feature checkpointing ON, backbone checkpointing OFF, effective batch16.")

    def _progress(self, message):
        if int(os.environ.get("RANK", "0")) == 0:
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [unroll-cfg-last] {message}", flush=True)

    def _build_model(self):
        self._progress("Building shared student with unchanged SAR90k parameter names.")
        model = build_frozen_dual_model(self._source_metadata, model_class=PiTFrozenDualUnrollCFGLastModel)
        if getattr(self.args, "train_dual_branches", False):
            model.configure_dual_branch_trainability(True)
        if getattr(self.args, "train_repa_projector", False):
            model.configure_repa_projector_trainability(True)
        model.disable_gradient_checkpointing()
        # Only the PiT pixel blocks recompute activations during backward.
        # The backbone stays off; perceptual checkpointing is configured separately.
        model.pixel_pit.gradient_checkpointing = self.args.pit_gradient_checkpointing
        return model

    def _sample_second_condition_keep_mask(self, batch_size):
        return torch.rand(batch_size, device=self.accelerator.device) >= self.args.second_step_condition_drop_prob

    def _build_patchgan_discriminator(self):
        if not _unconditional_gan(self.args):
            return super()._build_patchgan_discriminator()
        from reflow_dino_gan_pixrestore import PixRestoreDinoMultiLayerDiscriminator
        return PixRestoreDinoMultiLayerDiscriminator(
            feature_dim=self.args.dino_feature_dim,
            layer_indices=self.args.dino_layers,
            hidden_dim=self.args.dino_hidden_dim,
        )

    def _should_defer_patchgan_preparation(self):
        # Source90000 owns a conditional D with incompatible inputs. Register
        # only G/G-Adam during source restoration, then prepare the fresh D.
        # Native resumes register both and restore their complete saved state.
        return bool(_unconditional_gan(self.args) and self._experiment_initial_transition)

    def _patchgan_uses_condition(self):
        if _unconditional_gan(self.args):
            return False
        return super()._patchgan_uses_condition()

    def _patchgan_training_inputs(self, real, fake, sar):
        if not _unconditional_gan(self.args):
            return super()._patchgan_training_inputs(real, fake, sar)
        features = self.pixelgen_loss_fn.features
        # No SAR encoding, concatenation or projection is performed by D.
        return features.encode_target(real.detach()), features.extract(fake), None

    def _patchgan_real_images(self, clean_eo, prediction, *, global_step):
        if not getattr(self.args, "teacher_gan_unconditional", False):
            return super()._patchgan_real_images(clean_eo, prediction, global_step=global_step)
        target = self._teacher_gan_real_target
        if (target is None or self._teacher_gan_prediction is not prediction
                or target.shape != prediction.shape or target.device != prediction.device
                or target.requires_grad):
            raise RuntimeError("GAN real requires this microbatch's detached teacher endpoint")
        self._teacher_gan_real_target = self._teacher_gan_prediction = None
        return target

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        if getattr(self.args, "teacher_supervision", False) or self.args.relation_loss_weight == 0.:
            # Omit the clean-EO adapter forward and REL computation entirely.
            # The model's existing optional relation target preserves its
            # parameter names, ordinary inference and both connected calls.
            return {}
        if getattr(self.args, "train_dual_branches", False):
            if clean_eo is None:
                raise ValueError("REL requires paired clean GT EO pixels")
            model = self.accelerator.unwrap_model(self.model)
            clean = clean_eo.to(self.accelerator.device, dtype=torch.float32, non_blocking=True)
            # Keep the original directed REL objective: EO target tokens are
            # detached. EO still learns through both denoising forwards.
            with torch.no_grad(), torch.autocast(device_type=clean.device.type, enabled=False):
                target = model.opt_patch_embed(clean).detach()
            return {"adapter_relation_target": target}
        return super()._training_auxiliary_model_kwargs(
            sar_images, global_step=global_step, clean_eo=clean_eo)

    def _teacher_supervision_target(self, prediction):
        target, rollout = self._teacher_endpoint_target, self._unroll_output
        if (target is None or rollout is None or prediction is not rollout.final
                or target.shape != prediction.shape or target.device != prediction.device
                or target.requires_grad):
            raise RuntimeError("Teacher supervision requires this batch's detached teacher and final rollout")
        return target

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        if getattr(self.args, "teacher_supervision", False):
            clean = self._teacher_supervision_target(prediction)
        # The connected implementation computes endpoint differences directly,
        # retaining midpoint gradients and the original .5*(first+4*final) scale.
        return super()._flow_matching_loss(
            prediction, clean, noisy, flow_t, predicted_velocity, target_velocity,
            global_step=global_step)

    def _pixelgen_loss(self, prediction, target, timesteps, global_step):
        if getattr(self.args, "teacher_supervision", False):
            target = self._teacher_supervision_target(prediction)
        # Keep the existing selection, DDP reduction and VAPA2 at t=.5:
        # configured .5 LPIPS/DINO weights each have effective coefficient1.
        return super()._pixelgen_loss(prediction, target, timesteps, global_step)

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        if not getattr(self.args, "teacher_supervision", False):
            return super()._generator_auxiliary_loss(prediction, target, global_step=global_step)
        teacher = self._teacher_supervision_target(prediction)
        if self._relation_loss is not None or self._unroll_output.relation is not None:
            raise RuntimeError("Teacher supervision must not compute REL")
        logs = dict(self._unroll_loss_logs)
        logs.update({"train/teacher_supervision_enabled": 1.,
                     "train/relation_computed": 0.,
                     "train/separate_teacher_auxiliary_computed": 0.})
        if getattr(self.args, "teacher_gan_unconditional", False):
            # The generic loop evaluates GAN after this auxiliary hook. Retain
            # only q and final-output identity until the real-target hook runs.
            self._teacher_gan_real_target = teacher
            self._teacher_gan_prediction = prediction
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._unroll_loss_logs = {}
        # FM/perceptual hooks have already consumed q. There is no additional
        # L1, teacher-perceptual or REL forward, loss or retained target graph.
        return prediction.new_zeros(()), logs

    def _patchgan_discriminator_loss_weight(self, global_step):
        return .6 if (getattr(self.args, "pixrestore_stability", False)
                      or _unconditional_gan(self.args)) else 1.

    def _generator_loss_for_backward(self, base_loss, weighted_patchgan_generator, *, global_step):
        if getattr(self.args, "non_gan_normalization", True):
            return super()._generator_loss_for_backward(
                base_loss, weighted_patchgan_generator, global_step=global_step)
        # GAN already includes args.patchgan_loss_weight in the training loop.
        # Keep every component of S, without dividing S or any of its terms.
        backward = base_loss + weighted_patchgan_generator
        raw = base_loss.detach().float()
        one = torch.ones_like(raw)
        values = torch.stack((raw, raw, one, one, backward.detach().float(),
                              weighted_patchgan_generator.detach().float()))
        self._normalization_log_sum = (values if self._normalization_log_sum is None
                                       else self._normalization_log_sum + values)
        self._normalization_log_count += 1
        return backward

    def _optimizer_parameter_groups(self):
        groups = super()._optimizer_parameter_groups()
        rates = generator_group_base_lrs(
            [group["name"] for group in groups], self.args.learning_rate,
            getattr(self.args, "dual_learning_rate_scale", 1.))
        for group, rate in zip(groups, rates):
            group["lr"] = rate
        return groups

    def _build_lr_scheduler(self):
        # A floor of1 makes the serialized source-compatible clock exactly
        # constant, including at90000, every intermediate update and120000.
        # Keep its strict one-time source conversion and native-resume checks;
        # bind_optimizers applies this same factor to BOTH G and D immediately.
        scheduler_class = (TrainDualSAR90KCosineLR if getattr(self.args, "train_dual_branches", False)
                           else SAR90KCosineLR)
        options = ({"dual_learning_rate_scale": getattr(self.args, "dual_learning_rate_scale", 1.)}
                   if getattr(self.args, "train_dual_branches", False) else {})
        return scheduler_class(
            self.optimizer, allow_source_transition=self._experiment_initial_transition,
            min_ratio=1., discriminator_base_lrs=[self.args.patchgan_learning_rate],
            resume_end_step=self.args.num_iter,
            **options,
        )

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, adapter_relation_target=None,
                               teacher_initial_noise=None, **kwargs):
        if getattr(self.args, "teacher_gan_unconditional", False) and (
                self._teacher_gan_real_target is not None or self._teacher_gan_prediction is not None):
            raise RuntimeError("The previous microbatch's teacher GAN target was not consumed")
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._unroll_loss_logs = {}
        teacher_supervision = getattr(self.args, "teacher_supervision", False)
        if self.teacher_endpoint is None or kwargs:
            raise ValueError("Connected Euler training requires the frozen teacher without additional contexts")
        relation_enabled = not teacher_supervision and self.args.relation_loss_weight != 0.
        if relation_enabled != (adapter_relation_target is not None):
            raise ValueError("REL targets must be supplied exactly when the REL loss is enabled")
        if (teacher_initial_noise is not noisy_eo or flow_t.shape != (noisy_eo.shape[0],)
                or not bool((flow_t == .5).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("Start from original noise, final loss time.5 and fully retained first-call SAR")
        if self._first_training_forward:
            self._progress("First microbatch: generating frozen teacher target, then two connected student calls.")
            self._first_training_forward = False
        # Teacher is always fully SAR conditioned, with the original Gaussian
        # draw, independently of the second-call student's Bernoulli mask.
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(sar_tokens, teacher_initial_noise).detach()
            if teacher_supervision:
                self._teacher_endpoint_target = self._teacher_endpoint_target.float().clamp(-1., 1.)
        second_keep = self._sample_second_condition_keep_mask(noisy_eo.shape[0])
        self._unroll_loss_logs["train/second_step_sar_drop_fraction"] = (~second_keep.bool()).float().mean()
        try:
            inherited_scale = getattr(self.args, "unroll_inherited_grad_scale", 1.)
            inherited_kwargs = ({"unroll_inherited_grad_scale": inherited_scale}
                                if inherited_scale != 1. else {})
            rollout = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                second_condition_keep_mask=second_keep,
                return_repa_projection=return_repa_projection, adapter_relation_target=adapter_relation_target,
                unroll_two_step=True, **inherited_kwargs,
            )
            self._unroll_output, self._relation_loss = rollout, rollout.relation
            return (rollout.final, rollout.final_repa) if return_repa_projection else rollout.final
        except BaseException:
            self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
            self._teacher_gan_real_target = self._teacher_gan_prediction = None
            raise

    def _resume_batch_topology(self, state, metadata):
        if not self._experiment_initial_transition:
            return super()._resume_batch_topology(state, metadata)
        old_world = int(state.get("num_processes", self.args.final_num_processes))
        if old_world != self.accelerator.num_processes:
            raise ValueError("Initial source transition preserves the world size and per-rank RNG")
        transition = {
            "global_step": SOURCE_STEP,
            "reason": "second_call_dropout_initial_source_batch_regrouping",
            "source": {key: state.get(key) for key in ("num_processes", "batch_size", "gradient_accumulation_steps")},
            "target": {"num_processes": self.accelerator.num_processes, "batch_size": self.args.batch_size,
                       "gradient_accumulation_steps": self.args.gradient_accumulation_steps},
            "optimizer_state": "preserved", "rank_rng": "preserved",
            "loader_cursor": "reset_to_next_epoch", "accumulation_phase": "reset",
        }
        # Returning the new loader's end means start the next epoch at cursor0.
        # An old cursor measured in batches of8 is invalid for batches of4.
        return len(self.train_data_loader), transition

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        fresh_discriminator = (_unconditional_gan(self.args) and self._experiment_initial_transition)
        self._progress(
            f"Restoring G weights/Adam, scheduler and rank RNG from {checkpoint_path}; "
            "keeping the fresh unconditional D and empty D Adam."
            if fresh_discriminator else
            f"Restoring G/D weights, Adam, scheduler and rank RNG from {checkpoint_path}."
        )
        if getattr(self.args, "train_dual_branches", False) and self._experiment_initial_transition:
            optimizer = self.optimizer
            while hasattr(optimizer, "optimizer"):
                optimizer = optimizer.optimizer
            calls = []

            def migrate_source_adam(live_optimizer, saved):
                if calls:
                    raise RuntimeError("Source EO optimizer migration must occur exactly once")
                result = add_fresh_eo_optimizer_groups(live_optimizer, saved)
                calls.append(True)
                return result

            hook = optimizer.register_load_state_dict_pre_hook(migrate_source_adam)
            try:
                ReFlowPixelTrainer._load_resume_state(self, checkpoint_path, state, None)
            finally:
                hook.remove()
            if len(calls) != 1:
                raise RuntimeError("Source generator Adam state was not restored")
            self.source_best_dists = copy.deepcopy(state.get("best_dists_by_stage", {}))
            self._best_metrics = {}
            self._progress("Both dual branches/adapters trainable: preserved five source Adam roles; added two fresh EO roles.")
        else:
            FrozenDualCFGDistill90KTrainer._load_resume_state(
                self, checkpoint_path, state, None if self._experiment_initial_transition else topology_transition)
        if self._experiment_initial_transition:
            self.accelerator.step = 0
        if _unconditional_gan(self.args):
            if fresh_discriminator and self.discriminator_optimizer.state:
                raise RuntimeError("Fresh unconditional D must not inherit source Adam moments")
            if any(group.get("weight_decay") != .01
                   for group in self.discriminator_optimizer.param_groups):
                raise ValueError("Unconditional teacher GAN requires D weight decay0.01")
        if getattr(self.args, "allow_validation_guidance_change", False):
            self._best_metrics = {}
            self._progress("Validation CFG2.5 ->1.5: reset best FID/DISTS only; retain full training state.")
        if getattr(self.args, "allow_teacher_supervision_change", False):
            self._best_metrics = {}
            self._progress("Teacher-supervision fork: retain full native state; replace FM/perceptual targets and omit REL/teacher auxiliary losses. Reset best FID/DISTS.")
        if getattr(self.args, "pixrestore_stability", False):
            if getattr(self.args, "allow_stability_change", False):
                # load_state restores the source's WD=0; apply ONLY the requested
                # new decay afterwards, retaining every Adam moment and counter.
                for group in self.discriminator_optimizer.param_groups:
                    group["weight_decay"] = .01
                self._best_metrics = {}
                self._progress("EMA fork: D loss0.6, D weight decay0.01; retain G/D Adam, LR clock, RNG and loader cursor. Reset best FID/DISTS for EMA evaluation.")
            elif any(group.get("weight_decay") != .01
                     for group in self.discriminator_optimizer.param_groups):
                raise ValueError("Native stability resume must preserve D weight decay0.01")

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        model = self.accelerator.unwrap_model(self.model)
        if MARKER in metadata:
            if getattr(self.args, "allow_teacher_supervision_change", False):
                validate_native_checkpoint(path, self._experiment_marker, allow_teacher_supervision_change=True)
            elif getattr(self.args, "allow_stability_change", False):
                validate_native_checkpoint(path, self._experiment_marker, allow_stability_change=True)
            elif getattr(self.args, "allow_validation_guidance_change", False):
                validate_native_checkpoint(path, self._experiment_marker, allow_validation_guidance_change=True)
            elif getattr(self.args, "extend_to_step", None) is not None:
                validate_native_checkpoint(path, self._experiment_marker, allow_training_extension=True)
            else:
                validate_native_checkpoint(path, self._experiment_marker)
            if metadata.get("reflow_backbone_config") != model.backbone_config():
                raise ValueError("Native CFG-last model topology differs")
        else:
            validate_source_checkpoint(path)
            if (path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata
                    or state.get("global_step") != SOURCE_STEP
                    or metadata.get("reflow_backbone_config") != model.source_backbone_config()):
                raise ValueError("Initialize only from the requested SAR-dual-KD90000 full state")
        return metadata

    def _training_extra_log_scalars(self, global_step):
        result = super()._training_extra_log_scalars(global_step)
        result["train/non_gan_normalization_enabled"] = float(getattr(self.args, "non_gan_normalization", True))
        result["train/gan_weight"] = self.args.patchgan_loss_weight
        result["train/dual_branches_trainable"] = float(getattr(self.args, "train_dual_branches", False))
        result["train/relation_enabled"] = float(self.args.relation_loss_weight != 0.)
        result["train/frozen_dual_branches"] = float(not getattr(self.args, "train_dual_branches", False))
        result["train/relation_parameter_gradient"] = float(
            getattr(self.args, "train_dual_branches", False) and self.args.relation_loss_weight != 0.)
        result["train/repa_projector_trainable"] = float(getattr(self.args, "train_repa_projector", False))
        result["train/dual_learning_rate_scale"] = getattr(self.args, "dual_learning_rate_scale", 1.)
        result["train/lr_factor"] = result.pop("train/cosine_factor")
        result.update({"train/first_step_condition_drop_prob": 0.,
                       "train/second_step_condition_drop_prob": self.args.second_step_condition_drop_prob,
                       "train/gradient_checkpointing": 0., "train/pit_gradient_checkpointing": 1.,
                       "train/pixelgen_feature_checkpointing": 1.,
                       "train/ema_enabled": float(self._ema_enabled()),
                       "train/discriminator_loss_weight": self._patchgan_discriminator_loss_weight(global_step),
                       "train/discriminator_weight_decay": self.args.patchgan_weight_decay})
        if getattr(self.args, "teacher_supervision", False):
            result.update({"train/teacher_supervision_enabled": 1.,
                           "train/relation_enabled": 0.,
                           "train/separate_teacher_auxiliary_enabled": 0.})
        if getattr(self.args, "teacher_gan_unconditional", False):
            result.update({"train/gan_real_is_teacher": 1.,
                           "train/discriminator_uses_sar": 0.,
                           "train/ema_decay": self.args.ema_decay})
        if getattr(self.args, "gt_teacher_gan_unconditional", False):
            result.update({"train/gt_teacher_gan_unconditional": 1.,
                           "train/gan_real_is_teacher": 0.,
                           "train/discriminator_uses_sar": 0.,
                           "train/teacher_l1_final_scale": self.args.teacher_l1_final_scale,
                           "train/ema_decay": self.args.ema_decay})
        if getattr(self.args, "unroll_inherited_grad_scale", 1.) != 1.:
            result["train/unroll_inherited_grad_scale"] = self.args.unroll_inherited_grad_scale
        return result

    def _training_recipe(self):
        recipe = super()._training_recipe()
        recipe.update(training_timestep_sampling=copy.deepcopy(TIMESTEP_SAMPLING),
                      first_step_condition_drop_prob=0.,
                      second_step_condition_drop_prob=self.args.second_step_condition_drop_prob,
                      eval_update_interval=self.args.eval_update_interval,
                      guidance_scale=self.args.guidance_scale,
                      guidance_interval_min=self.args.guidance_interval_min,
                      guidance_interval_max=self.args.guidance_interval_max,
                      batch_size=self.args.batch_size, gradient_checkpointing=False,
                      pit_gradient_checkpointing=self.args.pit_gradient_checkpointing,
                      pixelgen_feature_checkpointing=True)
        if not getattr(self.args, "non_gan_normalization", True):
            recipe["non_gan_normalization"] = False
        if getattr(self.args, "pixrestore_stability", False):
            recipe.update(pixrestore_stability=True, use_ema=True, ema_decay=self.args.ema_decay,
                          eval_weights=self.args.eval_weights,
                          patchgan_weight_decay=self.args.patchgan_weight_decay,
                          discriminator_loss_weight=.6)
        if getattr(self.args, "teacher_supervision", False):
            recipe.update(teacher_supervision=True, supervision_target="frozen_teacher_endpoint",
                          teacher_l1_weight=self.args.teacher_l1_weight,
                          teacher_lpips_weight=self.args.teacher_lpips_weight,
                          teacher_dino_weight=self.args.teacher_dino_weight,
                          relation_loss_weight=self.args.relation_loss_weight)
        if getattr(self.args, "teacher_gan_unconditional", False):
            recipe.update(teacher_gan_unconditional=True,
                          patchgan_real_source="teacher_endpoint",
                          discriminator_uses_sar=False,
                          patchgan_loss_weight=.6, discriminator_loss_weight=.6,
                          patchgan_weight_decay=.01,
                          use_ema=True, ema_decay=.999, eval_weights="ema")
        if getattr(self.args, "gt_teacher_gan_unconditional", False):
            recipe.update(gt_teacher_gan_unconditional=True,
                          teacher_l1_final_scale=self.args.teacher_l1_final_scale,
                          teacher_l1_weight=self.args.teacher_l1_weight,
                          teacher_lpips_weight=self.args.teacher_lpips_weight,
                          teacher_dino_weight=self.args.teacher_dino_weight,
                          relation_loss_weight=self.args.relation_loss_weight,
                          patchgan_real_source="clean_eo", discriminator_uses_sar=False,
                          patchgan_loss_weight=.6, discriminator_loss_weight=.6,
                          patchgan_weight_decay=.01, use_ema=True,
                          ema_decay=.999, eval_weights="ema")
        if getattr(self.args, "unroll_inherited_grad_scale", 1.) != 1.:
            recipe["unroll_inherited_grad_scale"] = self.args.unroll_inherited_grad_scale
        if getattr(self.args, "train_dual_branches", False):
            recipe["train_dual_branches"] = True
        if getattr(self.args, "train_repa_projector", False):
            recipe["train_repa_projector"] = True
        if getattr(self.args, "dual_learning_rate_scale", 1.) != 1.:
            recipe["dual_learning_rate_scale"] = self.args.dual_learning_rate_scale
        return recipe

    def _patchgan_metadata(self):
        metadata = super()._patchgan_metadata()
        if _unconditional_gan(self.args):
            metadata.update(
                patchgan_discriminator_type="dino_multilayer",
                patchgan_discriminator_input="optical_rgb_only_no_sar_condition",
                patchgan_condition_source=None,
                patchgan_real_source=("teacher_endpoint" if getattr(self.args, "teacher_gan_unconditional", False)
                                     else "clean_eo"),
                patchgan_classifier="independent_per_layer_layernorm_spectralnorm_linear_leakyrelu02_spectralnorm_linear",
                patchgan_classifier_hidden_dim=self.args.dino_hidden_dim,
                patchgan_layers=list(self.args.dino_layers),
                patchgan_feature_dim=self.args.dino_feature_dim,
                patchgan_model_name_or_path=self.args.pixelgen_dino_model_name_or_path,
                patchgan_revision=self.args.pixelgen_dino_revision,
                patchgan_variant=None, patchgan_unet_subfolder=None,
                patchgan_vae_subfolder=None, patchgan_retained_down_blocks=None,
                patchgan_sdxl_timestep=None, patchgan_vae_frozen=False,
                patchgan_unet_prefix_frozen=False, patchgan_teacher_frozen=True,
                patchgan_initialization="fresh_unconditional_heads_at_source90000",
                patchgan_state_policy="fresh_D_and_Adam_at_source90000_preserve_on_native_resume",
                patchgan_best_checkpoint_scope="full_training_state_with_raw_G_D_and_EMA",
            )
        return metadata

    def _model_metadata(self):
        metadata = FrozenDualCFGDistill90KTrainer._model_metadata(self)
        metadata.pop(original_contract.MARKER, None)
        metadata.update({
            "architecture_revision": "pit_frozen_dual_cfgdistill90k_unroll2_cfg_last_v1",
            "objective": "connected_euler2_original_supervised_S_second_call_SAR_dropout",
            MARKER: copy.deepcopy(self._experiment_marker),
            "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
            "validation_sampling": validation_sampling(self.args.guidance_scale),
            "force_zero_t_ratio": 0., "flow_timestep_sampling": "uniform",
            "flow_matching_loss_weight": 1., "num_inference_steps": 2,
            "first_step_condition_drop_prob": 0.,
            "second_step_condition_drop_prob": self.args.second_step_condition_drop_prob,
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": self.args.guidance_interval_min,
            "guidance_interval_max": self.args.guidance_interval_max,
            "eval_update_interval": self.args.eval_update_interval,
            "teacher_initial_noise_source": "original_noise_before_student_rollout",
            "teacher_losses_timestep_weighting": "none",
            "gradient_checkpointing": False, "pixelgen_feature_checkpointing": True,
            "pit_gradient_checkpointing": self.args.pit_gradient_checkpointing,
            "end_step": self.args.num_iter,
            "remaining_updates": self.args.num_iter - SOURCE_STEP,
        })
        if not getattr(self.args, "non_gan_normalization", True):
            metadata.update(non_gan_normalization=False,
                            loss_normalization=copy.deepcopy(RAW_LOSS_NORMALIZATION),
                            objective="connected_euler2_raw_supervised_S_plus_GAN06_second_call_SAR_dropout")
        if getattr(self.args, "pixrestore_stability", False):
            metadata.update(pixrestore_discriminator_loss_weight=.6,
                            patchgan_weight_decay=.01,
                            objective="connected_euler2_raw_S_G06_D06_Dwd001_generator_EMA",
                            stability_initialization_checkpoint=str(self.args.resume_from_checkpoint)
                            if getattr(self.args, "allow_stability_change", False) else
                            getattr(self, "_stability_initialization_checkpoint", None))
        if getattr(self.args, "teacher_supervision", False):
            metadata.update(
                teacher_supervision=True, supervision_target="frozen_teacher_endpoint",
                relation_enabled=False, separate_teacher_auxiliary_enabled=False,
                flow_matching_target="0.5*(MSE(first,teacher)+4*MSE(final,teacher))",
                pixelgen_target="frozen_teacher_endpoint", repa_target="paired_GT_EO",
                patchgan_real_source="clean_eo", teacher_auxiliary_loss_enabled=False,
                teacher_dino_in_non_gan_sum=False,
                teacher_perceptual_scope=self._experiment_marker["teacher_perceptual_scope"],
                teacher_losses_timestep_weighting=self._experiment_marker["teacher_losses_timestep_weighting"],
                objective="connected_euler2_teacher_FM_LPIPS_DINO_GT_REPA_GAN_no_REL_no_teacher_auxiliary",
                teacher_supervision_initialization_checkpoint=str(self.args.resume_from_checkpoint)
                if (getattr(self.args, "allow_teacher_supervision_change", False)
                    or self._experiment_initial_transition) else
                getattr(self, "_teacher_supervision_initialization_checkpoint", None),
            )
        if getattr(self.args, "teacher_gan_unconditional", False):
            metadata.update(
                teacher_gan_unconditional=True,
                patchgan_real_source="teacher_endpoint",
                patchgan_discriminator_type="dino_multilayer",
                patchgan_discriminator_input="optical_rgb_only_no_sar_condition",
                pixrestore_discriminator_loss_weight=.6,
                patchgan_weight_decay=.01,
                discriminator_initialization_checkpoint=None,
                discriminator_initialization_step=SOURCE_STEP,
                generator_initialization_checkpoint=str(self.args.source_checkpoint),
                objective="connected_euler2_teacher_FM_LPIPS_DINO_unconditional_teacher_GAN_GT_REPA_EMA999",
            )
        if getattr(self.args, "gt_teacher_gan_unconditional", False):
            metadata.update(
                gt_teacher_gan_unconditional=True,
                teacher_l1_final_scale=self.args.teacher_l1_final_scale,
                teacher_supervision=False, teacher_gan_unconditional=False,
                supervision_target="paired_GT_EO", pixelgen_target="paired_GT_EO",
                flow_matching_target="0.5*(MSE(first,GT)+4*MSE(final,GT))",
                repa_target="paired_GT_EO", relation_enabled=self.args.relation_loss_weight != 0.,
                separate_teacher_auxiliary_enabled=True, teacher_auxiliary_loss_enabled=True,
                teacher_dino_in_non_gan_sum=True,
                teacher_l1=self._experiment_marker["teacher_l1"],
                patchgan_real_source="clean_eo", patchgan_discriminator_type="dino_multilayer",
                patchgan_discriminator_input="optical_rgb_only_no_sar_condition",
                pixrestore_discriminator_loss_weight=.6, patchgan_weight_decay=.01,
                discriminator_initialization_checkpoint=None, discriminator_initialization_step=SOURCE_STEP,
                generator_initialization_checkpoint=str(self.args.source_checkpoint),
                objective="connected_euler2_GT_primary_teacher_aux_L1final4_unconditional_GT_GAN_EMA999",
            )
        if getattr(self.args, "unroll_inherited_grad_scale", 1.) != 1.:
            metadata["unroll_inherited_grad_scale"] = self.args.unroll_inherited_grad_scale
        if getattr(self.args, "train_dual_branches", False):
            from reflow_pit_frozen_dual_model import ALL_DUAL_TRAINABLE_PREFIXES, GROUP_NAMES as DUAL_GROUP_NAMES
            metadata.update(train_dual_branches=True, freeze_eo_branch=False, freeze_sar_branch=False,
                            relation_loss_parameter_gradient=self.args.relation_loss_weight != 0.,
                            generator_trainable_parameter_prefixes=list(ALL_DUAL_TRAINABLE_PREFIXES),
                            generator_optimizer_group_names=list(DUAL_GROUP_NAMES))
        if (getattr(self.args, "gt_teacher_gan_unconditional", False)
                and self.args.relation_loss_weight == 0.):
            metadata.update(no_relation_loss=True, relation_enabled=False, relation_computed=False,
                            relation_loss_parameter_gradient=False)
        if getattr(self.args, "train_repa_projector", False):
            from reflow_pit_frozen_dual_model import ALL_REPA_TRAINABLE_PREFIXES
            metadata.update(train_repa_projector=True,
                            generator_trainable_parameter_prefixes=list(ALL_REPA_TRAINABLE_PREFIXES))
        if getattr(self.args, "dual_learning_rate_scale", 1.) != 1.:
            from reflow_pit_frozen_dual_model import GROUP_NAMES as DUAL_GROUP_NAMES
            metadata.update(
                dual_learning_rate_scale=self.args.dual_learning_rate_scale,
                generator_optimizer_group_learning_rates=generator_group_base_lrs(
                    DUAL_GROUP_NAMES, self.args.learning_rate, self.args.dual_learning_rate_scale))
        return metadata

    def val(self, test_log, epoch, val_len=None, *, global_step=None):
        # Metric initialization/IS shuffling must not change the next training
        # noise/dropout. Save best checkpoints only after restoring these RNGs.
        python_rng, numpy_rng = random.getstate(), np.random.get_state()
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                result = ReFlowPixelTrainer.val(self, test_log, epoch, None, global_step=global_step)
        finally:
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
        self._save_validation_bests(epoch, self.current_global_step)
        return result

    def _after_training_update(self, global_step, epoch):
        now = time.monotonic()
        if now - self._progress_time >= 30 or global_step == SOURCE_STEP + 1:
            self._progress(f"Generator/discriminator update {global_step}/{self.args.num_iter} completed (2 microbatches per full update).")
            self._progress_time = now
        if not self._scheduled_validation_enabled:
            return
        if global_step != self.args.num_iter and (global_step - SOURCE_STEP) % self.args.eval_update_interval:
            return
        self._progress(f"Validation at {global_step}: full test set, paired CFG1/last-step CFG{self.args.guidance_scale:g} (3 student calls).")
        try:
            self.val(self._scheduled_validation_log, epoch, global_step=global_step)
        finally:
            self._set_training_mode()
        self._progress(f"Validation finished at {global_step}.")

    @property
    def model_summary(self):
        stable = getattr(self.args, "pixrestore_stability", False)
        teacher_gan = getattr(self.args, "teacher_gan_unconditional", False)
        gt_teacher_gan = getattr(self.args, "gt_teacher_gan_unconditional", False)
        teacher_supervision = getattr(self.args, "teacher_supervision", False)
        supervised_objective = (
            "S=.5*(MSE(a,q)+4*MSE(b,q))+LPIPS(b,q)+DINO(b,q)+.5*mean(REPA_GT0,REPA_GT.5). "
            "q=frozen teacher(same augmented SAR, same original noise); no REL or separate teacher auxiliary loss. "
            if teacher_supervision else
            "S=.5*(MSE(a,GT)+4*MSE(b,GT))+.25*(L1(a,q)+L1(b,q)) "
            "+LPIPS(b,GT)+DINO(b,GT)+.5*(LPIPS(b,q)+DINO(b,q))+.5*mean(REPA0,REPA.5)+.5*REL. "
        )
        if gt_teacher_gan:
            supervised_objective = (
                "S=.5*(MSE(a,GT)+4*MSE(b,GT))+.25*(L1(a,q)+4*L1(b,q)) "
                "+LPIPS(b,GT)+DINO(b,GT)+.5*(LPIPS(b,q)+DINO(b,q)) "
                "+.5*mean(REPA_GT0,REPA_GT.5)+.5*REL. REL has no trainable parameter gradient. "
            )
        train_dual = getattr(self.args, "train_dual_branches", False)
        if self.args.relation_loss_weight == 0.:
            supervised_objective = supervised_objective.replace("+.5*REL", "").replace(
                "REL has no trainable parameter gradient.", "REL is disabled and is not computed.")
        elif train_dual:
            supervised_objective = supervised_objective.replace(
                "REL has no trainable parameter gradient.",
                "REL updates the SAR adapter against detached current EO-adapter targets.")
        generator_objective = ("G=S/stopgrad(sqrt(S+.01))+.5*conditionalGAN" if
                               getattr(self.args, "non_gan_normalization", True)
                               else "G=S+.6*conditionalGAN (non-GAN normalization OFF)")
        if teacher_gan:
            generator_objective = "G=S+.6*unconditionalGAN; GAN real=q, fake=b (non-GAN normalization OFF)"
        elif gt_teacher_gan:
            generator_objective = "G=S+.6*unconditionalGAN; GAN real=GT, fake=b (non-GAN normalization OFF)"
        else:
            generator_objective += "; GAN real=GT"
        restoration = ("Source G Adam and rank RNG retained; D heads/Adam freshly initialized at90000 and preserved on native resume. "
                       if teacher_gan or gt_teacher_gan else "Source G/D Adam and rank RNG retained. ")
        ema_description = (f"{self.args.ema_decay:g}, validation uses EMA"
                           if stable or teacher_gan or gt_teacher_gan else "OFF")
        inherited_scale = getattr(self.args, "unroll_inherited_grad_scale", 1.)
        trainability = ("shared/time/PiT and both SAR/EO dual towers/input adapters trainable"
                        if train_dual else "shared/time/PiT only")
        trainability += ("; student REPA projector trainable with source Adam history preserved"
                         if getattr(self.args, "train_repa_projector", False)
                         else "; student REPA projector frozen")
        rate_description = f"Constant G/D base LR5e-5 through{self.args.num_iter}, no warmup/decay"
        dual_lr_scale = getattr(self.args, "dual_learning_rate_scale", 1.)
        if dual_lr_scale != 1.:
            rate_description += (f"; both SAR/EO adapters and dual towers LR{5e-5 * dual_lr_scale:g} "
                                 f"(x{dual_lr_scale:g}), shared/time/PiT/REPA and D LR5e-5")
        return (
            f"SAR90k ->{self.args.num_iter} shared Euler2; a=f(z,0,SAR), h=z+.5*(a-z), b=f(h,.5,SAR or null). "
            "Second-call dropout10%; first/teacher retain SAR; h uses only the student endpoint and noise, without clamp or GT. "
            f"Forward midpoint unchanged; all second-call gradients into first endpoint scale={inherited_scale:g}; "
            "first-call local losses and second-call direct parameter gradients retain full scale. "
            f"{supervised_objective}"
            f"{generator_objective}; D{self._patchgan_discriminator_loss_weight(0):g}, D weight decay{self.args.patchgan_weight_decay:g}; {trainability}. "
            f"{restoration}Initial loader cursor reset for2x4x2 effective16. "
            f"{rate_description}; PiT/feature checkpointing ON; backbone checkpointing OFF; "
            f"generator EMA {ema_description}. "
            f"Every180 updates and final: original full test split, Euler2 last-call CFG{self.args.guidance_scale:g}/3NFE; "
            f"paired CFG1 reference from the same three calls; best FID/DISTS use CFG{self.args.guidance_scale:g}."
        )


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = FrozenDualUnrollCFGLastTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "frozen_dual_unroll_cfg_last_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = Report(args.work_dir, "frozen_dual_unroll_cfg_last_val") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_enabled = True
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        while step < args.num_iter:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("Training did not complete an optimizer update")
            if step == args.num_iter:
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
