"""Connected Euler2 finetuning from SAR90k with final perceptual/GAN supervision.

Every example traverses noise -> student midpoint -> final EO with full
backpropagation through both calls. FM, teacher L1 and REPA average both calls;
GT/teacher perceptual and GAN see only the final EO. Native validation uses
the same two Euler evaluations, without CFG or a teacher.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import copy
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_pit_frozen_dual_cfgdistill90k_train import (
    FrozenDualCFGDistill90KTrainer, GROUP_NAMES, get_parser as original_get_parser,
    build_frozen_dual_model,
)
from reflow_pit_cfg_lpips_distill import compute_teacher_lpips_endpoint_loss
from reflow_pit_frozen_dual_unroll_model import PiTFrozenDualUnrollModel
from reflow_repa import ReFlowREPAOutput
import reflow_pit_frozen_dual_cfgdistill90k_contract as original_contract
from reflow_pit_frozen_dual_unroll_contract import (
    MARKER, SOURCE_CHECKPOINT, SOURCE_STEP, END_STEP, DEFAULT_OUTPUT_ROOT,
    TIMESTEP_SAMPLING, make_contract, validate_native_checkpoint,
    validate_source_checkpoint, ensure_separate_output,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_pit_frozen_dual_cfgdistill_unroll_from90000_to120000.yaml"


def get_parser():
    parser = original_get_parser()
    parser.description = __doc__
    parser.allow_abbrev = False
    parser.set_defaults(config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_OUTPUT_ROOT),
                        force_zero_t_ratio=0., num_inference_steps=2,
                        pixelgen_t_min=.5, patchgan_clean_t_min=.5, gradient_checkpointing=True)
    parser.add_argument("--flow-matching-loss-weight", type=float, default=1.)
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
    if args.phase != "train" or not args.resume_from_checkpoint or args.init_from_pixel_checkpoint:
        parser.error("Restore a full-state SAR-dual-KD90000 or native two-step checkpoint")
    if (args.prediction_type != "x0" or args.patch_size != 16 or args.gamma != 1.
            or args.flow_time_convention != "unscaled" or args.flow_timestep_eps != .05
            or args.force_zero_t_ratio != 0. or args.flow_timestep_sampling != "uniform"
            or args.condition_drop_prob != 0 or args.guidance_scale != 1.
            or args.num_inference_steps != 2 or args.inference_sampler != "euler"
            or (args.sway_sampling_coef or 0.) != 0):
        parser.error("Use native P16 x0, connected Euler2 at0/.5, unscaled gamma1, CFG1 and dropout0")
    if (args.freeze_backbone or args.use_ema or args.dists_loss_weight
            or getattr(args, "cdiff_loss", False) or getattr(args, "fixmod_joint", False)
            or getattr(args, "fixmod_checkpoint", None)
            or any(getattr(args, key, 0) for key in ("seam_loss_weight", "mfs_loss_weight", "peak_loss_weight",
                                                    "patchgan_randpad_size"))):
        parser.error("Keep EMA/DISTS and unrelated model or objective variants disabled")
    if (args.final_num_processes, args.batch_size, args.gradient_accumulation_steps) != (2, 8, 1):
        parser.error("Preserve source topology: two GPUs x per-rank batch8 x accumulation1")
    args.source_checkpoint = str(Path(args.source_checkpoint).expanduser().resolve())
    args.teacher_checkpoint = str(Path(args.teacher_checkpoint).expanduser().resolve())
    args.resume_from_checkpoint = str(Path(args.resume_from_checkpoint).expanduser().resolve())
    args.final_phase = "full"
    args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
    args.val_distribution_metrics = args.full_val_metrics = args.val_dists = True
    args.eval_epoch, args.val_len, args.test_batch_size = 2, 1000000000, 1
    args.save_best_model = False
    args.checkpoint_milestone_steps = [100000, 110000, END_STEP]
    make_contract(args, num_processes=args.final_num_processes)
    return args


class FrozenDualUnrollTrainer(FrozenDualCFGDistill90KTrainer):
    """Train shared/time/PiT through both Euler calls, with source Adam state."""

    def __init__(self, args, data_loader):
        self._source_metadata = json.loads((Path(args.source_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._experiment_marker = make_contract(args, num_processes=args.final_num_processes)
        metadata = json.loads((Path(args.resume_from_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._experiment_initial_transition = MARKER not in metadata
        self.teacher_endpoint = None
        self._teacher_endpoint_target = None
        self._relation_loss = None
        self._normalization_log_sum, self._normalization_log_count = None, 0
        self._unroll_output = None
        self._unroll_loss_logs = {}
        self._best_metrics, self.source_best_dists = {}, {}
        args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
        args.val_distribution_metrics = True
        # The original __init__ uses the one-step contract. Reuse its concrete
        # model/loss/optimizer hooks with this experiment's distinct contract.
        ReFlowPixelTrainer.__init__(self, args, data_loader)
        if self.lr_scheduler.last_epoch != self.resume_global_step:
            raise ValueError("Restored scheduler and global update counters differ")
        self.lr_scheduler.bind_optimizers(self.discriminator_optimizer, [5e-5] * len(GROUP_NAMES))
        self.current_step_in_epoch = self.resume_step_in_epoch
        devices = [self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _build_model(self):
        return build_frozen_dual_model(self._source_metadata, model_class=PiTFrozenDualUnrollModel)

    def _sample_training_timesteps(self, batch_size, global_step):
        # All final-image loss consumers receive the last call's time. The
        # model executes both t=0 and t=.5 for every sample in this batch.
        return torch.full((batch_size,), .5, device=self.accelerator.device)

    def _make_training_noisy_pixels(self, clean, noise, flow_t):
        return noise

    def _training_patchgan_selection_probability(self):
        # All examples produce a final t=.5 output. The generic continuous
        # sampler's P(t>=.5)=.5 would incorrectly double both G and D losses.
        return 1.

    def _training_bridge_model_kwargs(self, noise, flow_t):
        return {"teacher_initial_noise": noise}

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, adapter_relation_target=None,
                               teacher_initial_noise=None, **kwargs):
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        self._unroll_loss_logs = {}
        if self.teacher_endpoint is None or adapter_relation_target is None or kwargs:
            raise ValueError("Connected Euler training requires the frozen teacher and REL target")
        if (teacher_initial_noise is None or teacher_initial_noise.shape != noisy_eo.shape
                or teacher_initial_noise.device != noisy_eo.device
                or teacher_initial_noise.dtype != noisy_eo.dtype):
            raise ValueError("Pass this batch's original Gaussian noise before GT bridge mixing")
        if (noisy_eo is not teacher_initial_noise or flow_t.shape != (noisy_eo.shape[0],)
                or not bool((flow_t == .5).all())
                or condition_keep_mask is not None and not bool((condition_keep_mask == 1).all())):
            raise ValueError("The rollout must start from original noise with final loss time.5 and retained SAR")
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(
                sar_tokens, teacher_initial_noise
            ).detach()
        try:
            rollout = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, adapter_relation_target=adapter_relation_target,
                unroll_two_step=True,
            )
            self._unroll_output, self._relation_loss = rollout, rollout.relation
            return (rollout.final, rollout.final_repa) if return_repa_projection else rollout.final
        except BaseException:
            self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
            raise

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        rollout = self._unroll_output
        if rollout is None or prediction is not rollout.final:
            raise RuntimeError("FM must consume this batch's connected final endpoint")
        first = F.mse_loss(rollout.first.float(), clean.float())
        final = 4. * F.mse_loss(prediction.float(), clean.float())
        # At the student midpoint h, v_pred=2*(b-h) and v_target=2*(GT-h).
        # Compute their difference directly. Detaching h only in the target
        # would introduce a spurious -dh/dtheta term into the backward pass.
        self._unroll_loss_logs.update({"train/fm_t0": first.detach(), "train/fm_t05": final.detach()})
        return .5 * (first + final)

    def _training_repa_output(self, projected, target, flow_t):
        rollout = self._unroll_output
        if rollout is None or projected is not rollout.final_repa or rollout.first_repa is None:
            raise RuntimeError("REPA must align both calls of this batch's rollout")
        first = self.repa_loss.align_projected_tokens(rollout.first_repa, target, torch.zeros_like(flow_t))
        final = self.repa_loss.align_projected_tokens(projected, target, flow_t)
        self._unroll_loss_logs.update({"train/repa_t0": first.unweighted_loss.detach(),
                                       "train/repa_t05": final.unweighted_loss.detach()})
        return ReFlowREPAOutput(
            loss=.5 * (first.loss + final.loss),
            unweighted_loss=.5 * (first.unweighted_loss + final.unweighted_loss),
            per_sample=.5 * (first.per_sample + final.per_sample),
            timestep_weights=final.timestep_weights,
        )

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        teacher, relation, rollout = self._teacher_endpoint_target, self._relation_loss, self._unroll_output
        self._teacher_endpoint_target = self._relation_loss = self._unroll_output = None
        if teacher is None or rollout is None or prediction is not rollout.final:
            raise RuntimeError("Auxiliary losses must consume exactly this batch's teacher and rollout")
        relation_enabled = self.args.relation_loss_weight != 0.
        if relation_enabled != (relation is not None) or rollout.relation is not relation:
            raise RuntimeError("REL must be computed only when its loss weight is nonzero")
        terms = compute_teacher_lpips_endpoint_loss(
            prediction, teacher, self.pixelgen_loss_fn, l1_weight=self.args.teacher_l1_weight,
            lpips_weight=self.args.teacher_lpips_weight, dino_weight=self.args.teacher_dino_weight,
        )
        first_l1 = F.l1_loss(rollout.first.float(), teacher.detach().float().clamp(-1., 1.))
        final_l1 = terms["l1"]
        final_l1_scale = getattr(self.args, "teacher_l1_final_scale", 1.)
        mean_l1 = .5 * (first_l1 + final_l1_scale * final_l1)
        weighted_l1 = self.args.teacher_l1_weight * mean_l1
        terms["total"] = terms["total"] - terms["weighted_l1"] + weighted_l1
        terms.update(l1=mean_l1, weighted_l1=weighted_l1)
        logs = {f"train/teacher_endpoint_{name}": value.detach() for name, value in terms.items()}
        logs.update(self._unroll_loss_logs)
        self._unroll_loss_logs = {}
        logs.update({"train/teacher_endpoint_l1_t0": first_l1.detach(),
                     "train/teacher_endpoint_l1_t05": final_l1.detach(),
                     "train/relation_computed": float(relation_enabled)})
        if relation_enabled:
            relation_weighted = self.args.relation_loss_weight * relation
            logs.update({"train/loss_sar_eo_relation_unweighted": relation.detach(),
                         "train/loss_sar_eo_relation_weighted": relation_weighted.detach()})
            return terms["total"] + relation_weighted, logs
        return terms["total"], logs

    def _training_extra_log_scalars(self, global_step):
        result = super()._training_extra_log_scalars(global_step)
        result.update({"train/fm_optimization_weight": 1., "train/student_inference_steps": 2.,
                       "train/student_calls_per_sample": 2., "train/intermediate_state_detached": 0.,
                       "train/gan_final_selected_fraction": 1.})
        return result

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        model = self.accelerator.unwrap_model(self.model)
        if MARKER in metadata:
            validate_native_checkpoint(path, self._experiment_marker)
            if metadata.get("reflow_backbone_config") != model.backbone_config():
                raise ValueError("Native two-step model topology differs")
        else:
            validate_source_checkpoint(path)
            if (path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata
                    or state.get("global_step") != SOURCE_STEP
                    or metadata.get("reflow_backbone_config") != model.source_backbone_config()):
                raise ValueError("Initialize only from the requested SAR-dual-KD90000 full state")
        return metadata

    def _training_recipe(self):
        recipe = super()._training_recipe()
        recipe.update(training_timestep_sampling=copy.deepcopy(TIMESTEP_SAMPLING),
                      flow_matching_loss_weight=1., num_inference_steps=2)
        return recipe

    def _model_metadata(self):
        metadata = super()._model_metadata()
        metadata.pop(original_contract.MARKER, None)
        metadata.update({
            "architecture_revision": "pit_frozen_dual_cfgdistill90k_unroll2_v1",
            "objective": "connected_euler2_mean_FM_REPA_teacher_L1_final_perceptual_and_GAN",
            MARKER: copy.deepcopy(self._experiment_marker),
            "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
            "force_zero_t_ratio": 0., "flow_timestep_sampling": "uniform",
            "flow_matching_loss_weight": 1., "num_inference_steps": 2,
            "teacher_initial_noise_source": "original_noise_before_student_rollout",
            "teacher_losses_timestep_weighting": "none",
        })
        return metadata

    @property
    def model_summary(self):
        return (
            "SAR90k connected Euler2: updates90001..120000; shared/time/PiT only. "
            "Every sample: a=f(z,0), h=z+.5*(a-z), b=f(h,.5); no detach/clamp/GT in h. "
            "S=.5*(MSE(a,GT)+4*MSE(b,GT))+.5*mean(REPA0,REPA.5)+.5*REL "
            "+.25*(L1(a,q)+L1(b,q))+LPIPS(b,GT)+DINO(b,GT)+.5*(LPIPS(b,q)+DINO(b,q)); "
            "G=S/stopgrad(sqrt(S+.01))+.5*conditionalGAN; D1. "
            "GAN G/D only b; GT VAPA2, teacher VAPA1; frozen teacher uses ORIGINAL noise. "
            "Source G/D Adam and rank RNG/cursor restored; original90000->120000 cosine5e-5->5e-6. "
            "Validation every2epochs and final on full original test set: raw Euler2/CFG1."
        )


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = FrozenDualUnrollTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "frozen_dual_unroll_train") if trainer.accelerator.is_main_process else None
        val_log = Report(args.work_dir, "frozen_dual_unroll_val") if trainer.accelerator.is_main_process else None
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        while step < END_STEP:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("Training did not complete an optimizer update")
            complete = trainer.current_step_in_epoch == len(trainer.train_data_loader)
            if (complete and epoch % 2 == 0) or step == END_STEP:
                trainer.val(val_log, epoch, global_step=step)
            if step == END_STEP:
                break
            if complete:
                epoch += 1
            else:
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
        trainer.save_training_state(Path(args.work_dir) / "latest", step, epoch,
                                    step_in_epoch=trainer.current_step_in_epoch)
    finally:
        _finish_trainer(trainer)


if __name__ == "__main__":
    main()
