"""Continue the actual SAR dual-KD 90k state for 30k frozen-dual CFG-KD updates.

The source generator/discriminator, both Adam states, per-rank RNG and data
cursor are restored. Only the completed SAR cosine is replaced with an explicit
90000->120000 clock. Historical SAR representation KD is not continued.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import copy
import json
import math
from pathlib import Path
import shutil
import sys

import torch

from reflow_dino_gan_pixrestore import pixrestore_generator_loss, pixrestore_discriminator_loss
from reflow_final_dino import FinalMultilayerPerceptualLoss
from reflow_final_pit_train import PiTCurriculumMixin
from reflow_final_gan_cosine_schedule import CurriculumGANCosineLR
from reflow_loss_normalization import pixrestore_non_gan_loss
from reflow_muon import build_hybrid_param_groups
from reflow_pixel_model import _load_reflowset_transformer_class
from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_pit_cfg_lpips_distill import FrozenPiTCFGTeacher, compute_teacher_lpips_endpoint_loss
from reflow_pit_frozen_dual_model import (
    PiTFrozenDualModel, frozen_dual_trainability, TRAINABLE_PREFIXES,
    GROUP_NAMES as DUAL_GROUP_NAMES, DUAL_BRANCH_TRAINABILITY_KEY, trainable_dual_backbone_config,
    REPA_PROJECTOR_TRAINABILITY_KEY, trainable_repa_backbone_config,
    phase_c_group_names, optional_phase_c_backbone_config,
)
from reflow_pit_model import PiTSARModel
from reflow_pixrestore_cosine import PixRestoreCosineLR
from reflow_sar_distill_model import pack_sar_condition
from reflow_sar_nokd_train import RawSARCarrier
from reflow_pit_frozen_dual_cfgdistill90k_contract import (
    MARKER, SOURCE_CHECKPOINT, SOURCE_STEP, END_STEP, DEFAULT_OUTPUT_ROOT, make_contract,
)


GROUP_NAMES = ("sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone",
               "output_and_time", "native_repa_projector")
NORM_POWER, NORM_EPS = .5, .01
ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_pit_frozen_dual_cfgdistill_sar_dual_kd_from90000_to120000.yaml"


class PiTFrozenDualSAR90KModel(PiTFrozenDualModel):
    """Keep SAR90k tensors and its five Adam roles; append two EO roles only when enabled."""

    def no_kd_parameter_groups(self, learning_rate=5e-5, weight_decay=.01):
        # The seven-group parent includes the frozen EO roles absent from the
        # SAR checkpoint. The first five retain source order, including frozen
        # SAR/REPA reservations and their historical Adam moments.
        groups = super().no_kd_parameter_groups(learning_rate, weight_decay)
        if not self.train_dual_branches:
            groups = [group for group in groups if not group["name"].startswith("eo_")]
        expected = phase_c_group_names(self, include_eo=self.train_dual_branches)
        assert tuple(group["name"] for group in groups) == expected
        return groups

    def source_backbone_config(self):
        proxy = copy.copy(self)
        # Calling PiTSARModel.backbone_config alone still dispatches super()
        # through this full-phase object's MRO. A read-only SAR proxy prevents
        # the full-model policy from rewriting joint-EO Phase-B metadata.
        proxy.__class__ = PiTSARModel
        policy = getattr(self, "_phase_c_source_sar_policy", {})
        proxy._no_kd_freeze_eo = policy.get("freeze_eo", True)
        proxy._no_kd_train_eo = policy.get("train_eo", False)
        proxy._no_kd_train_repa = policy.get("train_repa", True)
        proxy._no_kd_eo_learning_rate_scale = policy.get("eo_learning_rate_scale", .1)
        return PiTSARModel.backbone_config(proxy)

    def backbone_config(self):
        metadata = self.source_backbone_config()
        metadata.update(
            architecture="PiTFrozenDualSAR90KModel",
            student_trainability="shared_single_blocks_time_embedding_and_pit_only",
            training_policy="pit_sar90k_shared_time_pit_frozen_dual_v1",
            sar_optimizer_group_policy="source_sar_five_groups_with_frozen_reserved_parameters",
            train_repa_projector=False, freeze_eo=True,
            train_eo_adapter=False, train_eo_dual_towers=False,
            train_sar_adapter=False, train_sar_dual_towers=False,
            trainable_components=["blocks", "time_in", "pixel_pit"],
            frozen_components=["opt_patch_embed", "sar_patch_embed", "double_stream[*].eo",
                               "double_stream[*].sar", "repa_projector", "final_layer"],
            frozen_dual_policy={"version": 1, "trainable_parameter_prefixes": list(TRAINABLE_PREFIXES),
                                "optimizer_groups": list(GROUP_NAMES),
                                "frozen_operations_keep_input_gradients": True},
        )
        if self.train_dual_branches:
            metadata = trainable_dual_backbone_config(
                metadata, training_policy="pit_sar90k_shared_time_pit_train_dual_inputs_frozen_repa_v1",
                optimizer_group_policy="source_sar_five_groups_plus_trainable_eo_adapter_and_tower",
            )
        if self.train_repa_projector:
            metadata = trainable_repa_backbone_config(metadata)
        if hasattr(self, "_phase_c_source_sar_policy"):
            metadata["phase_c_source_sar_policy"] = copy.deepcopy(self._phase_c_source_sar_policy)
        return optional_phase_c_backbone_config(self, metadata)


def build_frozen_dual_model(metadata, *, model_class=PiTFrozenDualSAR90KModel):
    """Build source/native geometry on CPU without downloads or tensor mapping."""
    native = metadata.get("architecture") == "PiTFrozenDualSAR90KModel"
    if (metadata.get("architecture") not in ("PiTSARModel", "PiTFrozenDualSAR90KModel")
            or metadata.get("prediction_type") != "x0" or metadata.get("output_head") != "pit"):
        raise ValueError("Expected source SAR90k or native frozen-dual RGB PiT metadata")
    backbone = metadata["reflow_backbone_config"]
    if (backbone.get("long_skip_config") is not None or backbone.get("sar_repa_config") is not None
            or metadata.get("pixel_detailer", False) or metadata.get("repa_alignment") is not None
            or backbone.get("repa_projector_checkpoint") is not None):
        raise ValueError("Frozen SAR90k continuation requires the original native PiT topology")
    # Cross-check all saved copies, including the Phase-B provenance contract.
    from spaceset_core.models.pit_checkpoint import optional_model_kwargs
    optional = optional_model_kwargs(metadata)
    pit = dict(backbone["pixel_pit"])
    if (pit.pop("type", None) != "pit" or pit.pop("version", None) != 1
            or pit.pop("hidden_size", None) != backbone["hidden_size"]
            or pit.pop("patch_size", None) != 16):
        raise ValueError("Source PiT head geometry differs")
    with torch.random.fork_rng(devices=[]):
        options = {key: backbone[key] for key in (
            "in_channels", "out_channels", "hidden_size", "depth", "num_heads", "mlp_ratio",
            "axes_dim", "theta", "sample_size", "double_blocks", "double_merge")}
        options["out_channels"] = backbone["pretrained_output_channels"]
        transformer = _load_reflowset_transformer_class()(**options)
        model = model_class(
            transformer, patch_size=16, opt_token_dim=backbone["opt_token_dim"],
            opt_patch_embed_type=backbone["opt_patch_embed_type"],
            opt_patch_embed_bottleneck_dim=backbone["opt_patch_embed_bottleneck_dim"],
            repa_dim=backbone["repa_dim"], repa_block=backbone["repa_block"],
            train_repa=False, freeze_eo=True, pit_config=pit, zero_init_prediction_head=False,
            **optional,
        )
        if native and "phase_c_source_sar_policy" in backbone:
            model._phase_c_source_sar_policy = copy.deepcopy(backbone["phase_c_source_sar_policy"])
        elif not native and (backbone.get("train_eo", False)
                             or backbone.get("eo_learning_rate_scale", .1) != .1):
            model._phase_c_source_sar_policy = {
                "freeze_eo": backbone.get("freeze_eo", False),
                "train_eo": backbone.get("train_eo", False),
                "train_repa": backbone.get("train_repa_projector", True),
                "eo_learning_rate_scale": backbone.get("eo_learning_rate_scale", .1),
            }
        if native and DUAL_BRANCH_TRAINABILITY_KEY in backbone:
            model.configure_dual_branch_trainability(True)
        if native and REPA_PROJECTOR_TRAINABILITY_KEY in backbone:
            model.configure_repa_projector_trainability(True)
    expected = model.backbone_config() if native else model.source_backbone_config()
    if expected != backbone:
        raise ValueError("Reconstructed frozen SAR90k model differs from checkpoint metadata")
    return model


class SAR90KCosineLR(PixRestoreCosineLR):
    """One-time source-clock conversion; native states resume without restart."""

    def __init__(self, optimizer, *, allow_source_transition=False, min_ratio=.1,
                 discriminator_base_lrs=(5e-5,), resume_end_step=END_STEP,
                 generator_base_lrs=None):
        if (resume_end_step not in (END_STEP, 150000)
                or resume_end_step != END_STEP and (min_ratio != 1. or allow_source_transition)):
            raise ValueError("Only a native constant-LR continuation may restore updates through150000")
        # This is a resume validation bound, not a new LR schedule. Keep the
        # serialized clock/window byte-for-byte compatible with the 120k run.
        self._resume_end_step = resume_end_step
        self._allow_source_transition = bool(allow_source_transition)
        self._source_transition_consumed = False
        self._generator_base_lrs = (list(generator_base_lrs) if generator_base_lrs is not None
                                    else [5e-5] * len(optimizer.param_groups))
        if (len(self._generator_base_lrs) != len(optimizer.param_groups)
                or any(isinstance(rate, bool) or not math.isfinite(rate) or rate <= 0
                       for rate in self._generator_base_lrs)):
            raise ValueError("Generator base learning rates must match its optimizer groups")
        super().__init__(optimizer, start_step=SOURCE_STEP, end_step=END_STEP,
                         min_ratio=min_ratio, discriminator_base_lrs=discriminator_base_lrs)

    def state_dict(self):
        result = super().state_dict()
        result.pop("_allow_source_transition", None)
        result.pop("_source_transition_consumed", None)
        result.pop("_resume_end_step", None)
        result.pop("_generator_base_lrs", None)
        return result

    def load_state_dict(self, state_dict):
        copied = copy.deepcopy(state_dict)
        # Historical checkpoints were written by a newer torch scheduler.
        # These two inert bookkeeping flags differ across torch versions;
        # counters, LR values and the actual scheduling contract stay strict.
        expected_fields = set(self.state_dict())
        for name in ("_is_initial", "verbose"):
            if copied.get(name, False) is not False:
                raise ValueError(f"Unsupported saved scheduler bookkeeping: {name}")
            if name in expected_fields:
                copied.setdefault(name, False)
            else:
                copied.pop(name, None)
        step = copied.get("last_epoch")
        count = len(self.optimizer.param_groups)
        source_clock = "gan_cosine_phase" in copied
        expected_bases = [5e-5] * count if source_clock else self._generator_base_lrs
        if (type(step) is not int or not SOURCE_STEP <= step <= self._resume_end_step
                or copied.get("_step_count") != step + 1
                or copied.get("lr_lambdas") != [None] * count
                or copied.get("base_lrs") != expected_bases
                or copied.get("_get_lr_called_within_step", False)):
            raise ValueError("Saved SAR90k cosine counters or optimizer groups differ")
        if "gan_cosine_phase" in copied:
            if not self._allow_source_transition or self._source_transition_consumed or step != SOURCE_STEP:
                raise ValueError("SAR cosine conversion is permitted only once at the source boundary")
            expected = CurriculumGANCosineLR.contract("sar", .1, [5e-5])
            if any(copied.get(key) != value for key, value in expected.items()):
                raise ValueError("Source scheduler is not the completed native SAR cosine")
            if copied.get("_last_lr") != [5e-6] * count:
                raise ValueError("Source scheduler did not finish at the expected SAR learning rate")
            for key in ("gan_cosine_phase", "gan_cosine_version", "gan_cosine_windows"):
                copied.pop(key)
            copied.update({name: copy.deepcopy(getattr(self, name)) for name in self.CONTRACT_FIELDS})
            copied["base_lrs"] = list(self._generator_base_lrs)
            copied["_last_lr"] = list(self._generator_base_lrs)
            self._source_transition_consumed = True
        else:
            if self._allow_source_transition and not self._source_transition_consumed:
                raise ValueError("Initial continuation requires the source SAR scheduler")
            factor = self.factor(step)
            if copied.get("_last_lr") != [rate * factor for rate in self._generator_base_lrs]:
                raise ValueError("Native scheduler learning rates disagree with its absolute update")
        if set(copied) != set(self.state_dict()):
            raise ValueError("Saved SAR90k cosine state has missing or unexpected fields")
        super().load_state_dict(copied)


def get_parser():
    from reflow_pixel_main import get_parser as base_parser
    parser = base_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--source-checkpoint", default=str(SOURCE_CHECKPOINT))
    parser.add_argument("--teacher-checkpoint", default=str(SOURCE_CHECKPOINT))
    parser.add_argument("--teacher-l1-weight", type=float, default=.5)
    parser.add_argument("--teacher-lpips-weight", type=float, default=.5)
    parser.add_argument("--teacher-dino-weight", type=float, default=.5)
    parser.add_argument("--teacher-microbatch-size", type=int, default=1)
    parser.add_argument("--final-num-processes", type=int, default=2)
    parser.add_argument("--dino-layers", type=int, nargs="+", default=[2, 5, 9, 13, 17, 21])
    parser.add_argument("--dino-hidden-dim", type=int, default=512)
    parser.add_argument("--dino-feature-dim", type=int, default=1024)
    parser.add_argument("--relation-loss-weight", type=float, default=.5)
    parser.add_argument("--cosine-min-ratio", type=float, default=.1)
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
        parser.error("Use a full-state SAR90k or native frozen-dual resume")
    if (args.prediction_type != "x0" or args.patch_size != 16 or args.gamma != 1.
            or args.flow_time_convention != "unscaled" or args.flow_timestep_eps != .05
            or args.force_zero_t_ratio != 1. or args.flow_timestep_sampling != "uniform"
            or args.condition_drop_prob != 0 or args.guidance_scale != 1.
            or args.num_inference_steps != 1 or args.inference_sampler != "euler"
            or (args.sway_sampling_coef or 0.) != 0):
        parser.error("Student must remain native P16 x0, t=0, unscaled gamma1, Euler1/CFG1 and dropout0")
    if (args.num_iter != END_STEP or args.lr_scheduler_num_steps != END_STEP or args.num_warmup != 0
            or args.learning_rate != 5e-5 or args.patchgan_learning_rate != 5e-5
            or args.cosine_min_ratio != .1 or args.backbone_lr_scale != 1.):
        parser.error("Use the absolute 90000->120000 G/D cosine, base5e-5/floor5e-6 and no warmup")
    if (args.freeze_backbone or args.use_ema or args.dists_loss_weight
            or getattr(args, "cdiff_loss", False) or getattr(args, "fixmod_joint", False)
            or getattr(args, "fixmod_checkpoint", None)
            or any(getattr(args, key, 0) for key in ("seam_loss_weight", "mfs_loss_weight", "peak_loss_weight",
                                                    "patchgan_randpad_size"))):
        parser.error("This exact continuation disables EMA/DISTS and unrelated model/loss variants")
    weights = (args.repa_loss_weight, args.pixelgen_lpips_weight, args.pixelgen_dino_weight,
               args.relation_loss_weight, args.teacher_l1_weight, args.teacher_lpips_weight,
               args.teacher_dino_weight, args.patchgan_loss_weight)
    if any(value != .5 for value in weights):
        parser.error("Preserve all auxiliary G coefficients at .5; FM is 1 and D is 1")
    if (args.pixelgen_t_min != 0 or args.patchgan_clean_t_min != 0
            or args.pixelgen_warmup_steps != 0 or args.patchgan_warmup_steps != 0
            or args.pixelgen_start_step != 0 or args.patchgan_start_step != 0):
        parser.error("Every loss is active at the first new fixed-t0 update without loss warmup")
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


class FrozenDualCFGDistill90KTrainer(ReFlowPixelTrainer):
    """Direct continuation with no historical 100k/150k curriculum guards."""

    def __init__(self, args, data_loader):
        self._source_metadata = json.loads((Path(args.source_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._experiment_marker = make_contract(args, num_processes=args.final_num_processes)
        metadata = json.loads((Path(args.resume_from_checkpoint) / MODEL_CONFIG_NAME).read_text())
        self._experiment_initial_transition = MARKER not in metadata
        self.teacher_endpoint = None
        self._teacher_endpoint_target = None
        self._relation_loss = None
        self._normalization_log_sum = None
        self._normalization_log_count = 0
        self._best_metrics = {}
        self.source_best_dists = {}
        args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
        args.val_distribution_metrics = True
        super().__init__(args, data_loader)
        if self.lr_scheduler.last_epoch != self.resume_global_step:
            raise ValueError("Restored scheduler and global update counters differ")
        self.lr_scheduler.bind_optimizers(self.discriminator_optimizer, [5e-5] * len(GROUP_NAMES))
        self.current_step_in_epoch = self.resume_step_in_epoch
        devices = ([self.accelerator.device.index or 0] if self.accelerator.device.type == "cuda" else [])
        with torch.random.fork_rng(devices=devices):
            self.teacher_endpoint = self._build_endpoint_teacher()
        self.teacher_endpoint.requires_grad_(False).eval()
        self.accelerator.print(self.model_summary)

    def _build_model(self):
        return build_frozen_dual_model(self._source_metadata)

    def _build_endpoint_teacher(self):
        return FrozenPiTCFGTeacher.from_checkpoint(
            self.args.teacher_checkpoint, device=self.accelerator.device,
            microbatch_size=self.args.teacher_microbatch_size)

    def _build_sarmae_encoder(self, sarmae_dtype):
        return RawSARCarrier(input_size=self.args.sarmae_input_size)

    def _encode_sar_tokens(self, sar_images, *, target_height, target_width):
        if sar_images.shape[-2:] != (target_height, target_width):
            raise ValueError("SAR and EO must share augmented spatial geometry")
        return pack_sar_condition(sar_images)

    def _configure_trainable_parameters(self):
        frozen_dual_trainability(self.model)

    def _optimizer_parameter_groups(self):
        model = self.accelerator.unwrap_model(self.model)
        return build_hybrid_param_groups(
            model, model.no_kd_parameter_groups(self.args.learning_rate, self.args.weight_decay),
            enable_muon=False, muon_lr_scale=1.)

    def _build_lr_scheduler(self):
        return SAR90KCosineLR(self.optimizer, allow_source_transition=self._experiment_initial_transition,
                             min_ratio=self.args.cosine_min_ratio,
                             discriminator_base_lrs=[self.args.patchgan_learning_rate])

    def _should_defer_patchgan_preparation(self):
        return False

    def _build_patchgan_discriminator(self):
        return PiTCurriculumMixin._build_patchgan_discriminator(self)

    def _discriminator_optimizer_parameter_groups(self):
        return self.accelerator.unwrap_model(self.discriminator).optimizer_parameter_groups(
            learning_rate=self.args.patchgan_learning_rate, weight_decay=self.args.patchgan_weight_decay)

    def _configure_pixelgen_loss(self, network):
        wrapped = FinalMultilayerPerceptualLoss(network, self.args.dino_layers)
        if wrapped.features.feature_dim != self.args.dino_feature_dim:
            raise ValueError("DINO teacher and conditional discriminator dimensions differ")
        return wrapped.to(self.accelerator.device).eval()

    def _patchgan_training_inputs(self, real, fake, sar):
        features = self.pixelgen_loss_fn.features
        return features.encode_target(real.detach()), features.extract(fake), features.encode_target(sar.detach())

    def _patchgan_uses_condition(self):
        return True

    def _patchgan_generator_loss(self, fake_logits):
        return pixrestore_generator_loss(fake_logits)

    def _patchgan_discriminator_loss(self, real_logits, fake_logits):
        return pixrestore_discriminator_loss(real_logits, fake_logits)

    def _set_training_mode(self):
        super()._set_training_mode()
        frozen_dual_trainability(self.accelerator.unwrap_model(self.model))
        if self.teacher_endpoint is not None:
            self.teacher_endpoint.requires_grad_(False).eval()

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        if clean_eo is None:
            raise ValueError("REL requires paired clean GT EO pixels")
        model = self.accelerator.unwrap_model(self.model)
        if any(p.requires_grad for p in model.opt_patch_embed.parameters()):
            raise RuntimeError("REL target adapter must remain frozen")
        clean = clean_eo.to(self.accelerator.device, dtype=torch.float32, non_blocking=True)
        with torch.no_grad(), torch.autocast(device_type=clean.device.type, enabled=False):
            target = model.opt_patch_embed(clean).detach()
        return {"adapter_relation_target": target}

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask,
                               return_repa_projection, adapter_relation_target=None, **kwargs):
        self._teacher_endpoint_target = self._relation_loss = None
        if self.teacher_endpoint is None or adapter_relation_target is None or kwargs:
            raise ValueError("Fixed-t0 CFG distillation requires its endpoint teacher and frozen REL target")
        if bool((flow_t != 0).any()) or (condition_keep_mask is not None
                                      and not bool((condition_keep_mask == 1).all())):
            raise ValueError("Every student endpoint must be t=0 with its SAR condition retained")
        with torch.no_grad(), self.accelerator.autocast():
            self._teacher_endpoint_target = self.teacher_endpoint.generate(sar_tokens, noisy_eo).detach()
        try:
            output, self._relation_loss = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, adapter_relation_target=adapter_relation_target)
            return output
        except BaseException:
            self._teacher_endpoint_target = self._relation_loss = None
            raise

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        teacher, relation = self._teacher_endpoint_target, self._relation_loss
        self._teacher_endpoint_target = self._relation_loss = None
        if teacher is None or relation is None:
            raise RuntimeError("Auxiliary losses must consume exactly this batch's teacher and REL outputs")
        terms = compute_teacher_lpips_endpoint_loss(
            prediction, teacher, self.pixelgen_loss_fn, l1_weight=self.args.teacher_l1_weight,
            lpips_weight=self.args.teacher_lpips_weight, dino_weight=self.args.teacher_dino_weight)
        relation_weighted = self.args.relation_loss_weight * relation
        logs = {f"train/teacher_endpoint_{name}": value.detach() for name, value in terms.items()}
        logs.update({"train/loss_sar_eo_relation_unweighted": relation.detach(),
                     "train/loss_sar_eo_relation_weighted": relation_weighted.detach()})
        return terms["total"] + relation_weighted, logs

    def _generator_loss_for_backward(self, base_loss, weighted_patchgan_generator, *, global_step):
        backward, normalized, denominator = pixrestore_non_gan_loss(
            base_loss, weighted_patchgan_generator, power=NORM_POWER, eps=NORM_EPS)
        values = torch.stack((base_loss.detach().float(), normalized.detach().float(),
                              denominator.float(), denominator.reciprocal().float(),
                              backward.detach().float(), weighted_patchgan_generator.detach().float()))
        self._normalization_log_sum = values if self._normalization_log_sum is None else self._normalization_log_sum + values
        self._normalization_log_count += 1
        return backward

    def _training_extra_log_scalars(self, global_step):
        result = {"train/frozen_dual_branches": 1., "train/relation_parameter_gradient": 0.,
                  "train/teacher_endpoint_l1_weight": self.args.teacher_l1_weight,
                  "train/teacher_endpoint_lpips_weight": self.args.teacher_lpips_weight,
                  "train/teacher_endpoint_dino_weight": self.args.teacher_dino_weight,
                  "train/sar_dual_kd_weight": 0., "train/condition_drop_probability": 0.,
                  "train/cosine_factor": self.lr_scheduler.factor(self.lr_scheduler.last_epoch)}
        if self._normalization_log_count:
            total = self._normalization_log_sum
            reduced = self.accelerator.reduce(torch.cat((total, total.new_tensor([self._normalization_log_count]))), reduction="sum")
            names = ("non_gan_raw", "non_gan_normalized", "normalization_denominator",
                     "non_gan_gradient_scale", "loss_backward", "gan_weighted_unnormalized")
            result.update({f"train/{name}": value for name, value in zip(names, (reduced[:-1] / reduced[-1]).tolist())})
            self._normalization_log_sum, self._normalization_log_count = None, 0
        return result

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        state = json.loads((path / TRAINING_STATE_NAME).read_text())
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        native = MARKER in metadata
        model = self.accelerator.unwrap_model(self.model)
        if native:
            if (metadata.get(MARKER) != self._experiment_marker
                    or metadata.get("architecture") != "PiTFrozenDualSAR90KModel"
                    or metadata.get("reflow_backbone_config") != model.backbone_config()
                    or type(state.get("global_step")) is not int
                    or not SOURCE_STEP <= state["global_step"] <= END_STEP):
                raise ValueError("Native frozen-dual90k checkpoint objective, provenance or architecture differs")
        elif (path != Path(self.args.source_checkpoint).resolve()
              or metadata != self._source_metadata or state.get("global_step") != SOURCE_STEP
              or metadata.get("architecture") != "PiTSARModel" or metadata.get("final_phase") != "sar"
              or metadata.get("reflow_backbone_config") != model.source_backbone_config()):
            raise ValueError("Initial continuation must restore the exact supplied SAR dual-KD 90000 state")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if topology_transition is not None:
            raise ValueError("Frozen-dual90k continuation preserves source ranks, batch size and accumulation")
        saved = torch.load(Path(checkpoint_path) / "optimizer.bin", map_location="cpu", weights_only=True, mmap=True)
        expected = self._optimizer_parameter_groups()
        groups = saved.get("param_groups", [])
        if len(groups) != len(expected):
            raise ValueError("Preserve the five source generator Adam groups")
        for previous, current in zip(groups, expected):
            for key in ("name", "param_names", "algorithms", "optimizer_format", "muon_lr_scale"):
                if previous.get(key) != current.get(key):
                    raise ValueError(f"Source/native generator optimizer parameter mapping differs: {key}")
            if len(previous["params"]) != len(current["params"]):
                raise ValueError("Source/native generator Adam group tensor counts differ")
        del saved
        super()._load_resume_state(checkpoint_path, state, topology_transition)
        self.source_best_dists = copy.deepcopy(state.get("best_dists_by_stage", {}) if self._experiment_initial_transition
                                                else state.get("source_best_dists", {}))
        self._best_metrics = {} if self._experiment_initial_transition else copy.deepcopy(state.get("best_metrics", {}))

    def _model_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        return {
            "architecture": "PiTFrozenDualSAR90KModel", "architecture_revision": "pit_frozen_dual_cfgdistill90k_v1",
            "final_phase": "full", "prediction_type": "x0", "output_head": "pit",
            "objective": "normalized_fm_repa_gt_lpips_dino_relation_teacher_l1_lpips_dino_plus_conditional_gan",
            "reflow_backbone_config": model.backbone_config(), "pit_config": copy.deepcopy(self._source_metadata.get("pit_config")),
            MARKER: copy.deepcopy(self._experiment_marker), **self._ema_metadata(),
            "source_checkpoint": self.args.source_checkpoint, "source_global_step": SOURCE_STEP,
            "source_step": SOURCE_STEP, "end_step": END_STEP, "remaining_updates": END_STEP - SOURCE_STEP,
            "teacher_checkpoint": self.args.teacher_checkpoint,
            "source_best_dists": copy.deepcopy(self.source_best_dists),
            "sar_dual_kd": {"enabled": False, "source_only": True},
            "sar_dual_kd_teacher_required_for_inference": False,
            "full_generator_finetuning": False, "freeze_eo_branch": True, "freeze_sar_branch": True,
            "train_repa_projector": False, "relation_loss_parameter_gradient": False,
            "generator_trainable_parameter_prefixes": list(TRAINABLE_PREFIXES),
            "condition_drop_prob": 0., "patch_size": self.args.patch_size,
            "gamma": self.args.gamma, "flow_timestep_eps": self.args.flow_timestep_eps,
            "flow_timestep_sampling": "uniform", "force_zero_t_ratio": 1.,
            "training_recipe": self._training_recipe(), **self._flow_time_metadata(), **self._inference_metadata(),
            "guidance_scale": 1., "guidance_interval_min": self.args.guidance_interval_min,
            "guidance_interval_max": self.args.guidance_interval_max, "sway_sampling_coef": self.args.sway_sampling_coef,
            "repa_loss_weight": self.args.repa_loss_weight, "repa_block": self.args.repa_block, "repa_dim": self.args.repa_dim,
            "repa_model_name_or_path": self.args.repa_model_name_or_path, "repa_revision": self.args.repa_revision,
            "repa_teacher_frozen": True, "repa_uses_predicted_x0": False,
            "relation_loss_weight": self.args.relation_loss_weight,
            "teacher_l1_weight": self.args.teacher_l1_weight, "teacher_lpips_weight": self.args.teacher_lpips_weight,
            "teacher_dino_weight": self.args.teacher_dino_weight, "teacher_dino_layers": list(self.args.dino_layers),
            "teacher_dino_in_non_gan_sum": True,
            "loss_normalization": {"formula": "S/stopgrad(sqrt(S+0.01))+0.5*GAN", "power": NORM_POWER, "eps": NORM_EPS},
            **self._dists_metadata(), **self._pixelgen_metadata(), **self._perceptual_time_metadata(),
            **self._patchgan_metadata(),
            "patchgan_discriminator_type": "sar_conditional_dino_multilayer",
            "patchgan_loss_type": "binary_cross_entropy_with_logits_soft_real_and_generator_targets",
            "patchgan_layer_reduction": "sum_of_per_layer_bce_with_logits_losses",
            "pixrestore_real_target": .8, "pixrestore_generator_target": .8, "pixrestore_fake_target": 0.,
            "pixrestore_discriminator_loss_weight": 1.,
        }

    def _write_training_metadata(self, directory, global_step, epoch, *, step_in_epoch=None):
        super()._write_training_metadata(directory, global_step, epoch, step_in_epoch=step_in_epoch)
        if self.accelerator.is_main_process:
            path = Path(directory) / TRAINING_STATE_NAME
            state = json.loads(path.read_text())
            state.update(best_metrics=self._best_metrics, source_best_dists=self.source_best_dists)
            path.write_text(json.dumps(state, indent=2) + "\n")

    def val(self, test_log, epoch, val_len=1000000000, *, global_step=None):
        # None means every prepared local batch. A local loader length would
        # otherwise be divided by world size again in the common val loop.
        result = super().val(test_log, epoch, None, global_step=global_step)
        self._save_validation_bests(epoch, self.current_global_step)
        return result

    def _save_validation_bests(self, epoch, step):
        metrics = self.last_validation_metrics
        if metrics.get("num_examples") != len(self.test_data_loader.dataset):
            return
        improved = []
        for name in ("fid", "dists"):
            value = metrics.get(name)
            if (isinstance(value, (int, float)) and math.isfinite(value)
                    and value < self._best_metrics.get(name, {}).get("value", float("inf"))):
                self._best_metrics[name] = {"value": value, "global_step": step, "epoch": epoch}
                improved.append(name)
        for name in improved:
            root = Path(self.args.work_dir)
            pending, destination, backup = root / f".best_{name}-pending", root / f"best_{name}", root / f".best_{name}-previous"
            if self.accelerator.is_main_process and pending.exists():
                shutil.rmtree(pending)
            self.accelerator.wait_for_everyone()
            self.save_training_state(pending, step, epoch, step_in_epoch=self.current_step_in_epoch)
            if self.accelerator.is_main_process:
                (pending / "best_metric.json").write_text(json.dumps({"metric": name, **self._best_metrics[name]}, indent=2) + "\n")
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

    @property
    def model_summary(self):
        return ("SAR90k frozen-dual CFG distillation: updates90001..120000; train shared/time/PiT only. "
                "S=FM+.5*(REPA+GT_LPIPS+GT_DINO+REL+teacher_L1+teacher_LPIPS+teacher_DINO); "
                "G=S/stopgrad(sqrt(S+.01))+.5*conditionalGAN; D=1. "
                "Source G/D Adam and RNG/cursor restored; new90000->120000 cosine5e-5->5e-6. "
                "Student one-step CFG1; same SAR90k teacher Euler4 CFG[1,2.5,2.5,1]; no SAR dual KD.")


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = FrozenDualCFGDistill90KTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "frozen_dual90k_train") if trainer.accelerator.is_main_process else None
        val_log = Report(args.work_dir, "frozen_dual90k_val") if trainer.accelerator.is_main_process else None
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
