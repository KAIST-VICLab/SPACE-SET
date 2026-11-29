"""DINOv3-SAT main experiment: Phase B120k -> connected Euler2 Phase C150k.

Reuses the established GT/teacher objective and three-call validation. The
absolute phase clock, source provenance and resume contract are deliberately
separate from the historical SAR90k experiments.
"""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import copy
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
from safetensors.torch import load_model

from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_pit_frozen_dual_cfgdistill90k_train import build_frozen_dual_model, GROUP_NAMES
from reflow_pit_frozen_dual_unroll_cfg_last_train import (
    FrozenDualUnrollCFGLastTrainer, get_parser as legacy_parser,
)
from reflow_pit_frozen_dual_unroll_cfg_last_model import PiTFrozenDualUnrollCFGLastModel
from reflow_pit_frozen_dual_unroll_cfg_last_contract import TIMESTEP_SAMPLING, validation_sampling
from reflow_pit_frozen_dual_model import ALL_DUAL_TRAINABLE_PREFIXES, GROUP_NAMES as DUAL_GROUP_NAMES
from reflow_pit_train_dual_resume import add_fresh_eo_optimizer_groups
from reflow_pit_cfg_lpips_distill import FrozenPiTCFGTeacher, PIT_TEACHER_SAMPLING
from reflow_pixrestore_cosine import PixRestoreCosineLR
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_main150k_ab_contract import PROFILE, BOUNDARIES, PHASE_LIMITS, validate_ema_state
from reflow_main150k_batch import batch_sizes_for_args, batch_sizes_from_contract
from reflow_main150k_data import validate_geometry
from reflow_main150k_sare_state import (
    add_sare_arguments, config_from_args, validate_metadata as validate_sare_metadata,
    validate_sare_checkpoint,
)


MARKER = "main150k_phase_c"
SOURCE_STEP, END_STEP = 120000, 150000
PHASE_C_REVISION = "main150k_dinosat_phase_c_dcarry_v2"
DISCRIMINATOR_TRANSFER = "preserve_phase_b_D_weights_SN_and_Adam_apply_phase_c_LR_WD"

# These values define the requested replication of the established no-REL run.
PHASE_C_OPTIONS = {
    "final_phase": "full", "num_iter": END_STEP, "lr_scheduler_num_steps": END_STEP,
    "lr_scheduler": "constant", "cosine_min_ratio": 1., "num_warmup": 0,
    "learning_rate": 5e-5, "weight_decay": .01, "backbone_lr_scale": 1.,
    "batch_size": 4, "gradient_accumulation_steps": 2, "mixed_precision": "bf16",
    "gradient_checkpointing": False, "pit_gradient_checkpointing": True,
    "pixelgen_feature_checkpointing": True, "freeze_backbone": False,
    "teacher_supervision": False, "teacher_gan_unconditional": False,
    "gt_teacher_gan_unconditional": True, "pixrestore_stability": False,
    "train_dual_branches": True, "train_repa_projector": False,
    "dual_learning_rate_scale": 1., "unroll_inherited_grad_scale": .1,
    "teacher_l1_weight": .5, "teacher_l1_final_scale": 4.,
    "teacher_lpips_weight": .5, "teacher_dino_weight": .5, "teacher_microbatch_size": 1,
    "relation_loss_weight": 0., "non_gan_normalization": False,
    "flow_timestep_sampling": "uniform", "force_zero_t_ratio": 0.,
    "condition_drop_prob": 0., "second_step_condition_drop_prob": .1,
    "repa_loss_weight": .5, "repa_timestep_weighting": "none", "repa_time_gamma": 0.,
    "pixelgen_lpips_weight": .5, "pixelgen_dino_weight": .5,
    "pixelgen_t_min": .5, "pixelgen_time_gamma": 1., "perceptual_time_eps": .05,
    "pixelgen_start_step": 0, "pixelgen_warmup_steps": 0, "dists_loss_weight": 0.,
    "patchgan_loss_weight": .6, "patchgan_discriminator_type": "dino_multilayer",
    "patchgan_learning_rate": 5e-5, "patchgan_weight_decay": .01,
    "patchgan_backbone_lr_scale": 0., "patchgan_freeze_backbone": True,
    "patchgan_start_step": 0, "patchgan_warmup_steps": 0, "patchgan_clean_t_min": .5,
    "use_ema": True, "ema_decay": .999, "eval_weights": "ema", "init_weights": "raw",
    "num_inference_steps": 2, "inference_sampler": "euler", "guidance_scale": 1.5,
    "guidance_interval_min": .25, "guidance_interval_max": .75, "sway_sampling_coef": 0.,
    "eval_epoch": 0, "eval_update_interval": 180, "test_batch_size": 1,
    "val_len": 1000000000, "full_val_metrics": True, "val_distribution_metrics": True,
    "val_dists": True, "save_best_model": False,
}


def read_checkpoint(checkpoint):
    path = Path(checkpoint).expanduser().resolve()
    metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
    state = json.loads((path / TRAINING_STATE_NAME).read_text())
    if not isinstance(metadata, dict) or not isinstance(state, dict):
        raise ValueError("Checkpoint metadata/state must be objects")
    return path, metadata, state


def _validate_main_curriculum(metadata):
    curriculum = metadata.get("main150k_curriculum")
    if (not isinstance(curriculum, dict) or curriculum.get("version") != 1
            or curriculum.get("profile") != PROFILE
            or curriculum.get("boundaries") != list(BOUNDARIES)
            or curriculum.get("phase_limits") != {key: list(value) for key, value in PHASE_LIMITS.items()}):
        raise ValueError("Checkpoint must belong to the native60k/60k/30k DINOv3-SAT curriculum")
    batch_sizes_from_contract(curriculum)


def validate_phase_b_source(checkpoint):
    path, metadata, state = read_checkpoint(checkpoint)
    _validate_main_curriculum(metadata)
    sare = metadata.get("main150k_curriculum", {}).get("sar_speckle")
    validate_sare_metadata(metadata, sare)
    if sare is not None:
        validate_sare_checkpoint(path, sare["seed"], num_processes=state.get("num_processes"),
                                 variant=sare["variant"])
    batch_sizes = batch_sizes_from_contract(metadata["main150k_curriculum"])
    allowed_accumulation = (1, 2) if batch_sizes["sar"] == 8 else (1,)
    if (state.get("batch_size") != batch_sizes["sar"]
            or state.get("gradient_accumulation_steps") not in allowed_accumulation):
        raise ValueError("Phase B source batch/accumulation differs from its curriculum")
    validate_ema_state(metadata, state)
    if (metadata.get("architecture") != "PiTSARModel" or metadata.get("final_phase") != "sar"
            or state.get("global_step") != SOURCE_STEP or type(state.get("global_step")) is not int
            or metadata.get("prediction_type") != "x0" or metadata.get("output_head") != "pit"
            or metadata.get("weights_variant", "raw") != "raw"):
        raise ValueError("Phase C must start from the main150k raw Phase B120000 checkpoint")
    if metadata.get("flow_time_convention") != "unscaled":
        raise ValueError("Phase B must use the unscaled flow time convention")
    if not (path / "model.safetensors").is_file():
        raise ValueError("Phase B checkpoint is missing raw model weights")
    if (metadata.get("patchgan_discriminator_type") != "dino_multilayer"
            or metadata.get("patchgan_condition_source") is not None
            or metadata.get("main150k_curriculum", {}).get("ab_gan", {}).get("input") != "eo_only"):
        raise ValueError("Phase C must inherit the unconditional EO-only Phase B discriminator")
    for name in ("model_1.safetensors", "optimizer_1.bin"):
        if not (path / name).is_file():
            raise ValueError(f"Phase B checkpoint is missing discriminator state: {name}")
    if metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999:
        raise ValueError("Phase B source must include its EMA0.999 evaluation history")
    if not all((path / name).is_file() for name in ("ema.safetensors", "ema_state.json")):
        raise ValueError("Phase B source requires both EMA checkpoint files")
    ema_state = json.loads((path / "ema_state.json").read_text())
    if (ema_state.get("version") != 1 or ema_state.get("decay") != .999
            or type(ema_state.get("start_step")) is not int
            or type(ema_state.get("num_updates")) is not int
            or not 0 <= ema_state["start_step"] <= SOURCE_STEP
            or not 0 <= ema_state["num_updates"] <= SOURCE_STEP - ema_state["start_step"]
            or metadata.get("ema_start_step") != ema_state["start_step"]
            or metadata.get("ema_num_updates") != ema_state["num_updates"]):
        raise ValueError("Phase B EMA history and checkpoint metadata disagree")
    return metadata, state


def phase_c_contract(args):
    source = Path(args.source_checkpoint).expanduser().resolve()
    source_config = (source / MODEL_CONFIG_NAME).read_bytes()
    source_curriculum = json.loads(source_config).get("main150k_curriculum", {})
    expected_sare = config_from_args(args)
    validate_sare_metadata(json.loads(source_config), expected_sare)
    if (batch_sizes_from_contract(source_curriculum)
            != batch_sizes_for_args(args, validate_topology=False)):
        raise ValueError("Phase B and C must retain the same effective batch size")
    names = (*PHASE_C_OPTIONS, "seed", "final_num_processes", "gamma", "flow_timestep_eps",
             "max_grad_norm", "patchgan_max_grad_norm", "repa_block", "repa_dim",
             "repa_model_name_or_path", "repa_revision", "repa_input_size", "repa_teacher_dtype",
             "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision", "dino_layers",
             "dino_feature_dim", "dino_hidden_dim", "train_feeder", "train_feeder_args",
             "test_feeder", "test_feeder_args")
    return {
        "version": 2, "source_step": SOURCE_STEP, "end_step": END_STEP,
        "source_checkpoint": str(source), "teacher_checkpoint": str(Path(args.teacher_checkpoint).resolve()),
        "source_model_config_sha256": hashlib.sha256(source_config).hexdigest(),
        "teacher_sampling": copy.deepcopy(PIT_TEACHER_SAMPLING),
        "teacher_weights": getattr(args, "main_teacher_weights", "ema"),
        "ema_initialization": "fresh_from_raw_at_120000",
        "recipe": {name: copy.deepcopy(getattr(args, name, None)) for name in names},
        "optimizer_transition": "preserve_five_source_G_Adam_roles_append_two_EO_roles_preserve_D_Adam",
        "discriminator_transition": DISCRIMINATOR_TRANSFER,
    }


def make_contract(args, *, num_processes=None):
    if num_processes is not None and num_processes != args.final_num_processes:
        raise ValueError("Phase C process count differs from the requested recipe")
    return phase_c_contract(args)


def validate_native_checkpoint(checkpoint, expected=None):
    path, metadata, state = read_checkpoint(checkpoint)
    _validate_main_curriculum(metadata)
    sare = metadata.get("main150k_curriculum", {}).get("sar_speckle")
    validate_sare_metadata(metadata, sare)
    if sare is not None:
        validate_sare_checkpoint(path, sare["seed"], num_processes=state.get("num_processes"),
                                 variant=sare["variant"])
    marker = metadata.get(MARKER)
    if (not isinstance(marker, dict) or marker.get("version") != 2
            or marker.get("discriminator_transition") != DISCRIMINATOR_TRANSFER
            or marker.get("source_step") != SOURCE_STEP or marker.get("end_step") != END_STEP
            or metadata.get("final_phase") != "full"
            or metadata.get("architecture_revision") != PHASE_C_REVISION
            or type(state.get("global_step")) is not int
            or not SOURCE_STEP <= state["global_step"] <= END_STEP
            or metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999
            or metadata.get("weights_variant", "raw") != "raw"):
        raise ValueError("Expected a native main150k Phase C full training checkpoint")
    if expected is not None and marker != expected:
        raise ValueError("Native Phase C source or training recipe differs")
    if (batch_sizes_for_args(SimpleNamespace(**marker["recipe"]), validate_topology=False)
            != batch_sizes_from_contract(metadata["main150k_curriculum"])):
        raise ValueError("Native Phase C batch size differs from its source curriculum")
    for name in ("model.safetensors", "model_1.safetensors", "optimizer.bin", "optimizer_1.bin",
                 "custom_checkpoint_0.pkl", "ema.safetensors", "ema_state.json"):
        if not (path / name).is_file():
            raise ValueError(f"Native Phase C checkpoint is missing {name}")
    world = marker["recipe"].get("final_num_processes")
    if state.get("num_processes") != world:
        raise ValueError("Native Phase C checkpoint rank count differs")
    if any(state.get(key) != marker["recipe"].get(key)
           for key in ("batch_size", "gradient_accumulation_steps")):
        raise ValueError("Native Phase C checkpoint batch/accumulation differs from its saved recipe")
    for rank in range(world):
        if not (path / f"random_states_{rank}.pkl").is_file():
            raise ValueError("Native Phase C checkpoint is missing a rank RNG file")
    return metadata, state


def migrate_phase_b_adam(optimizer, saved):
    """Attach explicit names to the native plain-Adam roles, then append EO.

    Phase B writes the original PiTSARModel's five ordered AdamW groups. Its
    tensors/ordering are unchanged in C; the established C optimizer additionally
    records parameter names and algorithm labels. Validate that exact known
    layout and every existing moment shape before adding labels in memory.
    Already annotated source groups retain their stricter named validation.
    """
    previous = saved.get("param_groups", [])
    current = optimizer.state_dict()["param_groups"]
    labels = ("param_names", "algorithms", "optimizer_format", "muon_lr_scale")
    if (tuple(group.get("name") for group in previous) != GROUP_NAMES
            or tuple(group.get("name") for group in current) != DUAL_GROUP_NAMES
            or optimizer.state):
        raise ValueError("Phase B handoff requires native five-group Adam and fresh seven-group Adam")
    label_presence = [key in group for group in previous for key in labels]
    if any(label_presence):
        if not all(label_presence):
            raise ValueError("Source Adam parameter-name metadata must be complete or entirely absent")
        return add_fresh_eo_optimizer_groups(optimizer, saved)
    annotated = []
    identifiers = [pid for group in previous for pid in group["params"]]
    if (any(type(pid) is not int or pid < 0 for pid in identifiers)
            or len(identifiers) != len(set(identifiers))
            or not set(saved.get("state", {})).issubset(identifiers)):
        raise ValueError("Phase B Adam parameter IDs are invalid")
    for old, new, live in zip(previous, current, optimizer.param_groups):
        if len(old["params"]) != len(new["params"]):
            raise ValueError("Phase B Adam role tensor count differs from the native SAR layout")
        for name in ("betas", "eps", "weight_decay", "amsgrad"):
            if old.get(name) != new.get(name):
                raise ValueError(f"Phase B Adam hyperparameters differ: {name}")
        for pid, parameter in zip(old["params"], live["params"]):
            slot = saved["state"].get(pid)
            if slot is None:
                continue
            if (set(slot) != {"step", "exp_avg", "exp_avg_sq"}
                    or not isinstance(slot["step"], torch.Tensor) or slot["step"].numel() != 1
                    or any(not isinstance(slot[name], torch.Tensor) or slot[name].shape != parameter.shape
                           for name in ("exp_avg", "exp_avg_sq"))):
                raise ValueError("Phase B Adam moments differ from the ordered native parameter geometry")
        annotated.append({**old, **{key: copy.deepcopy(new[key]) for key in labels}})
    return add_fresh_eo_optimizer_groups(optimizer, {**saved, "param_groups": annotated})


def carry_phase_b_discriminator_adam(optimizer, saved, discriminator):
    """Retain the identical EO-only head's Adam history with C's LR and WD."""
    previous = saved.get("param_groups", [])
    current = optimizer.state_dict()["param_groups"]
    if (len(previous) != 1 or len(current) != 1 or optimizer.state
            or previous[0].get("name") != "dino_gan_heads"
            or current[0].get("name") != "dino_gan_heads"):
        raise ValueError("Phase B D handoff requires the native single-group DINO AdamW")
    old, new = previous[0], current[0]
    names = [name for name, parameter in discriminator.named_parameters() if parameter.requires_grad]
    identifiers = old.get("params", [])
    if (len(identifiers) != len(new["params"]) or len(identifiers) != len(names)
            or any(type(pid) is not int or pid < 0 for pid in identifiers)
            or len(set(identifiers)) != len(identifiers)
            or old.get("param_names", names) != names
            or set(saved.get("state", {})) != set(identifiers)):
        raise ValueError("Phase B D Adam parameter layout or trained history differs")
    for key in ("betas", "eps", "amsgrad"):
        if old.get(key) != new.get(key):
            raise ValueError(f"Phase B/C D Adam hyperparameters differ: {key}")
    for pid, parameter in zip(identifiers, optimizer.param_groups[0]["params"]):
        slot = saved["state"][pid]
        if (set(slot) != {"step", "exp_avg", "exp_avg_sq"}
                or not isinstance(slot["step"], torch.Tensor) or slot["step"].numel() != 1
                or not torch.isfinite(slot["step"]).all() or slot["step"].item() <= 0
                or any(not isinstance(slot[key], torch.Tensor) or slot[key].shape != parameter.shape
                       for key in ("exp_avg", "exp_avg_sq"))):
            raise ValueError("Phase B D Adam moments do not match the native head geometry")
    group = {**old, "lr": new["lr"], "initial_lr": new["lr"], "weight_decay": new["weight_decay"]}
    return {**saved, "param_groups": [group]}


class MainPhaseCConstantLR(PixRestoreCosineLR):
    """Native constant LR clock with an explicit, one-time Phase B boundary."""

    def __init__(self, optimizer, *, learning_rate=5e-5, discriminator_learning_rate=5e-5):
        super().__init__(optimizer, start_step=SOURCE_STEP, end_step=END_STEP, min_ratio=1.,
                         discriminator_base_lrs=[discriminator_learning_rate])
        self.base_lrs = [learning_rate] * len(optimizer.param_groups)

    def initialize_from_phase_b(self, saved, old_optimizer):
        groups = old_optimizer.get("param_groups", [])
        if (self.last_epoch != 0 or tuple(group.get("name") for group in groups) != GROUP_NAMES
                or saved.get("last_epoch") != SOURCE_STEP or saved.get("_step_count") != SOURCE_STEP + 1
                or len(saved.get("base_lrs", [])) != len(groups)
                or saved.get("lr_lambdas") != [None] * len(groups)
                or saved.get("_last_lr") != [group.get("lr") for group in groups]):
            raise ValueError("Phase B scheduler/Adam must agree at absolute update120000")
        # The old phase schedule is finished. Adam moments and absolute counters
        # survive; the new phase has the explicitly requested constant LR.
        self.last_epoch = SOURCE_STEP
        self._step_count = SOURCE_STEP + 1
        self._last_lr = list(self.base_lrs)

    def load_state_dict(self, state_dict):
        saved = copy.deepcopy(state_dict)
        step = saved.get("last_epoch")
        if (type(step) is not int or not SOURCE_STEP <= step <= END_STEP
                or saved.get("_step_count") != step + 1
                or saved.get("base_lrs") != self.base_lrs
                or saved.get("_last_lr") != self.base_lrs
                or saved.get("lr_lambdas") != [None] * len(self.base_lrs)):
            raise ValueError("Native Phase C constant LR counters or group rates differ")
        super().load_state_dict(saved)


class MainPhaseBEndpointTeacher(FrozenPiTCFGTeacher):
    """The same Euler4 CFG[1,2.5,2.5,1] sampler with a Phase B120k source."""

    @classmethod
    def from_checkpoint(cls, checkpoint, *, device="cpu", microbatch_size=1, weights="ema"):
        metadata, _ = validate_phase_b_source(checkpoint)
        if weights != "ema":
            raise ValueError("The main experiment distills the validated Phase B EMA teacher")
        if metadata.get("ema_enabled") is not True or metadata.get("ema_decay") != .999:
            raise ValueError("Phase B endpoint teacher requires the recorded EMA0.999 weights")
        weights_path, variant = ReFlowPixelTrainer._select_checkpoint_weights(
            checkpoint, metadata, requested=weights)
        with torch.random.fork_rng(devices=[]):
            model = build_frozen_dual_model(metadata)
            model.disable_gradient_checkpointing()
            model.pixel_pit.gradient_checkpointing = False
            load_model(model, str(weights_path), strict=True, device="cpu")
            teacher = cls(model, microbatch_size=microbatch_size, checkpoint=checkpoint).to(device)
            teacher.weights_variant = variant
            return teacher


class Main150KPhaseCTrainer(FrozenDualUnrollCFGLastTrainer):
    def __init__(self, args, data_loader):
        self._source_metadata, _ = validate_phase_b_source(args.source_checkpoint)
        self._sare_config = config_from_args(args)
        validate_sare_metadata(self._source_metadata, self._sare_config)
        source_recipe = self._source_metadata["main150k_curriculum"].get("recipe", {})
        for name in ("repa_model_name_or_path", "repa_revision", "repa_block", "repa_dim"):
            if source_recipe.get(name) != getattr(args, name):
                raise ValueError(f"Phase B and C must retain the same DINOv3-SAT representation setting: {name}")
        if Path(args.teacher_checkpoint).resolve() != Path(args.source_checkpoint).resolve():
            raise ValueError("Phase C source and frozen teacher must be the same Phase B120k checkpoint")
        self._experiment_marker = phase_c_contract(args)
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
        self._progress_time = time.monotonic()
        self._first_training_forward = True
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

    def _build_endpoint_teacher(self):
        return MainPhaseBEndpointTeacher.from_checkpoint(
            self.args.teacher_checkpoint, device=self.accelerator.device,
            microbatch_size=self.args.teacher_microbatch_size,
            weights=getattr(self.args, "main_teacher_weights", "ema"))

    def _build_model(self):
        model = build_frozen_dual_model(self._source_metadata, model_class=PiTFrozenDualUnrollCFGLastModel)
        model.configure_dual_branch_trainability(True)
        model.disable_gradient_checkpointing()
        model.pixel_pit.gradient_checkpointing = self.args.pit_gradient_checkpointing
        return model

    def _build_lr_scheduler(self):
        return MainPhaseCConstantLR(self.optimizer, learning_rate=self.args.learning_rate,
                                    discriminator_learning_rate=self.args.patchgan_learning_rate)

    def _should_defer_patchgan_preparation(self):
        # Both phases now use the same unconditional D. Register it together
        # with G before restoring its weights and Adam, including native resume.
        return False

    def _initialize_ema(self, checkpoint=None):
        # Phase B EMA is a separate evaluation history. Match the established
        # adaptation experiment by beginning C EMA from the raw student.
        ReFlowPixelTrainer._initialize_ema(
            self, None if self._experiment_initial_transition else checkpoint)

    def _resume_batch_topology(self, state, metadata):
        if not self._experiment_initial_transition:
            return ReFlowPixelTrainer._resume_batch_topology(self, state, metadata)
        if state.get("num_processes") != self.accelerator.num_processes:
            raise ValueError("Phase B -> C transition preserves rank count and per-rank RNG")
        return len(self.train_data_loader), {
            "global_step": SOURCE_STEP, "reason": "main150k_phase_b_to_c",
            "source": {name: state.get(name) for name in (
                "num_processes", "batch_size", "gradient_accumulation_steps")},
            "target": {"num_processes": self.accelerator.num_processes,
                       "batch_size": self.args.batch_size,
                       "gradient_accumulation_steps": self.args.gradient_accumulation_steps},
            "optimizer_state": "G_and_D_preserved", "rank_rng": "preserved",
            "loader_cursor": "reset_to_next_epoch", "accumulation_phase": "reset",
        }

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
        migrated = migrate_phase_b_adam(optimizer, old_adam)
        self.lr_scheduler.initialize_from_phase_b(old_schedule, old_adam)
        load_model(self.accelerator.unwrap_model(self.model), str(path / "model.safetensors"),
                   strict=True, device="cpu")
        optimizer.load_state_dict(migrated)
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        d_optimizer = self.discriminator_optimizer
        while hasattr(d_optimizer, "optimizer"):
            d_optimizer = d_optimizer.optimizer
        saved_d_adam = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True)
        migrated_d_adam = carry_phase_b_discriminator_adam(d_optimizer, saved_d_adam, discriminator)
        load_model(discriminator, str(path / "model_1.safetensors"), strict=True, device="cpu")
        d_optimizer.load_state_dict(migrated_d_adam)
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state["num_processes"])
        self.accelerator.step = 0
        self.source_best_dists = copy.deepcopy(state.get("best_dists_by_stage", {}))
        self._best_metrics = {}

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        path, metadata, state = read_checkpoint(checkpoint_path)
        validate_sare_metadata(metadata, self._sare_config)
        model = self.accelerator.unwrap_model(self.model)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if MARKER not in metadata:
            validate_phase_b_source(path)
            if (path != Path(self.args.source_checkpoint).resolve() or metadata != self._source_metadata
                    or metadata["reflow_backbone_config"] != model.source_backbone_config()):
                raise ValueError("Phase C must restore the exact configured Phase B source")
        else:
            validate_native_checkpoint(path, self._experiment_marker)
            if metadata.get("reflow_backbone_config") != model.backbone_config():
                raise ValueError("Native Phase C model topology differs")
        return metadata

    def _patchgan_metadata(self):
        result = super()._patchgan_metadata()
        result.update(patchgan_initialization="inherited_phase_b120000_unconditional_heads",
                      patchgan_state_policy=DISCRIMINATOR_TRANSFER,
                      discriminator_initialization_step=0, discriminator_restore_step=SOURCE_STEP)
        return result

    def _validation_sampling_metadata(self):
        return validation_sampling(self.args.guidance_scale)

    def _model_metadata(self):
        from reflow_dino_normalization import dino_image_normalization
        model = self.accelerator.unwrap_model(self.model)
        normalization = dino_image_normalization(
            None, model_name_or_path=self.args.repa_model_name_or_path,
            revision=self.args.repa_revision, cache_dir=self.args.cache_dir)
        return {
            **({"sar_speckle": copy.deepcopy(self._sare_config),
                "sar_speckle_active_phase": "sar", "sar_speckle_enabled": False}
               if self._sare_config is not None else {}),
            "architecture": "PiTFrozenDualSAR90KModel",  # Tensor-compatible established model class.
            "architecture_revision": PHASE_C_REVISION, "final_phase": "full",
            "prediction_type": "x0", "output_head": "pit", "weights_variant": "raw",
            "objective": "connected_euler2_GT_primary_teacher_aux_L1final4_unconditional_GT_GAN_EMA999",
            MARKER: copy.deepcopy(self._experiment_marker),
            "main150k_curriculum": copy.deepcopy(self._source_metadata["main150k_curriculum"]),
            "reflow_backbone_config": model.backbone_config(),
            "pit_config": copy.deepcopy(self._source_metadata.get("pit_config")),
            "source_checkpoint": self.args.source_checkpoint, "teacher_checkpoint": self.args.teacher_checkpoint,
            "source_step": SOURCE_STEP, "source_global_step": SOURCE_STEP, "end_step": END_STEP,
            "remaining_updates": END_STEP - SOURCE_STEP,
            "training_recipe": self._training_recipe(),
            "training_timestep_sampling": copy.deepcopy(TIMESTEP_SAMPLING),
            "validation_sampling": self._validation_sampling_metadata(),
            "teacher_sampling": copy.deepcopy(PIT_TEACHER_SAMPLING),
            "teacher_weights_variant": "ema", "teacher_initial_noise_source": "original_noise_before_student_rollout",
            "teacher_losses_timestep_weighting": "none", "teacher_l1_weight": .5,
            "teacher_l1_final_scale": 4., "teacher_lpips_weight": .5, "teacher_dino_weight": .5,
            "teacher_auxiliary_loss_enabled": True, "teacher_dino_in_non_gan_sum": True,
            "flow_matching_target": "0.5*(MSE(first,GT)+4*MSE(final,GT))", "flow_matching_loss_weight": 1.,
            "repa_target": "paired_GT_EO", "pixelgen_target": "paired_GT_EO",
            "repa_loss_weight": self.args.repa_loss_weight, "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim, "repa_model_name_or_path": self.args.repa_model_name_or_path,
            "repa_revision": self.args.repa_revision, "repa_teacher_frozen": True,
            "dino_image_normalization": {"profile": normalization.profile,
                                         "mean": list(normalization.mean), "std": list(normalization.std)},
            "train_dual_branches": True, "train_repa_projector": False,
            "freeze_eo_branch": False, "freeze_sar_branch": False,
            "generator_trainable_parameter_prefixes": list(ALL_DUAL_TRAINABLE_PREFIXES),
            "generator_optimizer_group_names": list(DUAL_GROUP_NAMES),
            "relation_loss_weight": 0., "relation_enabled": False, "relation_computed": False,
            "sar_dual_kd": {"enabled": False, "source_only": True},
            "non_gan_normalization": False, "unroll_inherited_grad_scale": .1,
            "loss_normalization": {"enabled": False, "formula": "S+0.6*GAN"},
            "condition_drop_prob": 0., "first_step_condition_drop_prob": 0.,
            "second_step_condition_drop_prob": self.args.second_step_condition_drop_prob,
            "force_zero_t_ratio": 0., "flow_timestep_sampling": "uniform", "patch_size": self.args.patch_size,
            "gamma": self.args.gamma, "flow_timestep_eps": self.args.flow_timestep_eps,
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": self.args.guidance_interval_min,
            "guidance_interval_max": self.args.guidance_interval_max, "sway_sampling_coef": 0.,
            "eval_update_interval": self.args.eval_update_interval,
            "gradient_checkpointing": False, "pit_gradient_checkpointing": True,
            "pixelgen_feature_checkpointing": True,
            "ema_initialization": "fresh_from_raw_phase_b120000",
            **self._ema_metadata(), **self._flow_time_metadata(), **self._inference_metadata(),
            **self._dists_metadata(), **self._pixelgen_metadata(), **self._perceptual_time_metadata(),
            **self._patchgan_metadata(), "pixrestore_discriminator_loss_weight": .6,
            "patchgan_real_source": "clean_eo",
        }

    def _after_training_update(self, global_step, epoch):
        now = time.monotonic()
        if now - self._progress_time >= 30 or global_step == SOURCE_STEP + 1:
            self._progress(f"Phase C update {global_step}/{END_STEP} completed.")
            self._progress_time = now
        if (self._scheduled_validation_enabled
                and (global_step == END_STEP or (global_step - SOURCE_STEP) % self.args.eval_update_interval == 0)):
            try:
                self.val(self._scheduled_validation_log, epoch, global_step=global_step)
            finally:
                self._set_training_mode()

    @property
    def model_summary(self):
        return (
            "Main DINOv3-SAT Phase C120000->150000: connected student Euler2; frozen EMA Phase B120k "
            "teacher Euler4 CFG[1,2.5,2.5,1]/6NFE. GT FM .5*(MSE(a,y)+4*MSE(b,y)); teacher MAE "
            ".25*(MAE(a,q)+4*MAE(b,q)); GT LPIPS+DINO and teacher .5*(LPIPS+DINO) on b; "
            ".5*mean(REPA0,REPA.5); no REL; raw S+.6*unconditional GAN (real GT), D .6 and WD.01. "
            "Both input adapters/dual towers plus shared/time/PiT train; REPA projector frozen. "
            "G Adam retained, two EO groups appended; D weights/SN/Adam retained; fresh EMA.999 from raw120k. "
            "Constant G/D LR5e-5; first SAR kept, second dropout.1; inherited gradient.1; "
            f"{self.accelerator.num_processes}GPU x batch{self.args.batch_size} x "
            f"accumulation{self.args.gradient_accumulation_steps}; PiT/feature checkpointing. "
            "Full test every180 updates "
            "and final: EMA Euler2 last-call CFG1.5/3NFE plus paired CFG1 reference."
        )


def get_parser():
    parser = legacy_parser()
    parser.description = __doc__
    # Phase C already uses RawSARCarrier plus the learned pixel adapter. Avoid
    # applying legacy SARMAE's fixed512 geometry/checkpoint validation to it.
    parser.set_defaults(sar_conditioning="raw_rgb", sarmae_checkpoint_path=None)
    parser.add_argument("--final-phase", choices=("full",), default="full")
    parser.add_argument("--main-phase-source-step", type=int, default=SOURCE_STEP)
    parser.add_argument("--main-teacher-weights", choices=("ema",), default="ema")
    parser.add_argument("--checkpoint-save-lock", default=None)
    parser.set_defaults(**{name: value for name, value in PHASE_C_OPTIONS.items()
                           if name in {action.dest for action in parser._actions}})
    return add_sare_arguments(parser)


def parse_training_args(argv=None, *, phase_c_options=None, batch_validator=None,
                        variable_options=(), main_lfa_endpoint=False):
    from reflow_pixel_main import merge_yaml_config
    options = PHASE_C_OPTIONS if phase_c_options is None else phase_c_options
    validate_batch = batch_sizes_for_args if batch_validator is None else batch_validator
    parser = get_parser()
    if main_lfa_endpoint:
        from spaceset_core.config.arguments import add_main_lfa_endpoint
        add_main_lfa_endpoint(parser, END_STEP)
    parser.set_defaults(**{name: value for name, value in options.items()
                           if name in {action.dest for action in parser._actions}})
    previous = sys.argv
    if argv is not None:
        sys.argv = [previous[0], *argv]
    try:
        args = merge_yaml_config(parser)
    finally:
        sys.argv = previous
    for name, value in options.items():
        if name in variable_options:
            # Variant trainers validate these explicitly; retain parser/YAML/CLI
            # precedence instead of replacing the supplied value with a constant.
            continue
        if name == "batch_size":
            # QXS256 supports the larger effective64 recipe; SAR2OPT512 and
            # explicitly selected legacy QXS runs retain effective16.
            continue
        # The trainer's complete FID/DISTS checkpoints replace the generic
        # model-only best export, independently of its YAML switch.
        if name != "save_best_model" and hasattr(args, name) and getattr(args, name) != value:
            parser.error(f"Main Phase C fixes {name}={value!r}")
        setattr(args, name, copy.deepcopy(value))
    if args.phase != "train" or not args.resume_from_checkpoint or args.init_from_pixel_checkpoint:
        parser.error("Phase C requires full Phase B120k or native C state")
    try:
        validate_batch(args)
        config_from_args(args)
    except ValueError as error:
        parser.error(str(error))
    if args.main_phase_source_step != SOURCE_STEP:
        parser.error("Main Phase C begins at the completed Phase B120000 checkpoint")
    for name in ("source_checkpoint", "teacher_checkpoint", "resume_from_checkpoint"):
        setattr(args, name, str(Path(getattr(args, name)).expanduser().resolve()))
    if (args.prediction_type != "x0" or args.patch_size != 16 or args.gamma != 1.
            or args.flow_time_convention != "unscaled" or args.flow_timestep_eps != .05):
        parser.error("Phase C requires the established native PiT x0/unscaled Euler architecture")
    try:
        validate_geometry(args)
    except ValueError as error:
        parser.error(str(error))
    args.checkpoint_milestone_steps = [130000, 140000, END_STEP]
    args.resume_source_num_processes = args.resume_target_num_processes = args.final_num_processes
    return args


def main(argv=None):
    from reflow_pixel_main import init_seed, load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    args = parse_training_args(argv)
    init_seed(args.seed)
    trainer = Main150KPhaseCTrainer(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "main150k_phase_c_train") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_log = Report(args.work_dir, "main150k_phase_c_val") if trainer.accelerator.is_main_process else None
        trainer._scheduled_validation_enabled = True
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        step, epoch = trainer.resume_global_step, trainer.resume_epoch + 1
        while step < END_STEP:
            previous = step
            step = trainer.train(train_log, step, epoch)
            if step <= previous:
                raise RuntimeError("Training did not complete an optimizer update")
            if step == END_STEP:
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
