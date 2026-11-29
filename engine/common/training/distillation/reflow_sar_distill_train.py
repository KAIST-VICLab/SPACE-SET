"""Stage-3 adaptation replacing the SAR VAE with a trainable pixel bottleneck.

Only the student and discriminator belong to Accelerate/checkpoints. The
original 60K generator and SAR VAE are immutable training-only teachers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from safetensors.torch import load_file, load_model

from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME, resume_batch_topology
from reflow_vae_pixel_train import ReFlowVAEPixelTrainer
from reflow_vae_pixel_model import ReFlowVAEPixelDiT
from reflow_vae_encoder import FrozenReFlowVAEEncoder
from reflow_sar_distill_model import ReFlowSARPixelStudent, pack_sar_condition
from reflow_sar_distill_resume import validate_sar_distill_horizon
from reflow_sar_distill_full_student import (
    PARTIAL_POLICY, FULL_POLICY, migrate_full_student_optimizer,
    expand_full_student_scheduler, rebase_full_student_learning_rates,
)

SOURCE_STEP = 60_000
STUDENT_ARCHITECTURE = "ReFlowSARPixelStudent"
FULL_FILES = (MODEL_CONFIG_NAME, TRAINING_STATE_NAME, "model.safetensors", "model_1.safetensors",
              "optimizer.bin", "optimizer_1.bin", "custom_checkpoint_0.pkl", "random_states_0.pkl")
SOURCE_FIELDS = (
    "prediction_type", "dists_loss_weight", "reflow_model_name_or_path", "reflow_subfolder", "reflow_revision", "patch_size",
    "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim", "opt_token_dim", "gamma",
    "flow_timestep_sampling", "flow_timestep_eps", "flow_time_convention",
    "logit_normal_mean", "logit_normal_std", "condition_drop_prob",
    "repa_loss_weight", "repa_block", "repa_dim", "repa_model_name_or_path", "repa_revision",
    "repa_input_size", "repa_timestep_weighting", "pixelgen_lpips_weight", "pixelgen_dino_weight",
    "pixelgen_t_min", "pixelgen_start_step", "pixelgen_warmup_steps", "pixelgen_time_gamma",
    "repa_time_gamma", "perceptual_time_eps", "pixelgen_dino_model_name_or_path", "pixelgen_dino_revision",
    "patchgan_loss_weight", "patchgan_discriminator_type", "patchgan_base_channels", "patchgan_num_layers",
    "patchgan_clean_t_min", "patchgan_start_step", "patchgan_warmup_steps", "patchgan_learning_rate",
    "patchgan_backbone_lr_scale", "patchgan_freeze_backbone", "patchgan_weight_decay", "patchgan_max_grad_norm",
    "sar_vae_model_name_or_path", "sar_vae_subfolder", "sar_vae_revision", "sar_vae_dtype", "sar_vae_input_size",
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_full_checkpoint(path):
    path = Path(path).expanduser().resolve()
    for name in FULL_FILES:
        if not (path / name).is_file() or not (path / name).stat().st_size:
            raise ValueError(f"Incomplete generator/discriminator checkpoint: {path / name}")
    return json.loads((path / MODEL_CONFIG_NAME).read_text()), json.loads((path / TRAINING_STATE_NAME).read_text())


def validate_teacher_source(args, metadata, state):
    """Permit the input/freeze transition and explicit removal of student REPA."""
    if metadata.get("architecture") != "ReFlowVAEPixelDiT" or state.get("global_step") != SOURCE_STEP:
        raise ValueError("SAR distillation requires the original Stage-3 ReFlowVAEPixelDiT checkpoint at 60000")
    if metadata.get("freeze_sar_branch") is not True or metadata.get("freeze_backbone"):
        raise ValueError("Teacher must be the original frozen-SAR, trainable EO/shared Stage-3 model")
    if metadata.get("patchgan_discriminator_type") != "sar_conditional" or metadata.get("patchgan_loss_weight", 0) <= 0:
        raise ValueError("Teacher must contain a trained SAR-conditional PatchGAN")
    for name in ("cdiff", "fixmod_joint", "sar_distillation", "eo_patch_adaptation", "ema_enabled",
                 "mfs_loss_weight", "peak_loss_weight", "seam_loss_weight", "patchgan_randpad_size"):
        if metadata.get(name):
            raise ValueError(f"Teacher must not contain {name}")
    for name in SOURCE_FIELDS:
        # A full-student continuation may have its own optimizer rates. Its
        # exact saved student recipe is checked separately before loading.
        if (name == "patchgan_learning_rate" and getattr(args, "sar_distill_full_student", False)
                and args.resume_from_checkpoint):
            continue
        # The source teacher was trained with REPA. Removing the student's
        # intermediate alignment objective does not change those saved weights
        # or the original Adam layout used for migration below.
        if name == "repa_loss_weight" and args.repa_loss_weight == 0:
            continue
        if name in metadata and metadata[name] != getattr(args, name, None):
            raise ValueError(f"Preserve Stage-3 {name}: {metadata[name]!r} != {getattr(args, name, None)!r}")
    recipe = metadata.get("training_recipe", {})
    if recipe.get("lr_scheduler") != "constant" or recipe.get("force_zero_t_ratio", 0) != 0:
        raise ValueError("Teacher must use constant LR and sampled-time Stage-3 training")
    if args.flow_timestep_sampling != "uniform" or args.force_zero_t_ratio != 0:
        raise ValueError("This adaptation preserves Stage-3 Uniform timesteps")
    if args.prediction_type != "x0" or getattr(args, "dists_loss_weight", 0) != 0:
        raise ValueError("SAR distillation retains the x0 Stage-3 objective without DISTS")
    if metadata.get("data_seed", args.seed) != args.seed:
        raise ValueError("Retain the source data seed when restoring its data cursor")
    for name in ("learning_rate", "backbone_lr_scale", "weight_decay", "num_warmup",
                 "gradient_accumulation_steps", "max_grad_norm", "mixed_precision"):
        if (name in ("learning_rate", "backbone_lr_scale")
                and getattr(args, "sar_distill_full_student", False) and args.resume_from_checkpoint):
            continue
        if name == "gradient_accumulation_steps" and getattr(args, "sar_distill_num_processes", 1) == 2:
            if not args.resume_from_checkpoint:
                raise ValueError("Two-process SAR distillation requires an existing student checkpoint")
            source_batch = state.get("batch_size", args.batch_size)
            source_world = state.get("num_processes", 1)
            source_accum = state.get("gradient_accumulation_steps", recipe.get(name))
            if source_world * source_batch * source_accum != 2 * args.batch_size * args.gradient_accumulation_steps:
                raise ValueError("Two-process SAR distillation must preserve the teacher effective batch")
            continue
        if name in recipe and recipe[name] != getattr(args, name):
            raise ValueError(f"Preserve Stage-3 optimization setting {name}")


class RawSARCarrier(nn.Module):
    """Parameter-free constructor compatibility; actual tokenization is in G."""
    concatenated_dim = feature_dim = out_dim = 128
    patch_size = 16
    layer_indices = (0,)
    layer_count = 1

    def __init__(self, input_size=512):
        super().__init__()
        self.input_size = input_size

    def provenance(self):
        return {"encoder_type": "RawSARCarrier", "input_size": self.input_size,
                "parameters": 0, "vae_loaded": False}


class ReFlowSARDistillTrainer(ReFlowVAEPixelTrainer):
    MODEL_CLASS = ReFlowSARPixelStudent

    def __init__(self, args, data_loader):
        self.distill_teacher = self.distill_teacher_vae = None
        self._distill_pending = None
        self._distill_stats = None
        self.optimizer_migration = None
        self._full_student_transition = False
        self._full_student_wrapup = None
        self._learning_rate_transitions = []
        self._initial_stage3 = args.phase == "train" and not args.resume_from_checkpoint
        if self._initial_stage3 and getattr(args, "sar_distill_full_student", False):
            raise ValueError("Full-student wrapup requires an existing SAR student checkpoint")
        if (getattr(args, "sar_distill_override_learning_rates", False) and args.phase == "train"
                and (not getattr(args, "sar_distill_full_student", False) or not args.resume_from_checkpoint)):
            raise ValueError("Learning-rate override requires a full-student training resume")
        if args.phase == "train":
            self.teacher_checkpoint = Path(args.sar_distill_teacher_checkpoint).expanduser().resolve()
            self._teacher_metadata, self._teacher_state = read_full_checkpoint(self.teacher_checkpoint)
            validate_teacher_source(args, self._teacher_metadata, self._teacher_state)
            self._template_metadata = self._teacher_metadata
            self._teacher_hashes = {
                "source_model_sha256": file_sha256(self.teacher_checkpoint / "model.safetensors"),
                "source_metadata_sha256": file_sha256(self.teacher_checkpoint / MODEL_CONFIG_NAME),
            }
            output = Path(args.work_dir).expanduser().resolve()
            if output == self.teacher_checkpoint or output in self.teacher_checkpoint.parents or self.teacher_checkpoint in output.parents:
                raise ValueError("Student output must be separate from the teacher run")
            if self._initial_stage3:
                # Route the initial conversion through the constructor's resume
                # point, after both optimizers exist but before metadata/logging.
                args.resume_from_checkpoint = str(self.teacher_checkpoint)
        else:
            self.teacher_checkpoint = None
            self._template_metadata = json.loads((Path(args.checkpoint) / MODEL_CONFIG_NAME).read_text())
            self._teacher_hashes = {}
            # Trainability changes no tensor shapes. Recover the saved policy
            # for inference without requiring training-only transition flags.
            args.sar_distill_full_student = (
                self._template_metadata.get("sar_optimizer_group_policy") == FULL_POLICY
            )
            args.repa_loss_weight = self._template_metadata.get("repa_loss_weight", args.repa_loss_weight)
            args.sar_distill_unfrozen_lr = self._template_metadata.get("training_recipe", {}).get(
                "sar_distill_unfrozen_lr", getattr(args, "sar_distill_unfrozen_lr", 5e-6)
            )
            self._full_student_wrapup = copy.deepcopy(
                self._template_metadata.get("sar_distill_full_student")
            )
            self._learning_rate_transitions = copy.deepcopy(
                self._template_metadata.get("sar_distill_learning_rate_transitions", [])
            )
        super().__init__(args, data_loader)

    def _build_sarmae_encoder(self, sarmae_dtype):
        return RawSARCarrier(self.args.sar_vae_input_size)

    def _encode_sar_tokens(self, sar_images, *, target_height, target_width):
        if tuple(sar_images.shape[-2:]) != (target_height, target_width):
            raise ValueError("SAR/EO spatial sizes must match for raw-pixel conditioning")
        return pack_sar_condition(sar_images)

    def _configure_trainable_parameters(self):
        self.model.configure_student_trainability(
            full_student=self._full_student_enabled(),
            train_repa=self.args.repa_loss_weight > 0,
        )

    def _full_student_enabled(self):
        return bool(getattr(self.args, "sar_distill_full_student", False))

    def _learning_rate_override_enabled(self):
        return (self.args.phase == "train" and self._full_student_enabled()
                and bool(getattr(self.args, "sar_distill_override_learning_rates", False)))

    def _apply_full_student_learning_rates(self):
        if not self._learning_rate_override_enabled():
            return
        generator_lrs = {group["name"]: group["lr"] for group in self._optimizer_parameter_groups()}
        discriminator_lrs = {group["name"]: group["lr"]
                             for group in self._discriminator_optimizer_parameter_groups()}
        rebase_full_student_learning_rates(
            self.optimizer, self.discriminator_optimizer, self.lr_scheduler,
            generator_lrs=generator_lrs, discriminator_lrs=discriminator_lrs,
        )
        self.accelerator.print(
            f"Resume learning rates: G {generator_lrs}; D {discriminator_lrs}. "
            "Adam moments and optimizer/scheduler step counters retained."
        )

    def _pixelgen_dino_load_dtype(self):
        # Without REPA, perceptual DINO is loaded independently. Preserve the
        # original shared teacher's precision instead of implicitly using FP32.
        provenance = self._template_metadata.get("pixelgen_teacher_provenance") or {}
        dtype = provenance.get("dino_teacher_dtype")
        if dtype is None:
            return None
        dtypes = {"float32": torch.float32, "float16": torch.float16,
                  "bfloat16": torch.bfloat16}
        if dtype not in dtypes:
            raise ValueError(f"Unsupported source perceptual DINO dtype: {dtype!r}")
        return dtypes[dtype]

    def _optimizer_parameter_groups(self):
        return self.accelerator.unwrap_model(self.model).student_parameter_groups(
            sar_embed_lr=self.args.learning_rate,
            sar_branch_lr=self.args.learning_rate * self.args.sar_branch_lr_scale,
            shared_lr=self.args.learning_rate * self.args.sar_distill_shared_lr_scale,
            weight_decay=self.args.weight_decay,
            unfrozen_lr=getattr(self.args, "sar_distill_unfrozen_lr", 5e-6),
        )

    def _resume_batch_topology(self, state, metadata):
        from reflow_sar_distill_distributed import sar_distill_resume_topology
        return sar_distill_resume_topology(
            state, metadata, num_processes=self.accelerator.num_processes,
            batch_size=self.args.batch_size,
            accumulation_steps=self.args.gradient_accumulation_steps,
            batches_per_epoch=len(self.train_data_loader),
            allow_transition=bool(getattr(self.args, "sar_distill_allow_topology_change", False)),
        )

    def _training_recipe(self):
        recipe = ReFlowPixelTrainer._training_recipe(self)
        recipe.update(sar_branch_lr_scale=self.args.sar_branch_lr_scale,
                      sar_distill_shared_lr_scale=self.args.sar_distill_shared_lr_scale,
                      sar_optimizer_group_policy=FULL_POLICY if self._full_student_enabled() else PARTIAL_POLICY)
        if self._full_student_enabled():
            recipe.update(sar_distill_full_student=True,
                          sar_distill_unfrozen_lr=float(getattr(self.args, "sar_distill_unfrozen_lr", 5e-6)))
        return recipe

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not self._full_student_transition:
            super()._load_resume_state(checkpoint_path, state, topology_transition)
            self._apply_full_student_learning_rates()
            return
        # Accelerate's ordinary optimizer loader requires equal group counts.
        # This one explicit transition appends a group while retaining the
        # original three groups' Adam history. Subsequent resumes are native.
        checkpoint = Path(checkpoint_path)
        optimizer_state = torch.load(checkpoint / "optimizer.bin", map_location="cpu",
                                     weights_only=True, mmap=True)
        migrated = migrate_full_student_optimizer(
            optimizer_state, self.optimizer.state_dict(), self.optimizer.param_groups,
        )
        scheduler_state = torch.load(checkpoint / "custom_checkpoint_0.pkl", map_location="cpu",
                                     weights_only=True, mmap=True)
        expanded_scheduler = expand_full_student_scheduler(
            scheduler_state, [group["lr"] for group in optimizer_state["param_groups"]]
            + [self.optimizer.param_groups[-1]["lr"]],
            int(state["global_step"]),
        )
        load_model(self.accelerator.unwrap_model(self.model),
                   str(checkpoint / "model.safetensors"), strict=True, device="cpu")
        load_model(self.accelerator.unwrap_model(self.discriminator),
                   str(checkpoint / "model_1.safetensors"), strict=True, device="cpu")
        self.optimizer.load_state_dict(migrated)
        self.discriminator_optimizer.load_state_dict(torch.load(
            checkpoint / "optimizer_1.bin", map_location="cpu", weights_only=True, mmap=True))
        self.lr_scheduler.load_state_dict(expanded_scheduler)
        self._apply_full_student_learning_rates()
        from reflow_sar_distill_distributed import restore_sar_distill_rng
        restore_sar_distill_rng(checkpoint, self.accelerator,
                               source_num_processes=state.get("num_processes", 1))
        self.accelerator.print(
            f"Full student wrapup from {state['global_step']}: retain G/D weights, original Adam slots, "
            "scheduler and rank RNG; add fresh Adam slots for EO/time/AdaLN/RGB/active REPA. "
            f"KD remains {self.args.sar_distill_loss_weight:g}."
        )

    def _build_distillation_teacher(self):
        args = self.args
        teacher = ReFlowVAEPixelDiT.from_pretrained(
            args.reflow_model_name_or_path, reflow_subfolder=args.reflow_subfolder,
            sarmae_feature_dim=128, sarmae_layer_indices=(0,), patch_size=args.patch_size,
            opt_token_dim=args.opt_token_dim, opt_patch_embed_type=args.opt_patch_embed_type,
            opt_patch_embed_bottleneck_dim=args.opt_patch_embed_bottleneck_dim,
            revision=args.reflow_revision, cache_dir=args.cache_dir,
            local_files_only=args.local_files_only, torch_dtype=torch.float32,
            repa_block=args.repa_block, repa_dim=args.repa_dim,
            repa_projector_checkpoint=args.repa_projector_checkpoint,
        )
        load_model(teacher, str(self.teacher_checkpoint / "model.safetensors"), strict=True, device="cpu")
        teacher.disable_gradient_checkpointing()
        # Match the original generator: FP32 parameter storage, with the same
        # Accelerator autocast policy used for its forward. In particular,
        # keep learned normalization weights at their checkpoint precision.
        self.distill_teacher = teacher.requires_grad_(False).eval().to(
            device=self.accelerator.device, dtype=torch.float32)
        self.distill_teacher_vae = FrozenReFlowVAEEncoder(
            args.sar_vae_model_name_or_path, subfolder=args.sar_vae_subfolder,
            revision=args.sar_vae_revision, dtype=args.sar_vae_dtype,
            input_size=args.sar_vae_input_size, encoder_microbatch_size=args.sar_vae_microbatch_size,
            cache_dir=args.cache_dir, local_files_only=args.local_files_only,
        ).to(self.accelerator.device).eval()

    def _migrate_source_optimizer(self, saved):
        """Map saved Adam slots by original parameter name; never by new index."""
        teacher = self.distill_teacher
        names = {id(p): name for name, p in teacher.named_parameters()}
        sar = list(teacher.sar_branch_parameters())
        sar_ids = {id(p) for p in sar}
        original_groups = {
            "pixel_adapters": list(teacher.adapter_parameters()),
            "reflow_backbone": [p for p in teacher.backbone_parameters() if id(p) not in sar_ids],
            "native_repa_projector": list(teacher.repa_projector_parameters()),
            "reflow_sar_branch": sar,
        }
        expected_groups = ["pixel_adapters", "reflow_backbone"]
        if self._teacher_metadata.get("repa_loss_weight", 0) > 0:
            expected_groups.append("native_repa_projector")
        expected_groups.append("reflow_sar_branch")
        if [group.get("name") for group in saved["param_groups"]] != expected_groups:
            raise ValueError("Original Stage-3 Adam group layout is incompatible")
        states_by_name = {}
        for group in saved["param_groups"]:
            parameters = original_groups[group["name"]]
            if len(parameters) != len(group["params"]):
                raise ValueError(f"Source Adam parameter count mismatch: {group['name']}")
            for parameter, index in zip(parameters, group["params"]):
                state = saved["state"].get(index)
                if state:
                    for key in ("exp_avg", "exp_avg_sq"):
                        if key not in state or state[key].shape != parameter.shape:
                            raise ValueError(f"Invalid source Adam {key} for {names[id(parameter)]}")
                    states_by_name[names[id(parameter)]] = state
        student = self.accelerator.unwrap_model(self.model)
        student_names = {id(p): name for name, p in student.named_parameters()}
        current = self.optimizer.state_dict()
        migrated = []
        for live_group, serialized in zip(self.optimizer.param_groups, current["param_groups"]):
            for parameter, index in zip(live_group["params"], serialized["params"]):
                name = student_names[id(parameter)]
                if name in states_by_name:
                    current["state"][index] = states_by_name[name]
                    migrated.append(name)
        self.optimizer.load_state_dict(current)
        self.optimizer_migration = {
            "policy": "retained_parameter_name_mapping_new_sar_slots_fresh",
            "migrated_parameter_names": migrated,
        }

    def _resume(self, checkpoint_path):
        if not self._initial_stage3:
            self._validate_checkpoint_metadata(checkpoint_path, for_resume=True)
        self._build_distillation_teacher()
        self.distill_teacher.requires_grad_(False).eval()
        self.distill_teacher_vae.requires_grad_(False).eval()
        if not self._initial_stage3:
            ReFlowPixelTrainer._resume(self, checkpoint_path)
            return
        metadata, state = self._teacher_metadata, self._teacher_state
        cursor, topology_change = resume_batch_topology(
            state, metadata, source_num_processes=None, num_processes=self.accelerator.num_processes,
            batch_size=self.args.batch_size, accumulation_steps=self.args.gradient_accumulation_steps,
            batches_per_epoch=len(self.train_data_loader),
        )
        if topology_change is not None:
            raise ValueError("SAR distillation preserves the source batch topology")
        student = self.accelerator.unwrap_model(self.model)
        student.load_stage3_state_dict(load_file(str(self.teacher_checkpoint / "model.safetensors"), device="cpu"))
        load_model(self.accelerator.unwrap_model(self.discriminator),
                   str(self.teacher_checkpoint / "model_1.safetensors"), strict=True, device="cpu")
        self._migrate_source_optimizer(torch.load(self.teacher_checkpoint / "optimizer.bin", map_location="cpu", weights_only=True, mmap=True))
        self.discriminator_optimizer.load_state_dict(torch.load(
            self.teacher_checkpoint / "optimizer_1.bin", map_location="cpu", weights_only=True, mmap=True))
        self.lr_scheduler.last_epoch = SOURCE_STEP
        self.lr_scheduler._step_count = SOURCE_STEP + 1
        self.lr_scheduler._last_lr = [group["lr"] for group in self.optimizer.param_groups]
        self.resume_global_step = SOURCE_STEP
        complete_epoch = cursor == len(self.train_data_loader)
        self.resume_epoch = int(state["epoch"]) if complete_epoch else max(0, int(state["epoch"]) - 1)
        self.resume_step_in_epoch = 0 if complete_epoch else cursor
        self.batch_topology_transitions = list(state.get("batch_topology_transitions", []))
        self.stage_initialization_checkpoint = str(self.teacher_checkpoint)
        # The student's changed input path needs its own validation best score.
        self.best_psnr, self.best_epoch = float("-inf"), 0
        rng = torch.load(self.teacher_checkpoint / f"random_states_{self.accelerator.process_index}.pkl",
                         map_location="cpu", weights_only=False)
        random.setstate(rng["random_state"])
        np.random.set_state(rng["numpy_random_seed"])
        torch.set_rng_state(rng["torch_manual_seed"])
        if self.accelerator.device.type == "cuda":
            cuda_states = rng.get("torch_cuda_manual_seed")
            if not cuda_states or len(cuda_states) != torch.cuda.device_count():
                raise ValueError("Source CUDA RNG topology must match the current visible devices")
            torch.cuda.set_rng_state_all(cuda_states)
        self.accelerator.print(
            f"SAR pixel distillation {SOURCE_STEP}->{self.args.num_iter}: copied EO bottleneck; "
            f"retained {len(self.optimizer_migration['migrated_parameter_names'])} Adam slots by name, "
            "new SAR slots fresh; D and Adam restored; teacher frozen; EO/time/RGB/REPA frozen."
        )

    def _distillation_metadata(self):
        if self.args.phase != "train":
            return copy.deepcopy(self._template_metadata.get("sar_distillation", {}))
        return {
            "format_version": 1, "source_global_step": SOURCE_STEP,
            "teacher_checkpoint": str(self.teacher_checkpoint), **self._teacher_hashes,
            "loss_weight": float(self.args.sar_distill_loss_weight),
            "warmup_steps": int(self.args.sar_distill_warmup_steps),
            "microbatch_size": int(self.args.sar_distill_microbatch_size),
            "shared_lr_scale": float(self.args.sar_distill_shared_lr_scale),
            "feature": "final_rgb_preprojection", "loss": "fp32_mean_squared_feature_error",
            "teacher_frozen": True, "teacher_required_for_inference": False,
            "teacher_parameter_dtype": "float32", "teacher_autocast": self.args.mixed_precision,
            "same_noise_timestep_and_condition_dropout": True,
            "timestep_gate": None, "vapa": False,
        }

    def _model_metadata(self):
        metadata = copy.deepcopy(self._template_metadata)
        model = self.accelerator.unwrap_model(self.model)
        full_student = self._full_student_enabled()
        frozen_components = ["opt_patch_embed", "double_stream[*].eo", "time_in", "final_layer", "repa_projector"]
        trainable_components = ["sar_patch_embed", "double_stream[*].sar", "blocks"]
        if full_student:
            frozen_components = [] if self.args.repa_loss_weight > 0 else ["repa_projector"]
            trainable_components = ["sar_patch_embed", "opt_patch_embed", "double_stream[*].sar",
                                    "double_stream[*].eo", "blocks", "time_in", "final_layer.adaLN",
                                    "final_layer.proj"]
            if self.args.repa_loss_weight > 0:
                trainable_components.append("repa_projector")
        for key in list(metadata):
            if key.startswith("sar_vae_") or key in ("sar_latent_token_dim", "sar_input_projection_in_dim",
                    "sar_input_projection_out_dim", "sar_branch_parameter_names", "sar_branch_freeze_scope",
                    "sar_branch_policy_change_on_full_resume", "component_initialization",
                    "randomly_initialized_components", "weights_variant", "checkpoint_scope"):
                metadata.pop(key)
        metadata.update(
            architecture=STUDENT_ARCHITECTURE, architecture_revision="raw_sar_stage3_feature_distill_v1",
            objective=("stage3_flow" + ("_repa" if self.args.repa_loss_weight > 0 else "")
                       + "_pixelgen_sar_patchgan_plus_final_feature_distillation"),
            repa_enabled=self.args.repa_loss_weight > 0,
            repa_projector_usage=(("trainable_alignment_projection" if full_student else "frozen_alignment_projection")
                                  if self.args.repa_loss_weight > 0
                                  else "unused_checkpoint_compatibility_only"),
            reflow_backbone_config=model.backbone_config(), sar_encoder_type="TrainableSARPixelBottleneck",
            sar_encoder_external=False, sar_vae=None, sar_input_projection="copied_eo_pixel_bottleneck",
            sar_condition_packet="rgb_plus_presence_channel", freeze_sar_branch=False, freeze_eo_branch=not full_student,
            freeze_backbone=False, sar_optimizer_group_policy=FULL_POLICY if full_student else PARTIAL_POLICY,
            frozen_components=frozen_components, trainable_components=trainable_components,
            training_recipe=self._training_recipe(), sar_distillation=self._distillation_metadata(),
            stage_initialization_checkpoint=getattr(self, "stage_initialization_checkpoint", None),
            stage_initialization_weights="raw", optimizer_migration=self.optimizer_migration,
            training_input_contract=self._input_contract("train"), configured_test_input_contract=self._input_contract("test"),
            **self._inference_metadata(), guidance_scale=self.args.guidance_scale,
            guidance_interval_min=self.args.guidance_interval_min, guidance_interval_max=self.args.guidance_interval_max,
            sway_sampling_coef=self.args.sway_sampling_coef,
        )
        if full_student:
            metadata["sar_distill_full_student"] = copy.deepcopy(self._full_student_wrapup)
            if self._learning_rate_transitions:
                metadata["sar_distill_learning_rate_transitions"] = copy.deepcopy(self._learning_rate_transitions)
        metadata.update(self._pixelgen_metadata())
        metadata.update(self._patchgan_metadata())
        metadata.update(self._perceptual_time_metadata())
        for name in SOURCE_FIELDS:
            if not name.startswith("sar_vae_") and hasattr(self.args, name):
                metadata[name] = getattr(self.args, name)
        return metadata

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        metadata = json.loads((Path(checkpoint_path) / MODEL_CONFIG_NAME).read_text())
        if metadata.get("architecture") != STUDENT_ARCHITECTURE:
            raise ValueError("Use a SAR pixel student checkpoint; Stage-3 initialization uses the teacher option")
        saved_policy = metadata.get("sar_optimizer_group_policy")
        if saved_policy not in (PARTIAL_POLICY, FULL_POLICY):
            raise ValueError("Unrecognized SAR student optimizer/trainability policy")
        source_full = saved_policy == FULL_POLICY
        requested_full = self._full_student_enabled()
        transition = bool(for_resume and requested_full and not source_full)
        if source_full and not requested_full:
            raise ValueError("A full-student checkpoint cannot resume with EO/time/RGB frozen again")
        if source_full:
            marker = metadata.get("sar_distill_full_student")
            if (not isinstance(marker, dict) or marker.get("format_version") != 1
                    or marker.get("optimizer_policy") != "retained_student_slots_newly_unfrozen_slots_fresh"
                    or marker.get("unfrozen_lr") != metadata.get("training_recipe", {}).get("sar_distill_unfrozen_lr")):
                raise ValueError("Full-student checkpoint is missing its valid wrapup provenance")
        expected = self._model_metadata()
        architecture_expected = copy.deepcopy(expected)
        if transition:
            # Only this explicit policy expansion is permitted. The retained
            # architecture and all loss/sampling settings must still match.
            architecture_expected.update(
                freeze_eo_branch=True,
                frozen_components=["opt_patch_embed", "double_stream[*].eo", "time_in", "final_layer", "repa_projector"],
                trainable_components=["sar_patch_embed", "double_stream[*].sar", "blocks"],
            )
            architecture_expected["reflow_backbone_config"]["student_trainability"] = "sar_bottleneck_sar_towers_and_shared_backbone"
            output = Path(self.args.work_dir).expanduser().resolve()
            source_run = Path(checkpoint_path).expanduser().resolve().parent
            if output == source_run or output in source_run.parents or source_run in output.parents:
                raise ValueError("Start full-student wrapup in a separate output directory from the partial student run")
        for key in ("reflow_backbone_config", "patch_size", "opt_patch_embed_type", "opt_patch_embed_bottleneck_dim",
                    "opt_token_dim", "sar_condition_packet", "freeze_sar_branch", "freeze_eo_branch",
                    "frozen_components", "trainable_components"):
            if metadata.get(key) != architecture_expected.get(key):
                raise ValueError(f"Student checkpoint {key} differs from the configured architecture")
        if for_resume:
            _, state = read_full_checkpoint(checkpoint_path)
            _, topology_transition = self._resume_batch_topology(state, metadata)
            saved_recipe = metadata.get("training_recipe", {})
            requested_recipe = expected["training_recipe"]
            validate_sar_distill_horizon(
                saved_recipe, requested_recipe,
                allow_extension=bool(getattr(self.args, "sar_distill_extend_training_horizon", False)),
            )
            # Preserve the recipe except for explicitly selected horizon,
            # topology, full-student and learning-rate transitions.
            horizon_fields = {"num_iter", "lr_scheduler_num_steps"}
            if topology_transition is not None:
                horizon_fields.add("gradient_accumulation_steps")
            if transition:
                if saved_recipe.get("sar_optimizer_group_policy") != PARTIAL_POLICY:
                    raise ValueError("Full-student expansion requires the original partial-student optimizer policy")
                if saved_recipe.get("sar_distill_full_student") or "sar_distill_unfrozen_lr" in saved_recipe:
                    raise ValueError("Partial-student recipe unexpectedly contains full-student settings")
                horizon_fields.update(("sar_optimizer_group_policy", "sar_distill_full_student", "sar_distill_unfrozen_lr"))
            if self._learning_rate_override_enabled():
                horizon_fields.update(("learning_rate", "backbone_lr_scale", "sar_branch_lr_scale",
                                       "sar_distill_shared_lr_scale", "sar_distill_unfrozen_lr"))
            if ({k: v for k, v in saved_recipe.items() if k not in horizon_fields}
                    != {k: v for k, v in requested_recipe.items() if k not in horizon_fields}):
                raise ValueError("Student resume training_recipe differs from its saved recipe")
            for key in SOURCE_FIELDS:
                if key == "patchgan_learning_rate" and self._learning_rate_override_enabled():
                    continue
                if not key.startswith("sar_vae_") and metadata.get(key) != expected.get(key):
                    raise ValueError(f"Student resume {key} differs from its saved recipe")
            previous = dict(metadata.get("sar_distillation", {}))
            current = dict(expected["sar_distillation"])
            # A relocated but byte-identical teacher is acceptable.
            previous.pop("teacher_checkpoint", None)
            current.pop("teacher_checkpoint", None)
            if self._learning_rate_override_enabled():
                # Historical KD metadata also stores an optimizer LR scale.
                # Only that optimizer field may change; KD weight/warmup and
                # the teacher fingerprint remain identical.
                previous.pop("shared_lr_scale", None)
                current.pop("shared_lr_scale", None)
            if previous != current:
                raise ValueError("Student resume distillation recipe or teacher fingerprint changed")
            self.optimizer_migration = metadata.get("optimizer_migration")
            self._full_student_transition = transition
            if transition:
                self._full_student_wrapup = {
                    "format_version": 1,
                    "source_checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                    "source_global_step": int(state["global_step"]),
                    "unfrozen_lr": float(getattr(self.args, "sar_distill_unfrozen_lr", 5e-6)),
                    "optimizer_policy": "retained_student_slots_newly_unfrozen_slots_fresh",
                }
            elif source_full:
                self._full_student_wrapup = copy.deepcopy(metadata["sar_distill_full_student"])
                if self._learning_rate_override_enabled():
                    self._full_student_wrapup["unfrozen_lr"] = float(self.args.sar_distill_unfrozen_lr)
            self._learning_rate_transitions = copy.deepcopy(
                metadata.get("sar_distill_learning_rate_transitions", [])
            )
            if self._learning_rate_override_enabled():
                before_g = {
                    "sar_pixel_bottleneck": saved_recipe["learning_rate"],
                    "sar_transformer_branch": saved_recipe["learning_rate"] * saved_recipe["sar_branch_lr_scale"],
                    "shared_backbone": saved_recipe["learning_rate"] * saved_recipe["sar_distill_shared_lr_scale"],
                }
                if source_full:
                    before_g["student_unfrozen"] = saved_recipe["sar_distill_unfrozen_lr"]
                after_g = {group["name"]: group["lr"] for group in self._optimizer_parameter_groups()}
                before_d, after_d = metadata["patchgan_learning_rate"], self.args.patchgan_learning_rate
                if before_g != after_g or before_d != after_d:
                    self._learning_rate_transitions.append({
                        "source_checkpoint": str(Path(checkpoint_path).expanduser().resolve()),
                        "source_global_step": int(state["global_step"]),
                        "generator_before": before_g, "generator_after": after_g,
                        "discriminator_before": before_d, "discriminator_after": after_d,
                        "optimizer_state": "moments_and_step_counters_preserved",
                    })
        return metadata

    def _set_training_mode(self):
        super()._set_training_mode()
        if self.distill_teacher is not None:
            self.distill_teacher.eval()
            self.distill_teacher_vae.eval()

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens,
                               condition_keep_mask, return_repa_projection, **model_kwargs):
        if model_kwargs:
            raise ValueError("SAR feature distillation is a separate Stage-3 experiment without auxiliary heads")
        teacher_features = []
        microbatch = int(self.args.sar_distill_microbatch_size)
        # Teacher activations are released before retaining student activations.
        # No inference_mode: saved targets must be regular tensors for backward.
        with torch.no_grad(), self.accelerator.autocast():
            for start in range(0, noisy_eo.shape[0], microbatch):
                stop = start + microbatch
                teacher_tokens, _ = self.distill_teacher_vae(sar_tokens[start:stop, :3].float())
                mask = None if condition_keep_mask is None else condition_keep_mask[start:stop]
                _, _, feature = self.distill_teacher(
                    noisy_eo[start:stop], flow_t[start:stop], sar_tokens=teacher_tokens,
                    condition_keep_mask=mask, return_repa_projection=False,
                    return_confidence_context=True, confidence_context="final_rgb_preprojection",
                )
                teacher_features.append(feature.detach())
            target = torch.cat(teacher_features, dim=0)
        predicted, projected, hidden = self.model(
            noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
            return_repa_projection=return_repa_projection,
            return_confidence_context=True, confidence_context="final_rgb_preprojection",
        )
        if hidden.shape != target.shape:
            raise RuntimeError("Student and teacher final EO feature grids must match")
        per_image = (hidden.float() - target.float()).square().mean(dim=(1, 2))
        self._distill_pending = per_image
        return (predicted, projected) if return_repa_projection else predicted

    def _training_extra_loss(self, reference_loss, global_step):
        if self._distill_pending is None:
            raise RuntimeError("SAR distillation feature loss was not computed")
        per_image, self._distill_pending = self._distill_pending, None
        warmup = self.args.sar_distill_warmup_steps
        ramp = min(1.0, max(0, global_step + 1 - SOURCE_STEP) / warmup) if warmup else 1.0
        weight = self.args.sar_distill_loss_weight * ramp
        unweighted = per_image.mean()
        stats = torch.stack((per_image.detach().sum(), per_image.detach().sum() * weight,
                             per_image.new_tensor(float(per_image.numel()))))
        self._distill_stats = stats if self._distill_stats is None else self._distill_stats + stats
        return unweighted * weight

    def _training_extra_log_scalars(self, global_step):
        if self._distill_stats is None:
            return {}
        stats = self.accelerator.reduce(self._distill_stats, reduction="sum")
        self._distill_stats = None
        warmup = self.args.sar_distill_warmup_steps
        ramp = min(1.0, max(0, global_step - SOURCE_STEP) / warmup) if warmup else 1.0
        return {"train/sar_distill_unweighted": float(stats[0] / stats[2]),
                "train/sar_distill_weighted": float(stats[1] / stats[2]),
                "train/sar_distill_weight_effective": self.args.sar_distill_loss_weight * ramp}

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        total = sum(p.numel() for p in model.parameters())
        active = sum(p.numel() for p in model.parameters() if p.requires_grad)
        scope = ("train full student including EO/time/AdaLN/RGB and active REPA; "
                 if self._full_student_enabled()
                 else "train SAR pixel bottleneck/SAR towers/shared backbone; freeze EO/time/RGB/REPA; ")
        return (f"{STUDENT_ARCHITECTURE}: {total/1e6:.2f}M parameters, {active/1e6:.2f}M trainable; "
                + scope +
                "student inference uses no VAE. Teacher frozen at 60000; final RGB preprojection KD."
                + self.patchgan_summary)
