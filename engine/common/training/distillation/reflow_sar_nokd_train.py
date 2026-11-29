"""Continue Stage3 with a raw-SAR student, frozen EO towers, and no KD.

The original checkpoint is an initialization source only. Neither a generator
teacher nor a SAR VAE is constructed, including during optimizer migration.
The inherited Stage3 loop supplies FM, REPA, perceptual/VAPA and PatchGAN.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import torch
from torch import nn
from safetensors.torch import load_file, load_model

from reflow_pixel_train import (
    ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME,
    clean_side_selection_probability,
)
from reflow_vae_pixel_train import ReFlowVAEPixelTrainer
from reflow_sar_distill_model import pack_sar_condition
from reflow_sar_distill_distributed import sar_distill_resume_topology, restore_sar_distill_rng
from reflow_sar_nokd_model import ReFlowSARNoKDStudent, NO_KD_POLICY
from reflow_sar_nokd_progressive import progressive_schedule, progressive_stage, progressive_sampling

SOURCE_STEP = 60_000
ARCHITECTURE = "ReFlowSARNoKDStudent"


class RawSARCarrier(nn.Module):
    """Parameter-free compatibility descriptor; tokenization belongs to G."""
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


def stage3_parameter_layout(model):
    """Recreate the source optimizer's ordered names without loading a teacher.

    Stage3 separates pixel adapters, the non-SAR trunk, REPA and a reserved SAR
    group. Parameter order comes from the same submodules as its group builder.
    The removed SAR projection is represented only by its name and shape.
    """
    custom_layout = getattr(model, "source_eo_parameter_layout", None)
    if custom_layout is not None:
        return custom_layout()

    def named(module, prefix):
        return [(prefix + name, tuple(p.shape)) for name, p in module.named_parameters()]

    trunk = named(model.transformer.time_in, "transformer.time_in.")
    sar = [("sar_input_proj.weight", (model.hidden_size, 128)),
           ("sar_input_proj.bias", (model.hidden_size,))]
    for i, block in enumerate(model.transformer.double_stream):
        trunk += named(block.eo, f"transformer.double_stream.{i}.eo.")
        sar += named(block.sar, f"transformer.double_stream.{i}.sar.")
    for i, block in enumerate(model.transformer.blocks):
        trunk += named(block, f"transformer.blocks.{i}.")
    trunk += named(model.transformer.final_layer.norm, "transformer.final_layer.norm.")
    trunk += named(model.transformer.final_layer.adaLN, "transformer.final_layer.adaLN.")
    return {
        "pixel_adapters": named(model.opt_patch_embed, "opt_patch_embed.")
                          + named(model.transformer.final_layer.proj, "transformer.final_layer.proj.")
                          + (named(model.pixel_detailer, "pixel_detailer.")
                             if hasattr(model, "pixel_detailer") else []),
        "reflow_backbone": trunk,
        "native_repa_projector": named(model.repa_projector, "repa_projector."),
        "reflow_sar_branch": sar,
    }


def migrate_stage3_optimizer(saved, optimizer, model, *, source_repa=True):
    """Preserve Adam history by source parameter name; new SAR inputs start fresh."""
    layout = stage3_parameter_layout(model)
    expected = ["pixel_adapters", "reflow_backbone"]
    if source_repa:
        expected.append("native_repa_projector")
    expected.append("reflow_sar_branch")
    groups = saved.get("param_groups", [])
    if [g.get("name") for g in groups] != expected:
        raise ValueError("Stage3 optimizer group layout does not match the source model")
    ids = [index for g in groups for index in g["params"]]
    if len(ids) != len(set(ids)) or not set(saved.get("state", {})).issubset(ids):
        raise ValueError("Stage3 optimizer contains duplicate or unknown parameter IDs")
    states_by_name = {}
    for group in groups:
        specs = layout[group["name"]]
        if len(specs) != len(group["params"]):
            raise ValueError(f"Stage3 Adam parameter count mismatch: {group['name']}")
        if tuple(group.get("betas", ())) != (0.9, 0.999) or group.get("eps") != 1e-8:
            raise ValueError("Preserve the supported Stage3 AdamW betas/epsilon")
        for (name, shape), index in zip(specs, group["params"]):
            state = saved["state"].get(index)
            if not state:
                if group["name"] != "reflow_sar_branch":
                    raise ValueError(f"Missing trained Stage3 Adam state for {name}")
                continue  # The source SAR group was reserved but frozen.
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in state or tuple(state[key].shape) != shape:
                    raise ValueError(f"Invalid Stage3 Adam {key} for {name}")
            if "step" not in state or not torch.isfinite(torch.as_tensor(state["step"])).all():
                raise ValueError(f"Invalid Stage3 Adam step for {name}")
            states_by_name[name] = state
    names = {id(p): name for name, p in model.named_parameters()}
    target = optimizer.state_dict()
    if target["state"]:
        raise ValueError("Initial Stage3 conversion requires an unstepped student optimizer")
    migrated, fresh = [], []
    for live, serialized in zip(optimizer.param_groups, target["param_groups"]):
        for parameter, index in zip(live["params"], serialized["params"]):
            name = names[id(parameter)]
            if name in states_by_name:
                target["state"][index] = states_by_name[name]
                migrated.append(name)
            else:
                fresh.append(name)
    optimizer.load_state_dict(target)
    return {"policy": "retained_parameter_name_mapping_new_sar_slots_fresh",
            "migrated_parameter_names": migrated, "fresh_parameter_names": fresh}


class ReFlowSARNoKDTrainer(ReFlowVAEPixelTrainer):
    MODEL_CLASS = ReFlowSARNoKDStudent

    def __init__(self, args, data_loader):
        from reflow_sar_nokd_launch import read_checkpoint, validate_source_metadata

        self._initial_stage3 = args.phase == "train" and not args.resume_from_checkpoint
        self._progressive_schedule = progressive_schedule(args)
        self._active_progressive_stage = None
        self.optimizer_migration = None
        self._no_kd_marker = None
        self.source_checkpoint = None
        args.resume_target_num_processes = getattr(args, "sar_nokd_num_processes", 1)
        if self._initial_stage3:
            if not getattr(args, "sar_nokd_source_checkpoint", None):
                raise ValueError("Initial SAR replacement requires --sar-nokd-source-checkpoint")
            self.source_checkpoint = Path(args.sar_nokd_source_checkpoint).expanduser().resolve()
            self._template_metadata, self._source_state = read_checkpoint(self.source_checkpoint)
            validate_source_metadata(args, self._template_metadata, self._source_state)
            source_run = self.source_checkpoint.parent
            output = Path(args.work_dir).expanduser().resolve()
            if output == source_run or source_run in output.parents or output in source_run.parents:
                raise ValueError("Use a separate output directory outside the original Stage3 run")
            self._no_kd_marker = {
                "format_version": 1, "policy": NO_KD_POLICY,
                "source_checkpoint": str(self.source_checkpoint), "source_global_step": SOURCE_STEP,
                "teacher_required": False, "kd_loss_weight": 0.0,
            }
            # Conversion must happen after optimizers/DDP exist, before logs.
            args.resume_from_checkpoint = str(self.source_checkpoint)
        else:
            checkpoint = args.resume_from_checkpoint if args.phase == "train" else args.checkpoint
            if not checkpoint:
                raise ValueError("A saved no-KD student checkpoint is required")
            path = Path(checkpoint).expanduser().resolve()
            self._template_metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
            self._no_kd_marker = copy.deepcopy(self._template_metadata.get("sar_pixel_no_kd"))
            self.optimizer_migration = copy.deepcopy(self._template_metadata.get("optimizer_migration"))
        super().__init__(args, data_loader)

    def _build_sarmae_encoder(self, sarmae_dtype):
        return RawSARCarrier(self.args.sar_vae_input_size)

    def _encode_sar_tokens(self, sar_images, *, target_height, target_width):
        if tuple(sar_images.shape[-2:]) != (target_height, target_width):
            raise ValueError("Raw SAR and EO spatial sizes must match")
        return pack_sar_condition(sar_images)

    def _configure_trainable_parameters(self):
        self.model.configure_no_kd_trainability(train_repa=self.args.repa_loss_weight > 0)

    def _optimizer_parameter_groups(self):
        return self.accelerator.unwrap_model(self.model).no_kd_parameter_groups(
            learning_rate=self.args.learning_rate, weight_decay=self.args.weight_decay)

    def _training_recipe(self):
        recipe = ReFlowPixelTrainer._training_recipe(self)
        recipe.update(sar_branch_lr_scale=float(self.args.sar_branch_lr_scale),
                      sar_optimizer_group_policy=NO_KD_POLICY,
                      freeze_eo_branch=True, train_output_and_time=True, kd_loss_weight=0.0)
        if self._progressive_schedule is not None:
            recipe["sar_nokd_progressive_schedule"] = copy.deepcopy(self._progressive_schedule)
        return recipe

    def _sampler_clean_probability(self, sampling):
        return clean_side_selection_probability(
            sampling=sampling, clean_t_min=self.args.patchgan_clean_t_min,
            terminal_eps=self.args.flow_timestep_eps,
            logit_mean=self.args.logit_normal_mean, logit_std=self.args.logit_normal_std,
            force_zero_t_ratio=getattr(self.args, "force_zero_t_ratio", 0.0),
            flow_time_convention=self.args.flow_time_convention)

    def _training_timestep_sampling(self, global_step):
        if self._progressive_schedule is None:
            return super()._training_timestep_sampling(global_step)
        duration = self._progressive_schedule["stage_steps"]
        stage = progressive_stage(global_step, duration)
        sampling = progressive_sampling(global_step, duration)
        if stage != self._active_progressive_stage:
            self._active_progressive_stage = stage
            # The GAN is active only under Uniform t, so its unbiased subset
            # normalization must not retain the initial logit-normal probability.
            self.patchgan_clean_selection_probability = self._sampler_clean_probability(sampling)
            losses = ("FM + REPA", "FM + REPA + perceptual/VAPA",
                      "FM + REPA + perceptual/VAPA + SAR PatchGAN")[stage - 1]
            self.accelerator.print(
                f"SAR progressive stage {stage}/3, next update {global_step + 1}: "
                f"{losses}; t ~ {sampling}; optimizer states and learning rates retained.")
        return sampling

    def _training_patchgan_loss_weight(self, global_step):
        if self._progressive_schedule is not None and progressive_stage(
                global_step, self._progressive_schedule["stage_steps"]) < 3:
            # Skip the entire D/G adversarial path, including dummy DDP forwards.
            # The prepared discriminator and its Adam moments remain unchanged.
            return 0.0
        return super()._training_patchgan_loss_weight(global_step)

    def _training_extra_log_scalars(self, global_step):
        values = super()._training_extra_log_scalars(global_step)
        if self._progressive_schedule is not None:
            duration = self._progressive_schedule["stage_steps"]
            stage = self._active_progressive_stage or progressive_stage(
                max(SOURCE_STEP, global_step - 1), duration)
            values.update({
                "train/sar_progressive_stage": stage,
                "train/sar_progressive_stage_step": global_step - SOURCE_STEP - (stage - 1) * duration,
                "train/sar_progressive_uniform_sampling": int(stage >= 2),
            })
        return values

    def _patchgan_metadata(self):
        metadata = super()._patchgan_metadata()
        if self._progressive_schedule is not None:
            metadata["patchgan_clean_selection_probability"] = self._sampler_clean_probability("uniform")
            metadata["patchgan_active_timestep_sampling"] = "uniform"
            metadata["patchgan_inactive_before_start"] = "no_forward_no_optimizer_update"
        return metadata

    def _resume_batch_topology(self, state, metadata):
        return sar_distill_resume_topology(
            state, metadata, num_processes=self.accelerator.num_processes,
            batch_size=self.args.batch_size, accumulation_steps=self.args.gradient_accumulation_steps,
            batches_per_epoch=len(self.train_data_loader),
            allow_transition=bool(getattr(self.args, "sar_nokd_allow_topology_change", False)))

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        # Native no-KD state has the same prepared G/D and scheduler layout.
        self.accelerator.load_state(str(checkpoint_path))
        restore_sar_distill_rng(checkpoint_path, self.accelerator,
                               source_num_processes=state.get("num_processes", 1))

    def _resume(self, checkpoint_path):
        if not self._initial_stage3:
            ReFlowPixelTrainer._resume(self, checkpoint_path)
            return
        model = self.accelerator.unwrap_model(self.model)
        metadata, state = self._template_metadata, self._source_state
        cursor, transition = self._resume_batch_topology(state, metadata)
        source = self.source_checkpoint
        model.load_stage3_state_dict(load_file(str(source / "model.safetensors"), device="cpu"))
        if self.discriminator is None or self.discriminator_optimizer is None:
            raise ValueError("Stage3 SAR replacement requires its trained discriminator")
        load_model(self.accelerator.unwrap_model(self.discriminator),
                   str(source / "model_1.safetensors"), strict=True, device="cpu")
        self.optimizer_migration = migrate_stage3_optimizer(
            torch.load(source / "optimizer.bin", map_location="cpu", weights_only=True, mmap=True),
            self.optimizer, model, source_repa=metadata.get("repa_loss_weight", 0) > 0)
        d_state = torch.load(source / "optimizer_1.bin", map_location="cpu", weights_only=True, mmap=True)
        if [g.get("name") for g in d_state["param_groups"]] != [
                g.get("name") for g in self.discriminator_optimizer.param_groups]:
            raise ValueError("Stage3 discriminator optimizer layout differs")
        for live, saved in zip(self.discriminator_optimizer.param_groups, d_state["param_groups"]):
            if len(live["params"]) != len(saved["params"]):
                raise ValueError("Stage3 discriminator parameter count differs")
            for p, index in zip(live["params"], saved["params"]):
                slot = d_state["state"].get(index, {})
                if any(key not in slot or slot[key].shape != p.shape for key in ("exp_avg", "exp_avg_sq")):
                    raise ValueError("Missing or malformed Stage3 discriminator Adam state")
        d_rates = [g["lr"] for g in self.discriminator_optimizer.param_groups]
        self.discriminator_optimizer.load_state_dict(d_state)
        for group, rate in zip(self.discriminator_optimizer.param_groups, d_rates):
            group["lr"] = rate
            group["initial_lr"] = rate

        saved_scheduler = torch.load(source / "custom_checkpoint_0.pkl", map_location="cpu",
                                     weights_only=True, mmap=True)
        if saved_scheduler.get("last_epoch") != SOURCE_STEP:
            raise ValueError("Stage3 scheduler step must match its 60000 checkpoint")
        if any(item is not None for item in saved_scheduler.get("lr_lambdas", [])):
            raise ValueError("Only the original constant LambdaLR scheduler is supported")
        rates = [g["lr"] for g in self.optimizer.param_groups]
        saved_scheduler.update(base_lrs=rates, _last_lr=rates, lr_lambdas=[None] * len(rates))
        self.lr_scheduler.load_state_dict(saved_scheduler)
        for group, rate in zip(self.optimizer.param_groups, rates):
            group["initial_lr"] = rate
        self.resume_global_step = SOURCE_STEP
        complete_epoch = cursor == len(self.train_data_loader)
        self.resume_epoch = int(state["epoch"]) if complete_epoch else max(0, int(state["epoch"]) - 1)
        self.resume_step_in_epoch = 0 if complete_epoch else cursor
        self.batch_topology_transitions = list(state.get("batch_topology_transitions", []))
        if transition is not None:
            self.batch_topology_transitions.append(transition)
        self.stage_initialization_checkpoint = str(source)
        self.stage_initialization_weights = "raw"
        self.best_psnr, self.best_epoch = float("-inf"), 0
        restore_sar_distill_rng(source, self.accelerator, source_num_processes=state.get("num_processes", 1))
        self.accelerator.print(
            f"SAR VAE replacement without KD {SOURCE_STEP}->{self.args.num_iter}: copied trained EO "
            "bottleneck into SAR; EO input/towers frozen; SAR/shared/time/AdaLN/RGB/REPA train. "
            f"Preserved {len(self.optimizer_migration['migrated_parameter_names'])} Adam slots, "
            "discriminator weights/moments, scheduler step and data cursor. No generator teacher or SAR VAE loaded.")

    def _model_metadata(self):
        metadata = copy.deepcopy(self._template_metadata)
        model = self.accelerator.unwrap_model(self.model)
        for key in list(metadata):
            if key.startswith(("sar_vae_", "sar_distill")) or key in (
                    "sar_latent_token_dim", "sar_input_projection_in_dim", "sar_input_projection_out_dim",
                    "sar_branch_parameter_names", "sar_branch_freeze_scope", "sar_branch_policy_change_on_full_resume",
                    "weights_variant", "checkpoint_scope", "sar_distillation"):
                metadata.pop(key)
        metadata.update(
            architecture=ARCHITECTURE, architecture_revision="raw_sar_eo_frozen_stage3_no_kd_v1",
            objective="stage3_flow_repa_pixelgen_sar_patchgan_no_kd",
            input_fusion="separate_raw_sar_and_noisy_eo_pixel_tokens_joint_attention_then_token_axis_merge",
            reflow_backbone_config=model.backbone_config(),
            sar_encoder_type="TrainableSARPixelBottleneck", sar_encoder_external=False, sar_vae=None,
            sar_input_projection="copied_eo_pixel_bottleneck", sar_condition_packet="rgb_plus_presence_channel",
            freeze_sar_branch=False, freeze_eo_branch=True, freeze_backbone=False,
            sar_branch_lr_scale=float(self.args.sar_branch_lr_scale),
            flow_timestep_sampling=self.args.flow_timestep_sampling,
            logit_normal_mean=self.args.logit_normal_mean, logit_normal_std=self.args.logit_normal_std,
            sar_optimizer_group_policy=NO_KD_POLICY,
            trainable_components=["sar_patch_embed", "double_stream[*].sar", "blocks", "time_in",
                                  "final_layer.adaLN", "final_layer.proj"]
                                 + (["repa_projector"] if self.args.repa_loss_weight > 0 else []),
            frozen_components=["opt_patch_embed", "double_stream[*].eo"]
                              + ([] if self.args.repa_loss_weight > 0 else ["repa_projector"]),
            repa_enabled=self.args.repa_loss_weight > 0,
            repa_projector_usage="trainable_alignment_projection" if self.args.repa_loss_weight > 0 else "unused",
            training_recipe=self._training_recipe(), sar_pixel_no_kd=copy.deepcopy(self._no_kd_marker),
            stage_initialization_checkpoint=getattr(self, "stage_initialization_checkpoint", None),
            stage_initialization_weights="raw", optimizer_migration=copy.deepcopy(self.optimizer_migration),
            component_initialization={"sar_patch_embed": "copied_trained_stage3_eo_bottleneck",
                                      "retained_student_components": "stage3_checkpoint"},
            randomly_initialized_components=[],
            training_input_contract=self._input_contract("train"), configured_test_input_contract=self._input_contract("test"),
            **self._inference_metadata(), guidance_scale=self.args.guidance_scale,
            guidance_interval_min=self.args.guidance_interval_min, guidance_interval_max=self.args.guidance_interval_max,
            sway_sampling_coef=self.args.sway_sampling_coef,
        )
        metadata.update(self._pixelgen_metadata())
        metadata.update(self._patchgan_metadata())
        metadata.update(self._perceptual_time_metadata())
        metadata.update(self._flow_time_metadata())
        if self._progressive_schedule is not None:
            metadata["objective"] = "progressive_flow_repa_then_perceptual_then_sar_patchgan_no_kd"
            metadata["sar_nokd_progressive_schedule"] = copy.deepcopy(self._progressive_schedule)
        return metadata

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        from reflow_sar_nokd_launch import is_student_metadata, validate_student_metadata

        checkpoint = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((checkpoint / MODEL_CONFIG_NAME).read_text())
        if not is_student_metadata(metadata):
            raise ValueError("Expected a no-KD SAR pixel student checkpoint")
        if metadata.get("reflow_backbone_config") != self.accelerator.unwrap_model(self.model).backbone_config():
            raise ValueError("No-KD student architecture differs from the saved checkpoint")
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if for_resume:
            state = json.loads((checkpoint / TRAINING_STATE_NAME).read_text())
            validate_student_metadata(self.args, metadata, state)
            current = self._model_metadata()
            for name in ("training_input_contract", "configured_test_input_contract", "pixelgen_teacher_provenance"):
                if metadata.get(name) != current.get(name):
                    raise ValueError(f"Preserve saved no-KD {name}")
        return metadata

    def _set_training_mode(self):
        ReFlowPixelTrainer._set_training_mode(self)
        model = self.accelerator.unwrap_model(self.model)
        model.opt_patch_embed.eval()
        for block in model.transformer.double_stream:
            block.eo.eval()

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        active = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (f"SAR pixel Stage3 without KD: trainable G {active / 1e6:.2f}M; "
                "SAR input/towers + shared + time/AdaLN/RGB/REPA train; EO input/towers frozen; "
                "no generator teacher or SAR VAE" + self.patchgan_summary)
