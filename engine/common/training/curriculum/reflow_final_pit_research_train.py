"""Opt-in optimizer, skips, joint EO/SAR learning and decoupled alignment."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, load_model

from reflow_final_pit_train import PiTEOTrainer, PiTSARTrainer, PiTFullTrainer
from reflow_final_pit_research_contract import (
    RESEARCH_KEY, build_research_contract, compatible_research_contract,
    research_config_from_args, resolve_teacher_artifacts,
)
from reflow_final_gan_cosine_schedule import GAN_COSINE_WINDOWS
from reflow_final_pit_contract import PIT_GAN_COSINE
from reflow_muon import (
    HybridMuonAdamW, build_hybrid_param_groups, migrate_named_optimizer_state,
    optimizer_algorithm_summary,
)
from reflow_pixrestore_cosine import cosine_factor
from reflow_sar_nokd_train import stage3_parameter_layout
from reflow_sar_distill_distributed import restore_sar_distill_rng


class PiTResearchMixin:
    def __init__(self, args, data_loader):
        self._research_args = args
        self._research_config = research_config_from_args(args)
        # Apply before model/optimizer/DDP setup, including direct trainer
        # callers that do not pass through the CLI's curriculum overrides.
        if args.final_phase == "eo":
            args.freeze_sar_branch = not getattr(args, "eo_train_sar", False)
        self.sar_repa_teacher = None
        self.saratr_teacher = None  # Backward-compatible alias for SARATR-specific callers.
        self._sar_repa_batch = None
        self._repa_decoupling_batch = None
        self._sar_eo_relation_batch = None
        self._research_import = bool(getattr(args, "research_import_eo60k", False))
        if self._research_import and (args.final_phase != "sar" or not args.final_source_checkpoint
                                      or args.resume_from_checkpoint):
            raise ValueError("research_import_eo60k requires an explicit EO60000 source for a new SAR run")
        if args.phase == "train" and self._research_config["sar_repa"]["enabled"]:
            resolve_teacher_artifacts(args)  # Fail before model/dataset training, including EO preparation.
        super().__init__(args, data_loader)
        if args.phase == "train" and self._sar_repa_active_in_phase():
            # Encoder construction must not perturb the restored training RNG.
            with self.accelerator.main_process_first(), torch.random.fork_rng(devices=[]):
                if getattr(args, "sar_repa_teacher", "saratr") == "sarmae":
                    from reflow_sarmae_repa import FrozenSARMAEREPATeacher
                    teacher = FrozenSARMAEREPATeacher(
                        args.sarmae_repa_checkpoint,
                        artifact_metadata=resolve_teacher_artifacts(args),
                        microbatch_size=args.sarmae_repa_microbatch_size,
                    )
                else:
                    from reflow_saratr import FrozenSARATRTeacher
                    teacher = FrozenSARATRTeacher(
                        args.saratr_repo_path, args.saratr_checkpoint,
                        variant=getattr(args, "saratr_variant", "base"),
                        feature_mode=getattr(args, "saratr_feature_mode", "encoder"),
                        artifact_metadata=resolve_teacher_artifacts(args),
                        microbatch_size=args.saratr_microbatch_size,
                    )
                    self.saratr_teacher = teacher
                if teacher.feature_dim != self._research_config["sar_repa"]["dim"]:
                    raise ValueError("SAR teacher feature width differs from the configured projector")
                self.sar_repa_teacher = teacher.to(self.accelerator.device).eval()
        if args.phase == "train":
            self.accelerator.print(f"Generator optimizer routing: {optimizer_algorithm_summary(self.optimizer)}")

    def _sar_repa_active_in_phase(self):
        config = self._research_config["sar_repa"]
        return config["enabled"] and (
            self._research_args.final_phase in ("sar", "full") or config["start_step"] == 0
        )

    def _model_extra_kwargs(self):
        result = super()._model_extra_kwargs()
        sar_config = {key: self._research_config["sar_repa"][key]
                      for key in ("enabled", "block", "dim")}
        sar_config["enabled"] = self._sar_repa_active_in_phase()
        result.update(long_skip_config={"enabled": self._research_config["long_skip"]["enabled"],
                                        "layout": getattr(self._research_args, "long_skip_layout", "paired_midpoint")},
                      sar_repa_config=sar_config)
        joint = self._research_config["joint_optimization"]
        if joint["enabled"] and self._research_args.final_phase in ("sar", "full"):
            result.update(train_eo=True, eo_learning_rate_scale=joint["eo_lr_scale"])
        if joint["freeze_eo"] and self._research_args.final_phase in ("sar", "full"):
            result.update(train_eo=False, freeze_eo=True)
        return result

    def _configure_trainable_parameters(self):
        super()._configure_trainable_parameters()
        joint = self._research_config["joint_optimization"]
        if joint["enabled"] and self.args.final_phase in ("sar", "full"):
            # Configure before optimizer construction and DDP registration.
            self.model.configure_no_kd_trainability(
                train_repa=self.args.repa_loss_weight > 0,
                train_eo=True, eo_learning_rate_scale=joint["eo_lr_scale"],
            )
        if joint["freeze_eo"] and self.args.final_phase in ("sar", "full"):
            self.model.configure_no_kd_trainability(
                train_repa=self.args.repa_loss_weight > 0, train_eo=False, freeze_eo=True,
            )

    def _set_training_mode(self):
        super()._set_training_mode()
        if (self._research_config["joint_optimization"]["enabled"]
                and self.args.final_phase in ("sar", "full")):
            model = self.accelerator.unwrap_model(self.model)
            model.opt_patch_embed.train()
            for block in model.transformer.double_stream:
                block.eo.train()
        if (self._research_config["joint_optimization"]["freeze_eo"]
                and self.args.final_phase in ("sar", "full")):
            model = self.accelerator.unwrap_model(self.model)
            model.opt_patch_embed.eval()
            for block in model.transformer.double_stream:
                block.eo.eval()

    def _build_final_contract(self):
        return build_research_contract(super()._build_final_contract(), self._research_args)

    def _compatible_final_contract(self, saved, expected, *, phase, global_step):
        return compatible_research_contract(saved, expected, phase=phase, global_step=global_step,
                                            import_eo60k=self._research_import)

    def _optimizer_parameter_groups(self):
        model = self.accelerator.unwrap_model(self.model)
        if self.args.final_phase == "eo":
            # The ordinary EO builder checks its partition before returning;
            # extend that partition with the opt-in skip parameters here.
            sar = list(model.sar_branch_parameters())
            sar_ids = {id(p) for p in sar}
            groups = []
            for name, parameters, scale in (
                ("pixel_adapters", model.adapter_parameters(), 1.),
                ("reflow_backbone", model.backbone_parameters(), self.args.backbone_lr_scale),
                ("native_repa_projector", model.repa_projector_parameters(), 1.),
            ):
                selected = [p for p in parameters if p.requires_grad and id(p) not in sar_ids]
                if selected:
                    groups.append({"params": selected, "lr": self.args.learning_rate * scale, "name": name})
            groups.append({"params": sar, "lr": self.args.learning_rate * self.args.sar_branch_lr_scale,
                           "name": "reflow_sar_branch"})
            skip = [p for p in model.long_skip_parameters() if p.requires_grad]
            if skip:
                groups.append({"params": skip, "lr": self.args.learning_rate, "name": "long_skip_projections"})
            sar_head = [p for p in model.sar_repa_projector_parameters() if p.requires_grad]
            if sar_head:
                groups.append({"params": sar_head, "lr": self.args.learning_rate, "name": "sar_repa_projector"})
            ids = [id(p) for g in groups for p in g["params"]]
            expected = {id(p) for p in model.parameters() if p.requires_grad} | sar_ids
            if len(ids) != len(set(ids)) or set(ids) != expected:
                raise RuntimeError("Research EO optimizer must cover trainable parameters plus reserved SAR exactly once")
        else:
            groups = super()._optimizer_parameter_groups()
        return build_hybrid_param_groups(
            model, groups, enable_muon=self.args.generator_optimizer == "muon",
            muon_lr_scale=self.args.muon_lr_scale,
        )

    def _build_optimizer(self, parameter_groups):
        if self.args.generator_optimizer == "adamw":
            return super()._build_optimizer(parameter_groups)
        return HybridMuonAdamW(
            parameter_groups, lr=self.args.learning_rate, weight_decay=self.args.weight_decay,
            momentum=self.args.muon_momentum, ns_steps=self.args.muon_ns_steps,
            muon_lr_scale=self.args.muon_lr_scale,
        )

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        result = super()._training_auxiliary_model_kwargs(
            sar_images, global_step=global_step, clean_eo=clean_eo,
        )
        if self._research_config["sar_eo_relation"]["enabled"]:
            if clean_eo is None:
                raise ValueError("SAR-to-EO relation requires paired clean GT EO pixels")
            model = self.accelerator.unwrap_model(self.model)
            if any(p.requires_grad for p in model.opt_patch_embed.parameters()):
                raise RuntimeError("SAR-to-EO relation target requires a frozen EO adapter")
            # Reuse only frozen weights outside DDP. No student operation or
            # gradient is evaluated here; the differentiable SAR tap/loss runs
            # inside the same DDP forward as the generation path.
            clean_pixels = clean_eo.to(
                self.accelerator.device, dtype=torch.float32, non_blocking=True,
            )
            with torch.no_grad(), torch.autocast(device_type=clean_pixels.device.type, enabled=False):
                result["adapter_relation_target"] = model.opt_patch_embed(clean_pixels).detach()
        if self.sar_repa_teacher is not None:
            # Use paired augmented float32 pixels, never decoded VAE latents or
            # CFG-dropped conditions; extraction precedes retained DiT activations.
            result["sar_repa_target"] = self.sar_repa_teacher(sar_images.float()).detach()
        return result

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens,
                               condition_keep_mask, return_repa_projection,
                               sar_repa_target=None, adapter_relation_target=None, **model_kwargs):
        self._sar_eo_relation_batch = None
        if self._research_config["sar_eo_relation"]["enabled"]:
            if adapter_relation_target is None:
                raise ValueError("SAR-to-EO relation requires this batch's frozen clean EO target")
            output, relation_loss = self.model(
                noisy_eo, flow_t, sar_tokens=sar_tokens,
                condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection,
                adapter_relation_target=adapter_relation_target, **model_kwargs,
            )
            keep = sar_tokens[:, 3, 0, 0].detach().float()
            if condition_keep_mask is not None:
                keep = keep * condition_keep_mask.detach().to(keep)
            self._sar_eo_relation_batch = (relation_loss, keep.mean())
            return output
        if adapter_relation_target is not None:
            raise ValueError("adapter_relation_target supplied while SAR-to-EO relation is disabled")
        if self.sar_repa_teacher is None:
            return super()._training_model_output(
                noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection, **model_kwargs,
            )
        if sar_repa_target is None:
            # Preserve direct calls for converted models. EO's VAE tokens do
            # not contain raw pixels, so require a target from the batch hook.
            if self.args.final_phase == "eo":
                raise ValueError("EO SAR REPA requires an explicit target from the original SAR image")
            if sar_tokens.ndim != 4 or sar_tokens.shape[1] != 4:
                raise ValueError("SAR REPA requires the raw SAR RGB + presence packet after SAR conversion")
            sar_repa_target = self.sar_repa_teacher(sar_tokens[:, :3].float())
        if model_kwargs.get("return_confidence_context", False):
            raise ValueError("The research PiT curriculum does not combine SAR REPA with confidence heads")
        from reflow_saratr import saratr_alignment_loss
        decoupling = self._research_config["repa_decoupling"]
        target = sar_repa_target
        prediction, eo_projection, sar_projection = self.model(
            noisy_eo, flow_t, sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
            return_repa_projection=return_repa_projection or decoupling["enabled"],
            return_sar_repa_projection=True,
            **model_kwargs,
        )
        grid = (noisy_eo.shape[-2] // 16, noisy_eo.shape[-1] // 16)
        loss = saratr_alignment_loss(sar_projection, target, keep_mask=condition_keep_mask,
                                    student_grid=grid, teacher_grid=grid)
        keep = (loss.detach().new_ones(()) if condition_keep_mask is None
                else condition_keep_mask.float().mean())
        self._sar_repa_batch = (loss, keep)
        self._repa_decoupling_batch = None
        if decoupling["enabled"]:
            from reflow_repa_decoupling import repa_decoupling_loss
            # Auxiliary heads only: raw tokens retain the existing
            # concat -> shared blocks -> PiT generation path.
            self._repa_decoupling_batch = repa_decoupling_loss(
                eo_projection, sar_projection, keep_mask=condition_keep_mask,
                max_tokens=decoupling["max_tokens"],
            )
        return (prediction, eo_projection) if return_repa_projection else prediction

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        if self._research_config["sar_eo_relation"]["enabled"]:
            if self._sar_eo_relation_batch is None:
                raise RuntimeError("SAR-to-EO relation must come from this batch's generator forward")
            loss, keep = self._sar_eo_relation_batch
            self._sar_eo_relation_batch = None
            # Constant coefficient from the first SAR conversion update;
            # no timestep weighting and no implicit warmup.
            weight = self._research_config["sar_eo_relation"]["weight"]
            weighted = weight * loss
            logs = {"sar_eo_relation": loss.detach(),
                    "weighted_sar_eo_relation": weighted.detach(),
                    "sar_eo_relation_keep_fraction": keep,
                    "sar_eo_relation_effective_weight": weight}
            inherited = super()._generator_auxiliary_loss(prediction, target, global_step=global_step)
            if inherited is not None:
                inherited_loss, inherited_logs = inherited
                weighted = weighted + inherited_loss
                logs.update(inherited_logs)
            return weighted, logs
        if self.sar_repa_teacher is None:
            return super()._generator_auxiliary_loss(prediction, target, global_step=global_step)
        if self._sar_repa_batch is None:
            raise RuntimeError("SAR REPA target/projection must come from this batch's generator forward")
        loss, keep = self._sar_repa_batch
        self._sar_repa_batch = None
        warmup = self.args.sar_repa_warmup_steps
        elapsed = max(0, global_step + 1 - self._research_config["sar_repa"]["start_step"])
        ramp = min(1., elapsed / warmup) if warmup else 1.
        weight = self.args.sar_repa_weight * ramp
        weighted = weight * loss
        logs = {"sar_repa": loss.detach(), "weighted_sar_repa": weighted.detach(),
                "sar_repa_keep_fraction": keep, "sar_repa_effective_weight": weight}
        decoupling = self._research_config["repa_decoupling"]
        if decoupling["enabled"]:
            dec_loss = self._repa_decoupling_batch
            self._repa_decoupling_batch = None
            if dec_loss is None:
                raise RuntimeError("REPA decoupling projections must come from this batch's generator forward")
            dec_warmup = decoupling["warmup_steps"]
            dec_elapsed = max(0, global_step + 1 - decoupling["start_step"])
            dec_ramp = min(1., dec_elapsed / dec_warmup) if dec_warmup else 1.
            dec_weight = decoupling["weight"] * dec_ramp
            weighted_decoupling = dec_weight * dec_loss
            weighted = weighted + weighted_decoupling
            logs.update(repa_decoupling=dec_loss.detach(),
                        weighted_repa_decoupling=weighted_decoupling.detach(),
                        repa_decoupling_effective_weight=dec_weight)
        return weighted, logs

    def _tensorboard_add_scalars(self, values, global_step):
        # Keep existing curves while making both alignment losses discoverable
        # together under TensorBoard's train/loss group and "loss" tag filter.
        aliases = {
            "sar_eo_relation": "train/loss_sar_eo_relation_unweighted",
            "weighted_sar_eo_relation": "train/loss_sar_eo_relation_weighted",
            "sar_eo_relation_effective_weight": "train/sar_eo_relation_effective_weight",
            "sar_eo_relation_keep_fraction": "train/sar_eo_relation_keep_fraction",
            "train/repa_unweighted": "train/loss_repa_eo_unweighted",
            "train/repa_weighted": "train/loss_repa_eo_weighted",
            "sar_repa": "train/loss_repa_sar_unweighted",
            "weighted_sar_repa": "train/loss_repa_sar_weighted",
            "sar_repa_effective_weight": "train/sar_repa_effective_weight",
            "sar_repa_keep_fraction": "train/sar_repa_keep_fraction",
            "repa_decoupling": "train/loss_repa_decoupling_unweighted",
            "weighted_repa_decoupling": "train/loss_repa_decoupling_weighted",
            "repa_decoupling_effective_weight": "train/repa_decoupling_effective_weight",
        }
        expanded = dict(values)
        expanded.update({target: values[source] for source, target in aliases.items() if source in values})
        return super()._tensorboard_add_scalars(expanded, global_step)

    def _model_metadata(self):
        result = super()._model_metadata()
        result.update(architecture_revision="final_curriculum_pit_research_v1",
                      research_experiment=copy.deepcopy(self._final_contract[RESEARCH_KEY]),
                      sar_representation_teacher_required_for_training=bool(self._sar_repa_active_in_phase()),
                      sar_representation_teacher_required_for_inference=False)
        if self.args.final_phase == "eo":
            result["freeze_sar_branch"] = self.args.freeze_sar_branch
        joint = self._research_config["joint_optimization"]["enabled"]
        if joint and self.args.final_phase in ("sar", "full"):
            result.update(freeze_eo_branch=False, full_generator_finetuning=True)
        if (self._research_config["joint_optimization"]["freeze_eo"]
                and self.args.final_phase in ("sar", "full")):
            result.update(freeze_eo_branch=True, full_generator_finetuning=False)
        if self._research_config["sar_eo_relation"]["enabled"]:
            result["sar_eo_relation"] = copy.deepcopy(self._research_config["sar_eo_relation"])
            result["sar_eo_relation_external_teacher_required"] = False
        # SAR foundation teacher weights are external training assets, never part of G's state.
        if getattr(self._research_args, "_saratr_artifacts", None) is not None:
            result["saratr_training_assets"] = copy.deepcopy(self._research_args._saratr_artifacts)
        if getattr(self._research_args, "_sarmae_repa_artifacts", None) is not None:
            result["sarmae_repa_training_assets"] = copy.deepcopy(self._research_args._sarmae_repa_artifacts)
        return result

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not (self._initial_sar_conversion or self._initial_full_conversion):
            return super()._load_resume_state(checkpoint_path, state, topology_transition)
        if topology_transition is not None:
            raise ValueError("Preserve process count, batch and accumulation on research continuation")
        path = Path(checkpoint_path)
        scheduler = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
        saved_optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
        old_groups = saved_optimizer["param_groups"]
        if (len(scheduler["base_lrs"]) != len(old_groups)
                or scheduler["lr_lambdas"] != [None] * len(old_groups)
                or [g["lr"] for g in old_groups] != scheduler["_last_lr"]):
            raise ValueError("Source optimizer and scheduler groups or rates differ")
        start, end = GAN_COSINE_WINDOWS[self._pit_source_phase]
        factor = cosine_factor(state["global_step"], start, end, PIT_GAN_COSINE["min_ratio"])
        if any(not math.isclose(rate, base * factor, rel_tol=1e-12, abs_tol=0.)
               for rate, base in zip(scheduler["_last_lr"], scheduler["base_lrs"])):
            raise ValueError("Source generator rates disagree with the saved cosine phase")
        model = self.accelerator.unwrap_model(self.model)
        bases = [group["lr"] for group in self._optimizer_parameter_groups()]
        if self._initial_sar_conversion:
            allowed = ["sar_repa_projector"] if self.args.sar_repa else []
            if self._research_import and self.args.long_skip:
                allowed.append("long_skip_projections")
            model.load_stage3_state_dict(load_file(str(path / "model.safetensors"), device="cpu"),
                                        allow_new_modules=tuple(allowed))
            source_layout = stage3_parameter_layout(model)
        else:
            load_model(model, str(path / "model.safetensors"), strict=True, device="cpu")
            source_layout = None  # All new research checkpoints record names explicitly.
        self.optimizer_migration = migrate_named_optimizer_state(
            saved_optimizer, self.optimizer, source_layout=source_layout,
        )
        self.optimizer_migration.update(source_checkpoint=str(path.resolve()),
                                        source_global_step=state["global_step"],
                                        explicit_research_fork=self._research_import)
        load_model(self.accelerator.unwrap_model(self.discriminator),
                   str(path / "model_1.safetensors"), strict=True, device="cpu")
        saved_d = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True)
        if [g["lr"] for g in saved_d["param_groups"]] != [
                base * factor for base in scheduler["cosine_discriminator_base_lrs"]]:
            raise ValueError("Source discriminator rates disagree with the saved cosine phase")
        self.discriminator_optimizer.load_state_dict(saved_d)
        scheduler.update(base_lrs=bases, _last_lr=[base * factor for base in bases],
                         lr_lambdas=[None] * len(bases))
        self.lr_scheduler.load_state_dict(scheduler)
        self._best_dists_by_stage = copy.deepcopy(state.get("best_dists_by_stage", {}))
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state.get("num_processes", 1))
        self.accelerator.print("Research conversion: preserved compatible optimizer states by parameter name; "
                               "new parameters and Adam-to-Muon momentum start fresh.")


class ResearchEOTrainer(PiTResearchMixin, PiTEOTrainer):
    pass


class ResearchSARTrainer(PiTResearchMixin, PiTSARTrainer):
    pass


class ResearchFullTrainer(PiTResearchMixin, PiTFullTrainer):
    pass
