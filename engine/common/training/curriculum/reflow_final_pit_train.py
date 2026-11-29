"""Fresh PiT head curriculum with conditional DINO GAN and per-phase cosine."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file, load_model

from reflow_final_train import FinalEOTrainer, FinalSARTrainer, FinalFullTrainer
from reflow_final_c40k_gan import SARConditionalPixRestoreDiscriminator
from reflow_dino_gan_pixrestore import PixRestoreDinoMultiLayerDiscriminator
from reflow_final_gan_cosine_schedule import CurriculumGANCosineLR, GAN_COSINE_WINDOWS
from reflow_final_pit_contract import (
    PIT_PROFILE, PIT_GAN_COSINE, build_pit_contract, compatible_pit_contract, pit_config_from_args,
    repa_alignment_from_args,
)
from reflow_pit_model import PiTEOModel, PiTSARModel, PiTFullModel
from reflow_pixrestore_cosine import cosine_factor
from reflow_sar_nokd_train import migrate_stage3_optimizer
from reflow_sar_nokd_one_step_full_train import migrate_eo_unfreeze_optimizer
from reflow_sar_distill_distributed import restore_sar_distill_rng


class PiTCurriculumMixin:
    def __init__(self, args, data_loader):
        if getattr(args, "pixel_detailer", False):
            raise ValueError("PiT replaces the output head; disable the residual detailer")
        self._pit_args = args
        self._pit_config = pit_config_from_args(args)
        self._repa_alignment = repa_alignment_from_args(args)
        self.MODEL_CLASS = getattr(self, "PIT_MODEL_CLASS_OVERRIDE", None) or {
            "eo": PiTEOModel, "sar": PiTSARModel, "full": PiTFullModel}[args.final_phase]
        checkpoint = getattr(args, "resume_from_checkpoint", None) or getattr(args, "final_source_checkpoint", None)
        if args.phase == "train" and not checkpoint and args.final_phase != "eo":
            raise ValueError("Fresh PiT training starts in EO at step zero; SAR/full require a source checkpoint")
        self._pit_source_phase = args.final_phase
        self._pit_source_step = 0
        if checkpoint:
            path = Path(checkpoint)
            metadata = json.loads((path / "reflow_pixel_model_config.json").read_text())
            if metadata.get("final_curriculum", {}).get("dino_gan_profile") != PIT_PROFILE:
                raise ValueError("Only native PiT checkpoints can be resumed; start a fresh run for this head")
            self._pit_source_phase = metadata["final_phase"]
            self._pit_source_step = json.loads((path / "training_state.json").read_text())["global_step"]
        super().__init__(args, data_loader)

    def _model_extra_kwargs(self):
        result = {**super()._model_extra_kwargs(), "pit_config": copy.deepcopy(self._pit_config)}
        if self._repa_alignment is not None:
            result["repa_mode"] = "irepa"
        return result

    def _repa_extra_kwargs(self):
        result = super()._repa_extra_kwargs()
        if self._repa_alignment is not None:
            result = {**result, "repa_mode": "irepa",
                      "irepa_spatial_norm_alpha": self._repa_alignment["spatial_norm_alpha"]}
        return result

    def _full_loss_weights(self):
        return {**super()._full_loss_weights(), "patchgan_loss_weight": .05}

    def _build_final_contract(self):
        return build_pit_contract(super()._build_final_contract(), self._pit_args)

    def _compatible_final_contract(self, saved, expected, *, phase, global_step):
        return compatible_pit_contract(saved, expected, phase=phase, global_step=global_step)

    def _build_lr_scheduler(self):
        transition = self._pit_source_phase != self.args.final_phase
        return CurriculumGANCosineLR(
            self.optimizer, phase=self.args.final_phase, min_ratio=PIT_GAN_COSINE["min_ratio"],
            discriminator_base_lrs=[self.args.patchgan_learning_rate],
            source_phase=self._pit_source_phase if transition else None,
            source_step=self._pit_source_step if transition else None,
        )

    def _build_patchgan_discriminator(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.args.seed + 401)
            options = dict(feature_dim=self.args.dino_feature_dim, layer_indices=self.args.dino_layers,
                           hidden_dim=self.args.dino_hidden_dim)
            # Match the established baseline's untrained optical head followed
            # by the C40 conversion: retained EO/SN state and zero SAR columns.
            optical = PixRestoreDinoMultiLayerDiscriminator(**options)
            conditional = SARConditionalPixRestoreDiscriminator(**options)
            conditional.load_state_dict(conditional.migrate_eo_state(optical.state_dict()), strict=True)
            return conditional

    def _patchgan_uses_condition(self):
        return True

    def _patchgan_training_inputs(self, real, fake, sar):
        features = self.pixelgen_loss_fn.features
        return features.encode_target(real.detach()), features.extract(fake), features.encode_target(sar.detach())

    def _patchgan_metadata(self):
        return {**super()._patchgan_metadata(),
                "patchgan_discriminator_type": "sar_conditional_dino_multilayer",
                "patchgan_discriminator_input": "separate_frozen_dino_eo_and_paired_sar_patch_features",
                "patchgan_condition_source": "original_paired_sar_before_generator_condition_dropout",
                "patchgan_classifier": "separate_eo_sar_layernorm_concat_spectralnorm_linear_leakyrelu02_spectralnorm_linear",
                "patchgan_initialization": "fresh_baseline_optical_head_sn_retained_zero_sar_columns"}

    def _model_metadata(self):
        result = {**super()._model_metadata(), "architecture_revision": "final_curriculum_pit_v1",
                "objective": "pit_x0_fm_repa_multilayer_perceptual_sar_conditional_dino_gan",
                "output_head": "pit", "pit_config": copy.deepcopy(self._pit_config),
                "initialization": "released_reflow_backbone_fresh_pixel_adapters_and_pit_head"}
        if self._repa_alignment is not None:
            result.update(
                objective="pit_x0_fm_irepa_multilayer_perceptual_sar_conditional_dino_gan",
                repa_alignment=copy.deepcopy(self._repa_alignment),
            )
        return result

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        metadata = super()._validate_checkpoint_metadata(checkpoint_path, for_resume=for_resume)
        if metadata.get("repa_alignment") != self._repa_alignment:
            raise ValueError("Checkpoint REPA/iREPA alignment settings differ")
        saved = metadata.get("reflow_backbone_config", {}).get("pixel_pit")
        current = self.accelerator.unwrap_model(self.model).backbone_config()["pixel_pit"]
        if saved != current or metadata.get("output_head") != "pit":
            raise ValueError("Checkpoint PiT head architecture differs")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not (self._initial_sar_conversion or self._initial_full_conversion):
            return super()._load_resume_state(checkpoint_path, state, topology_transition)
        if topology_transition is not None:
            raise ValueError("Preserve process count, batch and accumulation on PiT resume")
        path = Path(checkpoint_path)
        scheduler = torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
        saved_optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True)
        old_groups = saved_optimizer["param_groups"]
        if (len(scheduler["base_lrs"]) != len(old_groups)
                or scheduler["lr_lambdas"] != [None] * len(old_groups)
                or [group["lr"] for group in old_groups] != scheduler["_last_lr"]):
            raise ValueError("Source optimizer and PiT scheduler groups or rates differ")
        model = self.accelerator.unwrap_model(self.model)
        bases = [group["lr"] for group in self._optimizer_parameter_groups()]
        start, end = GAN_COSINE_WINDOWS[self._pit_source_phase]
        old_factor = cosine_factor(state["global_step"], start, end, PIT_GAN_COSINE["min_ratio"])
        if any(not math.isclose(rate, base * old_factor, rel_tol=1e-12, abs_tol=0.)
               for rate, base in zip(scheduler["_last_lr"], scheduler["base_lrs"])):
            raise ValueError("Source rates disagree with the saved PiT cosine phase")
        if self._initial_sar_conversion:
            model.load_stage3_state_dict(load_file(str(path / "model.safetensors"), device="cpu"))
            self.optimizer_migration = migrate_stage3_optimizer(
                saved_optimizer, self.optimizer, model, source_repa=self.args.repa_loss_weight > 0)
        else:
            load_model(model, str(path / "model.safetensors"), strict=True, device="cpu")
            if scheduler["base_lrs"] != bases[:len(old_groups)]:
                raise ValueError("Full phase must preserve trained generator base rates")
            rebased = {**saved_optimizer, "param_groups": [
                {**group, "lr": base, "initial_lr": base}
                for group, base in zip(old_groups, bases)]}
            self.optimizer.load_state_dict(migrate_eo_unfreeze_optimizer(
                rebased, self.optimizer.state_dict(), self.optimizer.param_groups))
            self.optimizer_migration = {
                "policy": "preserve_sar_shared_pit_adam_append_eo_groups",
                "source_checkpoint": str(path.resolve()), "source_global_step": 90000,
                "retained_groups": [group["name"] for group in self.optimizer.param_groups[:-2]],
                "fresh_groups": [group["name"] for group in self.optimizer.param_groups[-2:]],
            }
        load_model(self.accelerator.unwrap_model(self.discriminator),
                   str(path / "model_1.safetensors"), strict=True, device="cpu")
        saved_d = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True)
        if [group["lr"] for group in saved_d["param_groups"]] != [
                base * old_factor for base in scheduler["cosine_discriminator_base_lrs"]]:
            raise ValueError("Source D rates disagree with the saved PiT cosine phase")
        self.discriminator_optimizer.load_state_dict(saved_d)
        scheduler.update(base_lrs=bases, _last_lr=[base * old_factor for base in bases],
                         lr_lambdas=[None] * len(bases))
        self.lr_scheduler.load_state_dict(scheduler)
        self._best_dists_by_stage = copy.deepcopy(state.get("best_dists_by_stage", {}))
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state.get("num_processes", 1))

    @property
    def patchgan_summary(self):
        return ("\nPiT RGB head; SAR-conditioned frozen DINO GAN: G coefficient .05, D coefficient 1. "
                "G/D cosine 5e-5->5e-6 over EO40-60k, SAR80-90k, full90-150k; no reset at100k.")


class PiTEOTrainer(PiTCurriculumMixin, FinalEOTrainer):
    pass


class PiTSARTrainer(PiTCurriculumMixin, FinalSARTrainer):
    pass


class PiTFullTrainer(PiTCurriculumMixin, FinalFullTrainer):
    pass
