"""Resume a one-step SAR student while opening its previously frozen EO path."""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_model

from reflow_pixel_train import ReFlowPixelTrainer, MODEL_CONFIG_NAME, TRAINING_STATE_NAME
from reflow_sar_nokd_model import NO_KD_POLICY
from reflow_sar_nokd_one_step_train import ReFlowSARNoKDOneStepTrainer
from reflow_sar_nokd_one_step_full_model import (
    ReFlowSARNoKDOneStepFullStudent, FULL_NO_KD_POLICY, OLD_GROUP_NAMES, EO_GROUP_NAMES,
)
from reflow_sar_distill_distributed import restore_sar_distill_rng
from reflow_sar_distill_full_student import _groups, _validate_adam_slots


def migrate_eo_unfreeze_optimizer(saved, current, live_groups):
    """Append the two EO groups without resetting any old parameter's Adam.

    Share loaded moment tensors read-only until optimizer.load_state_dict moves
    them to the live device; avoid duplicating the multi-GB source in memory.
    New EO slots stay absent until their first real optimizer update.
    """
    names = (*OLD_GROUP_NAMES, *EO_GROUP_NAMES)
    old_groups, old_slots = _groups(saved, OLD_GROUP_NAMES, "Saved")
    new_groups, new_slots = _groups(current, names, "Current")
    if new_slots or len(live_groups) != len(names):
        raise ValueError("EO unfreeze requires a fresh seven-group destination optimizer")
    ids = []
    for group, serialized, name in zip(live_groups, new_groups, names):
        if group.get("name") != name or len(group["params"]) != len(serialized["params"]):
            raise ValueError(f"Live optimizer layout differs for {name}")
        ids.extend(id(p) for p in group["params"])
    if len(ids) != len(set(ids)):
        raise ValueError("Full optimizer contains duplicated live parameters")
    groups, slots = [], {}
    for old, new, live, name in zip(old_groups, new_groups, live_groups, OLD_GROUP_NAMES):
        if len(old["params"]) != len(new["params"]):
            raise ValueError(f"Saved parameter count differs for {name}")
        if old.get("param_names") != new.get("param_names"):
            raise ValueError(f"Saved parameter names differ for {name}")
        if old.get("lr") != live.get("lr") or old.get("weight_decay") != live.get("weight_decay"):
            raise ValueError(f"Preserve learning rate and weight decay for {name}")
        group = copy.deepcopy(old)
        group["params"] = list(new["params"])
        groups.append(group)
        for old_id, new_id, parameter in zip(old["params"], new["params"], live["params"]):
            if old_id not in old_slots:
                raise ValueError(f"Missing saved Adam state for {name}/{old_id}")
            _validate_adam_slots(old_slots[old_id], parameter, name=f"{name}/{old_id}")
            slots[new_id] = dict(old_slots[old_id])
    groups.extend(copy.deepcopy(new_groups[len(OLD_GROUP_NAMES):]))
    return {**current, "param_groups": groups, "state": slots}


def expand_eo_unfreeze_scheduler(saved, current_lrs, step):
    old_count, new_count = len(OLD_GROUP_NAMES), len(OLD_GROUP_NAMES) + len(EO_GROUP_NAMES)
    if type(step) is not int or step < 0 or saved.get("last_epoch") != step:
        raise ValueError("Saved scheduler counter must match the source checkpoint")
    if saved.get("_step_count") != step + 1:
        raise ValueError("Saved scheduler update count differs from the source checkpoint")
    if len(current_lrs) != new_count or any(not math.isfinite(lr) or lr <= 0 for lr in current_lrs):
        raise ValueError("Full one-step scheduler requires seven positive finite learning rates")
    for key in ("base_lrs", "_last_lr"):
        if saved.get(key) != list(current_lrs[:old_count]):
            raise ValueError(f"Preserve the saved constant scheduler {key}")
    if saved.get("lr_lambdas") != [None] * old_count:
        raise ValueError("EO unfreeze requires the saved stateless constant LambdaLR")
    expanded = copy.deepcopy(saved)
    expanded.update(base_lrs=list(current_lrs), _last_lr=list(current_lrs), lr_lambdas=[None] * new_count)
    return expanded


class ReFlowSARNoKDOneStepFullTrainer(ReFlowSARNoKDOneStepTrainer):
    MODEL_CLASS = ReFlowSARNoKDOneStepFullStudent

    def __init__(self, args, data_loader):
        checkpoint = args.resume_from_checkpoint if args.phase == "train" else args.checkpoint
        if not checkpoint:
            raise ValueError("Full one-step continuation requires a saved native one-step checkpoint")
        path = Path(checkpoint).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        self._full_one_step_marker = copy.deepcopy(metadata.get("sar_nokd_one_step_full"))
        self._initial_eo_unfreeze = self._full_one_step_marker is None
        self.eo_unfreeze_optimizer_migration = copy.deepcopy(metadata.get("eo_unfreeze_optimizer_migration"))
        if self._initial_eo_unfreeze:
            if args.phase != "train":
                raise ValueError("Full one-step inference requires an already converted full checkpoint")
            state = json.loads((path / TRAINING_STATE_NAME).read_text())
            self._full_one_step_marker = {
                "format_version": 1,
                "source_global_step": state["global_step"],
                "source_checkpoint": str(path),
                "source_optimizer_group_policy": NO_KD_POLICY,
                "target_optimizer_group_policy": FULL_NO_KD_POLICY,
            }
        super().__init__(args, data_loader)

    def _training_recipe(self):
        recipe = super()._training_recipe()
        recipe.update(freeze_eo_branch=False, sar_optimizer_group_policy=FULL_NO_KD_POLICY,
                      sar_nokd_one_step_full=True)
        return recipe

    def _model_metadata(self):
        metadata = super()._model_metadata()
        policy = self.accelerator.unwrap_model(self.model).backbone_config()
        metadata.update(
            architecture_revision="raw_sar_one_step_full_trainable_no_kd_v1",
            freeze_eo_branch=False, sar_optimizer_group_policy=FULL_NO_KD_POLICY,
            trainable_components=copy.deepcopy(policy["trainable_components"]),
            frozen_components=copy.deepcopy(policy["frozen_components"]),
            sar_nokd_one_step_full=copy.deepcopy(self._full_one_step_marker),
            eo_unfreeze_optimizer_migration=copy.deepcopy(self.eo_unfreeze_optimizer_migration),
        )
        return metadata

    def _validate_checkpoint_metadata(self, checkpoint_path, *, for_resume=False):
        from reflow_sar_nokd_one_step_full_launch import validate_checkpoint_metadata, is_full_metadata

        path = Path(checkpoint_path).expanduser().resolve()
        metadata = json.loads((path / MODEL_CONFIG_NAME).read_text())
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        saved = copy.deepcopy(metadata.get("reflow_backbone_config"))
        current = copy.deepcopy(self.accelerator.unwrap_model(self.model).backbone_config())
        if self._initial_eo_unfreeze:
            # No tensor shape or topology changes. Only these policy fields may
            # differ during the explicit initial optimizer-group expansion.
            for key in ("student_trainability", "training_policy", "sar_optimizer_group_policy",
                        "trainable_components", "frozen_components"):
                saved.pop(key, None)
                current.pop(key, None)
        if saved != current:
            raise ValueError("Full one-step generator architecture differs from the saved checkpoint")
        if for_resume:
            state = json.loads((path / TRAINING_STATE_NAME).read_text())
            validate_checkpoint_metadata(self.args, metadata, state)
            expected = self._model_metadata()
            for key in ("training_input_contract", "configured_test_input_contract", "pixelgen_teacher_provenance"):
                if metadata.get(key) != expected.get(key):
                    raise ValueError(f"Preserve saved full one-step {key}")
        elif not is_full_metadata(metadata):
            raise ValueError("Full one-step inference requires a saved full-training checkpoint")
        return metadata

    def _load_resume_state(self, checkpoint_path, state, topology_transition):
        if not self._initial_eo_unfreeze:
            super()._load_resume_state(checkpoint_path, state, topology_transition)
            return
        path = Path(checkpoint_path)
        model = self.accelerator.unwrap_model(self.model)
        saved_optimizer = torch.load(path / "optimizer.bin", map_location="cpu", weights_only=True, mmap=True)
        optimizer = migrate_eo_unfreeze_optimizer(saved_optimizer, self.optimizer.state_dict(), self.optimizer.param_groups)
        scheduler = expand_eo_unfreeze_scheduler(
            torch.load(path / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True, mmap=True),
            [group["lr"] for group in self.optimizer.param_groups], int(state["global_step"]),
        )
        if self.discriminator is None or self.discriminator_optimizer is None:
            raise ValueError("Full one-step continuation requires the saved trained discriminator")
        d_state = torch.load(path / "optimizer_1.bin", map_location="cpu", weights_only=True, mmap=True)
        d_groups, d_slots = _groups(d_state, ("patchgan_conv_classifier", "patchgan_conditional_backbone"), "Discriminator")
        for saved, live in zip(d_groups, self.discriminator_optimizer.param_groups):
            if saved["name"] != live["name"] or len(saved["params"]) != len(live["params"]):
                raise ValueError("Discriminator optimizer layout changed")
            if saved["lr"] != live["lr"] or saved["weight_decay"] != live["weight_decay"]:
                raise ValueError("Preserve discriminator learning rate and weight decay")
            for index, parameter in zip(saved["params"], live["params"]):
                _validate_adam_slots(d_slots.get(index), parameter, name=f"discriminator/{index}")
        load_model(model, str(path / "model.safetensors"), strict=True, device="cpu")
        load_model(self.accelerator.unwrap_model(self.discriminator), str(path / "model_1.safetensors"), strict=True, device="cpu")
        self.optimizer.load_state_dict(optimizer)
        self.discriminator_optimizer.load_state_dict(d_state)
        self.lr_scheduler.load_state_dict(scheduler)
        names = {id(p): name for name, p in model.named_parameters()}
        self.eo_unfreeze_optimizer_migration = {
            "policy": "retain_five_groups_append_fresh_eo_adam_v1",
            "retained_groups": list(OLD_GROUP_NAMES), "fresh_groups": list(EO_GROUP_NAMES),
            "fresh_parameter_names": [names[id(p)] for group in self.optimizer.param_groups[-2:] for p in group["params"]],
        }
        restore_sar_distill_rng(path, self.accelerator, source_num_processes=state["num_processes"])

    def _resume(self, checkpoint_path):
        ReFlowPixelTrainer._resume(self, checkpoint_path)
        self.accelerator.print(
            f"Full one-step no-KD resume {self.resume_global_step}->{self.args.num_iter}: "
            "SAR and EO inputs/towers, shared backbone, time/AdaLN/RGB and REPA train; "
            "retain G/D weights and existing Adam history; all LR constant 5e-5; "
            "t=0, original objectives and SAR dropout retained; validation Euler 1-step CFG=1."
        )

    def _set_training_mode(self):
        # Avoid the adaptation trainer's EO eval override. Feature teachers
        # remain frozen/eval in this base method.
        ReFlowPixelTrainer._set_training_mode(self)

    def _training_extra_log_scalars(self, global_step):
        return {**super()._training_extra_log_scalars(global_step),
                "train/eo_branch_trainable": 1,
                "train/eo_unfreeze_update": global_step - self._full_one_step_marker["source_global_step"]}

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        active = sum(p.numel() for p in model.parameters() if p.requires_grad)
        return (f"Full one-step no-KD generator {active / 1e6:.2f}M trainable; "
                "SAR/EO inputs and towers, shared/time/AdaLN/RGB/REPA train; "
                "no SAR VAE or KD teacher" + self.patchgan_summary)
