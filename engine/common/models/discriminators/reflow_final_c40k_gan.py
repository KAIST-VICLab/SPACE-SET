"""SAR-conditioned continuation of the trained PixRestore DINO discriminator.

The trainer extracts EO and SAR with the SAME frozen DINO teacher, separately.
Only these heads are trainable. EO checkpoints expand the first linear map as
``[W_eo, 0]`` so their learned discriminator is preserved at conversion. Losses
remain BCE with real/G target .8 and fake target 0, SUMMED across DINO layers.
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Mapping

import torch
from torch import Tensor, nn

from reflow_dino_gan import DEFAULT_LAYER_INDICES
from reflow_dino_gan_pixrestore import (
    PixRestoreDinoMultiLayerDiscriminator, SN_EPS, SN_POWER_ITERATIONS,
    _validate_adam_slot, pixrestore_discriminator_loss, pixrestore_generator_loss,
)


CONDITIONAL_GAN_TYPE = "dinov3_pixrestore_sar_conditional_multi_layer_discriminator_heads"


class SARConditionalPixRestoreDiscriminator(PixRestoreDinoMultiLayerDiscriminator):
    """Separate LN(EO)/LN(SAR), concat, SN Linear, LeakyReLU(.2), SN Linear.

    ``forward(eo_features, sar_features)`` accepts matching [B,L,N,C] tensors
    and returns [B,L,N] logits. The module neither owns nor trains a teacher.
    Native checkpoints use ordinary ``load_state_dict``. To convert an EO-only
    checkpoint, use ``load_state_dict(model.migrate_eo_state(saved_state))``.
    """

    def __init__(self, feature_dim: int = 1024, layer_indices=DEFAULT_LAYER_INDICES,
                 hidden_dim: int = 512):
        super().__init__(feature_dim, layer_indices, hidden_dim)
        for head in self.heads:
            head[1] = nn.utils.spectral_norm(
                nn.Linear(2 * self.feature_dim, self.hidden_dim),
                n_power_iterations=SN_POWER_ITERATIONS, eps=SN_EPS,
            )
        self.sar_norms = nn.ModuleList([
            nn.LayerNorm(self.feature_dim) for _ in self.layer_indices
        ])
        self.metadata.update({
            "type": CONDITIONAL_GAN_TYPE,
            "classifier": "independent_per_layer_separate_eo_sar_layernorm_concat_spectralnorm_linear_leakyrelu02_spectralnorm_linear",
            "input": "paired_eo_and_sar_frozen_dino_patch_features_B_L_N_C",
            "conditioning": "paired_sar_same_frozen_dino_teacher_separate_forward",
            "concatenation_order": ["eo", "sar"],
            "first_linear_input_dim": 2 * self.feature_dim,
            "eo_migration": "copy_eo_weights_adam_and_spectral_vectors_zero_pad_sar_columns",
            "sar_normalization": "independent_trainable_layernorm_identity_initialization",
            "loss_layer_reduction": "sum",
        })

    def forward(self, eo_features: Tensor, sar_features: Tensor):
        for name, features in (("EO", eo_features), ("SAR", sar_features)):
            if not isinstance(features, Tensor) or not torch.is_floating_point(features):
                raise TypeError(f"{name} DINO features must be a floating-point Tensor")
            if (features.ndim != 4 or features.shape[0] < 1 or features.shape[2] < 1
                    or features.shape[1] != len(self.layer_indices)
                    or features.shape[3] != self.feature_dim):
                raise ValueError(f"{name} features require [B,{len(self.layer_indices)},N,{self.feature_dim}] shape")
        if eo_features.shape != sar_features.shape or eo_features.device != sar_features.device:
            raise ValueError("EO and SAR feature shape/device must match for patch-wise conditioning")
        logits = []
        for index, (head, sar_norm) in enumerate(zip(self.heads, self.sar_norms)):
            dtype = next(head.parameters()).dtype
            eo = head[0](eo_features[:, index].to(dtype=dtype))
            sar = sar_norm(sar_features[:, index].to(dtype=dtype))
            fused = torch.cat((eo, sar), dim=-1)
            logits.append(head[3](head[2](head[1](fused))).squeeze(-1))
        return torch.stack(logits, dim=1)

    def classifier_parameters(self):
        return self.parameters()

    def optimizer_parameter_groups(self, learning_rate: float = 5e-5, weight_decay: float = 0.):
        for name, value, positive in (("learning rate", learning_rate, True),
                                      ("weight decay", weight_decay, False)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
                raise ValueError(f"Discriminator {name} must be finite and {'positive' if positive else 'nonnegative'}")
        named = [(name, parameter) for name, parameter in self.named_parameters() if parameter.requires_grad]
        if not named:
            raise ValueError("Discriminator optimizer requires trainable heads")
        return [{"name": "dino_gan_heads", "params": [parameter for _, parameter in named],
                 "param_names": [name for name, _ in named],
                 "lr": float(learning_rate), "weight_decay": float(weight_decay)}]

    def _eo_parameter_names(self):
        # Native torch.nn.utils.spectral_norm registration puts bias before
        # weight_orig. Never reuse the legacy, non-SN Linear weight/bias order.
        return [name for name, _ in self.named_parameters() if name.startswith("heads.")]

    def migrate_eo_state(self, source_state, *, source_metadata=None):
        """Return a complete conditional state dict without mutating inputs/model.

        Optional source metadata is validated when supplied. First weight and
        its right spectral vector receive zero SAR columns/elements; all other
        EO tensors and spectral buffers retain their values. SAR LayerNorm is
        explicitly identity even if this destination model was already trained.
        """
        if source_metadata is not None:
            if not isinstance(source_metadata, Mapping):
                raise ValueError("EO discriminator metadata must be a mapping")
            expected = {
                "type": "dinov3_pixrestore_multi_layer_discriminator_heads",
                "feature_dim": self.feature_dim,
                "hidden_dim": self.hidden_dim,
                "layer_indices": list(self.layer_indices),
            }
            if any(source_metadata.get(key) != value for key, value in expected.items()):
                raise ValueError("EO discriminator metadata differs from the migration contract")
        template = self.state_dict()
        expected_names = {name for name in template if name.startswith("heads.")}
        if not isinstance(source_state, Mapping) or set(source_state) != expected_names:
            raise ValueError("Expected a complete native spectral-normalized EO-only discriminator state")
        result = OrderedDict()
        for name, target in template.items():
            if name.startswith("sar_norms."):
                result[name] = torch.ones_like(target) if name.endswith(".weight") else torch.zeros_like(target)
                continue
            value = source_state[name]
            shape = list(target.shape)
            expands = name.endswith(".1.weight_orig") or name.endswith(".1.weight_v")
            if expands:
                shape[-1] = self.feature_dim
            if (not isinstance(value, Tensor) or not torch.is_floating_point(value)
                    or list(value.shape) != shape or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid EO discriminator state tensor {name}")
            result[name] = (torch.cat((value.detach(), torch.zeros_like(value)), dim=-1)
                            if expands else value.detach().clone())
        result._metadata = copy.deepcopy(getattr(template, "_metadata", {}))
        return result


def migrate_eo_optimizer(source_state, destination_optimizer, discriminator):
    """Return Adam/AdamW state for ``destination_optimizer.load_state_dict``.

    Requires exactly one dino_gan_heads group in the canonical model parameter
    order. Named source groups are mapped by name; unnamed groups use the
    documented native spectral_norm registration order. An entirely empty
    source state (the 40k pre-GAN checkpoint) is valid. Trained source slots
    must cover every EO head parameter. New SAR LayerNorm has no Adam history;
    SAR columns of first-layer moments are zero, with the original Adam step.
    No argument is modified, and source optimizer hyperparameters are retained.
    """
    if not isinstance(discriminator, SARConditionalPixRestoreDiscriminator):
        raise TypeError("Optimizer migration requires SARConditionalPixRestoreDiscriminator")
    if not isinstance(destination_optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise TypeError("Destination optimizer must be Adam or AdamW")
    if not isinstance(source_state, Mapping):
        raise ValueError("Source optimizer state must be a mapping")
    groups, slots = source_state.get("param_groups"), source_state.get("state")
    if (not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], Mapping)
            or groups[0].get("name") != "dino_gan_heads" or not isinstance(slots, Mapping)):
        raise ValueError("Expected exactly one dino_gan_heads Adam group")
    source_group = groups[0]
    eo_names = discriminator._eo_parameter_names()
    old_ids = source_group.get("params")
    old_names = source_group.get("param_names", eo_names)
    if (not isinstance(old_ids, (list, tuple)) or len(old_ids) != len(eo_names)
            or any(type(key) is not int for key in old_ids) or len(set(old_ids)) != len(old_ids)
            or not isinstance(old_names, (list, tuple)) or len(old_names) != len(eo_names)
            or any(not isinstance(name, str) for name in old_names)
            or len(set(old_names)) != len(old_names) or set(old_names) != set(eo_names)
            or (slots and set(slots) != set(old_ids))):
        raise ValueError("EO Adam parameter names/IDs/states do not match native SN heads")
    for field, positive in (("lr", True), ("weight_decay", False)):
        value = source_group.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or (value <= 0 if positive else value < 0)):
            raise ValueError(f"Invalid EO Adam {field}")
    named_parameters = dict(discriminator.named_parameters())
    destination_groups = destination_optimizer.param_groups
    if (len(destination_groups) != 1 or destination_groups[0].get("name") != "dino_gan_heads"
            or [id(parameter) for parameter in destination_groups[0]["params"]]
            != [id(parameter) for parameter in named_parameters.values()]
            or any(not parameter.requires_grad for parameter in named_parameters.values())):
        raise ValueError("Destination Adam must contain every conditional head parameter in native order")
    destination_names = destination_groups[0].get("param_names", list(named_parameters))
    if list(destination_names) != list(named_parameters):
        raise ValueError("Destination Adam parameter names do not match its parameter order")
    old_id_by_name = dict(zip(old_names, old_ids))
    migrated_slots = {}
    if slots:
        for new_id, (name, parameter) in enumerate(named_parameters.items()):
            if name not in old_id_by_name:
                continue
            slot = slots[old_id_by_name[name]]
            expands = name.endswith(".1.weight_orig")
            old_parameter = parameter[:, :discriminator.feature_dim] if expands else parameter
            _validate_adam_slot(slot, old_parameter, name)
            migrated_slot = copy.deepcopy(slot)
            if expands:
                for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    if field in migrated_slot:
                        value = migrated_slot[field]
                        migrated_slot[field] = torch.cat((value, torch.zeros_like(value)), dim=-1)
            migrated_slots[new_id] = migrated_slot
    migrated_group = copy.deepcopy(source_group)
    migrated_group.update(params=list(range(len(named_parameters))), param_names=list(named_parameters))
    return {**{key: copy.deepcopy(value) for key, value in source_state.items()
               if key not in ("state", "param_groups")},
            "state": migrated_slots, "param_groups": [migrated_group]}


__all__ = ["SARConditionalPixRestoreDiscriminator", "migrate_eo_optimizer",
           "pixrestore_generator_loss", "pixrestore_discriminator_loss", "CONDITIONAL_GAN_TYPE"]
