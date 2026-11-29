"""PixRestore-style spectral-normalized heads on the existing frozen DINO features.

Loss functions return unweighted sums over feature layers. Generator and
discriminator coefficients belong to the trainer, not this module. Migration
retains the learned legacy head tensors and every corresponding Adam slot.
"""
from __future__ import annotations

import copy
import math
from collections import OrderedDict
from collections.abc import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from reflow_dino_gan import DEFAULT_LAYER_INDICES, DinoMultiLayerDiscriminator


REAL_TARGET = .8
GENERATOR_TARGET = .8
FAKE_TARGET = 0.
SN_POWER_ITERATIONS = 1
SN_EPS = 1e-12
SN_INIT_POWER_ITERATIONS = 256
SN_INIT_SEED = 154000


class PixRestoreDinoMultiLayerDiscriminator(DinoMultiLayerDiscriminator):
    """Frozen-feature heads: LayerNorm, SN Linear, LeakyReLU(.2), SN Linear.

The inherited forward returns raw ``[B,L,N]`` logits. Spectral normalization
updates its buffers in train mode, including when head parameters are frozen
for a generator objective. The trainer controls this buffer-update policy.
    """

    def __init__(self, feature_dim: int = 1024, layer_indices=DEFAULT_LAYER_INDICES,
                 hidden_dim: int = 512):
        super().__init__(feature_dim, layer_indices, hidden_dim)
        for head in self.heads:
            head[1] = nn.utils.spectral_norm(head[1], n_power_iterations=SN_POWER_ITERATIONS, eps=SN_EPS)
            head[2] = nn.LeakyReLU(negative_slope=.2, inplace=False)
            head[3] = nn.utils.spectral_norm(head[3], n_power_iterations=SN_POWER_ITERATIONS, eps=SN_EPS)
        self.metadata.update({
            "type": "dinov3_pixrestore_multi_layer_discriminator_heads",
            "classifier": "independent_per_layer_layernorm_spectralnorm_linear_leakyrelu02_spectralnorm_linear",
            "spectral_norm": "torch.nn.utils.spectral_norm_both_linear_weights",
            "spectral_norm_power_iterations": SN_POWER_ITERATIONS,
            "spectral_norm_eps": SN_EPS,
            "negative_slope": .2,
        })


def _validated_logits(logits: Tensor) -> Tensor:
    if not isinstance(logits, Tensor) or not torch.is_floating_point(logits):
        raise TypeError("PixRestore losses require floating-point logits")
    if logits.ndim != 3 or any(size < 1 for size in logits.shape):
        raise ValueError("PixRestore logits must have nonempty [B,L,N] shape")
    # Keep BCE stable under mixed precision without losing float64 test precision.
    return logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits


def _patch_bce(logits: Tensor, target: float) -> Tensor:
    logits = _validated_logits(logits)
    return F.binary_cross_entropy_with_logits(
        logits, torch.full_like(logits, target), reduction="none",
    )


def _layer_sum_bce(logits: Tensor, target: float) -> Tensor:
    return _patch_bce(logits, target).mean(dim=(0, 2)).sum()


def pixrestore_generator_loss(logits: Tensor) -> Tensor:
    """Mean over examples/patches, SUM over layers, real target 0.8."""
    return _layer_sum_bce(logits, GENERATOR_TARGET)


def pixrestore_generator_loss_per_sample(logits: Tensor) -> Tensor:
    """Return one BCE per example, averaging patches and summing layers."""
    return _patch_bce(logits, GENERATOR_TARGET).mean(dim=2).sum(dim=1)


def pixrestore_discriminator_loss(real: Tensor, fake: Tensor) -> Tensor:
    """SUM layer means of real-target-0.8 plus fake-target-0 BCE; no half factor."""
    real, fake = _validated_logits(real), _validated_logits(fake)
    if real.shape[1] != fake.shape[1] or real.device != fake.device:
        raise ValueError("Real/fake logits must share their layer count and device")
    return _layer_sum_bce(real, REAL_TARGET) + _layer_sum_bce(fake, FAKE_TARGET)


def discriminator_parameter_name_map(discriminator) -> dict[str, str]:
    """Legacy parameter names in original order, mapped to native SN names.

PyTorch spectral_norm registers Linear.bias before Linear.weight_orig. The
legacy optimizer stored Linear.weight before Linear.bias; positional loading
would therefore attach its moments to the wrong tensors.
    """
    if not isinstance(discriminator, PixRestoreDinoMultiLayerDiscriminator):
        raise TypeError("Migration requires a PixRestoreDinoMultiLayerDiscriminator")
    mapping = {}
    for index in range(len(discriminator.heads)):
        for block in (0, 1, 3):
            for kind in ("weight", "bias"):
                old = f"heads.{index}.{block}.{kind}"
                mapping[old] = old + "_orig" if block in (1, 3) and kind == "weight" else old
    current = dict(discriminator.named_parameters())
    if set(current) != set(mapping.values()) or not all(p.requires_grad for p in current.values()):
        raise ValueError("Discriminator topology/trainability differs from the legacy migration contract")
    return mapping


def _deterministic_spectral_vectors(weight: Tensor, *, seed: int) -> tuple[Tensor, Tensor]:
    """Initialize accurate u/v on CPU without altering any global RNG stream."""
    matrix = weight.detach().to(device="cpu", dtype=torch.float64)
    if matrix.ndim != 2 or not torch.isfinite(matrix).all() or not matrix.abs().max() > 0:
        raise ValueError("Spectral normalization requires a finite, nonzero 2D weight")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    v = F.normalize(torch.randn(matrix.shape[1], generator=generator, dtype=torch.float64), dim=0)
    for _ in range(SN_INIT_POWER_ITERATIONS):
        product = torch.mv(matrix, v)
        if product.norm() == 0:
            # A deliberately constructed matrix can annihilate the initial
            # vector. Its largest nonzero column provides a deterministic retry.
            v.zero_()
            v[matrix.square().sum(dim=0).argmax()] = 1.
            product = torch.mv(matrix, v)
        u = F.normalize(product, dim=0, eps=SN_EPS)
        v = F.normalize(torch.mv(matrix.t(), u), dim=0, eps=SN_EPS)
    u = F.normalize(torch.mv(matrix, v), dim=0, eps=SN_EPS)
    sigma = torch.dot(u, torch.mv(matrix, v))
    if not torch.isfinite(sigma) or sigma <= 0:
        raise ValueError("Deterministic spectral initialization produced an invalid norm")
    return u.to(dtype=weight.dtype), v.to(dtype=weight.dtype)


def migrate_discriminator_state(model, saved_state: Mapping[str, Tensor]):
    """Return a native state dict; do not mutate the model, source, or RNG.

All LayerNorm/Linear values are copied exactly. Only the SN u/v buffers are
new: deterministic 256-step FP64 CPU power iteration starts from a local
fixed-seed generator. A native checkpoint must use normal state loading.
    """
    names = discriminator_parameter_name_map(model)
    if not isinstance(saved_state, Mapping) or set(saved_state) != set(names):
        raise ValueError("Expected the complete legacy DINO head state, without native SN buffers")
    template = model.state_dict()
    migrated = OrderedDict()
    for old_name, new_name in names.items():
        value = saved_state[old_name]
        if (not isinstance(value, Tensor) or not torch.is_floating_point(value)
                or value.shape != template[new_name].shape or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid legacy discriminator tensor {old_name}")
        migrated[new_name] = value.detach().clone()
    for index in range(len(model.heads)):
        for block in (1, 3):
            prefix = f"heads.{index}.{block}"
            u, v = _deterministic_spectral_vectors(
                saved_state[f"{prefix}.weight"], seed=SN_INIT_SEED + 2 * index + (block == 3),
            )
            migrated[f"{prefix}.weight_u"] = u
            migrated[f"{prefix}.weight_v"] = v
    if set(migrated) != set(template):
        raise ValueError("Migrated discriminator state does not match the destination topology")
    # Retain PyTorch's state_dict version metadata for legacy spectral_norm hooks.
    migrated._metadata = copy.deepcopy(getattr(template, "_metadata", {}))
    return migrated


def _validate_adam_slot(slot, parameter: Tensor, name: str):
    if not isinstance(slot, Mapping) or not {"step", "exp_avg", "exp_avg_sq"} <= set(slot):
        raise ValueError(f"Missing trained Adam state for {name}")
    if set(slot) - {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}:
        raise ValueError(f"Unsupported Adam state fields for {name}")
    step = slot["step"]
    if isinstance(step, Tensor):
        if step.numel() != 1 or not torch.isfinite(step).all() or step.item() < 0:
            raise ValueError(f"Invalid Adam step for {name}")
    elif isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step < 0:
        raise ValueError(f"Invalid Adam step for {name}")
    for field in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
        if field not in slot:
            continue
        value = slot[field]
        if (not isinstance(value, Tensor) or value.shape != parameter.shape
                or not torch.is_floating_point(value) or not torch.isfinite(value).all()):
            raise ValueError(f"Invalid Adam {field} for {name}")


def migrate_discriminator_optimizer(saved_optimizer, discriminator):
    """Remap legacy Adam IDs by parameter name, preserving histories and options.

Legacy unnamed groups have the documented LayerNorm/Linear registration
order. If param_names are available, use them directly and validate the exact
legacy name set. The returned group records names in native SN order.
    """
    names = discriminator_parameter_name_map(discriminator)
    if not isinstance(saved_optimizer, Mapping):
        raise ValueError("Expected a saved discriminator optimizer state dict")
    groups, slots = saved_optimizer.get("param_groups"), saved_optimizer.get("state")
    if (not isinstance(groups, list) or len(groups) != 1 or not isinstance(groups[0], Mapping)
            or groups[0].get("name") != "dino_gan_heads" or not isinstance(slots, Mapping)):
        raise ValueError("Expected the single trained dino_gan_heads Adam group")
    group = groups[0]
    old_ids = group.get("params")
    old_names = group.get("param_names", list(names))
    if (not isinstance(old_ids, (list, tuple)) or any(type(key) is not int for key in old_ids)
            or len(old_ids) != len(names) or len(set(old_ids)) != len(old_ids)
            or not isinstance(old_names, (list, tuple)) or len(old_names) != len(names)
            or len(set(old_names)) != len(old_names) or set(old_names) != set(names)
            or set(slots) != set(old_ids)):
        raise ValueError("Legacy discriminator optimizer parameter names/IDs/states are inconsistent")
    for field, strictly_positive in (("lr", True), ("weight_decay", False)):
        value = group.get(field)
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or (value <= 0 if strictly_positive else value < 0)):
            raise ValueError(f"Invalid discriminator optimizer {field}")
    old_id_by_native_name = {names[name]: key for name, key in zip(old_names, old_ids)}
    current = dict(discriminator.named_parameters())
    migrated_slots = {}
    for new_id, (name, parameter) in enumerate(current.items()):
        slot = slots[old_id_by_native_name[name]]
        _validate_adam_slot(slot, parameter, name)
        migrated_slots[new_id] = copy.deepcopy(slot)
    migrated_group = copy.deepcopy(group)
    migrated_group.update(params=list(range(len(current))), param_names=list(current))
    return {
        **{key: copy.deepcopy(value) for key, value in saved_optimizer.items()
           if key not in ("param_groups", "state")},
        "param_groups": [migrated_group],
        "state": migrated_slots,
    }


__all__ = [
    "PixRestoreDinoMultiLayerDiscriminator", "pixrestore_generator_loss", "pixrestore_discriminator_loss",
    "pixrestore_generator_loss_per_sample",
    "discriminator_parameter_name_map", "migrate_discriminator_state", "migrate_discriminator_optimizer",
]
