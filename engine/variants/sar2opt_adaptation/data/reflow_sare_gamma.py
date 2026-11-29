"""Fixed-probability GeoSET display-domain Gamma perturbation for Phase B.

Only the display operator and its Gamma looks are borrowed from GeoSET. The
constant 0.5 application probability and uniform selection of looks are this
experiment's explicit choices. No observed-energy rescaling is performed.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


GEOSET_GAMMA_VARIANT = "geoset_display_gamma_fixed_probability_v1"
GEOSET_GAMMA_L816_VARIANT = "geoset_display_gamma_l816_fixed_probability_v1"
GEOSET_GAMMA_L16_L8_VARIANT = "geoset_display_gamma_l16_l8_fixed_probability_v1"
GEOSET_GAMMA_VARIANTS = (GEOSET_GAMMA_VARIANT, GEOSET_GAMMA_L816_VARIANT,
                         GEOSET_GAMMA_L16_L8_VARIANT)
GEOSET_GAMMA_LOOKS = (16, 8, 4)
GEOSET_GAMMA_L816_LOOKS = (8, 16)
GEOSET_GAMMA_PROBABILITY = .5
GEOSET_GAMMA_KAPPA = .5
GAMMA_EXTRA_KEYS = (
    "look_16_count", "look_8_count", "look_4_count",
    "target_relative_energy_sum", "relative_energy_count",
    "preclip_relative_energy_sum", "postclip_relative_energy_sum", "zero_signal_count",
)


def _variant_looks(variant: str) -> tuple[int, ...]:
    if variant not in GEOSET_GAMMA_VARIANTS:
        raise ValueError("Unknown fixed-probability Gamma variant")
    if variant == GEOSET_GAMMA_L16_L8_VARIANT:
        # Historical QXS identity records this exact order; changing it to
        # (8,16) preserves the distribution but changes seeded per-image draws.
        return (16, 8)
    return GEOSET_GAMMA_L816_LOOKS if variant == GEOSET_GAMMA_L816_VARIANT else GEOSET_GAMMA_LOOKS


def geoset_gamma_config(seed: int, *, variant: str = GEOSET_GAMMA_VARIANT) -> dict[str, Any]:
    """Complete immutable recipe for initialization and exact native resume."""
    looks = _variant_looks(variant)
    return {
        "mode": "sare", "variant": variant, "version": 1,
        "seed": seed, "rank_seed_rule": "(seed + 1000003 * (rank + 1)) % 2**63",
        "phase": "B", "phase_start": 60000, "phase_end": 120000,
        "clock": "completed_global_optimizer_updates_before_forward",
        "eligibility": "presence AND CFG_condition_kept",
        "probability": {"type": "constant", "value": GEOSET_GAMMA_PROBABILITY,
                        "denominator": "eligible_SAR_samples"},
        "augmentation_warmup": False, "progressive_strength_schedule": False,
        "timestep_dependent_probability": False,
        "family_probabilities": {"gamma": 1., "rayleigh": 0., "gaussian": 0., "uniform": 0.},
        "looks": list(looks), "look_probabilities": [1. / len(looks)] * len(looks),
        "look_selection": "independent_uniform_per_selected_image",
        "gamma_parameterization": "shape=L,rate=L; mean=1,variance=1/L",
        "gamma_kappa": GEOSET_GAMMA_KAPPA,
        "raw_operator": "u*(1+.5*(Gamma(shape=L,rate=L)-1))",
        "input_output": "u=(raw_SAR+1)/2; raw_aug=2*clip(raw_operator(u),0,1)-1",
        "clipping": "one_clip_to_0_1_after_perturbation",
        "energy_matching": "none", "realized_RMS_normalization": False,
        "postclip_RMS_solver": False,
        "noise_shape": "N,1,H,W_shared_across_RGB", "calculation_dtype": "float32",
        "gamma_sampler": "sum_of_16_private_Exp(1)_draws_masked_to_each_L_then_divide_L",
        "draw_order": "eligible_bernoulli_selected_uniform_looks_gamma16_fields_v1",
        "statistics_schema": "geoset_gamma_v1_additive_float64_with_legacy_prefix",
        "statistics_extension_keys": list(GAMMA_EXTRA_KEYS),
        "statistics_domain": "rendered_SAR_0to1_pre_output_dtype_cast",
        "statistics_reduction": "deterministic_masked_sum_no_float_atomic_scatter",
    }


def sample_geoset_gamma_preclip(u: Tensor, looks: Tensor, *, generator: torch.Generator) -> Tensor:
    """Return un-clipped display SAR using exact integer-shape Gamma fields."""
    if u.ndim != 4 or u.shape[1] != 3 or u.dtype != torch.float32:
        raise ValueError("GeoSET Gamma requires float32 N,3,H,W SAR")
    if min(u.shape[-2:]) < 1 or bool(((~torch.isfinite(u)) | (u < 0.) | (u > 1.)).any()):
        raise ValueError("GeoSET Gamma SAR must be finite in [0,1] with nonempty spatial dimensions")
    if (looks.shape != (u.shape[0],) or looks.device != u.device
            or looks.dtype not in (torch.int32, torch.int64)
            or bool(((looks != 16) & (looks != 8) & (looks != 4)).any())):
        raise ValueError("GeoSET Gamma requires one integer L in {16,8,4} per image on the SAR device")
    device = torch.device(generator.device)
    if device.type != u.device.type or (device.type != "cpu" and device.index != u.device.index):
        raise ValueError("GeoSET Gamma generator and SAR must use the same device")
    shape = (u.shape[0], 1, u.shape[-2], u.shape[-1])
    image_looks = looks.float().view(-1, 1, 1, 1)
    gamma_sum = torch.zeros(shape, device=u.device, dtype=torch.float32)
    # The sum of L independent Exp(1) draws is Gamma(shape=L, rate=1).
    # Drawing all16 fields gives a fixed call order independent of chosen L.
    for draw_index in range(16):
        exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
            1., generator=generator)
        gamma_sum.add_(exponential * (draw_index < image_looks))
    return u * (1. + GEOSET_GAMMA_KAPPA * (gamma_sum / image_looks - 1.))


def augment_geoset_gamma(
    sar_packet: Tensor, *, global_step: int, keep_mask: Tensor | None,
    enabled: bool, generator: torch.Generator, stats, variant: str = GEOSET_GAMMA_VARIANT,
):
    """Fill SUM-reducible diagnostics; never modify caller-owned SAR tensors."""
    look_choices = _variant_looks(variant)
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be nonnegative completed optimizer updates")
    batch, device = sar_packet.shape[0], sar_packet.device
    if min(sar_packet.shape[-2:]) < 1:
        raise ValueError("GeoSET Gamma requires nonempty spatial dimensions")
    eligible = torch.ones(batch, device=device, dtype=torch.bool)
    if sar_packet.shape[1] == 4:
        presence = sar_packet[:, 3]
        if bool(((presence != 0) & (presence != 1)).any()) or not bool(
                (presence == presence[:, :1, :1]).all()):
            raise ValueError("GeoSET Gamma presence must be a constant binary flag per image")
        eligible &= presence[:, 0, 0].bool()
    if keep_mask is not None:
        if keep_mask.numel() != batch:
            raise ValueError("CFG keep_mask must have one value per SAR image")
        eligible &= keep_mask.to(device=device, dtype=torch.bool).reshape(batch)
    raw, index = stats.raw, stats.INDEX
    raw[index["sample_count"]] = batch
    raw[index["eligible_count"]] = eligible.sum()
    if not enabled or not 60000 <= global_step < 120000:
        return sar_packet, stats
    if bool(((~torch.isfinite(sar_packet[:, :3])) | (sar_packet[:, :3] < -1.)
             | (sar_packet[:, :3] > 1.)).any()):
        raise ValueError("GeoSET Gamma SAR must be finite in [-1,1]")
    raw[index["p_weighted_sum"]] = GEOSET_GAMMA_PROBABILITY * eligible.sum()
    raw[index["kappa_weighted_sum"]] = GEOSET_GAMMA_KAPPA * eligible.sum()
    selected = eligible.nonzero(as_tuple=False).flatten()
    if selected.numel() == 0:
        return sar_packet, stats
    selected = selected[torch.rand(selected.numel(), device=device, generator=generator)
                        < GEOSET_GAMMA_PROBABILITY]
    count = selected.numel()
    if count == 0:
        return sar_packet, stats
    look_indices = torch.randint(len(look_choices), (count,), device=device, generator=generator)
    looks = torch.tensor(look_choices, device=device)[look_indices]
    u = (sar_packet[selected, :3].float() + 1.) / 2.
    pre = sample_geoset_gamma_preclip(u, looks, generator=generator)
    post = pre.clamp(0., 1.)
    output = sar_packet.clone()
    output[selected, :3] = (2. * post - 1.).to(sar_packet.dtype)
    signal = u.square().sum((1, 2, 3), dtype=torch.float64)
    pre_energy = (pre - u).square().sum((1, 2, 3), dtype=torch.float64)
    post_energy = (post - u).square().sum((1, 2, 3), dtype=torch.float64)
    valid = signal > 0.
    target_energy = GEOSET_GAMMA_KAPPA ** 2 / looks.double()
    raw[index["applied_count"]] = count
    raw[index["gamma_count"]] = count
    raw[index["value_count"]] = u.numel()
    raw[index["clipped_count"]] = ((pre < 0.) | (pre > 1.)).sum()
    raw[index["brightness_sum"]] = (post - u).sum(dtype=torch.float64)
    raw[index["preclip_energy_sum"]] = pre_energy.sum()
    raw[index["postclip_energy_sum"]] = post_energy.sum()
    raw[index["expected_energy_sum"]] = (signal * target_energy).sum()
    raw[index["target_relative_energy_sum"]] = target_energy.sum()
    raw[index["relative_energy_count"]] = valid.sum()
    raw[index["preclip_relative_energy_sum"]] = (pre_energy[valid] / signal[valid]).sum()
    raw[index["postclip_relative_energy_sum"]] = (post_energy[valid] / signal[valid]).sum()
    raw[index["zero_signal_count"]] = count - valid.sum()
    if variant == GEOSET_GAMMA_VARIANT:
        # Preserve the legacy three-look implementation and random stream.
        start = index["look_16_count"]
        raw[start:start + 3] = torch.bincount(look_indices, minlength=3)
    else:
        # Keep all three telemetry keys, with L=4 explicitly zero for this arm.
        for value in GEOSET_GAMMA_LOOKS:
            raw[index[f"look_{value}_count"]] = (looks == value).sum()
    return output, stats


def geoset_gamma_metrics(values: dict[str, float]) -> dict[str, float]:
    """Compute diagnostics after SUM reduction across microbatches and ranks."""
    def ratio(numerator, denominator):
        return values[numerator] / max(values[denominator], 1.)

    metrics = {
        "sare/p": ratio("p_weighted_sum", "eligible_count"),
        "sare/kappa": ratio("kappa_weighted_sum", "eligible_count"),
        "sare/expected_applied_batch_fraction": ratio("p_weighted_sum", "sample_count"),
        "sare/eligible_fraction": ratio("eligible_count", "sample_count"),
        "sare/applied_fraction": ratio("applied_count", "sample_count"),
        "sare/applied_eligible_fraction": ratio("applied_count", "eligible_count"),
        "sare/clipping_fraction": ratio("clipped_count", "value_count"),
        "sare/signed_brightness_change": ratio("brightness_sum", "value_count"),
        "sare/mean_target_relative_energy": ratio("target_relative_energy_sum", "applied_count"),
        "sare/mean_preclip_relative_energy": ratio("preclip_relative_energy_sum", "relative_energy_count"),
        "sare/mean_postclip_relative_energy": ratio("postclip_relative_energy_sum", "relative_energy_count"),
        "sare/zero_signal_fraction": ratio("zero_signal_count", "applied_count"),
    }
    for prefix, field in (("preclip", "preclip_energy_sum"), ("postclip", "postclip_energy_sum"),
                          ("expected_energy", "expected_energy_sum")):
        metrics[f"sare/{prefix}_rms"] = math.sqrt(max(0., ratio(field, "value_count")))
    for family in ("gamma", "rayleigh", "gaussian", "uniform"):
        metrics[f"sare/family_{family}_fraction"] = ratio(f"{family}_count", "applied_count")
    for looks in GEOSET_GAMMA_LOOKS:
        metrics[f"sare/look_{looks}_fraction"] = ratio(f"look_{looks}_count", "applied_count")
    return metrics
