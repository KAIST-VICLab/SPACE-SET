"""Discrete expected-preclip-energy SAR augmentation (no training curriculum).

This module contains the new recipe only. Legacy SARE numerical operations and
random call order remain in reflow_sare.py. All diagnostics are additive sums;
postclip energy is measured, never used to renormalize a sample.
"""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor


DISCRETE_ENERGY_VARIANT = "sare_discrete_energy_timestep_probability_v1"
ENERGY_LEVELS = (0.015625, 0.03125, 0.0625)
ENERGY_LOOKS = (16, 8, 4)
ENERGY_LABELS = ("weak", "medium", "strong")
FAMILIES = ("gamma", "rayleigh", "gaussian", "uniform")
TIME_LABELS = ("t0_025", "t025_05", "t05_075", "t075_1")
ENERGY_DRAW_ORDER = (
    "eligible_bernoulli_selected_family_selected_discrete_energy_selected_rayleigh_sigma_"
    "gamma16_rayleigh_gaussian_uniform_fields_v1"
)

# Groups are contiguous in the vector. Masked reductions aggregate diagnostics
# without per-image Python loops or nondeterministic floating-point CUDA atomics.
GROUP_FIELDS = (
    "count", "value_count", "clipped_count", "brightness_sum", "signal_energy_sum",
    "expected_energy_sum", "preclip_energy_sum", "postclip_energy_sum",
    "target_relative_energy_sum", "relative_energy_count",
    "preclip_relative_energy_sum", "postclip_relative_energy_sum",
)
GROUP_LABELS = tuple(f"family_{f}" for f in FAMILIES) + tuple(
    f"energy_{e}" for e in ENERGY_LABELS
) + TIME_LABELS
ENERGY_EXTRA_KEYS = (
    "signal_energy_sum", "target_relative_energy_sum", "relative_energy_count",
    "preclip_relative_energy_sum", "postclip_relative_energy_sum", "zero_signal_count",
    *(f"{label}_eligible_count" for label in TIME_LABELS),
    *(f"{label}_p_sum" for label in TIME_LABELS),
    *(f"{label}_{field}" for label in GROUP_LABELS for field in GROUP_FIELDS),
    *(f"family_{f}_energy_{e}_count" for f in FAMILIES for e in ENERGY_LABELS),
    *(f"{t}_energy_{e}_count" for t in TIME_LABELS for e in ENERGY_LABELS),
    *(f"{t}_family_{f}_count" for t in TIME_LABELS for f in FAMILIES),
)


def discrete_energy_config(seed: int) -> dict[str, Any]:
    """Full immutable numerical recipe, including its private random stream."""
    return {
        "mode": "sare", "variant": DISCRETE_ENERGY_VARIANT, "version": 1,
        "seed": seed, "rank_seed_rule": "(seed + 1000003 * (rank + 1)) % 2**63",
        "phase": "B", "phase_start": 60000, "phase_end": 120000,
        "clock": "completed_global_optimizer_updates_before_forward",
        "eligibility": "presence AND CFG_condition_kept",
        "probability": {"formula": "0.8-0.6*t", "at_t0": .8, "at_t1": .2,
                        "flow_convention": "unscaled_t0_noise_t1_clean"},
        "progressive_energy_schedule": False, "augmentation_warmup": False,
        "energy_levels": list(ENERGY_LEVELS), "energy_probabilities": [1. / 3.] * 3,
        "energy_distribution": "three_discrete_values_not_uniform_intervals",
        "family_probabilities": dict.fromkeys(FAMILIES, .25),
        "energy_and_family_selection": "independent_per_selected_image",
        "energy_matching": "conditional_expected_preclip_relative_mean_square",
        "energy_definition": "E_noise[mean(delta^2)|u,e,family,parameters]=e*mean(u^2)",
        "looks_by_energy_level": list(ENERGY_LOOKS), "gamma_kappa": .5,
        "rayleigh_sigma_range": [0., .5], "rayleigh_mean_centering": False,
        "raw_operators": {
            "gamma": "u+.5*u*(Gamma(shape=L,rate=L)-1), L tied to energy",
            "rayleigh": "u+u*sqrt(e/(1-sqrt(2*pi)*sigma+2*sigma^2))*(Rayleigh(sigma)-1)",
            "gaussian": "u+RMS(u)*sqrt(e)*Normal(0,1)",
            "uniform": "u+RMS(u)*sqrt(e)*Uniform(-sqrt(3),sqrt(3))",
        },
        "clipping": "one_clip_to_0_1_after_analytic_scaling",
        "input_output": "u=(raw_SAR+1)/2; raw_aug=2*clip(u+delta,0,1)-1",
        "realized_RMS_normalization": False, "postclip_RMS_solver": False,
        "common_capacity_cap": False, "sample_only_selected_family": True,
        "noise_shape": "N,1,H,W_shared_across_RGB", "calculation_dtype": "float32",
        "zero_signal": "unchanged_pixels_relative_energy_undefined_logged_separately",
        "gamma_sampler": "sum_of_16_private_Exp(1)_draws_masked_to_each_L_then_divide_L",
        "rayleigh_sampler": "sigma*sqrt(2*private_Exp(1))_uncentered",
        "draw_order": ENERGY_DRAW_ORDER,
        "statistics_schema": "discrete_energy_v1_additive_float64_with_legacy_prefix",
        "statistics_extension_keys": list(ENERGY_EXTRA_KEYS),
        "statistics_t_bins": [0., .25, .5, .75, 1.],
        "statistics_domain": "rendered_SAR_0to1_pre_output_dtype_cast",
        "statistics_reduction": "deterministic_masked_sum_no_float_atomic_scatter",
    }


def _same_device(generator: torch.Generator, tensor: Tensor) -> bool:
    device = torch.device(generator.device)
    return device.type == tensor.device.type and (device.type == "cpu" or device.index == tensor.device.index)


def sample_discrete_energy_preclip(
    u: Tensor, family_indices: Tensor, energy_indices: Tensor, rayleigh_scales: Tensor,
    *, generator: torch.Generator,
) -> Tensor:
    """Generate one chosen family per image with analytic expected energy.

    Additional Rayleigh sigma values are already selected by the caller. Values
    for other families are ignored, so only actual Rayleigh images need draws.
    """
    if u.ndim != 4 or u.shape[1] != 3 or u.dtype != torch.float32:
        raise ValueError("Discrete-energy SARE requires float32 N,3,H,W SAR")
    if not _same_device(generator, u):
        raise ValueError("Discrete-energy generator and SAR must use the same device")
    n = u.shape[0]
    for name, values in (("family", family_indices), ("energy", energy_indices), ("Rayleigh sigma", rayleigh_scales)):
        if values.shape != (n,) or values.device != u.device:
            raise ValueError(f"Discrete-energy {name} needs one value per image on the SAR device")
    for name, values, limit in (("family", family_indices, 4), ("energy", energy_indices, 3)):
        if values.dtype not in (torch.int32, torch.int64) or bool(((values < 0) | (values >= limit)).any()):
            raise ValueError(f"Invalid discrete-energy {name} index")
    if not rayleigh_scales.is_floating_point() or bool(
        ((~torch.isfinite(rayleigh_scales)) | (rayleigh_scales < 0.) | (rayleigh_scales > .5)).any()
    ):
        raise ValueError("Discrete-energy Rayleigh sigma must be finite in [0,.5]")
    if bool(((~torch.isfinite(u)) | (u < 0.) | (u > 1.)).any()):
        raise ValueError("Discrete-energy SAR must be finite in [0,1]")
    energy = u.new_tensor(ENERGY_LEVELS)[energy_indices.long()]
    looks = torch.tensor(ENERGY_LOOKS, device=u.device)[energy_indices.long()]
    result = u.clone()
    for family in range(4):
        indices = (family_indices == family).nonzero(as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        images = u[indices]
        e = energy[indices].view(-1, 1, 1, 1)
        shape = (indices.numel(), 1, u.shape[-2], u.shape[-1])
        if family == 0:
            image_looks = looks[indices].float().view(-1, 1, 1, 1)
            total = torch.zeros(shape, device=u.device, dtype=torch.float32)
            for draw_index in range(16):
                exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(1., generator=generator)
                total.add_(exponential * (draw_index < image_looks))
            result[indices] = images + .5 * images * (total / image_looks - 1.)
        elif family == 1:
            sigma = rayleigh_scales[indices].float().view(-1, 1, 1, 1)
            rayleigh = sigma * (2. * torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
                1., generator=generator)).sqrt()
            m2 = 1. - math.sqrt(2. * math.pi) * sigma + 2. * sigma.square()
            result[indices] = images + images * (e / m2).sqrt() * (rayleigh - 1.)
        else:
            rms = images.square().mean((1, 2, 3), keepdim=True).sqrt()
            if family == 2:
                z = torch.randn(shape, device=u.device, dtype=torch.float32, generator=generator)
            else:
                z = torch.empty(shape, device=u.device, dtype=torch.float32).uniform_(
                    -math.sqrt(3.), math.sqrt(3.), generator=generator)
            result[indices] = images + rms * e.sqrt() * z
    return result


def _t_bins(flow_t: Tensor) -> Tensor:
    # Left-closed bins; t=1 belongs to the last bin.
    return (4. * flow_t).long().clamp(max=3)


def augment_discrete_energy(
    sar_packet: Tensor, *, global_step: int, flow_t: Tensor | None,
    keep_mask: Tensor | None, enabled: bool, generator: torch.Generator,
    stats,
):
    """Fill a variant-aware statistics object and return untouched or new SAR."""
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be nonnegative completed optimizer updates")
    batch, device = sar_packet.shape[0], sar_packet.device
    active = enabled and 60000 <= global_step < 120000
    if active:
        if (not isinstance(flow_t, Tensor) or flow_t.shape != (batch,)
                or not flow_t.is_floating_point() or flow_t.device != device):
            raise ValueError("Discrete-energy SARE flow_t must be a floating B-vector on the SAR device")
        if bool(((~torch.isfinite(flow_t)) | (flow_t < 0.) | (flow_t > 1.)).any()):
            raise ValueError("Discrete-energy SARE flow_t must be finite in [0,1]")
    eligible = torch.ones(batch, device=device, dtype=torch.bool)
    if sar_packet.shape[1] == 4:
        eligible &= sar_packet[:, 3].flatten(1).amax(dim=1) > 0
    if keep_mask is not None:
        if keep_mask.numel() != batch:
            raise ValueError("CFG keep_mask must have one value per SAR image")
        eligible &= keep_mask.to(device=device, dtype=torch.bool).reshape(batch)
    raw, index = stats.raw, stats.INDEX
    raw[index["sample_count"]] = batch
    raw[index["eligible_count"]] = eligible.sum()
    if not active:
        return sar_packet, stats
    times = flow_t.float()
    probabilities = .8 - .6 * times
    raw[index["p_weighted_sum"]] = probabilities[eligible].sum(dtype=torch.float64)
    bins = _t_bins(times)
    eligible_bins = bins[eligible]
    start = index[f"{TIME_LABELS[0]}_eligible_count"]
    raw[start:start + 4] = torch.bincount(eligible_bins, minlength=4)
    start = index[f"{TIME_LABELS[0]}_p_sum"]
    eligible_bin_mask = eligible_bins[None, :] == torch.arange(4, device=device)[:, None]
    raw[start:start + 4] = torch.where(
        eligible_bin_mask, probabilities[eligible].double()[None, :], 0.,
    ).sum(dim=1)
    eligible_indices = eligible.nonzero(as_tuple=False).flatten()
    if eligible_indices.numel() == 0:
        return sar_packet, stats
    apply = torch.rand(eligible_indices.numel(), device=device, generator=generator) < probabilities[eligible_indices]
    selected = eligible_indices[apply]
    count = selected.numel()
    if count == 0:
        return sar_packet, stats
    families = torch.randint(4, (count,), device=device, generator=generator)
    energy_indices = torch.randint(3, (count,), device=device, generator=generator)
    scales = torch.zeros(count, device=device, dtype=torch.float32)
    rayleigh_indices = (families == 1).nonzero(as_tuple=False).flatten()
    if rayleigh_indices.numel():
        scales[rayleigh_indices] = .5 * torch.rand(rayleigh_indices.numel(), device=device, generator=generator)
    energy = torch.tensor(ENERGY_LEVELS, device=device, dtype=torch.float64)[energy_indices]
    u = (sar_packet[selected, :3].float() + 1.) / 2.
    pre = sample_discrete_energy_preclip(u, families, energy_indices, scales, generator=generator)
    post = pre.clamp(0., 1.)
    output = sar_packet.clone()
    output[selected, :3] = (2. * post - 1.).to(sar_packet.dtype)

    value_count = float(u[0].numel())
    signal = u.square().sum((1, 2, 3), dtype=torch.float64)
    valid = signal > 0.
    pre_energy = (pre - u).square().sum((1, 2, 3), dtype=torch.float64)
    post_energy = (post - u).square().sum((1, 2, 3), dtype=torch.float64)
    expected = energy * signal
    brightness = (post - u).sum((1, 2, 3), dtype=torch.float64)
    clipped = ((pre < 0.) | (pre > 1.)).sum((1, 2, 3)).double()
    safe_signal = torch.where(valid, signal, torch.ones_like(signal))
    relative_pre = torch.where(valid, pre_energy / safe_signal, torch.zeros_like(signal))
    relative_post = torch.where(valid, post_energy / safe_signal, torch.zeros_like(signal))
    per_image = torch.stack((
        torch.ones_like(signal), torch.full_like(signal, value_count), clipped, brightness,
        signal, expected, pre_energy, post_energy, energy, valid.double(), relative_pre, relative_post,
    ), dim=1)
    totals = per_image.sum(dim=0)
    for key, field in (("applied_count", "count"), ("value_count", "value_count"),
                       ("clipped_count", "clipped_count"), ("brightness_sum", "brightness_sum"),
                       ("preclip_energy_sum", "preclip_energy_sum"), ("postclip_energy_sum", "postclip_energy_sum"),
                       ("expected_energy_sum", "expected_energy_sum"), ("signal_energy_sum", "signal_energy_sum"),
                       ("target_relative_energy_sum", "target_relative_energy_sum"),
                       ("relative_energy_count", "relative_energy_count"),
                       ("preclip_relative_energy_sum", "preclip_relative_energy_sum"),
                       ("postclip_relative_energy_sum", "postclip_relative_energy_sum")):
        raw[index[key]] = totals[GROUP_FIELDS.index(field)]
    raw[index["zero_signal_count"]] = count - valid.sum()
    raw[index["gamma_count"]:index["uniform_count"] + 1] = torch.bincount(families, minlength=4)
    selected_bins = bins[selected]
    group_mask = torch.cat((
        families[None, :] == torch.arange(4, device=device)[:, None],
        energy_indices[None, :] == torch.arange(3, device=device)[:, None],
        selected_bins[None, :] == torch.arange(4, device=device)[:, None],
    ))
    grouped = torch.where(group_mask[:, :, None], per_image[None, :, :], 0.).sum(dim=1)
    start = index[f"{GROUP_LABELS[0]}_{GROUP_FIELDS[0]}"]
    raw[start:start + grouped.numel()] = grouped.flatten()
    start = index[f"family_{FAMILIES[0]}_energy_{ENERGY_LABELS[0]}_count"]
    raw[start:start + 12] = torch.bincount(3 * families + energy_indices, minlength=12)
    start = index[f"{TIME_LABELS[0]}_energy_{ENERGY_LABELS[0]}_count"]
    raw[start:start + 12] = torch.bincount(3 * selected_bins + energy_indices, minlength=12)
    start = index[f"{TIME_LABELS[0]}_family_{FAMILIES[0]}_count"]
    raw[start:start + 16] = torch.bincount(4 * selected_bins + families, minlength=16)
    return output, stats


def discrete_energy_metrics(values: dict[str, float]) -> dict[str, float]:
    """Convert globally SUM-reduced sufficient statistics into diagnostics."""
    def ratio(numerator, denominator):
        return values[numerator] / max(values[denominator], 1.)

    metrics = {
        "sare/p": ratio("p_weighted_sum", "eligible_count"),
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
    for label in GROUP_LABELS:
        key = lambda field: f"{label}_{field}"
        metrics[f"sare/{label}_fraction"] = ratio(key("count"), "applied_count")
        metrics[f"sare/{label}/mean_target_relative_energy"] = ratio(key("target_relative_energy_sum"), key("count"))
        metrics[f"sare/{label}/mean_preclip_relative_energy"] = ratio(key("preclip_relative_energy_sum"), key("relative_energy_count"))
        metrics[f"sare/{label}/mean_postclip_relative_energy"] = ratio(key("postclip_relative_energy_sum"), key("relative_energy_count"))
        metrics[f"sare/{label}/clipping_fraction"] = ratio(key("clipped_count"), key("value_count"))
        metrics[f"sare/{label}/signed_brightness_change"] = ratio(key("brightness_sum"), key("value_count"))
        for prefix, field in (("preclip", "preclip_energy_sum"), ("postclip", "postclip_energy_sum"),
                              ("expected", "expected_energy_sum")):
            metrics[f"sare/{label}/{prefix}_rms"] = math.sqrt(max(0., ratio(key(field), key("value_count"))))
    for t in TIME_LABELS:
        metrics[f"sare/{t}/p"] = ratio(f"{t}_p_sum", f"{t}_eligible_count")
        metrics[f"sare/{t}/applied_fraction"] = ratio(f"{t}_count", f"{t}_eligible_count")
        for level in ENERGY_LABELS:
            metrics[f"sare/{t}/energy_{level}_fraction"] = ratio(f"{t}_energy_{level}_count", f"{t}_count")
        for family in FAMILIES:
            metrics[f"sare/{t}/family_{family}_fraction"] = ratio(f"{t}_family_{family}_count", f"{t}_count")
    for family in FAMILIES:
        for level in ENERGY_LABELS:
            metrics[f"sare/family_{family}/energy_{level}_fraction"] = ratio(
                f"family_{family}_energy_{level}_count", f"family_{family}_count")
    return metrics
