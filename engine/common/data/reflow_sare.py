"""Phase-B student SAR augmentation with isolated, checkpointed randomness.

The statistics are additive sufficient statistics. Sum ``stats.raw`` over all
microbatches and DDP ranks *before* calling ``metrics``. Energies and brightness
are measured in rendered SAR [0, 1], on the selected images only.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import torch
from torch import Tensor

from reflow_sare_energy import (
    DISCRETE_ENERGY_VARIANT, ENERGY_EXTRA_KEYS, ENERGY_LEVELS, ENERGY_LOOKS,
    augment_discrete_energy, discrete_energy_config, discrete_energy_metrics,
    sample_discrete_energy_preclip,
)
from reflow_sare_gamma import (
    GEOSET_GAMMA_VARIANT, GEOSET_GAMMA_L16_L8_VARIANT, GEOSET_GAMMA_VARIANTS,
    GAMMA_EXTRA_KEYS, GEOSET_GAMMA_LOOKS, GEOSET_GAMMA_L16_L8_LOOKS,
    augment_geoset_gamma, geoset_gamma_config, geoset_gamma_metrics,
    sample_geoset_gamma_preclip,
)


SARE_VARIANT = "sare_rms_matched_v1"
SARE_KAPPA_0102_VARIANT = "sare_rms_matched_kappa0102_v1"
SARMAE_PROGRESSIVE_VARIANT = "sare_sarmae_progressive_v1"
SARE_VARIANTS = (SARE_VARIANT, SARE_KAPPA_0102_VARIANT, SARMAE_PROGRESSIVE_VARIANT,
                 DISCRETE_ENERGY_VARIANT, *GEOSET_GAMMA_VARIANTS)
SARE_DEFAULT_SEED = 20261020
SARE_FAMILIES = ("gamma", "rayleigh", "gaussian", "uniform")
_DRAW_ORDER = "eligible_bernoulli_selected_family_selected_looks_gamma16_rayleigh_gaussian_uniform_v1"
_SARMAE_DRAW_ORDER = (
    "eligible_bernoulli_selected_family_all_selected_L1to4_all_selected_scale0to0.5_"
    "gamma4_rayleigh_gaussian_uniform_v1"
)


@dataclass(frozen=True)
class SAREConfig:
    seed: int = SARE_DEFAULT_SEED
    variant: str = SARE_VARIANT

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("SARE seed must be an integer")
        if self.variant not in SARE_VARIANTS:
            raise ValueError(f"Unsupported SARE variant: {self.variant!r}")

    def to_dict(self) -> dict[str, Any]:
        """Complete immutable recipe for launcher and native-resume checks."""
        if self.variant == SARE_KAPPA_0102_VARIANT:
            # Keep historical .125/.25 checkpoints and their RNG recipe intact.
            # Only the new experiment identity and strength endpoints change.
            result = SAREConfig(seed=self.seed, variant=SARE_VARIANT).to_dict()
            result["variant"] = self.variant
            result["schedule"]["kappa"].update(min=.1, max=.2)
            return result
        if self.variant == DISCRETE_ENERGY_VARIANT:
            return discrete_energy_config(self.seed)
        if self.variant in GEOSET_GAMMA_VARIANTS:
            return geoset_gamma_config(self.seed, variant=self.variant)
        if self.variant == SARMAE_PROGRESSIVE_VARIANT:
            return {
                "mode": "sare", "variant": self.variant, "version": 1,
                "seed": self.seed,
                "rank_seed_rule": "(seed + 1000003 * (rank + 1)) % 2**63",
                "family_probabilities": dict.fromkeys(SARE_FAMILIES, .25),
                "looks": [1, 2, 3, 4], "look_probabilities": [.25] * 4,
                "hyperparameter_sampling": "independent_per_image_uniform",
                "gaussian_sigma_range": [0., .5],
                "rayleigh_sigma_range": [0., .5],
                "uniform_amplitude_range": [0., .5],
                "raw_operators": {
                    "gamma": "u*Gamma(shape=L,rate=L)",
                    "rayleigh": "u*Rayleigh(scale=sigma)_uncentered",
                    "gaussian": "u+sigma*Normal(0,1)",
                    "uniform": "u+Uniform(-amplitude,amplitude)",
                },
                "phase": "B", "phase_start": 60000, "phase_end": 120000,
                "schedule": {
                    "clock": "completed_global_optimizer_updates_before_forward",
                    "probability": {"start_local": 3000, "ramp_updates": 17000, "max": .5},
                    "beta": {"start_local": 20000, "ramp_updates": 20000, "min": .125, "max": 1.},
                },
                "progressive_operator": "u+beta*(raw_operator(u)-u)_then_single_clip_0_1",
                "eligibility": "presence AND CFG_condition_kept",
                "noise_shape": "N,1,H,W_shared_across_RGB",
                "calculation_dtype": "float32", "energy_matching": "none",
                "expected_energy_metric": "preclip_second_moment_including_Rayleigh_mean_shift",
                "gamma_sampler": "sum_of_4_private_Exp(1)_draws_masked_to_each_L_then_divide_L",
                "rayleigh_sampler": "sigma*sqrt(2*private_Exp(1))_uncentered",
                "draw_order": _SARMAE_DRAW_ORDER,
            }
        # Preserve the exact original metadata: existing checkpoints must load
        # without rewriting configuration or changing their random stream.
        return {
            "mode": "sare", "variant": SARE_VARIANT, "version": 1,
            "seed": self.seed,
            "rank_seed_rule": "(seed + 1000003 * (rank + 1)) % 2**63",
            "family_probabilities": dict.fromkeys(SARE_FAMILIES, .25),
            "looks": [8, 16], "look_probabilities": [.5, .5],
            "phase": "B", "phase_start": 60000, "phase_end": 120000,
            "schedule": {
                "clock": "completed_global_optimizer_updates_before_forward",
                "probability": {"start_local": 3000, "ramp_updates": 17000, "max": .5},
                "kappa": {"start_local": 20000, "ramp_updates": 20000, "min": .125, "max": .25},
            },
            "eligibility": "presence AND CFG_condition_kept",
            "noise_shape": "N,1,H,W_shared_across_RGB",
            "calculation_dtype": "float32", "energy_matching": "preclip_expected_mean_square",
            "gamma_sampler": "sum_of_16_private_Exp(1)_draws_masked_to_each_L_then_divide_L",
            "rayleigh_sampler": "sqrt(2*private_Exp(1))_centered_and_standardized",
            "draw_order": _DRAW_ORDER,
        }


def sare_schedule(global_step: int) -> tuple[float, float]:
    """Return the requested B-local schedule, using completed optimizer updates.

    The augmenter additionally gates this schedule to [60000, 120000).
    """
    if isinstance(global_step, bool) or not isinstance(global_step, int) or global_step < 0:
        raise ValueError("global_step must be nonnegative completed optimizer updates")
    local = global_step - 60000
    clip01 = lambda value: min(1., max(0., value))
    return .5 * clip01((local - 3000) / 17000), .125 + .125 * clip01((local - 20000) / 20000)


def sare_kappa0102_schedule(global_step: int) -> tuple[float, float]:
    """Original probability schedule, with kappa .1 -> .2 during 80k-100k."""
    p, _ = sare_schedule(global_step)
    ramp = min(1., max(0., (global_step - 80000) / 20000))
    return p, .1 + .1 * ramp


def sare_sarmae_schedule(global_step: int) -> tuple[float, float]:
    """Keep the original application frequency; attenuate raw SARMAE by beta.

    Beta stays .125 through completed update 80000 and reaches 1 at 100000.
    As with the original schedule, phase gating belongs to the augmenter.
    """
    p, _ = sare_schedule(global_step)
    ramp = min(1., max(0., (global_step - 80000) / 20000))
    return p, .125 + .875 * ramp


def _same_generator_device(generator: torch.Generator, tensor: Tensor) -> bool:
    generator_device = torch.device(generator.device)
    return generator_device.type == tensor.device.type and (
        generator_device.type == "cpu" or generator_device.index == tensor.device.index
    )


def sample_sare_preclip(
    u: Tensor, family_indices: Tensor, looks: Tensor, kappa: float, *, generator: torch.Generator,
) -> Tensor:
    """Sample exact family perturbations in [0,1] units, without clipping.

    All random calls explicitly use ``generator``. This implementation fixes
    its call order in metadata; no external reference sampler was available.
    Families and looks are already selected per image by the caller.
    """
    if u.ndim != 4 or u.shape[1] != 3 or u.dtype != torch.float32:
        raise ValueError("SARE preclip input must be float32 N,3,H,W")
    if not _same_generator_device(generator, u):
        raise ValueError("SARE generator and SAR must use the same device")
    count = u.shape[0]
    if family_indices.shape != (count,) or looks.shape != (count,):
        raise ValueError("family and L must have one value per image")
    if family_indices.device != u.device or looks.device != u.device:
        raise ValueError("family and L must be on the SAR device")
    if bool(((family_indices < 0) | (family_indices > 3)).any()):
        raise ValueError("unknown SARE family")
    if bool(((looks != 8) & (looks != 16)).any()) or not math.isfinite(kappa) or kappa < 0:
        raise ValueError("SARE requires L in {8,16} and finite nonnegative kappa")
    result = u.clone()
    for family in range(4):
        indices = (family_indices == family).nonzero(as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        images = u[indices]
        image_looks = looks[indices].float().view(-1, 1, 1, 1)
        shape = (indices.numel(), 1, u.shape[-2], u.shape[-1])
        rho = kappa / image_looks.sqrt()
        if family == 0:
            gamma_sum = torch.zeros(shape, device=u.device, dtype=torch.float32)
            for draw_index in range(16):
                exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
                    1., generator=generator
                )
                gamma_sum.add_(exponential * (draw_index < image_looks))
            result[indices] = images * (1. + kappa * (gamma_sum / image_looks - 1.))
        elif family == 1:
            exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
                1., generator=generator
            )
            z = ((2. * exponential).sqrt() - math.sqrt(math.pi / 2.)) / math.sqrt((4. - math.pi) / 2.)
            result[indices] = images + rho * images * z
        else:
            rms = images.square().mean(dim=(1, 2, 3), keepdim=True).sqrt()
            if family == 2:
                z = torch.randn(shape, device=u.device, dtype=torch.float32, generator=generator)
            else:
                z = torch.empty(shape, device=u.device, dtype=torch.float32).uniform_(
                    -math.sqrt(3.), math.sqrt(3.), generator=generator
                )
            result[indices] = images + rho * rms * z
    return result


def _validate_sarmae_parameters(u, family_indices, looks, scales, beta) -> None:
    if u.ndim != 4 or u.shape[1] != 3 or u.dtype != torch.float32:
        raise ValueError("SARMAE preclip input must be float32 N,3,H,W")
    for name, value in (("family", family_indices), ("L", looks), ("scale", scales)):
        if value.shape != (u.shape[0],) or value.device != u.device:
            raise ValueError(f"SARMAE {name} requires one value per image on the SAR device")
    if family_indices.dtype not in (torch.int32, torch.int64) or bool(
        ((family_indices < 0) | (family_indices > 3)).any()
    ):
        raise ValueError("Unknown SARMAE family")
    if looks.dtype not in (torch.int32, torch.int64) or bool(((looks < 1) | (looks > 4)).any()):
        raise ValueError("SARMAE requires integer L in {1,2,3,4}")
    if not scales.is_floating_point() or bool((~torch.isfinite(scales) | (scales < 0) | (scales > .5)).any()):
        raise ValueError("SARMAE sigma/amplitude must lie in [0,0.5]")
    if not math.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("SARMAE beta must be finite and in [0,1]")


def sample_sarmae_preclip(
    u: Tensor, family_indices: Tensor, looks: Tensor, scales: Tensor, beta: float,
    *, generator: torch.Generator,
) -> Tensor:
    """Interpolate toward the raw SARMAE operators, without clipping or matching.

    ``looks`` is used only by Gamma; ``scales`` means sigma for Gaussian and
    Rayleigh, and amplitude for Uniform. The augmenter samples both vectors for
    every selected image before drawing fields in the fixed family order.
    Literal Rayleigh is ``u * R_sigma``: its brightness shift is intentional.
    """
    _validate_sarmae_parameters(u, family_indices, looks, scales, beta)
    if not _same_generator_device(generator, u):
        raise ValueError("SARMAE generator and SAR must use the same device")
    raw = u.clone()
    for family in range(4):
        indices = (family_indices == family).nonzero(as_tuple=False).flatten()
        if indices.numel() == 0:
            continue
        images = u[indices]
        scale = scales[indices].float().view(-1, 1, 1, 1)
        shape = (indices.numel(), 1, u.shape[-2], u.shape[-1])
        if family == 0:
            image_looks = looks[indices].float().view(-1, 1, 1, 1)
            gamma_sum = torch.zeros(shape, device=u.device, dtype=torch.float32)
            for draw_index in range(4):
                exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
                    1., generator=generator
                )
                gamma_sum.add_(exponential * (draw_index < image_looks))
            raw[indices] = images * (gamma_sum / image_looks)
        elif family == 1:
            exponential = torch.empty(shape, device=u.device, dtype=torch.float32).exponential_(
                1., generator=generator
            )
            raw[indices] = images * (scale * (2. * exponential).sqrt())
        elif family == 2:
            z = torch.randn(shape, device=u.device, dtype=torch.float32, generator=generator)
            raw[indices] = images + scale * z
        else:
            z = torch.empty(shape, device=u.device, dtype=torch.float32).uniform_(
                -1., 1., generator=generator
            )
            raw[indices] = images + scale * z
    # Do not clip raw before interpolation: that would attenuate an already
    # truncated distribution and change the progressive experiment.
    return u + beta * (raw - u)


def sarmae_expected_energy_sum(
    u: Tensor, family_indices: Tensor, looks: Tensor, scales: Tensor, beta: float,
) -> Tensor:
    """Conditional expected *sum* of preclip squared changes, never a rescale.

    Conditioning includes the sampled family and hyperparameter per image.
    For literal Rayleigh E[(R_sigma-1)^2] = 2*sigma^2 -
    2*sigma*sqrt(pi/2) + 1, including its nonzero mean change.
    """
    _validate_sarmae_parameters(u, family_indices, looks, scales, beta)
    intensity_energy = u.square().sum(dim=(1, 2, 3), dtype=torch.float64)
    scale = scales.double()
    values_per_image = u.shape[1] * u.shape[2] * u.shape[3]
    energies = torch.empty(u.shape[0], device=u.device, dtype=torch.float64)
    for family in range(4):
        mask = family_indices == family
        if family == 0:
            energies[mask] = intensity_energy[mask] / looks[mask].double()
        elif family == 1:
            energies[mask] = intensity_energy[mask] * (
                2. * scale[mask].square() - 2. * math.sqrt(math.pi / 2.) * scale[mask] + 1.
            )
        elif family == 2:
            energies[mask] = values_per_image * scale[mask].square()
        else:
            energies[mask] = values_per_image * scale[mask].square() / 3.
    return (beta * beta * energies).sum()


class SAREStatistics:
    """DDP SUM-reducible counts/energy sums, including empty-rank statistics."""

    KEYS = (
        "sample_count", "eligible_count", "applied_count", "gamma_count", "rayleigh_count",
        "gaussian_count", "uniform_count", "value_count", "clipped_count", "brightness_sum",
        "preclip_energy_sum", "postclip_energy_sum", "expected_energy_sum",
        "p_weighted_sum", "kappa_weighted_sum",
    )
    INDEX = {key: index for index, key in enumerate(KEYS)}

    def __init__(self, raw: Tensor, *, variant: str = SARE_VARIANT):
        if variant not in SARE_VARIANTS:
            raise ValueError(f"Unsupported SARE statistics variant: {variant!r}")
        self.variant = variant
        if variant == DISCRETE_ENERGY_VARIANT:
            self.KEYS = type(self).KEYS + ENERGY_EXTRA_KEYS
            self.INDEX = {key: index for index, key in enumerate(self.KEYS)}
        elif variant in GEOSET_GAMMA_VARIANTS:
            self.KEYS = type(self).KEYS + GAMMA_EXTRA_KEYS
            self.INDEX = {key: index for index, key in enumerate(self.KEYS)}
        if raw.shape != (len(self.KEYS),) or raw.dtype != torch.float64:
            raise ValueError("SARE statistics require the variant's fixed float64 raw-count/energy vector")
        self.raw = raw

    @classmethod
    def zeros(cls, device: torch.device | str = "cpu", *, variant: str = SARE_VARIANT) -> SAREStatistics:
        extra = (ENERGY_EXTRA_KEYS if variant == DISCRETE_ENERGY_VARIANT
                 else GAMMA_EXTRA_KEYS if variant in GEOSET_GAMMA_VARIANTS else ())
        count = len(cls.KEYS) + len(extra)
        return cls(torch.zeros(count, device=device, dtype=torch.float64), variant=variant)

    @classmethod
    def from_tensor(cls, raw: Tensor, *, variant: str = SARE_VARIANT) -> SAREStatistics:
        return cls(raw, variant=variant)

    def add_(self, other: SAREStatistics) -> SAREStatistics:
        if (self.KEYS != other.KEYS or
                (self.variant in GEOSET_GAMMA_VARIANTS and self.variant != other.variant)):
            raise ValueError("SARE statistics schema mismatch")
        self.raw.add_(other.raw)
        return self

    def metrics(self, *, variant: str | None = None) -> dict[str, float]:
        """Compute ratios/RMS only after caller has summed raw values across ranks.

        The original strength accumulator slot is retained for compatibility;
        callers must pass the variant to label its value as kappa or beta.
        """
        variant = self.variant if variant is None else variant
        if variant not in SARE_VARIANTS:
            raise ValueError(f"Unsupported SARE statistics variant: {variant!r}")
        if (variant == DISCRETE_ENERGY_VARIANT) != (self.variant == DISCRETE_ENERGY_VARIANT):
            raise ValueError("SARE statistics schema does not match requested metrics variant")
        if ((variant in GEOSET_GAMMA_VARIANTS) != (self.variant in GEOSET_GAMMA_VARIANTS)
                or (variant in GEOSET_GAMMA_VARIANTS and variant != self.variant)):
            raise ValueError("SARE statistics schema does not match requested metrics variant")
        values = dict(zip(self.KEYS, self.raw.detach().cpu().tolist()))
        if variant == DISCRETE_ENERGY_VARIANT:
            return discrete_energy_metrics(values)
        if variant in GEOSET_GAMMA_VARIANTS:
            return geoset_gamma_metrics(values)
        ratio = lambda numerator, denominator: values[numerator] / max(values[denominator], 1.)
        strength_key = "sare/beta" if variant == SARMAE_PROGRESSIVE_VARIANT else "sare/kappa"
        metrics = {
            "sare/p": ratio("p_weighted_sum", "sample_count"),
            strength_key: ratio("kappa_weighted_sum", "sample_count"),
            "sare/eligible_fraction": ratio("eligible_count", "sample_count"),
            "sare/applied_fraction": ratio("applied_count", "sample_count"),
            "sare/applied_eligible_fraction": ratio("applied_count", "eligible_count"),
            "sare/clipping_fraction": ratio("clipped_count", "value_count"),
            "sare/signed_brightness_change": ratio("brightness_sum", "value_count"),
            "sare/preclip_rms": math.sqrt(max(0., ratio("preclip_energy_sum", "value_count"))),
            "sare/postclip_rms": math.sqrt(max(0., ratio("postclip_energy_sum", "value_count"))),
            "sare/expected_energy_rms": math.sqrt(max(0., ratio("expected_energy_sum", "value_count"))),
        }
        metrics.update({f"sare/family_{family}_fraction": ratio(f"{family}_count", "applied_count")
                        for family in SARE_FAMILIES})
        return metrics


class SAREAugmenter:
    def __init__(
        self, *, seed: int = SARE_DEFAULT_SEED, rank: int = 0, device: torch.device | str = "cpu",
        variant: str = SARE_VARIANT,
    ):
        if isinstance(rank, bool) or not isinstance(rank, int) or rank < 0:
            raise ValueError("SARE rank must be a nonnegative integer")
        self.config = SAREConfig(seed=seed, variant=variant)
        self.rank = rank
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed((seed + 1000003 * (rank + 1)) % (2**63))

    def state_dict(self) -> dict[str, Any]:
        return {"config": self.config.to_dict(), "rank": self.rank,
                "generator_device_type": torch.device(self.generator.device).type,
                "rng_state": self.generator.get_state().clone()}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if not isinstance(state, Mapping) or set(state) != {
            "config", "rank", "generator_device_type", "rng_state"
        }:
            raise ValueError("Native SARE resume requires complete private RNG and config state")
        if state["config"] != self.config.to_dict():
            raise ValueError("SARE resume config/version/seed mismatch (baseline and Gamma resumes are forbidden)")
        if state["rank"] != self.rank:
            raise ValueError("SARE resume RNG state belongs to a different rank")
        if state["generator_device_type"] != torch.device(self.generator.device).type:
            raise ValueError("SARE RNG device type changed; exact native resume is impossible")
        if not isinstance(state["rng_state"], Tensor) or state["rng_state"].dtype != torch.uint8:
            raise ValueError("SARE private RNG state is missing or invalid")
        try:
            self.generator.set_state(state["rng_state"].cpu())
        except (RuntimeError, TypeError) as exc:
            raise ValueError("SARE private RNG state is invalid") from exc

    @torch.no_grad()
    def augment(
        self, sar_packet: Tensor, *, global_step: int, keep_mask: Tensor | None = None,
        enabled: bool = True, flow_t: Tensor | None = None,
    ) -> tuple[Tensor, SAREStatistics]:
        if sar_packet.ndim != 4 or sar_packet.shape[1] not in (3, 4) or not sar_packet.is_floating_point():
            raise ValueError("SARE requires floating point B,3,H,W RGB or B,4,H,W RGB+presence")
        if not _same_generator_device(self.generator, sar_packet):
            raise ValueError("SARE generator and SAR must use the same device")
        if self.config.variant == DISCRETE_ENERGY_VARIANT:
            stats = SAREStatistics.zeros(sar_packet.device, variant=self.config.variant)
            return augment_discrete_energy(
                sar_packet, global_step=global_step, flow_t=flow_t, keep_mask=keep_mask,
                enabled=enabled, generator=self.generator, stats=stats)
        if self.config.variant in GEOSET_GAMMA_VARIANTS:
            stats = SAREStatistics.zeros(sar_packet.device, variant=self.config.variant)
            return augment_geoset_gamma(
                sar_packet, global_step=global_step, keep_mask=keep_mask,
                enabled=enabled, generator=self.generator, stats=stats, variant=self.config.variant)
        batch = sar_packet.shape[0]
        sarmae_variant = self.config.variant == SARMAE_PROGRESSIVE_VARIANT
        schedule = (sare_sarmae_schedule if sarmae_variant else sare_kappa0102_schedule
                    if self.config.variant == SARE_KAPPA_0102_VARIANT else sare_schedule)
        p, strength = schedule(global_step)
        if not enabled or not 60000 <= global_step < 120000:
            p = 0.
        eligible = torch.ones(batch, device=sar_packet.device, dtype=torch.bool)
        if sar_packet.shape[1] == 4:
            eligible &= sar_packet[:, 3].flatten(1).amax(dim=1) > 0
        if keep_mask is not None:
            if keep_mask.numel() != batch:
                raise ValueError("CFG keep_mask must have one value per SAR image")
            eligible &= keep_mask.to(device=sar_packet.device, dtype=torch.bool).reshape(batch)
        stats = SAREStatistics.zeros(sar_packet.device, variant=self.config.variant)
        raw, index = stats.raw, stats.INDEX
        raw[index["sample_count"]] = batch
        raw[index["eligible_count"]] = eligible.sum()
        raw[index["p_weighted_sum"]] = p * batch
        raw[index["kappa_weighted_sum"]] = strength * batch
        # Returning the input itself preserves all original bits, with no RNG
        # draws in the warmup, other phases, validation, or absent-condition case.
        if p == 0. or not bool(eligible.any()):
            return sar_packet, stats
        eligible_indices = eligible.nonzero(as_tuple=False).flatten()
        apply = torch.rand(eligible_indices.numel(), device=sar_packet.device, generator=self.generator) < p
        selected = eligible_indices[apply]
        count = selected.numel()
        if count == 0:
            return sar_packet, stats
        families = torch.randint(4, (count,), device=sar_packet.device, generator=self.generator)
        if sarmae_variant:
            looks = torch.randint(1, 5, (count,), device=sar_packet.device, generator=self.generator)
            scales = .5 * torch.rand(count, device=sar_packet.device, dtype=torch.float32, generator=self.generator)
            u = (sar_packet[selected, :3].float() + 1.) / 2.
            pre = sample_sarmae_preclip(u, families, looks, scales, strength, generator=self.generator)
            expected_energy = sarmae_expected_energy_sum(u, families, looks, scales, strength)
        else:
            # Preserve the original sampler's draw order and arithmetic exactly.
            looks = 8 * (1 + torch.randint(2, (count,), device=sar_packet.device, generator=self.generator))
            u = (sar_packet[selected, :3].float() + 1.) / 2.
            pre = sample_sare_preclip(u, families, looks, strength, generator=self.generator)
            expected_energy = (
                u.square().sum(dim=(1, 2, 3), dtype=torch.float64) * (strength * strength / looks.double())
            ).sum()
        post = pre.clamp(0., 1.)
        output = sar_packet.clone()
        output[selected, :3] = (2. * post - 1.).to(dtype=sar_packet.dtype)
        raw[index["applied_count"]] = count
        raw[index["gamma_count"]:index["uniform_count"] + 1] = torch.bincount(families, minlength=4)
        raw[index["value_count"]] = u.numel()
        raw[index["clipped_count"]] = ((pre < 0.) | (pre > 1.)).sum()
        raw[index["brightness_sum"]] = (post - u).sum(dtype=torch.float64)
        raw[index["preclip_energy_sum"]] = (pre - u).square().sum(dtype=torch.float64)
        raw[index["postclip_energy_sum"]] = (post - u).square().sum(dtype=torch.float64)
        raw[index["expected_energy_sum"]] = expected_energy
        return output, stats
