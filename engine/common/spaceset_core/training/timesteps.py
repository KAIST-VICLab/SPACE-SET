"""Training timestep distributions, importance weights and flow perturbation."""

from __future__ import annotations

import math

import torch

from reflow_pixel_model import validate_flow_time_convention


def sample_flow_timesteps(
    batch_size: int,
    device: torch.device,
    *,
    sampling: str,
    logit_mean: float,
    logit_std: float,
    terminal_eps: float,
    force_zero_t_ratio: float = 0.0,
    flow_time_convention: str = "unscaled",
) -> torch.Tensor:
    """Sample flow time, optionally reproducing the original eps-scaled run.

    The default leaves the sampled time unscaled. Legacy mode deliberately
    multiplies it by 1-eps before applying the same exact-t=0 mixture.
    """
    legacy = validate_flow_time_convention(flow_time_convention) == "legacy_eps_scaled"
    if (
        isinstance(force_zero_t_ratio, bool)
        or not math.isfinite(force_zero_t_ratio)
        or not 0.0 <= force_zero_t_ratio <= 1.0
    ):
        raise ValueError("force_zero_t_ratio must be finite and lie in [0, 1]")
    if sampling == "uniform":
        timesteps = torch.rand(batch_size, device=device)
    elif sampling == "logit_normal":
        logits = (
            torch.randn(batch_size, device=device) * logit_std + logit_mean
        )
        timesteps = torch.sigmoid(logits)
    else:
        raise ValueError(
            "flow timestep sampling must be 'uniform' or 'logit_normal', "
            f"got {sampling!r}"
        )
    if legacy:
        timesteps = timesteps * (1.0 - terminal_eps)
    # Keep the default sampler's RNG sequence unchanged. PointDiT forces only
    # the time to zero; the image at t=0 remains Gaussian noise.
    if force_zero_t_ratio > 0.0:
        mask_zero = torch.rand(timesteps.shape, device=device) < force_zero_t_ratio
        timesteps = timesteps.masked_fill(mask_zero, 0.0)
    return timesteps


def clean_side_selection_probability(
    *,
    sampling: str,
    clean_t_min: float,
    terminal_eps: float,
    logit_mean: float,
    logit_std: float,
    force_zero_t_ratio: float = 0.0,
    flow_time_convention: str = "unscaled",
) -> float:
    """Return ``P(t >= clean_t_min)`` for the configured flow sampler.

    PatchGAN is trained on a random clean-side subset. Its per-microbatch loss
    therefore needs the sampler probability rather than the realized selected
    count in its denominator; the latter biases a gradient-accumulated update
    whenever a microbatch selects no examples.
    """

    terminal_eps = float(terminal_eps)
    clean_t_min = float(clean_t_min)
    if (
        isinstance(force_zero_t_ratio, bool)
        or not math.isfinite(force_zero_t_ratio)
        or not 0.0 <= force_zero_t_ratio <= 1.0
    ):
        raise ValueError("force_zero_t_ratio must be finite and lie in [0, 1]")
    if (
        not math.isfinite(terminal_eps)
        or terminal_eps < 0.0
        or terminal_eps >= 1.0
    ):
        raise ValueError("terminal_eps must be finite and lie in [0, 1)")
    upper = (
        1.0 - terminal_eps
        if validate_flow_time_convention(flow_time_convention) == "legacy_eps_scaled"
        else 1.0
    )
    if (
        not math.isfinite(clean_t_min)
        or clean_t_min < 0.0
        or clean_t_min >= upper
    ):
        raise ValueError(
            f"clean_t_min must be finite and lie in [0, {upper:g})"
        )

    normalized_threshold = clean_t_min / upper
    if sampling == "uniform":
        probability = 1.0 - normalized_threshold
    elif sampling == "logit_normal":
        logit_mean = float(logit_mean)
        logit_std = float(logit_std)
        if not math.isfinite(logit_mean):
            raise ValueError("logit_mean must be finite")
        if not math.isfinite(logit_std) or logit_std <= 0.0:
            raise ValueError("logit_std must be finite and positive")
        if clean_t_min == 0.0:
            probability = 1.0
        else:
            logit_threshold = math.log(normalized_threshold) - math.log1p(-normalized_threshold)
            standardized = (logit_threshold - logit_mean) / logit_std
            probability = 0.5 * math.erfc(standardized / math.sqrt(2.0))
    else:
        raise ValueError(
            "flow timestep sampling must be 'uniform' or 'logit_normal', "
            f"got {sampling!r}"
        )

    # The atom at t=0 passes only a zero threshold. Positive clean-side gates
    # see the continuous part of the mixture with probability 1 - ratio.
    if clean_t_min > 0.0:
        probability *= 1.0 - force_zero_t_ratio

    # Runtime count tensors are float32. Reject a tail probability that would
    # round to zero there and turn inverse-probability scaling into infinity.
    if (
        not math.isfinite(probability)
        or probability < torch.finfo(torch.float32).tiny
        or probability > 1.0
    ):
        raise ValueError(
            "clean-side selection probability is not representable as a "
            f"positive float32 value: {probability!r}"
        )
    return probability


def clean_side_unbiased_loss_scale(
    local_selected: torch.Tensor,
    global_batch_size: torch.Tensor,
    *,
    selection_probability: float,
    num_processes: int,
) -> torch.Tensor:
    """Scale a rank-local selected-row mean for DDP and accumulation.

    DDP averages rank gradients and Accelerator averages accumulation
    microsteps. Multiplying a local selected-row mean by this scale produces
    ``sum(selected losses) / (global_batch_size * p)`` after the DDP mean, an
    unbiased estimator of the loss conditional on the clean-side gate.
    """

    probability = float(selection_probability)
    if (
        not math.isfinite(probability)
        or probability <= 0.0
        or probability > 1.0
    ):
        raise ValueError("selection_probability must lie in (0, 1]")
    if int(num_processes) != num_processes or num_processes < 1:
        raise ValueError("num_processes must be a positive integer")
    return (
        float(num_processes)
        * local_selected
        / (global_batch_size * probability)
    )


def gradient_accumulation_backward_scale(
    batch_index: int,
    *,
    total_batches: int,
    accumulation_steps: int,
) -> float:
    """Correct Accelerator's fixed ``1/K`` division for an epoch tail.

    Accelerator synchronizes at the end of a dataloader even when its final
    accumulation window has fewer than ``K`` microbatches, while ``backward``
    still divides every loss by ``K``. Multiplying the final remainder by
    ``K/remainder`` makes that update an average over the microbatches that
    actually exist. Logging should continue to use the unscaled loss.
    """

    if int(total_batches) != total_batches or total_batches < 1:
        raise ValueError("total_batches must be a positive integer")
    if int(accumulation_steps) != accumulation_steps or accumulation_steps < 1:
        raise ValueError("accumulation_steps must be a positive integer")
    if int(batch_index) != batch_index or not 0 <= batch_index < total_batches:
        raise ValueError("batch_index must lie in [0, total_batches)")
    remainder = int(total_batches) % int(accumulation_steps)
    if remainder and batch_index >= total_batches - remainder:
        return float(accumulation_steps) / float(remainder)
    return 1.0


def make_noisy_pixels(
    clean_eo: torch.Tensor,
    noise: torch.Tensor,
    flow_timesteps: torch.Tensor,
    *,
    gamma: float,
) -> torch.Tensor:
    """Linear pixel flow ``x_t = t*x0 + (1-t)*gamma*epsilon``."""
    if clean_eo.shape != noise.shape:
        raise ValueError(
            f"clean/noise shapes differ: {clean_eo.shape} vs {noise.shape}"
        )
    if flow_timesteps.numel() != clean_eo.shape[0]:
        raise ValueError("one flow timestep is required per image")
    t = flow_timesteps.to(clean_eo).reshape(-1, 1, 1, 1)
    return t * clean_eo + (1.0 - t) * gamma * noise
