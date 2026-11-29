"""Sway timestep grids and the native Euler and Heun pixel samplers."""

from __future__ import annotations

import math

import torch

from reflow_pixel_model import validate_flow_time_convention, x0_to_flow_velocity
SWAY_SAMPLING_MIN_COEF = -1.0
SWAY_SAMPLING_MAX_COEF = 2.0 / (math.pi - 2.0)


def validate_sway_sampling_coef(
    sway_sampling_coef: float | None,
) -> float | None:
    """Validate coefficients that keep the F5 Sway transform monotone."""
    if sway_sampling_coef is None:
        return None
    coefficient = float(sway_sampling_coef)
    if not math.isfinite(coefficient):
        raise ValueError("sway_sampling_coef must be finite")
    if not (
        SWAY_SAMPLING_MIN_COEF
        <= coefficient
        <= SWAY_SAMPLING_MAX_COEF
    ):
        raise ValueError(
            "sway_sampling_coef must preserve an increasing flow schedule: "
            f"[{SWAY_SAMPLING_MIN_COEF}, "
            f"{SWAY_SAMPLING_MAX_COEF:.8f}]"
        )
    return coefficient


def flow_inference_timesteps(
    num_inference_steps: int,
    *,
    timestep_eps: float,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    sway_sampling_coef: float | None = None,
    flow_time_convention: str = "unscaled",
) -> torch.Tensor:
    """Build the ReFlow sampling grid, optionally warped with F5 Sway.

    Unscaled mode defines N intervals on [0,1]. Legacy mode reproduces the
    original N-point [0,1-eps] grid, including its final x0 prediction time.
    """
    legacy = validate_flow_time_convention(flow_time_convention) == "legacy_eps_scaled"
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    coefficient = validate_sway_sampling_coef(sway_sampling_coef)
    terminal_time = 1.0 - float(timestep_eps) if legacy else 1.0
    point_count = num_inference_steps if legacy else num_inference_steps + 1
    uniform = torch.linspace(
        0.0,
        terminal_time,
        point_count,
        device=device,
        dtype=dtype,
    )
    if coefficient is None or coefficient == 0.0 or num_inference_steps == 1:
        return uniform

    progress = (
        torch.linspace(0.0, 1.0, point_count, device=device, dtype=dtype)
        if legacy else uniform
    )
    progress = progress + coefficient * (
        torch.cos(torch.pi * 0.5 * progress) - 1.0 + progress
    )
    timesteps = terminal_time * progress if legacy else progress
    # Preserve both boundaries exactly despite finite-precision cosine.
    timesteps[0] = 0.0
    timesteps[-1] = terminal_time
    if not torch.all(timesteps[1:] > timesteps[:-1]):
        raise ValueError(
            "sway_sampling_coef produced a non-increasing flow schedule"
        )
    return timesteps


@torch.no_grad()
def heun_sample_x0(
    model,
    sar_tokens: torch.Tensor,
    *,
    height: int,
    width: int,
    num_inference_steps: int,
    gamma: float,
    timestep_eps: float,
    guidance_scale: float,
    initial_noise: torch.Tensor | None = None,
    sway_sampling_coef: float | None = None,
    guidance_interval_min: float = 0.0,
    guidance_interval_max: float = 1.0,
    flow_time_convention: str = "unscaled",
    step_callback=None,
) -> torch.Tensor:
    """Heun-integrate an x0-parameterized pixel flow with cached SAR tokens.

    Use the original pixel sampler's full [0, 1] grid: Heun on the first N-1
    intervals, then return x0 at the last grid point below 1. The denominator
    floor does not move that point in unscaled mode. Explicit legacy mode uses
    N points on [0,1-eps] and returns x0 at the final point instead.
    Classifier-free guidance uses the same zero
    SAR-token null condition that is sampled row-wise during training.
    Guidance is applied only inside the inclusive interval in physical flow
    time (0=noise, 1=clean); outside it the conditional prediction is used.

    ``step_callback``, when supplied, receives keyword arguments ``step_index``,
    ``timestep``, ``state``, ``conditional``, ``configured`` and
    ``effective_guidance_scale`` once at each committed trajectory point,
    including the final x0 prediction. Provisional Euler/corrector evaluations
    are excluded. Tensor arguments are borrowed and must be treated as
    read-only; recorders should detach and clone any values they retain.
    Recording reuses existing model evaluations and does not add forward calls.
    """
    return _sample_x0(
        model,
        sar_tokens,
        sampler="heun",
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        gamma=gamma,
        timestep_eps=timestep_eps,
        guidance_scale=guidance_scale,
        initial_noise=initial_noise,
        sway_sampling_coef=sway_sampling_coef,
        guidance_interval_min=guidance_interval_min,
        guidance_interval_max=guidance_interval_max,
        flow_time_convention=flow_time_convention,
        step_callback=step_callback,
    )


@torch.no_grad()
def euler_sample_x0(
    model,
    sar_tokens: torch.Tensor,
    *,
    height: int,
    width: int,
    num_inference_steps: int,
    gamma: float,
    timestep_eps: float,
    guidance_scale: float,
    initial_noise: torch.Tensor | None = None,
    sway_sampling_coef: float | None = None,
    guidance_interval_min: float = 0.0,
    guidance_interval_max: float = 1.0,
    flow_time_convention: str = "unscaled",
    step_callback=None,
) -> torch.Tensor:
    """Euler-integrate an x0 flow using the same grid and CFG as Heun.

    Update the state on the first N-1 intervals, then return the terminal x0
    prediction, matching ``heun_sample_x0`` for both time conventions. This
    takes N denoiser evaluations before accounting for classifier-free guidance;
    Heun takes 2N-1. The callback has the same committed-point contract as Heun
    and adds no model evaluations.
    """
    return _sample_x0(
        model,
        sar_tokens,
        sampler="euler",
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        gamma=gamma,
        timestep_eps=timestep_eps,
        guidance_scale=guidance_scale,
        initial_noise=initial_noise,
        sway_sampling_coef=sway_sampling_coef,
        guidance_interval_min=guidance_interval_min,
        guidance_interval_max=guidance_interval_max,
        flow_time_convention=flow_time_convention,
        step_callback=step_callback,
    )


def _sample_x0(
    model,
    sar_tokens: torch.Tensor,
    *,
    sampler: str,
    height: int,
    width: int,
    num_inference_steps: int,
    gamma: float,
    timestep_eps: float,
    guidance_scale: float,
    initial_noise: torch.Tensor | None,
    sway_sampling_coef: float | None,
    guidance_interval_min: float,
    guidance_interval_max: float,
    flow_time_convention: str,
    step_callback,
) -> torch.Tensor:
    """Share schedule, guidance, and recording across the two integrators."""
    legacy = validate_flow_time_convention(flow_time_convention) == "legacy_eps_scaled"
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    if guidance_scale < 1:
        raise ValueError("guidance_scale must be at least one")
    if (
        isinstance(guidance_interval_min, bool)
        or isinstance(guidance_interval_max, bool)
        or not math.isfinite(float(guidance_interval_min))
        or not math.isfinite(float(guidance_interval_max))
        or not 0.0 <= guidance_interval_min < guidance_interval_max <= 1.0
    ):
        raise ValueError("guidance interval must satisfy 0 <= min < max <= 1 with finite bounds")
    batch = sar_tokens.shape[0]
    expected = (batch, 3, height, width)
    if initial_noise is None:
        initial_noise = torch.randn(
            expected,
            device=sar_tokens.device,
            dtype=sar_tokens.dtype,
        )
    if tuple(initial_noise.shape) != expected:
        raise ValueError(
            f"initial_noise must have shape {expected}, got "
            f"{tuple(initial_noise.shape)}"
        )
    pixels = gamma * initial_noise
    timesteps = flow_inference_timesteps(
        num_inference_steps,
        timestep_eps=timestep_eps,
        device=pixels.device,
        dtype=torch.float32,
        sway_sampling_coef=sway_sampling_coef,
        flow_time_convention=flow_time_convention,
    )
    null_tokens = (
        torch.zeros_like(sar_tokens) if guidance_scale != 1.0 else None
    )
    # Resolve the tiny grid once, avoiding a device/host synchronization after
    # every denoiser evaluation. Tensor comparisons preserve exact FP32 bounds.
    guidance_active = (
        (timesteps >= guidance_interval_min) & (timesteps <= guidance_interval_max)
    ).tolist()

    def predict_x0(state, scalar_t, apply_guidance, *, step_index=None):
        t_batch = scalar_t.expand(batch)
        conditional = model(state, t_batch, sar_tokens=sar_tokens)
        if null_tokens is None or not apply_guidance:
            configured = conditional
        else:
            unconditional = model(state, t_batch, sar_tokens=null_tokens)
            configured = unconditional + guidance_scale * (conditional - unconditional)
        if step_callback is not None and step_index is not None:
            step_callback(
                step_index=step_index,
                timestep=scalar_t,
                state=state,
                conditional=conditional,
                configured=configured,
                effective_guidance_scale=(
                    float(guidance_scale) if null_tokens is not None and apply_guidance else 1.0
                ),
            )
        return configured

    def velocity(state, scalar_t, apply_guidance, *, step_index=None):
        prediction = predict_x0(state, scalar_t, apply_guidance, step_index=step_index)
        return x0_to_flow_velocity(
            prediction,
            state,
            scalar_t.expand(batch),
            eps=timestep_eps,
        )

    for step in range(num_inference_steps - 1):
        t, t_next = timesteps[step], timesteps[step + 1]
        dt = t_next - t
        first = velocity(pixels, t, guidance_active[step], step_index=step)
        euler = pixels + dt * first
        if sampler == "heun":
            second = velocity(euler, t_next, guidance_active[step + 1])
            pixels = pixels + dt * 0.5 * (first + second)
        else:
            pixels = euler

    final_index = -1 if legacy else -2
    return predict_x0(
        pixels, timesteps[final_index], guidance_active[final_index],
        step_index=num_inference_steps - 1,
    )
