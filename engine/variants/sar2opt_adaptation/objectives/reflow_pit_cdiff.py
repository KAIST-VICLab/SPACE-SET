"""Released-code-style C-Diff variance loss adapted to pixel flow matching.

The default arm's shared-feature gradient, Gaussian NLL kernel, variance
initialization and bounds follow C-DiffSET's released implementation. The
velocity target, RF exponent and optional beta1/full-coefficient ablation are
explicit adaptations, not official RF results.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


PIT_CDIFF_RF_VARIANT = "pit_velocity_cdiff_rf_v1"
PIT_CDIFF_RF_BETA1_FULL_VARIANT = "pit_velocity_cdiff_rf_beta1_full_v1"
# QXS Phase B was saved under this distinct identity. Its complete recorded
# head/loss contract matches beta1/full v1, except for variant and version.
# Preserve the identity when loading and saving; never rewrite source metadata.
PIT_CDIFF_RF_BETA1_FULL_V2_VARIANT = "pit_velocity_cdiff_beta1_full_v2"
PIT_CDIFF_RF_BETA1_FULL_VARIANTS = (
    PIT_CDIFF_RF_BETA1_FULL_VARIANT, PIT_CDIFF_RF_BETA1_FULL_V2_VARIANT,
)
PIT_CDIFF_RF_VARIANTS = (PIT_CDIFF_RF_VARIANT, *PIT_CDIFF_RF_BETA1_FULL_VARIANTS)
VARIANCE_MIN = 1e-6
VARIANCE_MAX = 10.0


def pit_cdiff_rf_config(variant: str = PIT_CDIFF_RF_VARIANT) -> dict:
    """Immutable model/loss identity stored separately from legacy PiT config."""
    if variant not in PIT_CDIFF_RF_VARIANTS:
        raise ValueError("Unsupported PiT C-Diff RF variant")
    result = {
        "enabled": True,
        "variant": PIT_CDIFF_RF_VARIANT,
        "version": 1,
        "head": "linear_on_final_normalized_pit_pixels",
        "input_channels": 16,
        "output_channels": 1,
        "shared_over_rgb": True,
        "head_initialization": "zero_weight_and_bias",
        "initial_variance": 1.0,
        "variance_min": VARIANCE_MIN,
        "variance_max": VARIANCE_MAX,
        "variance_parameterization": "softplus_offset_plus_floor_then_clamp",
        "detach_feature_input": False,
        "detach_outer_variance_weight": True,
        "detach_inner_variance": False,
        "prediction_domain": "pixel_velocity",
        "velocity_denominator_floor": 0.05,
        "exponent": "t_over_sqrt_t2_plus_one_minus_t2",
        "flow_gamma": 1.0,
        "kernel_factor": 0.5,
        "loss_multiplier": 1.0,
        "include_log_2pi": True,
        "reduction": "mean_BCHW",
        "head_and_loss_precision": "float32",
        "auxiliary_confidence_weighting": False,
        "inference_variance_feedback": False,
    }
    if variant in PIT_CDIFF_RF_BETA1_FULL_VARIANTS:
        # Explicit RF ablation: this is not the released C-DiffSET loss recipe.
        result.update(variant=variant, exponent="constant_one", kernel_factor=1.0)
    if variant == PIT_CDIFF_RF_BETA1_FULL_V2_VARIANT:
        result["version"] = 2
    return result


def normalize_pit_cdiff_rf_config(config: Mapping | None) -> dict | None:
    if config is None:
        return None
    if not isinstance(config, Mapping):
        raise TypeError("pit_cdiff_rf_config must be a mapping or None")
    value = dict(config)
    if type(value.get("enabled", False)) is not bool:
        raise TypeError("pit_cdiff_rf_config.enabled must be a boolean")
    expected = pit_cdiff_rf_config(value.get("variant", PIT_CDIFF_RF_VARIANT))
    if set(value) - set(expected):
        raise ValueError("Unknown pit_cdiff_rf_config options")
    if not value.get("enabled", False):
        if set(value) - {"enabled"}:
            raise ValueError("Disabled PiT C-Diff RF must not specify an active recipe")
        return None
    if (value.get("variant") == PIT_CDIFF_RF_BETA1_FULL_V2_VARIANT
            and set(value) != set(expected)):
        # A saved v2 identity is accepted only with its complete audited schema.
        # Default filling could hide an unverified historical recipe difference.
        raise ValueError("QXS beta1/full v2 requires the complete pit_cdiff_rf_config")
    merged = {**expected, **value}
    for key, wanted in expected.items():
        actual = merged[key]
        if type(actual) is not type(wanted) or actual != wanted:
            raise ValueError(f"Unsupported pit_cdiff_rf_config field: {key}")
    return merged


def config_from_args(args) -> dict | None:
    enabled = getattr(args, "pit_cdiff_rf", False)
    if type(enabled) is not bool:
        raise TypeError("pit_cdiff_rf must be a boolean")
    variant = getattr(args, "pit_cdiff_rf_variant", PIT_CDIFF_RF_VARIANT)
    config = pit_cdiff_rf_config(variant)
    return config if enabled else None


class PiTPixelVarianceHead(nn.Module):
    """One variance per packed pixel; input features intentionally stay live."""

    def __init__(self, pixel_dim: int = 16):
        super().__init__()
        if type(pixel_dim) is not int or pixel_dim != 16:
            raise ValueError("PiT C-Diff RF requires 16-channel final pixel features")
        self.pixel_dim = pixel_dim
        # Linear's default constructor samples weights before zeroing. Preserve
        # the existing diffusion/data/augmentation RNG sequence even in tests
        # and when this module is constructed independently of the PiT wrapper.
        with torch.random.fork_rng(devices=[]):
            self.linear = nn.Linear(pixel_dim, 1, device="cpu", dtype=torch.float32)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.init_var_offset = math.log(math.expm1(1.0 - VARIANCE_MIN))

    def forward(self, normalized_pixels: Tensor) -> Tensor:
        if (not isinstance(normalized_pixels, Tensor) or normalized_pixels.ndim != 3
                or normalized_pixels.shape[-1] != self.pixel_dim
                or min(normalized_pixels.shape) < 1):
            raise ValueError("Variance head expects packed [B*patches, pixels, 16] features")
        if not normalized_pixels.is_floating_point():
            raise TypeError("Variance features must be floating point")
        if normalized_pixels.device != self.linear.weight.device:
            raise ValueError("Variance head and features must share a device")
        # No detach: both the mean and variance branches update shared features.
        # Explicit casts retain autograd even if a loaded model was cast to bf16.
        with torch.autocast(device_type=normalized_pixels.device.type, enabled=False):
            raw = F.linear(normalized_pixels.float(), self.linear.weight.float(),
                           self.linear.bias.float())
            variance = F.softplus(raw + self.init_var_offset) + VARIANCE_MIN
            return variance.clamp(VARIANCE_MIN, VARIANCE_MAX)


def pit_cdiff_rf_exponent(flow_t: Tensor | float, *, variant: str = PIT_CDIFF_RF_VARIANT) -> Tensor:
    """Return the immutable arm's exponent, validating t for both recipes."""
    if variant not in PIT_CDIFF_RF_VARIANTS:
        raise ValueError("Unsupported PiT C-Diff RF variant")
    if isinstance(flow_t, bool):
        raise TypeError("flow_t must be a real scalar or tensor")
    times = torch.as_tensor(flow_t).float()
    if not torch.isfinite(times).all() or not ((times >= 0) & (times <= 1)).all():
        raise ValueError("flow_t must contain finite values in [0,1]")
    if variant in PIT_CDIFF_RF_BETA1_FULL_VARIANTS:
        return torch.ones_like(times)
    return times / torch.sqrt(times.square() + (1.0 - times).square())


def pit_cdiff_rf_loss(predicted_velocity: Tensor, target_velocity: Tensor,
                     variance: Tensor, flow_t: Tensor | float, *,
                     variant: str = PIT_CDIFF_RF_VARIANT) -> Tensor:
    """Gaussian beta-NLL with ONLY the outer variance power detached.

    The original arm keeps its time-dependent exponent and 0.5 coefficient.
    The explicit beta1/full arm uses exponent1 and coefficient1: its direct
    prediction gradient matches ordinary MSE for every positive q, while the
    non-detached variance branch still contributes to shared feature gradients.
    """
    recipe = pit_cdiff_rf_config(variant)
    for name, value in (("predicted_velocity", predicted_velocity),
                        ("target_velocity", target_velocity), ("variance", variance)):
        if not isinstance(value, Tensor) or not value.is_floating_point():
            raise TypeError(f"{name} must be a floating-point tensor")
    if (predicted_velocity.ndim != 4 or predicted_velocity.shape[1] != 3
            or min(predicted_velocity.shape) < 1):
        raise ValueError("predicted_velocity must have nonempty [B,3,H,W] shape")
    if target_velocity.shape != predicted_velocity.shape:
        raise ValueError("target_velocity must match predicted_velocity shape")
    batch, _, height, width = predicted_velocity.shape
    if variance.shape != (batch, 1, height, width):
        raise ValueError("variance must have RGB-shared [B,1,H,W] shape")
    if (variance.device != predicted_velocity.device
            or target_velocity.device != predicted_velocity.device):
        raise ValueError("Prediction, target and variance must share a device")
    times = torch.as_tensor(flow_t, device=predicted_velocity.device)
    times = times.expand(batch) if times.ndim == 0 else times
    if times.shape != (batch,):
        raise ValueError("flow_t must be a scalar or [B]")
    with torch.autocast(device_type=predicted_velocity.device.type, enabled=False):
        prediction = predicted_velocity.float()
        target = target_velocity.float()
        q = variance.float()
        if not torch.isfinite(q).all() or not (q > 0).all():
            raise ValueError("variance must contain finite positive values")
        exponent = pit_cdiff_rf_exponent(times, variant=variant).view(batch, 1, 1, 1)
        outer_weight = q.detach().pow(exponent)
        nll = recipe["kernel_factor"] * ((prediction - target).square() / q
                                         + q.log() + math.log(2.0 * math.pi))
        return (outer_weight * nll).mean()


__all__ = ["PIT_CDIFF_RF_VARIANT", "PIT_CDIFF_RF_BETA1_FULL_VARIANT",
           "PIT_CDIFF_RF_BETA1_FULL_V2_VARIANT", "PIT_CDIFF_RF_BETA1_FULL_VARIANTS",
           "PIT_CDIFF_RF_VARIANTS",
           "VARIANCE_MIN", "VARIANCE_MAX",
           "pit_cdiff_rf_config", "normalize_pit_cdiff_rf_config", "config_from_args",
           "PiTPixelVarianceHead", "pit_cdiff_rf_exponent", "pit_cdiff_rf_loss"]
