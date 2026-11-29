"""Connected Euler2 with second-call SAR dropout and last-call-only CFG."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch

from reflow_pit_frozen_dual_unroll_model import (
    EulerTwoStepOutput,
    PiTFrozenDualUnrollModel,
)


def _require_full_sar(sar_tokens, batch_size):
    if (not isinstance(sar_tokens, torch.Tensor) or sar_tokens.ndim != 4
            or sar_tokens.shape[:2] != (batch_size, 4)
            or not bool((sar_tokens[:, 3:4] == 1).all())):
        raise ValueError("The first call requires the original packed SAR with presence=1")


def _integration_precision(prediction):
    # Ordinary Accelerate forwards promote AMP outputs before Euler arithmetic.
    # Inner unrolled forwards bypass that wrapper and must do the same here.
    return prediction.float() if prediction.dtype in (torch.float16, torch.bfloat16) else prediction


def scale_inherited_gradient(value, scale):
    """Keep the forward value while scaling only gradients through this edge.

    Apply this to the copy of the first endpoint used by the midpoint. Local
    first-call losses must retain the original endpoint/features, and the
    second call's own parameter gradients do not pass through this edge.
    """
    if (isinstance(scale, bool) or not isinstance(scale, (int, float))
            or not math.isfinite(scale) or not 0. <= scale <= 1.):
        raise ValueError("Inherited gradient scale must be finite and between zero and one")
    if scale == 1.:
        return value
    detached = value.detach()
    return detached + scale * (value - detached)


class PiTFrozenDualUnrollCFGLastModel(PiTFrozenDualUnrollModel):
    """Keep source state keys and share one student across both connected calls.

    The caller samples ``second_condition_keep_mask``. No dropout is sampled
    here, and the first call/REL always retain SAR. Null second-call examples
    still receive the same SAR-derived midpoint. Its inherited gradient can
    be scaled without changing either forward values or first-call losses.
    """

    def disable_gradient_checkpointing(self):
        """Disable both backbone recomputation and inherited PiT recomputation."""
        super().disable_gradient_checkpointing()
        self.pixel_pit.gradient_checkpointing = False

    def forward(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask=None,
                second_condition_keep_mask=None, return_repa_projection=False,
                adapter_relation_target=None, unroll_two_step=False,
                unroll_inherited_grad_scale=1., return_pixel_variance=False, **kwargs):
        if not unroll_two_step:
            if second_condition_keep_mask is not None:
                raise ValueError("second_condition_keep_mask is only valid for the two-call rollout")
            if unroll_inherited_grad_scale != 1.:
                raise ValueError("Inherited gradient scaling is only valid for the training rollout")
            return super().forward(
                noisy_eo, flow_t, sar_tokens=sar_tokens,
                condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection,
                adapter_relation_target=adapter_relation_target,
                return_pixel_variance=return_pixel_variance, **kwargs,
            )
        if kwargs:
            raise ValueError("The connected Euler objective does not use additional model contexts")
        batch_size = noisy_eo.shape[0]
        if (not isinstance(flow_t, torch.Tensor) or flow_t.shape != (batch_size,)
                or not bool((flow_t == .5).all())):
            raise ValueError("Rollout loss consumers must use the final call's t=0.5")
        _require_full_sar(sar_tokens, batch_size)
        if condition_keep_mask is not None:
            self._validate_condition_keep_mask(condition_keep_mask, batch_size=batch_size)
            if not bool((condition_keep_mask == 1).all()):
                raise ValueError("The first Euler call must retain every SAR condition")
        if second_condition_keep_mask is not None:
            self._validate_condition_keep_mask(second_condition_keep_mask, batch_size=batch_size)
            if not bool(((second_condition_keep_mask == 0)
                         | (second_condition_keep_mask == 1)).all()):
                raise ValueError("The second-call SAR keep mask must contain only zero or one")

        # REL is computed exactly once from the original full SAR, independently
        # of second-call dropout. No global mask can affect this first call.
        first_output = super().forward(
            noisy_eo, torch.zeros_like(flow_t), sar_tokens=sar_tokens,
            return_repa_projection=return_repa_projection,
            adapter_relation_target=adapter_relation_target,
            return_pixel_variance=return_pixel_variance,
        )
        relation = None
        if adapter_relation_target is not None:
            first_output, relation = first_output
        first_variance = final_variance = None
        if return_pixel_variance:
            first, first_repa, first_variance = first_output
        elif return_repa_projection:
            first, first_repa = first_output
        else:
            first, first_repa = first_output, None
        first = _integration_precision(first)
        first_for_midpoint = scale_inherited_gradient(first, unroll_inherited_grad_scale)
        midpoint = noisy_eo + .5 * (first_for_midpoint - noisy_eo)
        final_output = super().forward(
            midpoint, flow_t, sar_tokens=sar_tokens,
            condition_keep_mask=second_condition_keep_mask,
            return_repa_projection=return_repa_projection,
            return_pixel_variance=return_pixel_variance,
        )
        if return_pixel_variance:
            final, final_repa, final_variance = final_output
        elif return_repa_projection:
            final, final_repa = final_output
        else:
            final, final_repa = final_output, None
        return EulerTwoStepOutput(first, final, midpoint, first_repa, final_repa, relation,
                                  first_variance, final_variance)


class EulerTwoStepCFGLastOutput(NamedTuple):
    first: torch.Tensor
    midpoint: torch.Tensor
    conditional: torch.Tensor
    unconditional: torch.Tensor | None
    guided: torch.Tensor


@torch.no_grad()
def sample_euler2_cfg_last(model, sar_tokens, initial_noise, guidance_scale=2.5):
    """Return paired CFG1/CFG-s endpoints from one unchanged Euler midpoint.

    Scale one uses two model calls; scales above one use exactly three. All
    endpoints remain unclamped. The caller owns eval mode, autocast and the
    final image/metric range policy. The null call uses the model's native
    post-adapter mask, leaving the original packed SAR tensor unchanged.
    """
    if (isinstance(guidance_scale, bool) or not isinstance(guidance_scale, (int, float))
            or not math.isfinite(guidance_scale) or guidance_scale < 1.):
        raise ValueError("guidance_scale must be finite and at least one")
    if (not isinstance(initial_noise, torch.Tensor) or initial_noise.ndim != 4
            or initial_noise.shape[0] < 1 or initial_noise.shape[1] != 3
            or not initial_noise.is_floating_point()):
        raise ValueError("initial_noise must be a floating RGB BCHW tensor")
    batch_size = initial_noise.shape[0]
    _require_full_sar(sar_tokens, batch_size)
    if (sar_tokens.shape[2:] != initial_noise.shape[2:]
            or sar_tokens.device != initial_noise.device):
        raise ValueError("SAR and initial noise must share their spatial shape and device")
    t0 = torch.zeros(batch_size, device=initial_noise.device, dtype=torch.float32)
    half = torch.full_like(t0, .5)
    first = _integration_precision(model(initial_noise, t0, sar_tokens=sar_tokens))
    midpoint = initial_noise + .5 * (first - initial_noise)
    conditional = _integration_precision(model(midpoint, half, sar_tokens=sar_tokens))
    if guidance_scale == 1.:
        return EulerTwoStepCFGLastOutput(first, midpoint, conditional, None, conditional)
    unconditional = _integration_precision(model(
        midpoint, half, sar_tokens=sar_tokens,
        condition_keep_mask=torch.zeros(batch_size, device=sar_tokens.device, dtype=torch.bool),
    ))
    guided = unconditional + guidance_scale * (conditional - unconditional)
    return EulerTwoStepCFGLastOutput(first, midpoint, conditional, unconditional, guided)


__all__ = [
    "PiTFrozenDualUnrollCFGLastModel", "EulerTwoStepCFGLastOutput",
    "sample_euler2_cfg_last", "scale_inherited_gradient",
]
