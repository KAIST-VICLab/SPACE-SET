"""Connected two-step UFM for the joint-EO, SAR-CNN/gate PiT student.

The wrapper adds no parameters or state-dict prefixes. Both calls execute inside
one outer forward, so DDP sees the whole shared graph. SAR augmentation and the
second-call keep mask are sampled by the trainer once, outside recomputation.
"""
from __future__ import annotations

from typing import NamedTuple

import torch

from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT, pit_cdiff_rf_loss
from reflow_pit_model import PiTSARModel
from reflow_pit_frozen_dual_unroll_cfg_last_model import (
    _integration_precision,
    _require_full_sar,
    sample_euler2_cfg_last,
    scale_inherited_gradient,
)


class UFMTwoStepOutput(NamedTuple):
    first: torch.Tensor
    final: torch.Tensor
    midpoint: torch.Tensor
    first_repa: torch.Tensor | None
    final_repa: torch.Tensor | None
    relation: torch.Tensor | None
    first_variance: torch.Tensor
    final_variance: torch.Tensor


class UFMTwoStepLoss(NamedTuple):
    total: torch.Tensor
    first: torch.Tensor
    final: torch.Tensor


class PiTQXSUFMTwoStepModel(PiTSARModel):
    """Native Phase-B topology with two connected conditional training calls.

    Inference retains the ordinary PiTSARModel interface. In the training
    rollout, the first call always keeps SAR; only the second call may use a
    null condition. Its midpoint keeps the full first-call *forward* value
    while scaling the inherited gradient, by 0.1 by default.

    Checkpointing and trainability are configured by the trainer. In
    particular, no frozen-dual parameter whitelist is applied here: the learned
    SAR CNN, timestep gate and variance head remain part of the native model.
    """

    def forward(self, noisy_eo, flow_t, *, sar_tokens,
                condition_keep_mask=None, second_condition_keep_mask=None,
                return_repa_projection=False, return_pixel_variance=False,
                adapter_relation_target=None, unroll_two_step=False,
                unroll_inherited_grad_scale=None, **kwargs):
        if not unroll_two_step:
            if second_condition_keep_mask is not None:
                raise ValueError("second_condition_keep_mask is only valid for the two-call rollout")
            if unroll_inherited_grad_scale is not None:
                raise ValueError("Inherited gradient scaling is only valid for the two-call rollout")
            return super().forward(
                noisy_eo, flow_t, sar_tokens=sar_tokens,
                condition_keep_mask=condition_keep_mask,
                return_repa_projection=return_repa_projection,
                return_pixel_variance=return_pixel_variance,
                adapter_relation_target=adapter_relation_target, **kwargs,
            )
        if kwargs or adapter_relation_target is not None:
            raise ValueError("The two-step UFM rollout does not use additional model contexts or REL")
        if (self.pit_cdiff_rf_config is None
                or self.pit_cdiff_rf_config["variant"] != PIT_CDIFF_RF_BETA1_VARIANT):
            raise ValueError("Two-step UFM requires the beta1/full-scale PiT variance objective")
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

        scale = .1 if unroll_inherited_grad_scale is None else unroll_inherited_grad_scale
        # Validate before the first expensive forward, including NaN/bool values.
        scale_inherited_gradient(noisy_eo, scale)
        first, first_repa, first_variance = super().forward(
            noisy_eo, torch.zeros_like(flow_t), sar_tokens=sar_tokens,
            return_repa_projection=return_repa_projection,
            return_pixel_variance=True,
        )
        first = _integration_precision(first)
        first_for_midpoint = scale_inherited_gradient(first, scale)
        midpoint = noisy_eo + .5 * (first_for_midpoint - noisy_eo)
        final, final_repa, final_variance = super().forward(
            midpoint, flow_t, sar_tokens=sar_tokens,
            condition_keep_mask=second_condition_keep_mask,
            return_repa_projection=return_repa_projection,
            return_pixel_variance=True,
        )
        return UFMTwoStepOutput(
            first, _integration_precision(final), midpoint,
            first_repa, final_repa, None, first_variance, final_variance,
        )


def two_step_ufm_loss(output: UFMTwoStepOutput, target: torch.Tensor) -> UFMTwoStepLoss:
    """Average beta1 UFM at t=0 and t=0.5, with a live variance at each call.

    The velocity errors are a-y and 2(b-y). At t=0.5 the shared midpoint
    cancels between predicted and target velocities; writing the endpoint
    error directly avoids accidentally keeping an extra midpoint-gradient
    term. Only the squared residual gets the factor four, not the log-q term.

    The outer factor 0.5 averages the two calls. It is unrelated to the removed
    Gaussian-NLL factor: each call uses sg(q) * (error^2/q + log(q) + log(2*pi)).
    """
    first = pit_cdiff_rf_loss(
        output.first, target, output.first_variance, 0.,
        variant=PIT_CDIFF_RF_BETA1_VARIANT,
    )
    final = pit_cdiff_rf_loss(
        2. * output.final, 2. * target, output.final_variance, .5,
        variant=PIT_CDIFF_RF_BETA1_VARIANT,
    )
    return UFMTwoStepLoss(.5 * (first + final), first, final)


__all__ = [
    "PiTQXSUFMTwoStepModel", "UFMTwoStepOutput", "UFMTwoStepLoss",
    "two_step_ufm_loss", "sample_euler2_cfg_last", "scale_inherited_gradient",
]
