"""Two connected Euler calls in a single DDP forward, with unchanged weights."""
from __future__ import annotations

from typing import NamedTuple

import torch

from reflow_pit_frozen_dual_cfgdistill90k_train import PiTFrozenDualSAR90KModel


class EulerTwoStepOutput(NamedTuple):
    first: torch.Tensor
    final: torch.Tensor
    midpoint: torch.Tensor
    first_repa: torch.Tensor | None
    final_repa: torch.Tensor | None
    relation: torch.Tensor | None
    first_variance: torch.Tensor | None = None
    final_variance: torch.Tensor | None = None


class PiTFrozenDualUnrollModel(PiTFrozenDualSAR90KModel):
    """Training-only rollout with no new parameters or state-dict prefixes.

    Calling both denoising steps inside one DDP forward keeps its reducer and
    non-reentrant activation checkpointing aware of the complete shared graph.
    Ordinary forwards retain the original one-call inference interface.
    """

    def forward(self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask=None,
                return_repa_projection=False, adapter_relation_target=None,
                unroll_two_step=False, **kwargs):
        common = dict(sar_tokens=sar_tokens, condition_keep_mask=condition_keep_mask,
                      return_repa_projection=return_repa_projection)
        if not unroll_two_step:
            return super().forward(noisy_eo, flow_t, adapter_relation_target=adapter_relation_target,
                                   **common, **kwargs)
        if kwargs:
            raise ValueError("The connected Euler objective does not use additional model contexts")
        if flow_t.shape != (noisy_eo.shape[0],) or not bool((flow_t == .5).all()):
            raise ValueError("Rollout loss consumers must use the final call's t=0.5")
        if condition_keep_mask is not None and not bool((condition_keep_mask == 1).all()):
            raise ValueError("Both connected Euler calls must retain their SAR condition")

        # REL compares frozen SAR/clean-EO adapters and is independent of the
        # denoising state. Compute it once, without doubling its scalar weight.
        first_output = super().forward(
            noisy_eo, torch.zeros_like(flow_t), adapter_relation_target=adapter_relation_target,
            **common,
        )
        relation = None
        if adapter_relation_target is not None:
            first_output, relation = first_output
        if return_repa_projection:
            first, first_repa = first_output
        else:
            first, first_repa = first_output, None

        # Accelerate promotes each ordinary forward's AMP output to FP32
        # before native Euler integration. Our inner call bypasses that outer
        # wrapper, so reproduce its promotion here (while retaining autograd).
        if first.dtype in (torch.float16, torch.bfloat16):
            first = first.float()
        # Match the native Euler sampler's operation order and precision.
        # Never detach, clamp, or mix GT into this student-generated state.
        midpoint = noisy_eo + .5 * (first - noisy_eo)
        final_output = super().forward(midpoint, flow_t, **common)
        if return_repa_projection:
            final, final_repa = final_output
        else:
            final, final_repa = final_output, None
        return EulerTwoStepOutput(first, final, midpoint, first_repa, final_repa, relation)


__all__ = ["PiTFrozenDualUnrollModel", "EulerTwoStepOutput"]
