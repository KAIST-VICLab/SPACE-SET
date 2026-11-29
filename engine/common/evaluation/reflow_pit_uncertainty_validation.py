"""Observe the PiT variance head without changing the sampling trajectory."""
from __future__ import annotations

import torch


class PiTConditionalUncertaintyCapture:
    """Keep conditional q_v at the last committed denoiser evaluation.

    The sampler preserves the original SAR tensor for conditional calls and
    passes a distinct zero tensor for CFG's null branch. Identity therefore
    also distinguishes an originally all-zero SAR input. No extra generator
    call or RNG draw is needed; the small existing variance head runs alongside
    conditional RGB predictions. Only the final map is copied to the CPU.
    """

    def __init__(self, model, sar_tokens, *, num_inference_steps):
        if type(num_inference_steps) is not int or num_inference_steps < 1:
            raise ValueError("num_inference_steps must be a positive integer")
        self.model = model
        self.sar_tokens = sar_tokens
        self.final_step = num_inference_steps - 1
        self.record = None
        self._variance = self._time = None

    @torch.no_grad()
    def __call__(self, state, timestep, *, sar_tokens):
        if sar_tokens is not self.sar_tokens:
            return self.model(state, timestep, sar_tokens=sar_tokens)
        output = self.model(state, timestep, sar_tokens=sar_tokens,
                            return_pixel_variance=True)
        if not isinstance(output, tuple) or len(output) != 3:
            raise RuntimeError("PiT uncertainty requires (prediction, repa, variance)")
        prediction, _repa, variance = output
        expected = (prediction.shape[0], 1, *prediction.shape[-2:])
        if not isinstance(variance, torch.Tensor) or variance.shape != expected:
            raise RuntimeError("PiT uncertainty requires RGB-shared [B,1,H,W] variance")
        self._variance, self._time = variance.detach(), timestep.detach()
        return prediction

    @torch.no_grad()
    def step_callback(self, *, step_index, timestep, effective_guidance_scale, **_unused):
        if step_index != self.final_step:
            return
        if self._variance is None or self._time is None:
            raise RuntimeError("Final PiT uncertainty callback has no conditional variance")
        if not torch.all(self._time == timestep):
            raise RuntimeError("PiT uncertainty timestep differs from the sampling evaluation")
        self.record = {
            "values": self._variance.float().cpu().clone(),
            "timestep": float(timestep),
            "step_index": int(step_index),
            "effective_guidance_scale": float(effective_guidance_scale),
            "head_class": "PiTPixelVarianceHead",
            "head_branch": "conditional_only_no_cfg_combination",
        }
        self._variance = self._time = None
