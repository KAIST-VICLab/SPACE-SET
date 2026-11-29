"""Record conditional uncertainty from the actual final sampling evaluation."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


class ConditionalUncertaintyCapture:
    """A sampler callable which retains only the latest conditional features.

    CFG's unconditional call must not overwrite them. The existing samplers
    pass the original SAR token object to conditional calls and a distinct
    zero tensor to unconditional calls, including when SAR itself is all zero.
    The head runs once, at the final committed callback, without another G call.
    """

    def __init__(self, model, head, sar_tokens, *, patch_size, context_mode, num_inference_steps):
        if patch_size < 1 or num_inference_steps < 1:
            raise ValueError("patch_size and num_inference_steps must be positive")
        self.model, self.head, self.sar_tokens = model, head, sar_tokens
        self.patch_size, self.context_mode = patch_size, context_mode
        self.final_step = num_inference_steps - 1
        self.record = None
        self._context = None
        self._output_size = None
        self._time = None

    @torch.no_grad()
    def __call__(self, state, timestep, *, sar_tokens):
        if sar_tokens is not self.sar_tokens:
            return self.model(state, timestep, sar_tokens=sar_tokens)
        output = self.model(
            state, timestep, sar_tokens=sar_tokens,
            return_confidence_context=True, confidence_context=self.context_mode,
        )
        if not isinstance(output, tuple) or len(output) != 3 or output[2] is None:
            raise RuntimeError("Uncertainty visualization requires the model's confidence context")
        prediction, _repa, context = output
        self._context = context.detach()
        self._output_size = tuple(prediction.shape[-2:])
        self._time = timestep.detach()
        return prediction

    @torch.no_grad()
    def step_callback(self, *, step_index, timestep, effective_guidance_scale, **_unused):
        if step_index != self.final_step:
            return
        if self._context is None or self._output_size is None:
            raise RuntimeError("Final uncertainty callback has no conditional features")
        if not torch.all(self._time == timestep):
            raise RuntimeError("Uncertainty context does not match the final sampling timestep")
        height, width = self._output_size
        if height % self.patch_size or width % self.patch_size:
            raise ValueError("Uncertainty visualization requires whole pixel patches")
        # Accelerate's caller normally unwraps the head. Also support a wrapped
        # head here so DDP does not hide its opt-in timestep contract.
        head_module = self.head
        while hasattr(head_module, "module"):
            head_module = head_module.module
        requires_timestep = bool(getattr(head_module, "requires_timestep", False))
        head_kwargs = {"timestep": self._time} if requires_timestep else {}
        previous_mode = self.head.training
        try:
            self.head.eval()
            values = self.head(
                self._context,
                grid_size=(height // self.patch_size, width // self.patch_size),
                output_size=(height, width),
                **head_kwargs,
            )
        finally:
            self.head.train(previous_mode)
        self.record = {
            "values": values.detach().float().cpu().clone(),
            "timestep": float(timestep), "step_index": int(step_index),
            "effective_guidance_scale": float(effective_guidance_scale),
            "head_class": type(head_module).__name__,
            "head_timestep_conditioned": requires_timestep,
        }
        self._context = self._time = None


def save_uncertainty_batch(directory, sar, generated, gt, record, *, variant, beta,
                           global_batch_index, global_step, configured_guidance_scale):
    """Save annotated panels and quantitative maps with collision-free names."""
    from PIL import Image
    from reflow_uncertainty_visualization import render_uncertainty_panel, uncertainty_scalar_maps

    if record is None:
        raise RuntimeError("Sampling did not record final conditional uncertainty")
    destination = Path(directory)
    destination.mkdir(parents=True, exist_ok=True)
    values = record["values"]
    if not (len(sar) == len(generated) == len(gt) == len(values)):
        raise ValueError("Uncertainty maps must match the validation image batch")
    panels, minmax_panels = [], []
    for index in range(len(values)):
        suffix = "" if len(values) == 1 else f"_{index:03}"
        name = f"{global_batch_index:04}{suffix}"
        panel = render_uncertainty_panel(
            sar[index], gt[index], generated[index], values[index], variant=variant,
            beta=beta, timestep=record["timestep"],
            effective_guidance_scale=record["effective_guidance_scale"],
        )
        minmax_panel = render_uncertainty_panel(
            sar[index], gt[index], generated[index], values[index], variant=variant,
            beta=beta, timestep=record["timestep"],
            effective_guidance_scale=record["effective_guidance_scale"], normalization="minmax",
        )
        for rendered, filename in ((panel, f"{name}.png"), (minmax_panel, f"{name}_minmax.png")):
            pixels = (rendered.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            Image.fromarray(pixels).save(destination / filename)
        maps = uncertainty_scalar_maps(values[index], variant=variant, beta=beta)
        np.savez_compressed(
            destination / f"{name}.npz", head_values=values[index].numpy(),
            **{key: tensor.numpy() for key, tensor in maps.items()},
        )
        metadata = {
            "variant": variant, "beta": beta, "global_step": global_step,
            "sampling_step_index": record["step_index"], "timestep": record["timestep"],
            "configured_guidance_scale": configured_guidance_scale,
            "final_step_guidance_scale": record["effective_guidance_scale"],
            "head_branch": "conditional_only_no_cfg_combination",
            "head_class": record.get("head_class"),
            "head_timestep_conditioned": record.get("head_timestep_conditioned", False),
            "state": "last_actual_committed_denoiser_evaluation",
            "display_transform": "z/(1+z), fixed across images and checkpoints",
            "minmax_image": f"{name}_minmax.png",
            "minmax_transform": "(z-min)/(max-min), separately per image and scalar map; constant maps display zero",
            "minmax_ranges": {
                key: {"min": float(tensor.min()), "max": float(tensor.max())}
                for key, tensor in maps.items()
            },
            "head_values": "RGB flow-velocity variance" if variant == "uknow" else "scalar confidence",
            "confidence": "mean_RGB(variance**(beta-1)); not a probability"
                          if variant == "uknow" else "predicted confidence",
            "variance": "mean_RGB(variance)" if variant == "uknow" else None,
        }
        (destination / f"{name}.json").write_text(json.dumps(metadata, indent=2) + "\n")
        panels.append(panel)
        minmax_panels.append(minmax_panel)
    return {"fixed": torch.stack(panels), "minmax": torch.stack(minmax_panels)}
