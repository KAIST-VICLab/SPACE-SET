"""Optional detailer variants for the native EO -> SAR -> full curriculum.

Only enabled runs instantiate these subclasses. Baseline model construction,
state keys, RNG consumption and forwards are unchanged. EO-phase conditions
carry both frozen VAE tokens and raw SAR in one tensor, so existing batched
sampling / classifier-free zeros_like operations retain their semantics.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn import functional as F

from reflow_detailer import RawPixelDetailer
from reflow_pixel_model import patchify_rgb, unpatchify_rgb, _validate_rgb
from reflow_vae_pixel_model import ReFlowVAEPixelDiT
from reflow_sar_nokd_model import ReFlowSARNoKDStudent
from reflow_sar_nokd_one_step_full_model import ReFlowSARNoKDOneStepFullStudent

EO_PACKET_CHANNELS = 128 + 16 * 16 * 3 + 1


def pack_eo_detailer_condition(latents: Tensor, sar_rgb: Tensor) -> Tensor:
    """Pack [VAE token | raw RGB patch | presence] without losing raw pixels."""
    patches = patchify_rgb(sar_rgb, 16)
    if latents.shape != (*patches.shape[:2], 128):
        raise ValueError("EO detailer needs aligned P16 VAE tokens with 128 channels")
    if not latents.is_floating_point() or latents.device != sar_rgb.device:
        raise ValueError("VAE tokens and raw SAR must be floating point on the same device")
    return torch.cat((latents, patches, torch.ones_like(patches[..., :1])), dim=-1)


class _DetailerMixin:
    _detailer_vae_condition = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.patch_size != 16 or self.eo_patch_adaptation:
            raise ValueError("Raw pixel detailer requires native P16 EO/SAR grids")
        # Adding the optional module must not consume the baseline RNG stream
        # used for teacher construction, data order or diffusion noise.
        with torch.random.fork_rng(devices=[]):
            self.pixel_detailer = RawPixelDetailer(self.hidden_size)
        reference = self.prediction_head.weight
        self.pixel_detailer.to(device=reference.device, dtype=reference.dtype)
        self.requires_grad_(True)

    def requires_grad_(self, requires_grad=True):
        super().requires_grad_(requires_grad)
        detailer = getattr(self, "pixel_detailer", None)
        if detailer is not None:
            detailer.requires_grad_(requires_grad)
        return self

    def adapter_parameters(self):
        # Phase A keeps the established group order and appends this output
        # module to pixel_adapters. The original SAR freeze excludes it.
        yield from super().adapter_parameters()
        detailer = getattr(self, "pixel_detailer", None)
        if detailer is not None:
            yield from detailer.parameters()

    def _output_and_time_parameters(self):
        # Phase B/C retain the five/seven native group layouts, including all
        # detailer parameters in the trainable output_and_time group.
        yield from super()._output_and_time_parameters()
        detailer = getattr(self, "pixel_detailer", None)
        if detailer is not None:
            yield from detailer.parameters()

    def backbone_config(self):
        metadata = super().backbone_config()
        metadata["pixel_detailer"] = self.pixel_detailer.architecture_config()
        if "trainable_components" in metadata:
            metadata["trainable_components"] = [*metadata["trainable_components"], "pixel_detailer"]
        return metadata

    def _unpack_detailer_condition(self, noisy_eo, sar_tokens, condition_keep_mask):
        batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if not isinstance(sar_tokens, Tensor) or not sar_tokens.is_floating_point():
            raise TypeError("detailer SAR condition must be a floating-point tensor")
        if self._detailer_vae_condition:
            expected = (batch, (height // 16) * (width // 16), EO_PACKET_CHANNELS)
            if tuple(sar_tokens.shape) != expected:
                raise ValueError(f"EO detailer SAR packet must have shape {expected}")
            presence = sar_tokens[..., -1]
            keep = presence[:, 0]
            if not torch.all((presence == 0) | (presence == 1)) or not torch.all(presence == keep[:, None]):
                raise ValueError("EO detailer presence must be uniformly zero or one per sample")
            raw_sar = unpatchify_rgb(sar_tokens[..., 128:-1], (height // 16, width // 16), 16)
            condition = sar_tokens[..., :128] * keep[:, None, None]
        else:
            if tuple(sar_tokens.shape) != (batch, 4, height, width):
                raise ValueError("SAR detailer needs the native raw RGB-plus-presence packet")
            # The native SAR model validates the complete presence map.
            keep = sar_tokens[:, 3, 0, 0]
            raw_sar = sar_tokens[:, :3]
            condition = sar_tokens
        if condition_keep_mask is not None:
            self._validate_condition_keep_mask(condition_keep_mask, batch_size=batch)
            keep = keep * condition_keep_mask.to(keep)
        return condition, raw_sar, keep

    def forward(
        self, noisy_eo, flow_t, *, sar_tokens, condition_keep_mask=None,
        return_repa_projection=False, return_confidence_context=False,
        confidence_context="final_eo_tokens",
    ):
        if confidence_context not in ("final_eo_tokens", "final_rgb_preprojection"):
            raise ValueError("Unsupported confidence context")
        condition, raw_sar, keep = self._unpack_detailer_condition(
            noisy_eo, sar_tokens, condition_keep_mask,
        )
        base, repa, hidden, time = super().forward(
            noisy_eo, flow_t, sar_tokens=condition,
            condition_keep_mask=condition_keep_mask,
            return_repa_projection=return_repa_projection,
            return_detailer_context=True,
        )
        # No base-RGB input, target input, detach, or extra backbone evaluation.
        residual = self.pixel_detailer(hidden, raw_sar, noisy_eo, time, sar_keep_mask=keep)
        prediction = base + residual.to(base.dtype)
        if return_confidence_context:
            context = hidden
            if confidence_context == "final_rgb_preprojection":
                final = self.transformer.final_layer
                modulation = final.adaLN(F.silu(time))
                if modulation.ndim == 2:
                    modulation = modulation[:, None, :]
                shift, scale = modulation.chunk(2, dim=-1)
                context = (1 + scale) * final.norm(hidden) + shift
            return prediction, repa, context
        return (prediction, repa) if return_repa_projection else prediction


class DetailerEOModel(_DetailerMixin, ReFlowVAEPixelDiT):
    """Frozen SAR VAE branch plus jointly trained raw-pixel detailer."""
    _detailer_vae_condition = True


class DetailerSARModel(_DetailerMixin, ReFlowSARNoKDStudent):
    """EO input/towers frozen; trained detailer continues through SAR conversion."""


class DetailerFullModel(_DetailerMixin, ReFlowSARNoKDOneStepFullStudent):
    """All executed generator paths, including the detailer, train jointly."""
