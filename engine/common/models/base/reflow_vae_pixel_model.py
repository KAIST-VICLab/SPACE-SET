"""Pixel EO diffusion conditioned by the released ReFlowSET SAR VAE path."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import chain
from typing import Any

from torch import nn

from reflow_dual_stream_pixel_model import ReFlowDualStreamPixelDiT

REFLOW_VAE_LATENT_CHANNELS = 128
PINNED_REFLOW_REVISION = "d38604f02a11747ce51bd97c0f9dd842e7c86d14"


class ReFlowVAEPixelDiT(ReFlowDualStreamPixelDiT):
    """Retain the original SAR projection while adapting the EO endpoints.

    ``sar_tokens`` are packed, BN-normalized FLUX.2 posterior means with shape
    ``[B, H/16 * W/16, 128]``. The two ``sarmae_*`` constructor names are only
    compatibility arguments for the shared trainer; no SARMAE is constructed.
    SAR tower parameters may be frozen independently with
    :meth:`sar_branch_parameters`. Their forward graph must remain enabled:
    joint attention makes SAR states depend on noisy EO and the shared time
    embedding even when every SAR parameter is frozen.
    """

    def __init__(
        self,
        transformer: nn.Module,
        sarmae_feature_dim: int = REFLOW_VAE_LATENT_CHANNELS,
        *,
        sarmae_layer_indices: Sequence[int] = (0,),
        **kwargs: Any,
    ) -> None:
        if sarmae_feature_dim != REFLOW_VAE_LATENT_CHANNELS:
            raise ValueError("ReFlow VAE condition must contain 128 packed latent channels")
        if tuple(sarmae_layer_indices) != (0,):
            raise ValueError("ReFlow VAE uses one latent endpoint, represented by (0,)")
        source_projection = getattr(transformer, "in_proj_sar", None)
        if not isinstance(source_projection, nn.Linear) or source_projection.in_features != 128:
            raise TypeError("original transformer.in_proj_sar must be the pretrained 128-channel Linear")
        # The parent replaces both latent input projections with Identity. Hold
        # this exact object (including its bias) until we can register it again.
        super().__init__(
            transformer,
            sarmae_feature_dim=REFLOW_VAE_LATENT_CHANNELS,
            sarmae_layer_indices=(0,),
            **kwargs,
        )
        self.sar_input_proj = source_projection
        self.sar_feature_dim = REFLOW_VAE_LATENT_CHANNELS

    @classmethod
    def from_pretrained(
        cls,
        reflow_model_name_or_path: str,
        reflow_subfolder: str | None = "sar2opt/transformer",
        *,
        sarmae_feature_dim: int = REFLOW_VAE_LATENT_CHANNELS,
        sarmae_layer_indices: Sequence[int] = (0,),
        revision: str | None = PINNED_REFLOW_REVISION,
        **kwargs: Any,
    ) -> "ReFlowVAEPixelDiT":
        load_kwargs = kwargs.get("transformer_load_kwargs") or {}
        if "revision" in load_kwargs and load_kwargs["revision"] != revision:
            raise ValueError("transformer_load_kwargs revision conflicts with the configured revision")
        return super().from_pretrained(
            reflow_model_name_or_path,
            reflow_subfolder,
            sarmae_feature_dim=sarmae_feature_dim,
            sarmae_layer_indices=sarmae_layer_indices,
            revision=revision,
            **kwargs,
        )

    def sar_branch_parameters(self):
        """Yield all separate SAR weights; shared attention has no parameters."""
        yield from self.sar_input_proj.parameters()
        for block in self.transformer.double_stream:
            yield from block.sar.parameters()

    def backbone_parameters(self):
        yield from super().backbone_parameters()
        yield from self.sar_input_proj.parameters()

    def adapter_parameters(self):
        return chain(self.opt_patch_embed.parameters(), self.prediction_head.parameters())

    def backbone_config(self) -> dict[str, Any]:
        metadata = super().backbone_config()
        for name in tuple(metadata):
            if name.startswith("sarmae_"):
                metadata.pop(name)
        double_count = len(self.transformer.double_stream)
        single_count = len(self.transformer.blocks)
        metadata.update(
            architecture="ReFlowVAEPixelDiT",
            active_topology=f"{double_count}_reflow_dual_plus_{single_count}_single_token_merge",
            sar_encoder_type="FrozenReFlowFlux2VAE",
            sar_latent_channels=REFLOW_VAE_LATENT_CHANNELS,
            sar_latent_spatial_factor=16,
            sar_latent_mode="posterior_mean_pack2_bn",
            sar_input_projection="pretrained_reflow_linear_128_to_hidden",
            source_input_projections_pruned=False,
            source_eo_input_projection_pruned=True,
            source_sar_input_projection_retained=True,
            source_sar_towers_pruned=False,
        )
        return metadata


__all__ = ["ReFlowVAEPixelDiT", "REFLOW_VAE_LATENT_CHANNELS", "PINNED_REFLOW_REVISION"]
