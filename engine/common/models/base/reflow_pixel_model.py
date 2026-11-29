"""Pixel-space ReFlowSET initialized from the released DiT transformer.

This module deliberately does not use an image VAE, a text encoder, or a
convolutional detail head.  A noisy EO image is embedded by a patch-sized
convolution followed by a 1x1 bottleneck expansion to the DiT hidden width.
Four normalized, equally-spaced SARMAE patch-token layers are
channel-concatenated with that OPT token and one joint linear projection maps
the result into a single DiT stream.

ReFlowSET's first eight blocks are originally dual stream.  In this PointDiT
adaptation their pretrained EO sub-blocks become the first eight single-stream
blocks, followed by the released sixteen single-stream blocks.  The inactive
SAR towers and the two legacy 128-channel input projections are pruned after
the published checkpoint has loaded.

The latent-velocity projection in the released checkpoint is task-specific and
is replaced by a direct linear RGB-patch projection.  ReFlowSET's final
LayerNorm/AdaLN path is retained, so the only output-specific operation is that
linear layer.
"""

from __future__ import annotations

import importlib
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from spaceset_core.models.opt_patches import (
    RGB_CHANNELS,
    DEFAULT_PATCH_SIZE,
    _validate_rgb,
    patchify_rgb,
    unpatchify_rgb,
    validate_opt_patch_embed_type,
    resolve_opt_patch_embed_bottleneck_dim,
    OPTPatchEmbed,
    OPTBottleneckPatchEmbed,
    make_opt_patch_embed,
)
from spaceset_core.models.repa import (
    ReFlowREPAProjector,
    _load_repa_projector_state,
)


REFLOW_INPUT_CHANNELS = 128
def _load_reflowset_transformer_class():
    """Import the local ReFlowSET class without depending on the current CWD.

    ``C-DiffSET`` and ``ReFlowSET`` are sibling checkouts in this workspace.  An
    installed ``reflowset`` package still takes precedence; the sibling ``src``
    directory is added only when the package is otherwise unavailable.
    """

    try:
        module = importlib.import_module("reflowset.transformer_reflowset")
    except ModuleNotFoundError as error:
        if error.name not in {"reflowset", "reflowset.transformer_reflowset"}:
            raise
        source_root = Path(__file__).resolve().parent / "ReFlowSET" / "src"
        if not (source_root / "reflowset" / "transformer_reflowset.py").is_file():
            raise ModuleNotFoundError(
                "Could not import ReFlowSETTransformer2DModel. Install the "
                "ReFlowSET package or keep ReFlowSET/src beside C-DiffSET."
            ) from error
        source_root_text = str(source_root)
        if source_root_text not in sys.path:
            sys.path.insert(0, source_root_text)
        module = importlib.import_module("reflowset.transformer_reflowset")
    return module.ReFlowSETTransformer2DModel

def _flow_timesteps(
    flow_t: Tensor | float,
    *,
    batch_size: int,
    device: torch.device,
) -> Tensor:
    flow_t = torch.as_tensor(flow_t, device=device)
    if not torch.is_floating_point(flow_t):
        flow_t = flow_t.float()
    if flow_t.ndim == 0:
        flow_t = flow_t.expand(batch_size)
    elif flow_t.ndim != 1 or flow_t.shape[0] != batch_size:
        raise ValueError(
            "flow_t must be a scalar or have shape [B], got "
            f"{tuple(flow_t.shape)} for batch {batch_size}"
        )
    if not torch.isfinite(flow_t).all():
        raise ValueError("flow_t must contain only finite values")
    if torch.any((flow_t < 0) | (flow_t > 1)):
        raise ValueError("flow_t must lie in [0, 1]")
    return flow_t


class ReFlowPixelDiT(nn.Module):
    """PointDiT-style SARMAE-conditioned pixel x0 model.

    Four external SARMAE layer features arrive already concatenated as cached
    ``[B, P, 4*C]`` tokens. They are concatenated with one hidden-width raw OPT
    bottleneck patch embedding and projected exactly once into a P-token DiT
    stream.
    The first eight active blocks reuse the EO sub-blocks from ReFlowSET's
    double-stream prefix; its sixteen original single-stream blocks follow.
    """

    def __init__(
        self,
        transformer: nn.Module,
        sarmae_feature_dim: int,
        *,
        patch_size: int = DEFAULT_PATCH_SIZE,
        sarmae_layer_indices: Sequence[int] = (5, 11, 17, 23),
        opt_token_dim: int | None = None,
        opt_patch_embed_bottleneck_dim: int | None = 128,
        opt_patch_embed_type: str = "conv_patch_bottleneck",
        zero_init_prediction_head: bool = True,
        repa_block: int | None = None,
        repa_dim: int | None = None,
        repa_mode: str = "repa",
        repa_projector_checkpoint: str | None = None,
    ) -> None:
        super().__init__()
        if patch_size != DEFAULT_PATCH_SIZE:
            raise ValueError(
                "ReFlowSET pixel transfer requires patch_size=16 so raw RGB, "
                "SARMAE, and the pretrained RoPE grid align"
            )
        if isinstance(sarmae_feature_dim, bool) or int(sarmae_feature_dim) < 1:
            raise ValueError("sarmae_feature_dim must be a positive integer")
        layer_indices = tuple(int(index) for index in sarmae_layer_indices)
        if not layer_indices:
            raise ValueError("sarmae_layer_indices must not be empty")
        if tuple(sorted(set(layer_indices))) != layer_indices:
            raise ValueError(
                "sarmae_layer_indices must be unique and strictly increasing"
            )
        if int(sarmae_feature_dim) % len(layer_indices):
            raise ValueError(
                "sarmae_feature_dim must split evenly across the configured "
                f"layer taps, got {sarmae_feature_dim} and {len(layer_indices)}"
            )
        self.patch_size = int(patch_size)
        self.patch_dim = RGB_CHANNELS * self.patch_size * self.patch_size
        self.sarmae_feature_dim = int(sarmae_feature_dim)
        self.sarmae_single_layer_dim = self.sarmae_feature_dim // len(layer_indices)
        self.sarmae_layer_indices = layer_indices

        config = getattr(transformer, "config", None)
        if config is None:
            raise TypeError("transformer must expose a ReFlowSET config")
        if int(getattr(config, "in_channels", -1)) != REFLOW_INPUT_CHANNELS:
            raise ValueError(
                "Expected the released 128-channel ReFlowSET source model, got "
                f"in_channels={getattr(config, 'in_channels', None)!r}"
            )
        num_double_blocks = int(getattr(config, "double_blocks", 0))
        if num_double_blocks < 1:
            raise ValueError("ReFlowSET pixel transfer requires double-stream blocks")
        if not isinstance(getattr(transformer, "in_proj_eo", None), nn.Linear):
            raise TypeError("transformer.in_proj_eo must be an nn.Linear")
        if not isinstance(getattr(transformer, "in_proj_sar", None), nn.Linear):
            raise TypeError("transformer.in_proj_sar must be an nn.Linear")
        if transformer.in_proj_eo.in_features != REFLOW_INPUT_CHANNELS:
            raise ValueError("transformer.in_proj_eo must accept 128 channels")
        if transformer.in_proj_sar.in_features != REFLOW_INPUT_CHANNELS:
            raise ValueError("transformer.in_proj_sar must accept 128 channels")

        final_layer = getattr(transformer, "final_layer", None)
        source_projection = getattr(final_layer, "proj", None)
        if not isinstance(source_projection, nn.Linear):
            raise TypeError("transformer.final_layer.proj must be an nn.Linear")
        hidden_size = int(getattr(config, "hidden_size", -1))
        if hidden_size < 1 or source_projection.in_features != hidden_size:
            raise ValueError(
                "ReFlowSET final projection input must match config.hidden_size"
            )
        if opt_token_dim is None:
            opt_token_dim = hidden_size
        if int(opt_token_dim) != hidden_size:
            raise ValueError(
                "PointDiT-style OPT tokens must use the DiT hidden width "
                f"{hidden_size}, got {opt_token_dim}"
            )
        self.hidden_size = hidden_size
        self.opt_token_dim = int(opt_token_dim)
        self.opt_patch_embed_type = validate_opt_patch_embed_type(opt_patch_embed_type)
        self.opt_patch_embed_bottleneck_dim = resolve_opt_patch_embed_bottleneck_dim(
            self.opt_patch_embed_type, opt_patch_embed_bottleneck_dim,
        )
        self.joint_input_dim = self.sarmae_feature_dim + self.opt_token_dim
        if repa_block is None:
            repa_block = num_double_blocks
        if not 1 <= int(repa_block) <= num_double_blocks:
            raise ValueError(
                f"repa_block must lie in [1, {num_double_blocks}], got "
                f"{repa_block}"
            )
        if repa_dim is None:
            repa_dim = hidden_size
        if int(repa_dim) < 1:
            raise ValueError("repa_dim must be positive")
        self.repa_block = int(repa_block)
        self.repa_dim = int(repa_dim)
        self.repa_mode = repa_mode
        if not isinstance(getattr(final_layer, "norm", None), nn.LayerNorm):
            raise TypeError(
                "ReFlowSET final LayerNorm/AdaLN path is missing final norm"
            )
        if not isinstance(getattr(final_layer, "adaLN", None), nn.Linear):
            raise TypeError(
                "ReFlowSET final LayerNorm/AdaLN path is missing final adaLN"
            )

        self.pretrained_output_channels = int(source_projection.out_features)
        if source_projection.out_features not in {
            REFLOW_INPUT_CHANNELS,
            self.patch_dim,
        }:
            raise ValueError(
                "Expected a released 128-channel ReFlowSET head or an already "
                f"adapted {self.patch_dim}-channel pixel head, got "
                f"{source_projection.out_features}"
            )
        if source_projection.out_features != self.patch_dim:
            prediction_head = nn.Linear(
                hidden_size,
                self.patch_dim,
                bias=source_projection.bias is not None,
                device=source_projection.weight.device,
                dtype=source_projection.weight.dtype,
            )
            if zero_init_prediction_head:
                nn.init.zeros_(prediction_head.weight)
                if prediction_head.bias is not None:
                    nn.init.zeros_(prediction_head.bias)
            else:
                nn.init.xavier_uniform_(prediction_head.weight)
                if prediction_head.bias is not None:
                    nn.init.zeros_(prediction_head.bias)
            final_layer.proj = prediction_head
            if hasattr(transformer, "register_to_config"):
                transformer.register_to_config(out_channels=self.patch_dim)
            else:
                config.out_channels = self.patch_dim
        elif int(getattr(config, "out_channels", -1)) != self.patch_dim:
            raise ValueError(
                "An adapted prediction head requires config.out_channels="
                f"{self.patch_dim}"
            )

        # ReFlowSET keeps this beta-NLL head solely for checkpoint compatibility;
        # neither the released MSE model nor this direct-x0 model evaluates it.
        # Keep it out of both autograd and the optimizer partition.  Our
        # ``requires_grad_`` override below preserves this invariant when a
        # trainer enables all model parameters in one call.
        unused_logvar_head = getattr(final_layer, "logvar_proj", None)
        if isinstance(unused_logvar_head, nn.Module):
            unused_logvar_head.requires_grad_(False)

        # The source weights are fully loaded before this wrapper is built.
        # Prune every module that cannot participate in the fused P-token graph
        # so it consumes neither GPU memory nor adapted-checkpoint space.
        for block_index, block in enumerate(transformer.double_stream):
            if not isinstance(getattr(block, "eo", None), nn.Module):
                raise TypeError(
                    f"double_stream[{block_index}] must expose an EO sub-block"
                )
            if not isinstance(getattr(block, "sar", None), nn.Module):
                raise TypeError(
                    f"double_stream[{block_index}] must expose a SAR sub-block"
                )
            block.sar = nn.Identity()
        transformer.in_proj_eo = nn.Identity()
        transformer.in_proj_sar = nn.Identity()
        if isinstance(getattr(transformer, "merge", None), nn.Module):
            transformer.merge = nn.Identity()

        self.transformer = transformer
        self.opt_patch_embed = make_opt_patch_embed(
            embed_type=self.opt_patch_embed_type,
            patch_size=self.patch_size,
            bottleneck_dim=self.opt_patch_embed_bottleneck_dim,
            token_channels=self.opt_token_dim,
        )
        self.joint_input_proj = nn.Linear(
            self.joint_input_dim,
            hidden_size,
            bias=True,
        )
        nn.init.xavier_uniform_(self.joint_input_proj.weight)
        nn.init.zeros_(self.joint_input_proj.bias)
        adapter_device = source_projection.weight.device
        adapter_dtype = source_projection.weight.dtype
        self.opt_patch_embed.to(device=adapter_device, dtype=adapter_dtype)
        self.joint_input_proj.to(device=adapter_device, dtype=adapter_dtype)
        self.repa_projector = ReFlowREPAProjector(
            hidden_size,
            self.repa_dim,
            repa_mode=self.repa_mode,
        ).to(
            device=adapter_device,
            dtype=adapter_dtype,
        )
        self.repa_projector_checkpoint = None
        if repa_projector_checkpoint is not None:
            self.repa_projector_checkpoint = _load_repa_projector_state(
                self.repa_projector,
                repa_projector_checkpoint,
            )
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func: Callable[..., Any] | None = None

    @classmethod
    def from_pretrained(
        cls,
        reflow_model_name_or_path: str,
        reflow_subfolder: str | None = "sar2opt/transformer",
        *,
        sarmae_feature_dim: int = 4096,
        sarmae_layer_indices: Sequence[int] = (5, 11, 17, 23),
        patch_size: int = DEFAULT_PATCH_SIZE,
        opt_token_dim: int | None = None,
        opt_patch_embed_bottleneck_dim: int | None = 128,
        opt_patch_embed_type: str = "conv_patch_bottleneck",
        zero_init_prediction_head: bool = True,
        repa_block: int | None = None,
        repa_dim: int | None = None,
        repa_mode: str = "repa",
        repa_projector_checkpoint: str | None = None,
        revision: str | None = None,
        cache_dir: str | None = None,
        local_files_only: bool = False,
        torch_dtype: torch.dtype | None = torch.float32,
        transformer_load_kwargs: Mapping[str, Any] | None = None,
    ) -> ReFlowPixelDiT:
        """Load and convert a released ReFlowSET SAR2Opt transformer.

        For a Hub repository containing both arms, use the default
        ``sar2opt/transformer`` subfolder.  When the path already points at an
        arm, pass ``reflow_subfolder="transformer"``.  The frozen SARMAE is an
        external feature extractor and is intentionally not registered here.
        """

        transformer_class = _load_reflowset_transformer_class()
        reflow_kwargs = dict(transformer_load_kwargs or {})
        if revision is not None:
            reflow_kwargs.setdefault("revision", revision)
        if cache_dir is not None:
            reflow_kwargs.setdefault("cache_dir", cache_dir)
        reflow_kwargs.setdefault("local_files_only", local_files_only)
        if torch_dtype is not None:
            reflow_kwargs.setdefault("torch_dtype", torch_dtype)
        if reflow_subfolder is not None:
            reflow_kwargs["subfolder"] = reflow_subfolder
        transformer = transformer_class.from_pretrained(
            reflow_model_name_or_path,
            **reflow_kwargs,
        )
        return cls(
            transformer,
            sarmae_feature_dim,
            patch_size=patch_size,
            sarmae_layer_indices=sarmae_layer_indices,
            opt_token_dim=opt_token_dim,
            opt_patch_embed_bottleneck_dim=opt_patch_embed_bottleneck_dim,
            opt_patch_embed_type=opt_patch_embed_type,
            zero_init_prediction_head=zero_init_prediction_head,
            repa_block=repa_block,
            repa_dim=repa_dim,
            repa_mode=repa_mode,
            repa_projector_checkpoint=repa_projector_checkpoint,
        )

    @property
    def prediction_head(self) -> nn.Linear:
        return self.transformer.final_layer.proj

    def requires_grad_(self, requires_grad: bool = True):
        """Set active trainability while preserving all pruned-path invariants."""

        super().requires_grad_(requires_grad)
        unused_logvar_head = getattr(self.transformer.final_layer, "logvar_proj", None)
        if isinstance(unused_logvar_head, nn.Module):
            unused_logvar_head.requires_grad_(False)
        return self

    def backbone_config(self) -> dict[str, Any]:
        """Return stable, JSON-friendly metadata for the transferred DiT trunk."""

        config = self.transformer.config
        fields = (
            "in_channels",
            "out_channels",
            "hidden_size",
            "depth",
            "num_heads",
            "mlp_ratio",
            "axes_dim",
            "theta",
            "sample_size",
            "double_blocks",
            "double_merge",
        )
        metadata = {
            name: getattr(config, name)
            for name in fields
            if hasattr(config, name)
        }
        if "axes_dim" in metadata:
            metadata["axes_dim"] = list(metadata["axes_dim"])
        metadata["pretrained_output_channels"] = self.pretrained_output_channels
        metadata["repa_block"] = self.repa_block
        metadata["repa_dim"] = self.repa_dim
        metadata["repa_projector_checkpoint"] = self.repa_projector_checkpoint
        if self.repa_mode != "repa":
            metadata["repa_mode"] = self.repa_mode
            metadata["repa_projector_architecture"] = "conv3x3"
        metadata["active_topology"] = "8_reflow_eo_prefix_plus_16_single"
        metadata["source_sar_towers_pruned"] = True
        metadata["source_input_projections_pruned"] = True
        metadata["sarmae_feature_dim"] = self.sarmae_feature_dim
        metadata["sarmae_single_layer_dim"] = self.sarmae_single_layer_dim
        metadata["sarmae_layer_indices"] = list(self.sarmae_layer_indices)
        metadata["opt_token_dim"] = self.opt_token_dim
        metadata["opt_patch_embed_type"] = self.opt_patch_embed_type
        metadata["opt_patch_embed_bottleneck_dim"] = (
            self.opt_patch_embed_bottleneck_dim
        )
        metadata["joint_input_dim"] = self.joint_input_dim
        return metadata

    def enable_gradient_checkpointing(
        self,
        gradient_checkpointing_func: Callable[..., Any] | None = None,
    ) -> None:
        """Checkpoint every active ReFlow single-stream block during training.

        ReFlowSET's published diffusers port intentionally marks checkpointing as
        unsupported.  The wrapper therefore applies the supplied callable to
        each reused EO-prefix and original single-stream block.
        """

        if gradient_checkpointing_func is None:
            from torch.utils.checkpoint import checkpoint

            gradient_checkpointing_func = partial(
                checkpoint,
                use_reentrant=False,
            )

        self._gradient_checkpointing_func = gradient_checkpointing_func
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        """Disable wrapper block checkpointing."""

        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

    def backbone_parameters(self):
        """Yield only parameters executed from the transferred ReFlow trunk."""

        yield from self.transformer.time_in.parameters()
        for block in self.transformer.double_stream:
            yield from block.eo.parameters()
        for block in self.transformer.blocks:
            yield from block.parameters()
        yield from self.transformer.final_layer.norm.parameters()
        yield from self.transformer.final_layer.adaLN.parameters()

    def adapter_parameters(self):
        """Yield new PointDiT input adapters and the direct x0 linear head."""

        return chain(
            self.opt_patch_embed.parameters(),
            self.joint_input_proj.parameters(),
            self.prediction_head.parameters(),
        )

    def repa_projector_parameters(self):
        """Yield the training-only native ReFlowSET REPA projector parameters."""

        return self.repa_projector.parameters()

    @staticmethod
    def _timestep_embedding(timestep: Tensor, dim: int) -> Tensor:
        """Reproduce ReFlowSET's cos-first, internally x1000 time embedding."""

        scaled = 1000.0 * timestep
        half = dim // 2
        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                0,
                half,
                device=timestep.device,
                dtype=torch.float32,
            )
            / half
        )
        arguments = scaled[:, None].float() * frequencies[None]
        embedding = torch.cat(
            (torch.cos(arguments), torch.sin(arguments)),
            dim=-1,
        )
        if dim % 2:
            embedding = torch.cat(
                (embedding, torch.zeros_like(embedding[:, :1])),
                dim=-1,
            )
        return embedding.to(timestep)

    @staticmethod
    def _image_ids(
        height: int,
        width: int,
        *,
        device: torch.device,
    ) -> Tensor:
        """Reproduce ReFlowSET's centred half-integer two-axis RoPE ids."""

        y = torch.arange(height, device=device, dtype=torch.float32)
        x = torch.arange(width, device=device, dtype=torch.float32)
        y = y - (height - 1) / 2
        x = x - (width - 1) / 2
        ids = torch.zeros(height, width, 2, device=device, dtype=torch.float32)
        ids[..., 0] = y[:, None]
        ids[..., 1] = x[None, :]
        return ids.reshape(height * width, 2)

    def _transformer_forward(
        self,
        opt_tokens: Tensor,
        timesteps: Tensor,
        sar_tokens: Tensor,
        *,
        grid_size: tuple[int, int],
        capture_repa: bool,
    ) -> tuple[Tensor, Tensor | None]:
        """Run the converted 24-block P-token graph and capture fused REPA."""

        checkpoint = None
        if self.gradient_checkpointing and self.training:
            checkpoint = self._gradient_checkpointing_func
            if checkpoint is None:
                raise RuntimeError(
                    "Gradient checkpointing function is not configured"
                )

        def run_block(block: nn.Module, *inputs: Tensor):
            return block(*inputs) if checkpoint is None else checkpoint(
                block, *inputs
            )

        transformer = self.transformer
        batch = opt_tokens.shape[0]
        grid_height, grid_width = grid_size
        # Match PointDiT exactly: condition layers first, noisy-target token
        # last, followed by one joint projection into the transformer width.
        hidden = self.joint_input_proj(
            torch.cat(
                (
                    sar_tokens.to(dtype=self.joint_input_proj.weight.dtype),
                    opt_tokens.to(dtype=self.joint_input_proj.weight.dtype),
                ),
                dim=-1,
            )
        )
        time_input = getattr(transformer.time_in, "in_layer", None)
        time_dim = int(getattr(time_input, "in_features", 256))
        vec = transformer.time_in(
            self._timestep_embedding(timesteps, time_dim).to(hidden.dtype)
        )

        ids = self._image_ids(
            grid_height,
            grid_width,
            device=opt_tokens.device,
        )
        pe = transformer.pe_embedder(ids[None].expand(batch, -1, -1))
        repa_hidden = None
        for block_index, block in enumerate(transformer.double_stream, start=1):
            hidden = run_block(block.eo, hidden, vec, pe)
            if capture_repa and block_index == self.repa_block:
                repa_hidden = hidden

        for block in transformer.blocks:
            hidden = run_block(block, hidden, vec, pe)

        patches = transformer.final_layer(hidden, vec)
        expected = (batch, grid_height * grid_width, self.patch_dim)
        if tuple(patches.shape) != expected:
            raise RuntimeError(
                f"final layer returned {tuple(patches.shape)}, expected {expected}"
            )
        if capture_repa and repa_hidden is None:
            raise RuntimeError(
                f"REPA block {self.repa_block} did not produce a fused hidden state"
            )
        return patches, repa_hidden

    def _validate_sar_tokens(
        self,
        sar_tokens: Tensor,
        *,
        batch_size: int,
        grid_size: tuple[int, int],
    ) -> None:
        expected = (
            batch_size,
            grid_size[0] * grid_size[1],
            self.sarmae_feature_dim,
        )
        if not isinstance(sar_tokens, Tensor) or tuple(sar_tokens.shape) != expected:
            actual = (
                tuple(sar_tokens.shape)
                if isinstance(sar_tokens, Tensor)
                else type(sar_tokens).__name__
            )
            raise ValueError(
                f"sar_tokens must have shape {expected}, got {actual}"
            )
        if not torch.is_floating_point(sar_tokens):
            raise TypeError("sar_tokens must be floating point")

    def forward(
        self,
        noisy_eo: Tensor,
        flow_t: Tensor | float,
        *,
        sar_tokens: Tensor,
        condition_keep_mask: Tensor | None = None,
        return_repa_projection: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Predict clean RGB ``x0`` from noisy OPT and cached SARMAE tokens.

        ``condition_keep_mask`` is a per-example mask applied after SAR token
        extraction and before channel concatenation.  It therefore changes
        only the condition, never the noisy OPT token.
        """

        batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"noisy_eo size {(height, width)} must be divisible by "
                f"patch_size={self.patch_size}"
            )
        grid_size = (height // self.patch_size, width // self.patch_size)
        self._validate_sar_tokens(
            sar_tokens,
            batch_size=batch,
            grid_size=grid_size,
        )
        if condition_keep_mask is not None:
            if not isinstance(condition_keep_mask, Tensor):
                raise TypeError("condition_keep_mask must be a torch.Tensor")
            if (
                condition_keep_mask.ndim != 1
                or condition_keep_mask.shape[0] != batch
            ):
                raise ValueError(
                    "condition_keep_mask must have shape [B], got "
                    f"{tuple(condition_keep_mask.shape)} for batch {batch}"
                )
            if not (
                condition_keep_mask.dtype == torch.bool
                or torch.is_floating_point(condition_keep_mask)
            ):
                raise TypeError(
                    "condition_keep_mask must use bool or floating-point values"
                )
            if torch.is_floating_point(condition_keep_mask) and (
                not torch.isfinite(condition_keep_mask).all()
                or torch.any((condition_keep_mask < 0) | (condition_keep_mask > 1))
            ):
                raise ValueError(
                    "floating condition_keep_mask values must lie in [0, 1]"
                )
            sar_tokens = sar_tokens * condition_keep_mask.to(sar_tokens).view(
                batch, 1, 1
            )

        opt_tokens = self.opt_patch_embed(noisy_eo)
        expected_token_shape = (
            batch,
            grid_size[0] * grid_size[1],
            self.opt_token_dim,
        )
        if tuple(opt_tokens.shape) != expected_token_shape:
            raise RuntimeError(
                "OPT patch embedding returned an invalid shape: expected "
                f"{expected_token_shape}, got {tuple(opt_tokens.shape)}"
            )
        timesteps = _flow_timesteps(
            flow_t,
            batch_size=batch,
            device=noisy_eo.device,
        )
        patch_tokens, repa_hidden = self._transformer_forward(
            opt_tokens,
            timesteps,
            sar_tokens,
            grid_size=grid_size,
            capture_repa=return_repa_projection,
        )
        predicted_x0 = unpatchify_rgb(
            patch_tokens,
            grid_size,
            self.patch_size,
        )
        if not return_repa_projection:
            return predicted_x0
        if repa_hidden is None:
            raise RuntimeError("Native REPA requested without a captured hidden state")
        return predicted_x0, self.repa_projector(repa_hidden, grid_size=grid_size)


def make_noisy_eo(
    clean_eo: Tensor,
    flow_t: Tensor | float,
    noise: Tensor,
    *,
    gamma: float = 1.0,
) -> Tensor:
    """Linear pixel bridge ``x_t=t*x0+(1-t)*gamma*epsilon``."""

    batch, _height, _width = _validate_rgb(clean_eo, "clean_eo")
    if noise.shape != clean_eo.shape:
        raise ValueError(
            f"noise shape {tuple(noise.shape)} must match clean_eo "
            f"{tuple(clean_eo.shape)}"
        )
    if not torch.is_floating_point(noise):
        raise TypeError("noise must be floating point")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number")
    timesteps = _flow_timesteps(
        flow_t,
        batch_size=batch,
        device=clean_eo.device,
    )
    t_image = timesteps.to(clean_eo).view(-1, 1, 1, 1)
    return t_image * clean_eo + (1.0 - t_image) * gamma * noise


def validate_flow_time_convention(value: str) -> str:
    if value not in ("unscaled", "legacy_eps_scaled"):
        raise ValueError("flow_time_convention must be unscaled or legacy_eps_scaled")
    return value


def x0_to_flow_velocity(
    predicted_x0: Tensor,
    noisy_eo: Tensor,
    flow_t: Tensor | float,
    *,
    eps: float = 5e-2,
) -> Tensor:
    """Convert a direct x0 prediction to the bridge velocity used by FM."""

    batch, _height, _width = _validate_rgb(predicted_x0, "predicted_x0")
    if noisy_eo.shape != predicted_x0.shape:
        raise ValueError(
            f"noisy_eo shape {tuple(noisy_eo.shape)} must match predicted_x0 "
            f"{tuple(predicted_x0.shape)}"
        )
    if not math.isfinite(eps) or not 0 < eps < 1:
        raise ValueError("eps must be finite and lie in (0, 1)")
    timesteps = _flow_timesteps(
        flow_t,
        batch_size=batch,
        device=predicted_x0.device,
    )
    denominator = (1.0 - timesteps).clamp_min(eps)
    denominator = denominator.to(predicted_x0).view(-1, 1, 1, 1)
    return (predicted_x0 - noisy_eo) / denominator


def x0_flow_matching_loss(
    predicted_x0: Tensor,
    clean_eo: Tensor,
    noisy_eo: Tensor,
    flow_t: Tensor | float,
    *,
    eps: float = 5e-2,
    reduction: str = "mean",
) -> Tensor:
    """Velocity-space FM MSE for a model parameterized as direct RGB x0."""

    if clean_eo.shape != predicted_x0.shape:
        raise ValueError(
            f"clean_eo shape {tuple(clean_eo.shape)} must match predicted_x0 "
            f"{tuple(predicted_x0.shape)}"
        )
    predicted_velocity = x0_to_flow_velocity(
        predicted_x0,
        noisy_eo,
        flow_t,
        eps=eps,
    )
    target_velocity = x0_to_flow_velocity(
        clean_eo,
        noisy_eo,
        flow_t,
        eps=eps,
    )
    return F.mse_loss(
        predicted_velocity.float(),
        target_velocity.float(),
        reduction=reduction,
    )


@torch.no_grad()
def heun_sample_x0(
    model: ReFlowPixelDiT,
    sar_tokens: Tensor,
    *,
    height: int,
    width: int,
    num_inference_steps: int = 50,
    gamma: float = 1.0,
    timestep_eps: float = 5e-2,
    guidance_scale: float = 1.0,
    initial_noise: Tensor | None = None,
    flow_time_convention: str = "unscaled",
) -> Tensor:
    """Integrate N intervals with Heun and a terminal clean-image prediction.

    Match the existing pixel model's full [0, 1] grid: use Heun on the first
    N - 1 intervals, then return x0 at the penultimate time. The model is never
    evaluated at t=1. ``timestep_eps`` only floors the velocity denominator.
    Explicit legacy mode instead uses N points on [0,1-eps] and returns x0
    at the final point, reproducing checkpoints trained with eps-scaled time.
    """

    legacy = validate_flow_time_convention(flow_time_convention) == "legacy_eps_scaled"
    if num_inference_steps < 1:
        raise ValueError("num_inference_steps must be positive")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be a finite positive number")
    if not math.isfinite(timestep_eps) or not 0 < timestep_eps < 1:
        raise ValueError("timestep_eps must be finite and lie in (0, 1)")
    if not math.isfinite(guidance_scale) or guidance_scale < 0:
        raise ValueError("guidance_scale must be finite and nonnegative")
    if not isinstance(sar_tokens, Tensor) or sar_tokens.ndim != 3:
        raise ValueError("sar_tokens must have shape [B, P, C]")
    if height < 1 or width < 1:
        raise ValueError("height and width must be positive")
    batch = sar_tokens.shape[0]
    expected_image_shape = (batch, RGB_CHANNELS, height, width)
    if initial_noise is None:
        initial_noise = torch.randn(
            expected_image_shape,
            device=sar_tokens.device,
            dtype=sar_tokens.dtype,
        )
    elif tuple(initial_noise.shape) != expected_image_shape:
        raise ValueError(
            f"initial_noise must have shape {expected_image_shape}, got "
            f"{tuple(initial_noise.shape)}"
        )
    if not torch.is_floating_point(initial_noise):
        raise TypeError("initial_noise must be floating point")

    null_sar_tokens = (
        torch.zeros_like(sar_tokens) if guidance_scale != 1.0 else None
    )
    state = gamma * initial_noise
    grid = torch.linspace(
        0.0,
        1.0 - timestep_eps if legacy else 1.0,
        num_inference_steps if legacy else num_inference_steps + 1,
        device=state.device,
        dtype=torch.float32,
    )

    def predict_x0(pixels: Tensor, timestep: Tensor) -> Tensor:
        conditional = model(
            pixels,
            timestep.expand(batch),
            sar_tokens=sar_tokens,
        )
        if null_sar_tokens is None:
            return conditional
        unconditional = model(
            pixels,
            timestep.expand(batch),
            sar_tokens=null_sar_tokens,
        )
        return unconditional + guidance_scale * (conditional - unconditional)

    def predict_velocity(pixels: Tensor, timestep: Tensor) -> Tensor:
        prediction = predict_x0(pixels, timestep)
        return x0_to_flow_velocity(
            prediction,
            pixels,
            timestep.expand(batch),
            eps=timestep_eps,
        )

    for step in range(num_inference_steps - 1):
        timestep, next_timestep = grid[step], grid[step + 1]
        step_size = next_timestep - timestep
        velocity = predict_velocity(state, timestep)
        euler_state = state + step_size * velocity
        next_velocity = predict_velocity(euler_state, next_timestep)
        state = state + 0.5 * step_size * (velocity + next_velocity)

    return predict_x0(state, grid[-1 if legacy else -2])


__all__ = [
    "OPTPatchEmbed",
    "OPTBottleneckPatchEmbed",
    "ReFlowPixelDiT",
    "ReFlowREPAProjector",
    "heun_sample_x0",
    "make_noisy_eo",
    "make_opt_patch_embed",
    "patchify_rgb",
    "unpatchify_rgb",
    "validate_opt_patch_embed_type",
    "resolve_opt_patch_embed_bottleneck_dim",
    "x0_flow_matching_loss",
    "x0_to_flow_velocity",
]
