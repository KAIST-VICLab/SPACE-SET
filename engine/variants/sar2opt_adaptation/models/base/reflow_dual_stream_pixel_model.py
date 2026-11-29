"""Dual-stream SARMAE-conditioned pixel adaptation of ReFlowSET.

Unlike :mod:`reflow_pixel_model`, this variant preserves ReFlowSET's released
token topology.  Noisy-OPT and frozen SARMAE features enter separate towers for
the leading double-stream blocks, whose attention is joint over ``[EO | SAR]``.
The two streams are then concatenated on the token axis for the released
single-stream suffix.  Only EO tokens are decoded into raw RGB patches. Opt-in EO P32 adaptation
keeps native P16 SAR tokens and assigns each stream its own spatial RoPE grid.

The frozen SARMAE remains external to this module.  Its cached intermediate
tokens are supplied through the same ``forward(..., sar_tokens=...)`` API used
by :class:`reflow_pixel_model.ReFlowPixelDiT`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import partial
from itertools import chain
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from reflow_pixel_model import (
    DEFAULT_PATCH_SIZE,
    REFLOW_INPUT_CHANNELS,
    RGB_CHANNELS,
    make_opt_patch_embed,
    resolve_opt_patch_embed_bottleneck_dim,
    validate_opt_patch_embed_type,
    ReFlowPixelDiT,
    ReFlowREPAProjector,
    _flow_timesteps,
    _load_reflowset_transformer_class,
    _load_repa_projector_state,
    _validate_rgb,
    unpatchify_rgb,
)


def _run_eo_checkpointed_dual_block(block, checkpoint, *inputs):
    """Recompute only this block's EO pre/post operations on backward.

    Keep the upstream block's own ``forward`` and module hooks intact: its
    SAR tower and joint attention still execute normally. Each checkpoint
    captures the original bound method, so backward does not depend on these
    temporary wrappers remaining installed. No modules or state keys change.
    """
    tower = block.eo
    previous = {}
    try:
        for name in ("pre_attention", "post_attention"):
            original = getattr(tower, name)
            previous[name] = (name in tower.__dict__, tower.__dict__.get(name))
            setattr(tower, name, partial(checkpoint, original))
        return block(*inputs)
    finally:
        for name, (had_override, value) in previous.items():
            if had_override:
                setattr(tower, name, value)
            else:
                delattr(tower, name)


class ReFlowDualStreamPixelDiT(nn.Module):
    """Keep both pretrained ReFlowSET towers around fresh pixel adapters.

    Args mirror :class:`ReFlowPixelDiT`.  ``sar_tokens`` supplied at forward
    time must contain the channel-concatenated frozen SARMAE taps with one token
    per P16 image location.
    """

    # The raw-SAR P32/PiT16 subclass overrides the common EO/SAR input stride.
    # The separate eo_patch_adaptation option preserves P16 SAR in older runs.
    joint_patch_size = DEFAULT_PATCH_SIZE

    # Keep the time/RoPE definitions byte-for-byte shared with the single-stream
    # pixel adaptation.
    _timestep_embedding = staticmethod(ReFlowPixelDiT._timestep_embedding)
    _image_ids = staticmethod(ReFlowPixelDiT._image_ids)

    def __init__(
        self,
        transformer: nn.Module,
        sarmae_feature_dim: int,
        *,
        patch_size: int = DEFAULT_PATCH_SIZE,
        eo_patch_adaptation: bool = False,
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
        if not isinstance(eo_patch_adaptation, bool):
            raise TypeError("eo_patch_adaptation must be a bool")
        if eo_patch_adaptation:
            if patch_size != 2 * DEFAULT_PATCH_SIZE:
                raise ValueError("eo_patch_adaptation requires patch_size=32")
        elif patch_size != self.joint_patch_size:
            raise ValueError(
                "ReFlowSET dual-stream pixel transfer requires patch_size=16; "
                "set eo_patch_adaptation=True for EO P32 with native P16 SAR"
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
        self.eo_patch_adaptation = eo_patch_adaptation
        self.sar_patch_size = self.joint_patch_size
        # The joint P32 PiT subclass bypasses and preserves the old P16 linear
        # output head. The EO-only P32 linear decoder still expands its head.
        output_patch_size = self.patch_size if eo_patch_adaptation else DEFAULT_PATCH_SIZE
        self.patch_dim = RGB_CHANNELS * output_patch_size ** 2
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
            raise ValueError(
                "ReFlowSET dual-stream pixel transfer requires double-stream blocks"
            )
        if getattr(config, "double_merge", None) != "token":
            raise ValueError(
                "ReFlowSET dual-stream pixel transfer requires double_merge='token'"
            )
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
                "Dual-stream OPT tokens must use the DiT hidden width "
                f"{hidden_size}, got {opt_token_dim}"
            )
        self.opt_patch_embed_type = validate_opt_patch_embed_type(opt_patch_embed_type)
        self.opt_patch_embed_bottleneck_dim = resolve_opt_patch_embed_bottleneck_dim(
            self.opt_patch_embed_type, opt_patch_embed_bottleneck_dim,
        )
        if not isinstance(getattr(final_layer, "norm", None), nn.LayerNorm):
            raise TypeError(
                "ReFlowSET final LayerNorm/AdaLN path is missing final norm"
            )
        if not isinstance(getattr(final_layer, "adaLN", None), nn.Linear):
            raise TypeError(
                "ReFlowSET final LayerNorm/AdaLN path is missing final adaLN"
            )

        self.hidden_size = hidden_size
        self.opt_token_dim = int(opt_token_dim)
        if repa_block is None:
            repa_block = num_double_blocks
        if not 1 <= int(repa_block) <= num_double_blocks:
            raise ValueError(
                f"repa_block must lie in [1, {num_double_blocks}], got {repa_block}"
            )
        if repa_dim is None:
            repa_dim = hidden_size
        if int(repa_dim) < 1:
            raise ValueError("repa_dim must be positive")
        self.repa_block = int(repa_block)
        self.repa_dim = int(repa_dim)
        self.repa_mode = repa_mode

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

        # The source checkpoint is loaded before this constructor runs.  Replace
        # only modules whose input/output contracts changed; both towers and all
        # transformer blocks retain their released weights.
        transformer.in_proj_eo = nn.Identity()
        transformer.in_proj_sar = nn.Identity()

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

        # Retained only for compatibility with the released checkpoint; neither
        # the MSE ReFlowSET path nor this direct-x0 adaptation evaluates it.
        unused_logvar_head = getattr(final_layer, "logvar_proj", None)
        if isinstance(unused_logvar_head, nn.Module):
            unused_logvar_head.requires_grad_(False)

        self.transformer = transformer
        self.opt_patch_embed = make_opt_patch_embed(
            embed_type=self.opt_patch_embed_type,
            patch_size=self.patch_size,
            bottleneck_dim=self.opt_patch_embed_bottleneck_dim,
            token_channels=self.opt_token_dim,
        )
        self.sar_input_proj = nn.Linear(
            self.sarmae_feature_dim,
            hidden_size,
            bias=True,
        )
        nn.init.xavier_uniform_(self.sar_input_proj.weight)
        nn.init.zeros_(self.sar_input_proj.bias)

        adapter_device = prediction_head.weight.device
        adapter_dtype = prediction_head.weight.dtype
        self.opt_patch_embed.to(device=adapter_device, dtype=adapter_dtype)
        self.sar_input_proj.to(device=adapter_device, dtype=adapter_dtype)
        self.repa_projector = ReFlowREPAProjector(
            hidden_size,
            self.repa_dim,
            repa_mode=self.repa_mode,
        ).to(device=adapter_device, dtype=adapter_dtype)
        self.repa_projector_checkpoint = None
        if repa_projector_checkpoint is not None:
            self.repa_projector_checkpoint = _load_repa_projector_state(
                self.repa_projector,
                repa_projector_checkpoint,
            )

        self.gradient_checkpointing = False
        self._gradient_checkpointing_func: Callable[..., Any] | None = None
        self.dual_stream_gradient_checkpointing = False
        self._dual_stream_gradient_checkpointing_func: Callable[..., Any] | None = None
        self.eo_stream_gradient_checkpointing = False
        self._eo_stream_gradient_checkpointing_func: Callable[..., Any] | None = None

    @classmethod
    def from_pretrained(
        cls,
        reflow_model_name_or_path: str,
        reflow_subfolder: str | None = "sar2opt/transformer",
        *,
        sarmae_feature_dim: int = 4096,
        sarmae_layer_indices: Sequence[int] = (5, 11, 17, 23),
        patch_size: int = DEFAULT_PATCH_SIZE,
        eo_patch_adaptation: bool = False,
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
        model_constructor_kwargs: Mapping[str, Any] | None = None,
    ) -> ReFlowDualStreamPixelDiT:
        """Load the complete released transformer before adapting its endpoints."""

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
            eo_patch_adaptation=eo_patch_adaptation,
            sarmae_layer_indices=sarmae_layer_indices,
            opt_token_dim=opt_token_dim,
            opt_patch_embed_bottleneck_dim=opt_patch_embed_bottleneck_dim,
            opt_patch_embed_type=opt_patch_embed_type,
            zero_init_prediction_head=zero_init_prediction_head,
            repa_block=repa_block,
            repa_dim=repa_dim,
            repa_mode=repa_mode,
            repa_projector_checkpoint=repa_projector_checkpoint,
            **dict(model_constructor_kwargs or {}),
        )

    @property
    def prediction_head(self) -> nn.Linear:
        return self.transformer.final_layer.proj

    def requires_grad_(self, requires_grad: bool = True):
        """Set active trainability while keeping the unused logvar head frozen."""

        super().requires_grad_(requires_grad)
        unused_logvar_head = getattr(
            self.transformer.final_layer,
            "logvar_proj",
            None,
        )
        if isinstance(unused_logvar_head, nn.Module):
            unused_logvar_head.requires_grad_(False)
        return self

    def backbone_config(self) -> dict[str, Any]:
        """Return stable metadata for the retained dual-stream transformer."""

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
            name: getattr(config, name) for name in fields if hasattr(config, name)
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
        metadata["active_topology"] = "8_reflow_dual_plus_16_single_token_merge"
        metadata["source_sar_towers_pruned"] = False
        metadata["source_input_projections_pruned"] = True
        metadata["sarmae_feature_dim"] = self.sarmae_feature_dim
        metadata["sarmae_single_layer_dim"] = self.sarmae_single_layer_dim
        metadata["sarmae_layer_indices"] = list(self.sarmae_layer_indices)
        metadata["opt_token_dim"] = self.opt_token_dim
        metadata["opt_patch_embed_type"] = self.opt_patch_embed_type
        metadata["opt_patch_embed_bottleneck_dim"] = self.opt_patch_embed_bottleneck_dim
        metadata["sar_input_projection_dim"] = self.hidden_size
        if self.eo_patch_adaptation:
            metadata.update(
                eo_patch_adaptation=True,
                eo_patch_size=self.patch_size,
                sar_patch_size=self.sar_patch_size,
                rope_coordinate_policy="native_p16_centers_eo32_stride2",
            )
        return metadata

    def enable_gradient_checkpointing(
        self,
        gradient_checkpointing_func: Callable[..., Any] | None = None,
    ) -> None:
        """Checkpoint every retained double- and single-stream block."""

        if gradient_checkpointing_func is None:
            from torch.utils.checkpoint import checkpoint

            gradient_checkpointing_func = partial(
                checkpoint,
                use_reentrant=False,
            )
        self._gradient_checkpointing_func = gradient_checkpointing_func
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False
        self._gradient_checkpointing_func = None

    def enable_dual_stream_gradient_checkpointing(
        self,
        gradient_checkpointing_func: Callable[..., Any] | None = None,
    ) -> None:
        """Checkpoint joint EO/SAR dual blocks, leaving the shared suffix unchanged.

        EO and SAR use a joint attention operation: the upstream dual block
        calls each tower's pre/post-attention methods directly, rather than
        its ``forward``. Checkpoint the complete dual block so EO activations
        are actually recomputed and existing dual-output KD hooks still run.
        This execution-only option does not add parameters or alter weights.
        """
        if gradient_checkpointing_func is None:
            from torch.utils.checkpoint import checkpoint

            gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        self._dual_stream_gradient_checkpointing_func = gradient_checkpointing_func
        self.dual_stream_gradient_checkpointing = True

    def disable_dual_stream_gradient_checkpointing(self) -> None:
        self.dual_stream_gradient_checkpointing = False
        self._dual_stream_gradient_checkpointing_func = None

    def enable_eo_stream_gradient_checkpointing(
        self,
        gradient_checkpointing_func: Callable[..., Any] | None = None,
    ) -> None:
        """Checkpoint EO pre/post only; SAR, attention and shared blocks stay native.

        Full-backbone and whole-dual checkpointing, when explicitly enabled,
        take precedence over this narrower option to avoid nested recompute.
        """
        if gradient_checkpointing_func is None:
            from torch.utils.checkpoint import checkpoint

            gradient_checkpointing_func = partial(checkpoint, use_reentrant=False)
        self._eo_stream_gradient_checkpointing_func = gradient_checkpointing_func
        self.eo_stream_gradient_checkpointing = True

    def disable_eo_stream_gradient_checkpointing(self) -> None:
        self.eo_stream_gradient_checkpointing = False
        self._eo_stream_gradient_checkpointing_func = None

    def backbone_parameters(self):
        """Yield every executed parameter inherited from ReFlowSET."""

        yield from self.transformer.time_in.parameters()
        for block in self.transformer.double_stream:
            yield from block.eo.parameters()
            yield from block.sar.parameters()
        for block in self.transformer.blocks:
            yield from block.parameters()
        yield from self.transformer.final_layer.norm.parameters()
        yield from self.transformer.final_layer.adaLN.parameters()

    def adapter_parameters(self):
        """Yield the two fresh inputs and direct RGB-patch output head."""

        return chain(
            self.opt_patch_embed.parameters(),
            self.sar_input_proj.parameters(),
            self.prediction_head.parameters(),
        )

    def repa_projector_parameters(self):
        return self.repa_projector.parameters()

    def _project_sar_tokens(self, sar_tokens: Tensor) -> Tensor:
        """Map the supplied SAR representation to the joint-attention width."""
        return self.sar_input_proj(sar_tokens.to(dtype=self.sar_input_proj.weight.dtype))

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
            raise ValueError(f"sar_tokens must have shape {expected}, got {actual}")
        if not torch.is_floating_point(sar_tokens):
            raise TypeError("sar_tokens must be floating point")

    @staticmethod
    def _validate_condition_keep_mask(
        condition_keep_mask: Tensor,
        *,
        batch_size: int,
    ) -> None:
        if not isinstance(condition_keep_mask, Tensor):
            raise TypeError("condition_keep_mask must be a torch.Tensor")
        if condition_keep_mask.ndim != 1 or condition_keep_mask.shape[0] != batch_size:
            raise ValueError(
                "condition_keep_mask must have shape [B], got "
                f"{tuple(condition_keep_mask.shape)} for batch {batch_size}"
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
            raise ValueError("floating condition_keep_mask values must lie in [0, 1]")

    def _transformer_forward(
        self,
        opt_tokens: Tensor,
        timesteps: Tensor,
        sar_tokens: Tensor,
        *,
        grid_size: tuple[int, int],
        sar_grid_size: tuple[int, int],
        capture_repa: bool,
        capture_sar_repa: bool = False,
        capture_confidence_context: bool = False,
        confidence_context: str = "final_eo_tokens",
        capture_detailer_context: bool = False,
        capture_backbone_context: bool = False,
        extra_time_condition: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None] | tuple[Tensor, Tensor | None, Tensor] | tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """Run joint [EO | SAR] attention, allowing distinct spatial grids."""

        checkpoint = None
        if self.gradient_checkpointing and self.training:
            checkpoint = self._gradient_checkpointing_func
            if checkpoint is None:
                raise RuntimeError("Gradient checkpointing function is not configured")

        dual_checkpoint = checkpoint
        if (dual_checkpoint is None and self.dual_stream_gradient_checkpointing
                and self.training and torch.is_grad_enabled()):
            dual_checkpoint = self._dual_stream_gradient_checkpointing_func
            if dual_checkpoint is None:
                raise RuntimeError("Dual-stream gradient checkpointing function is not configured")

        eo_checkpoint = None
        if (dual_checkpoint is None and self.eo_stream_gradient_checkpointing
                and self.training and torch.is_grad_enabled()):
            eo_checkpoint = self._eo_stream_gradient_checkpointing_func
            if eo_checkpoint is None:
                raise RuntimeError("EO-stream gradient checkpointing function is not configured")

        def run_block(block: nn.Module, *inputs: Tensor, dual_stream: bool = False):
            # The all-block option takes precedence: never checkpoint a dual
            # block twice when both execution options are enabled.
            function = dual_checkpoint if dual_stream else checkpoint
            if function is None and dual_stream and eo_checkpoint is not None:
                return _run_eo_checkpointed_dual_block(block, eo_checkpoint, *inputs)
            return block(*inputs) if function is None else function(block, *inputs)

        transformer = self.transformer
        batch, token_count, _ = opt_tokens.shape
        grid_height, grid_width = grid_size
        expected_tokens = grid_height * grid_width
        if token_count != expected_tokens:
            raise RuntimeError(
                f"OPT token count {token_count} does not match grid {grid_size}"
            )

        eo = opt_tokens.to(dtype=self.opt_patch_embed.weight_dtype)
        sar = self._project_sar_tokens(sar_tokens)
        expected_hidden_shape = (batch, expected_tokens, self.hidden_size)
        if tuple(eo.shape) != expected_hidden_shape:
            raise RuntimeError(
                f"OPT tokens have shape {tuple(eo.shape)}, expected "
                f"{expected_hidden_shape}"
            )
        expected_sar_shape = (
            batch, sar_grid_size[0] * sar_grid_size[1], self.hidden_size,
        )
        if tuple(sar.shape) != expected_sar_shape:
            raise RuntimeError(
                f"projected SAR tokens have shape {tuple(sar.shape)}, expected "
                f"{expected_sar_shape}"
            )

        time_input = getattr(transformer.time_in, "in_layer", None)
        time_dim = int(getattr(time_input, "in_features", 256))
        vec = transformer.time_in(
            self._timestep_embedding(timesteps, time_dim).to(eo.dtype)
        )
        if extra_time_condition is not None:
            if extra_time_condition.shape != vec.shape or extra_time_condition.device != vec.device:
                raise ValueError("extra_time_condition must match the shared time embedding")
            vec = vec + extra_time_condition.to(dtype=vec.dtype)
        ids = self._image_ids(
            grid_height,
            grid_width,
            device=opt_tokens.device,
        )
        if self.eo_patch_adaptation:
            # EO positions are centers of 2x2 native P16 cells. SAR retains
            # its pretrained coordinate system and full spatial resolution.
            ids = ids * (self.patch_size / self.sar_patch_size)
            sar_ids = self._image_ids(
                *sar_grid_size, device=opt_tokens.device,
            )
            pe_eo = transformer.pe_embedder(ids[None].expand(batch, -1, -1))
            pe_sar = transformer.pe_embedder(sar_ids[None].expand(batch, -1, -1))
            pe_joint = torch.cat((pe_eo, pe_sar), dim=2)
        else:
            pe = transformer.pe_embedder(ids[None].expand(batch, -1, -1))
            pe_joint = torch.cat((pe, pe), dim=2)

        repa_eo = None
        repa_sar = None
        skip_states = []
        long_skips = getattr(self, "long_skip_projections", None)
        for block_index, block in enumerate(transformer.double_stream, start=1):
            eo, sar = run_block(block, eo, sar, vec, pe_joint, dual_stream=True)
            if capture_repa and block_index == self.repa_block:
                repa_eo = eo
            if capture_sar_repa and block_index == self.sar_repa_block:
                repa_sar = sar
            if long_skips is not None:
                skip_states.append((eo, sar))

        hidden = torch.cat((eo, sar), dim=1)
        skip_targets = getattr(self, "_long_skip_target_to_source", {})
        for block_index, block in enumerate(transformer.blocks):
            if long_skips is not None and block_index in skip_targets:
                skip_index = skip_targets[block_index]
                skip_eo, skip_sar = skip_states[skip_index]
                projections = long_skips[skip_index]
                current_eo, current_sar = hidden.split(
                    (expected_tokens, expected_sar_shape[1]), dim=1,
                )
                hidden = torch.cat((
                    projections["eo"](torch.cat((current_eo, skip_eo), dim=-1)),
                    projections["sar"](torch.cat((current_sar, skip_sar), dim=-1)),
                ), dim=1)
            hidden = run_block(block, hidden, vec, pe_joint)
        hidden = hidden[:, :expected_tokens]

        if capture_sar_repa and repa_sar is None:
            raise RuntimeError("Requested SAR REPA block did not produce a SAR state")

        if capture_backbone_context:
            # Output-head variants consume pre-final tokens and shared time
            # directly; do not execute the unused legacy RGB projection.
            if capture_repa and repa_eo is None:
                raise RuntimeError("Requested REPA block did not produce an EO state")
            result = (hidden, repa_eo, vec)
            return (*result, repa_sar) if capture_sar_repa else result
        confidence_hidden = hidden
        if capture_confidence_context and confidence_context == "final_rgb_preprojection":
            # Use the existing pretrained LayerNorm and time AdaLN exactly as
            # FinalLayer.forward does. Compute once and share the SAME tensor
            # between RGB projection and the training-only confidence branch.
            # No extra normalization weights or duplicated AdaLN are introduced.
            final_layer = transformer.final_layer
            modulation = final_layer.adaLN(F.silu(vec))
            if modulation.ndim == 2:
                modulation = modulation[:, None, :]
            shift, scale = modulation.chunk(2, dim=-1)
            confidence_hidden = (1 + scale) * final_layer.norm(hidden) + shift
            patches = final_layer.proj(confidence_hidden)
        else:
            patches = transformer.final_layer(hidden, vec)
        expected_patch_shape = (batch, expected_tokens, self.patch_dim)
        if tuple(patches.shape) != expected_patch_shape:
            raise RuntimeError(
                f"final layer returned {tuple(patches.shape)}, expected "
                f"{expected_patch_shape}"
            )
        if capture_repa and repa_eo is None:
            raise RuntimeError(
                f"REPA block {self.repa_block} did not produce an EO hidden state"
            )
        if capture_detailer_context:
            # Exact pre-RGB features and shared time embedding, without detach.
            return patches, repa_eo, hidden, vec
        if capture_confidence_context:
            return patches, repa_eo, confidence_hidden
        return patches, repa_eo

    def forward(
        self,
        noisy_eo: Tensor,
        flow_t: Tensor | float,
        *,
        sar_tokens: Tensor,
        condition_keep_mask: Tensor | None = None,
        return_repa_projection: bool = False,
        return_confidence_context: bool = False,
        confidence_context: str = "final_eo_tokens",
        return_detailer_context: bool = False,
        return_backbone_context: bool = False,
        return_sar_repa_projection: bool = False,
        extra_time_condition: Tensor | None = None,
    ) -> Tensor | tuple[Tensor, Tensor] | tuple[Tensor, Tensor | None, Tensor] | tuple[Tensor, Tensor | None, Tensor, Tensor]:
        """Predict clean RGB ``x0`` from noisy OPT and frozen SARMAE tokens."""

        if confidence_context not in ("final_eo_tokens", "final_rgb_preprojection"):
            raise ValueError("confidence_context must be final_eo_tokens or final_rgb_preprojection")
        if return_sar_repa_projection:
            if not return_backbone_context:
                raise ValueError("SAR REPA projection currently requires the PiT backbone context")
            if not hasattr(self, "sar_repa_projector"):
                raise ValueError("SAR REPA projection requested from a model without its projector")
        batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"noisy_eo size {(height, width)} must be divisible by "
                f"patch_size={self.patch_size}"
            )
        grid_size = (height // self.patch_size, width // self.patch_size)
        sar_grid_size = (height // self.sar_patch_size, width // self.sar_patch_size)
        self._validate_sar_tokens(
            sar_tokens,
            batch_size=batch,
            grid_size=sar_grid_size,
        )
        if condition_keep_mask is not None:
            self._validate_condition_keep_mask(
                condition_keep_mask,
                batch_size=batch,
            )
            sar_tokens = sar_tokens * condition_keep_mask.to(sar_tokens).view(
                batch,
                1,
                1,
            )

        opt_tokens = self.opt_patch_embed(noisy_eo)
        expected_opt_shape = (
            batch,
            grid_size[0] * grid_size[1],
            self.opt_token_dim,
        )
        if tuple(opt_tokens.shape) != expected_opt_shape:
            raise RuntimeError(
                "OPT patch embedding returned an invalid shape: expected "
                f"{expected_opt_shape}, got {tuple(opt_tokens.shape)}"
            )
        timesteps = _flow_timesteps(
            flow_t,
            batch_size=batch,
            device=noisy_eo.device,
        )
        context_kwargs = (
            {"capture_confidence_context": True, "confidence_context": confidence_context}
            if return_confidence_context else {}
        )
        if return_detailer_context:
            context_kwargs["capture_detailer_context"] = True
        if return_backbone_context:
            context_kwargs["capture_backbone_context"] = True
        if return_sar_repa_projection:
            context_kwargs["capture_sar_repa"] = True
        if extra_time_condition is not None:
            context_kwargs["extra_time_condition"] = extra_time_condition
        transformer_output = self._transformer_forward(
            opt_tokens,
            timesteps,
            sar_tokens,
            grid_size=grid_size,
            sar_grid_size=sar_grid_size,
            capture_repa=return_repa_projection,
            **context_kwargs,
        )
        if return_backbone_context:
            hidden, repa_eo, time = transformer_output[:3]
            projected_repa = self.repa_projector(repa_eo, grid_size=grid_size) if return_repa_projection else None
            if return_sar_repa_projection:
                projected_sar_repa = self.sar_repa_projector(
                    transformer_output[3], grid_size=sar_grid_size,
                )
                return hidden, projected_repa, time, projected_sar_repa
            return hidden, projected_repa, time
        patch_tokens, repa_eo = transformer_output[:2]
        predicted_x0 = unpatchify_rgb(
            patch_tokens,
            grid_size,
            self.patch_size,
        )
        if return_detailer_context:
            projected_repa = self.repa_projector(repa_eo, grid_size=grid_size) if return_repa_projection else None
            return predicted_x0, projected_repa, transformer_output[2], transformer_output[3]
        if return_confidence_context:
            projected_repa = self.repa_projector(repa_eo, grid_size=grid_size) if return_repa_projection else None
            # The external head detaches after the selected feature endpoint,
            # including after shared LayerNorm/AdaLN in preprojection mode.
            return predicted_x0, projected_repa, transformer_output[2]
        if not return_repa_projection:
            return predicted_x0
        if repa_eo is None:
            raise RuntimeError("Native REPA requested without a captured EO state")
        return predicted_x0, self.repa_projector(repa_eo, grid_size=grid_size)


__all__ = ["ReFlowDualStreamPixelDiT"]
