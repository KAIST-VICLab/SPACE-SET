"""VAE-free SAR student for feature distillation from a Stage-3 pixel model.

The student's SAR patch embedder is a separate copy of the trained EO
bottleneck.  A fourth, non-image channel marks whether a condition is present.
This keeps ``zeros_like(sar_tokens)`` classifier-free sampling compatible with
the old model's *biased* projection of an all-zero VAE latent.
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from typing import Any

import torch
from torch import Tensor, nn

from reflow_eo_relation import sar_eo_relation_loss
from reflow_pixel_model import DEFAULT_PATCH_SIZE, _validate_rgb
from reflow_vae_pixel_model import ReFlowVAEPixelDiT


def pack_sar_condition(sar_rgb: Tensor) -> Tensor:
    """Pack normalized SAR RGB with a presence flag, preserving its gradients.

    The flag is one for real images (including a genuine zero-valued image).
    Samplers create unconditional packets with ``torch.zeros_like(packet)``.
    No image range conversion is performed here.
    """
    _validate_rgb(sar_rgb, "sar_rgb")
    return torch.cat((sar_rgb, torch.ones_like(sar_rgb[:, :1])), dim=1)


class ReFlowSARPixelStudent(ReFlowVAEPixelDiT):
    """Replace VAE+latent projection with a copied, trainable P16 bottleneck.

    ``from_pretrained`` first constructs the released model using the inherited
    loader.  For the initial Stage-3 checkpoint call
    :meth:`load_stage3_state_dict`; subsequent student checkpoints use ordinary
    strict ``load_state_dict``.  The VAE never belongs to this model.
    """

    def __init__(self, transformer: nn.Module, *args: Any, **kwargs: Any) -> None:
        self._full_student_training = False
        self._train_repa_projector = False
        super().__init__(transformer, *args, **kwargs)
        if self.patch_size != DEFAULT_PATCH_SIZE or self.eo_patch_adaptation:
            raise ValueError("SAR distillation currently requires native EO/SAR P16")
        if self.opt_patch_embed_type != "conv_patch_bottleneck":
            raise ValueError("SAR distillation requires the EO conv_patch_bottleneck")
        self.sar_patch_embed = deepcopy(self.opt_patch_embed)
        self.register_buffer("null_sar_token", self.sar_input_proj.bias.detach().clone())
        del self.sar_input_proj
        # Parent forward validates the already embedded [B, L, hidden] tensor.
        self.sarmae_feature_dim = self.hidden_size
        self.sarmae_single_layer_dim = self.hidden_size
        self.sar_feature_dim = self.hidden_size
        self.requires_grad_(True)

    def configure_student_trainability(
        self, full_student: bool = False, train_repa: bool = False,
    ):
        """Select adaptation or full-generator training without changing weights.

        The mode survives temporary ``requires_grad_(False)`` calls, including
        inference. REPA has trainable weights only when its objective is active;
        the unused legacy log-variance head remains frozen in both modes.
        """
        if type(full_student) is not bool or type(train_repa) is not bool:
            raise TypeError("student trainability switches must be booleans")
        self._full_student_training = full_student
        self._train_repa_projector = train_repa
        return self.requires_grad_(True)

    def _unfrozen_student_parameters(self):
        """Executed EO/time/output weights made trainable by full adaptation."""
        yield from self.opt_patch_embed.parameters()
        for block in self.transformer.double_stream:
            yield from block.eo.parameters()
        yield from self.transformer.time_in.parameters()
        final = self.transformer.final_layer
        yield from final.norm.parameters()
        yield from final.adaLN.parameters()
        yield from final.proj.parameters()
        if self._train_repa_projector:
            yield from self.repa_projector.parameters()

    def requires_grad_(self, requires_grad: bool = True):
        """Freeze EO endpoints/towers, time and REPA while adapting SAR/shared.

        Frozen operations still run with autograd enabled.  In particular, the
        final RGB head must carry gradients back into shared/SAR parameters.
        """
        super().requires_grad_(False)
        if requires_grad:
            # Parent construction can invoke a subclass override before the
            # SAR replacement exists; tolerate that construction-only phase.
            sar_embed = getattr(self, "sar_patch_embed", None)
            if sar_embed is not None:
                sar_embed.requires_grad_(True)
            for block in self.transformer.double_stream:
                block.sar.requires_grad_(True)
            for block in self.transformer.blocks:
                block.requires_grad_(True)
            if self._full_student_training:
                for parameter in self._unfrozen_student_parameters():
                    parameter.requires_grad_(True)
        return self

    def adapter_parameters(self):
        return self.sar_patch_embed.parameters()

    def sar_branch_parameters(self):
        yield from self.sar_patch_embed.parameters()
        for block in self.transformer.double_stream:
            yield from block.sar.parameters()

    def backbone_parameters(self):
        for block in self.transformer.double_stream:
            yield from block.sar.parameters()
        for block in self.transformer.blocks:
            yield from block.parameters()

    def student_parameter_groups(
        self,
        *,
        sar_embed_lr: float = 5e-5,
        sar_branch_lr: float = 5e-5,
        shared_lr: float = 5e-6,
        unfrozen_lr: float = 5e-6,
        weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Return the complete, nonoverlapping trainable student optimizer."""
        rates = [sar_embed_lr, sar_branch_lr, shared_lr]
        if self._full_student_training:
            rates.append(unfrozen_lr)
        if any(not 0 < float(rate) < float("inf") for rate in rates):
            raise ValueError("student learning rates must be finite and positive")
        if not 0 <= float(weight_decay) < float("inf"):
            raise ValueError("weight_decay must be finite and nonnegative")
        parameters = [
            list(self.sar_patch_embed.parameters()),
            [p for block in self.transformer.double_stream for p in block.sar.parameters()],
            [p for block in self.transformer.blocks for p in block.parameters()],
        ]
        names = ["sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone"]
        if self._full_student_training:
            parameters.append(list(self._unfrozen_student_parameters()))
            names.append("student_unfrozen")
        groups = [
            {"name": name, "params": [p for p in params if p.requires_grad],
             "lr": float(rate), "weight_decay": float(weight_decay)}
            for name, params, rate in zip(names, parameters, rates)
        ]
        grouped = [id(p) for group in groups for p in group["params"]]
        active = {id(p) for p in self.parameters() if p.requires_grad}
        if len(grouped) != len(set(grouped)) or set(grouped) != active:
            raise RuntimeError("student optimizer groups do not match trainable parameters")
        return groups

    def load_stage3_state_dict(
        self, state_dict: Mapping[str, Tensor], strict: bool = True,
        *, allow_new_modules: tuple[str, ...] = (),
        allow_new_sar_pixel_skip: bool = False,
        allow_new_pixel_variance_head: bool = False,
    ):
        """Strictly import a VAE-conditioned model, copying its *trained* EO input.

        Validate the complete original architecture before changing any weights.
        The only removed weights are the latent SAR linear projection; its bias
        survives as the fixed unconditional token.  No optimizer-state migration
        is implied by this model conversion.
        """
        if strict is not True:
            raise ValueError("Stage-3 conversion requires strict=True")
        if type(allow_new_sar_pixel_skip) is not bool:
            raise TypeError("allow_new_sar_pixel_skip must be a boolean")
        if type(allow_new_pixel_variance_head) is not bool:
            raise TypeError("allow_new_pixel_variance_head must be a boolean")
        target = self.state_dict()
        supported = {"long_skip_projections", "sar_repa_projector"}
        if (not isinstance(allow_new_modules, tuple)
                or any(name not in supported for name in allow_new_modules)
                or len(set(allow_new_modules)) != len(allow_new_modules)):
            raise ValueError("Only explicitly named long-skip/SAR-REPA modules may initialize on conversion")
        if allow_new_sar_pixel_skip:
            allow_new_modules = (*allow_new_modules, "sar_pixel_skip")
        if allow_new_pixel_variance_head:
            allow_new_modules = (*allow_new_modules, "pixel_variance_head")
        fresh_keys = set()
        for name in allow_new_modules:
            keys = {key for key in target if key.startswith(name + ".")}
            if not keys:
                raise ValueError(f"Allowed new module is not enabled: {name}")
            # Partial or malformed source modules still fail the strict contract.
            if not any(key.startswith(name + ".") for key in state_dict):
                fresh_keys.update(keys)
        source_shapes = {
            key: tuple(value.shape) for key, value in target.items()
            if not key.startswith("sar_patch_embed.") and key != "null_sar_token"
            and key not in fresh_keys
        }
        source_shapes["sar_input_proj.weight"] = (self.hidden_size, 128)
        source_shapes["sar_input_proj.bias"] = (self.hidden_size,)
        missing = set(source_shapes) - set(state_dict)
        unexpected = set(state_dict) - set(source_shapes)
        if missing or unexpected:
            raise RuntimeError(
                f"Stage-3 state mismatch: missing={sorted(missing)}, unexpected={sorted(unexpected)}"
            )
        for key, shape in source_shapes.items():
            value = state_dict[key]
            if not isinstance(value, Tensor) or tuple(value.shape) != shape:
                raise RuntimeError(f"Stage-3 shape mismatch for {key}: expected {shape}")
        mapped = {
            key: value for key, value in state_dict.items()
            if not key.startswith("sar_input_proj.")
        }
        for key in target:
            if key.startswith("sar_patch_embed."):
                mapped[key] = state_dict[key.replace("sar_patch_embed.", "opt_patch_embed.", 1)]
        mapped["null_sar_token"] = state_dict["sar_input_proj.bias"]
        mapped.update({key: target[key] for key in fresh_keys})
        result = self.load_state_dict(mapped, strict=True)
        self.requires_grad_(True)
        return result

    def _project_sar_tokens(self, sar_tokens: Tensor) -> Tensor:
        return sar_tokens.to(dtype=self.opt_patch_embed.weight_dtype)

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
        adapter_relation_target: Tensor | None = None,
        adapter_relation_clean_eo: Tensor | None = None,
        extra_time_condition: Tensor | None = None,
    ) -> Tensor | tuple[Any, ...]:
        """Optionally wrap the normal output with pre-joint adapter relation loss.

        ``adapter_relation_target`` contains clean EO adapter tokens computed by
        the trainer and is detached by the loss. Alternatively,
        ``adapter_relation_clean_eo`` supplies paired RGB pixels: the EO adapter
        runs inside this forward and relation gradients reach both adapters.
        No target or student activation is cached between forwards.
        """
        batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if adapter_relation_target is not None and adapter_relation_clean_eo is not None:
            raise ValueError("adapter relation target and clean EO are mutually exclusive")
        if adapter_relation_clean_eo is not None:
            if _validate_rgb(adapter_relation_clean_eo, "adapter_relation_clean_eo") != (batch, height, width):
                raise ValueError("adapter_relation_clean_eo must match noisy_eo batch and spatial shape")
            if adapter_relation_clean_eo.device != noisy_eo.device:
                raise ValueError("adapter_relation_clean_eo and noisy_eo must be on the same device")
        has_relation = adapter_relation_target is not None or adapter_relation_clean_eo is not None
        expected = (batch, 4, height, width)
        if not isinstance(sar_tokens, Tensor) or tuple(sar_tokens.shape) != expected:
            raise ValueError(f"student sar_tokens must be packed raw SAR with shape {expected}")
        if not torch.is_floating_point(sar_tokens):
            raise TypeError("student sar_tokens must be floating point")
        presence = sar_tokens[:, 3:4]
        keep = presence[:, 0, 0, 0]
        if not torch.all((presence == 0) | (presence == 1)) or not torch.all(
            presence == keep[:, None, None, None]
        ):
            raise ValueError("SAR presence channel must be uniformly zero or one per sample")
        if condition_keep_mask is not None:
            self._validate_condition_keep_mask(condition_keep_mask, batch_size=batch)
            keep = keep * condition_keep_mask.to(keep)
        hidden = self.sar_patch_embed(sar_tokens[:, :3])
        # Align the production adapter output before any joint attention or
        # CFG null replacement. Trainable clean EO must be encoded here so both
        # adapters belong to the same DDP forward as the generation path.
        relation_loss = None
        if adapter_relation_clean_eo is not None:
            clean_eo_hidden = self.opt_patch_embed(adapter_relation_clean_eo)
            relation_loss = sar_eo_relation_loss(
                hidden, clean_eo_hidden, keep_mask=keep, detach_eo=False,
            )
        elif adapter_relation_target is not None:
            relation_loss = sar_eo_relation_loss(
                hidden, adapter_relation_target, keep_mask=keep,
            )
        keep = keep.to(hidden).view(batch, 1, 1)
        null_token = self.null_sar_token.to(hidden).view(1, 1, self.hidden_size)
        hidden = hidden * keep + null_token * (1 - keep)
        output = super().forward(
            noisy_eo, flow_t, sar_tokens=hidden,
            condition_keep_mask=None,
            return_repa_projection=return_repa_projection,
            return_confidence_context=return_confidence_context,
            confidence_context=confidence_context,
            **({"return_detailer_context": True} if return_detailer_context else {}),
            **({"return_backbone_context": True} if return_backbone_context else {}),
            **({"return_sar_repa_projection": True} if return_sar_repa_projection else {}),
            **({"extra_time_condition": extra_time_condition} if extra_time_condition is not None else {}),
        )
        return (output, relation_loss) if has_relation else output

    def backbone_config(self) -> dict[str, Any]:
        metadata = super().backbone_config()
        for key in ("sar_latent_channels", "sar_latent_spatial_factor", "sar_latent_mode"):
            metadata.pop(key, None)
        metadata.update(
            architecture="ReFlowSARPixelStudent",
            sar_encoder_type="TrainableSARPixelBottleneck",
            sar_input_channels=3,
            sar_patch_size=self.sar_patch_size,
            sar_patch_embed_type=self.opt_patch_embed_type,
            sar_patch_embed_bottleneck_dim=self.opt_patch_embed_bottleneck_dim,
            sar_input_projection="copied_eo_conv_patch_bottleneck_rgb_to_hidden",
            sar_condition_packet="rgb_plus_presence_channel",
            sar_null_condition="frozen_stage3_sar_projection_bias",
            sar_feature_dim=self.hidden_size,
            source_input_projections_pruned=True,
            source_sar_input_projection_retained=False,
            student_trainability=("full_student" if self._full_student_training
                                  else "sar_bottleneck_sar_towers_and_shared_backbone"),
            distillation_endpoint="final_rgb_preprojection",
        )
        return metadata


__all__ = ["ReFlowSARPixelStudent", "pack_sar_condition"]
