"""VAE-free SAR adaptation with optional joint EO training and no teacher.

The Stage-3 import and packed raw-SAR contract are shared with the distillation
student, but this model has its own trainability and optimizer policy.  SAR
input/towers, shared blocks, time/output weights and the active REPA projector
learn from the ordinary Stage-3 objectives.  By default EO input/towers and unused
weights stay frozen; their forward operations retain autograd. Joint EO training
opens the executed EO input/towers at a separately scaled learning rate.
Explicit freeze_eo=True carries the frozen EO policy into the full phase too.
"""

from __future__ import annotations

import math
from typing import Any

from torch import nn

from reflow_sar_distill_model import ReFlowSARPixelStudent, pack_sar_condition


NO_KD_POLICY = "sar_pixel_eo_frozen_output_trainable_no_kd_v1"
JOINT_NO_KD_POLICY = "sar_pixel_eo_joint_output_trainable_no_kd_v1"


class ReFlowSARNoKDStudent(ReFlowSARPixelStudent):
    """Copy the trained EO input to SAR, then adapt without a teacher model."""

    def __init__(
        self, transformer: nn.Module, *args: Any, train_repa: bool = True,
        train_eo: bool = False, freeze_eo: bool = False,
        eo_learning_rate_scale: float = 0.1,
        **kwargs: Any,
    ) -> None:
        if type(train_repa) is not bool:
            raise TypeError("train_repa must be a boolean")
        scale = self._validate_eo_policy(train_eo, eo_learning_rate_scale)
        self._validate_freeze_eo(train_eo, freeze_eo)
        self._no_kd_freeze_eo = freeze_eo
        self._no_kd_train_repa = train_repa
        self._no_kd_train_eo = train_eo
        self._no_kd_eo_learning_rate_scale = scale
        super().__init__(transformer, *args, **kwargs)

    @staticmethod
    def _validate_eo_policy(train_eo: bool, eo_learning_rate_scale: float) -> float:
        if type(train_eo) is not bool:
            raise TypeError("train_eo must be a boolean")
        if isinstance(eo_learning_rate_scale, bool):
            raise ValueError("eo_learning_rate_scale must be finite and positive")
        scale = float(eo_learning_rate_scale)
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("eo_learning_rate_scale must be finite and positive")
        return scale

    @staticmethod
    def _validate_freeze_eo(train_eo: bool, freeze_eo: bool) -> None:
        if type(freeze_eo) is not bool:
            raise TypeError("freeze_eo must be a boolean")
        if train_eo and freeze_eo:
            raise ValueError("train_eo and freeze_eo are mutually exclusive")

    @property
    def freeze_eo(self) -> bool:
        """Keep EO input/towers frozen even in the later full curriculum phase."""
        return self._no_kd_freeze_eo

    @property
    def train_eo(self) -> bool:
        """Whether the optional joint-training policy was selected."""
        return self._no_kd_train_eo

    @property
    def eo_learning_rate_scale(self) -> float:
        return self._no_kd_eo_learning_rate_scale

    def configure_no_kd_trainability(
        self, train_repa: bool = True, *, train_eo: bool | None = None,
        freeze_eo: bool | None = None, eo_learning_rate_scale: float | None = None,
    ):
        """Select active paths without resetting an existing EO policy.

        Omitted EO options preserve the constructor/restored policy. Temporary
        inference freezes via ``requires_grad_(False)`` preserve it as well.
        Explicit freeze_eo also prevents the full-phase subclass opening EO.
        """
        if type(train_repa) is not bool:
            raise TypeError("train_repa must be a boolean")
        selected_eo = self._no_kd_train_eo if train_eo is None else train_eo
        selected_freeze = self._no_kd_freeze_eo if freeze_eo is None else freeze_eo
        selected_scale = (self._no_kd_eo_learning_rate_scale
                          if eo_learning_rate_scale is None else eo_learning_rate_scale)
        scale = self._validate_eo_policy(selected_eo, selected_scale)
        self._validate_freeze_eo(selected_eo, selected_freeze)
        self._no_kd_freeze_eo = selected_freeze
        self._no_kd_train_repa = train_repa
        self._no_kd_train_eo = selected_eo
        self._no_kd_eo_learning_rate_scale = scale
        return self.requires_grad_(True)

    @classmethod
    def from_pretrained(
        cls, *args: Any, train_eo: bool | None = None,
        freeze_eo: bool | None = None, eo_learning_rate_scale: float | None = None, **kwargs: Any,
    ):
        constructor = dict(kwargs.pop("model_constructor_kwargs", {}) or {})
        for name, value in (("train_eo", train_eo), ("freeze_eo", freeze_eo),
                            ("eo_learning_rate_scale", eo_learning_rate_scale)):
            if value is not None:
                if name in constructor:
                    raise ValueError(f"Provide {name} only once")
                constructor[name] = value
        return super().from_pretrained(
            *args, model_constructor_kwargs=constructor, **kwargs,
        )

    def configure_student_trainability(self, *args: Any, **kwargs: Any):
        raise RuntimeError("Use configure_no_kd_trainability for the no-KD student")

    def _output_and_time_parameters(self):
        yield from self.transformer.time_in.parameters()
        final = self.transformer.final_layer
        yield from final.norm.parameters()
        yield from final.adaLN.parameters()
        yield from final.proj.parameters()

    def requires_grad_(self, requires_grad: bool = True):
        # Do not wrap the frozen EO path in no_grad: its joint attention must
        # propagate both image and REPA losses into the learned SAR features.
        super().requires_grad_(False)
        if requires_grad:
            if self._no_kd_train_eo:
                self.opt_patch_embed.requires_grad_(True)
                for block in self.transformer.double_stream:
                    block.eo.requires_grad_(True)
            sar_embed = getattr(self, "sar_patch_embed", None)
            if sar_embed is not None:
                sar_embed.requires_grad_(True)
            for block in self.transformer.double_stream:
                block.sar.requires_grad_(True)
            for block in self.transformer.blocks:
                block.requires_grad_(True)
            for parameter in self._output_and_time_parameters():
                parameter.requires_grad_(True)
            projector = getattr(self, "repa_projector", None)
            if self._no_kd_train_repa and projector is not None:
                projector.requires_grad_(True)
        return self

    def no_kd_parameter_groups(
        self, learning_rate: float = 5e-5, weight_decay: float = 0.01,
    ) -> list[dict[str, Any]]:
        """Cover active weights exactly, optionally scaling the two EO groups.

        There are four fixed role groups.  The fifth, native_repa_projector,
        exists only when the REPA objective is active; this policy must remain
        unchanged across an optimizer-state resume. Joint EO roles are appended
        after every existing role, so the original group order is unchanged.
        """
        if not 0 < float(learning_rate) < float("inf"):
            raise ValueError("learning_rate must be finite and positive")
        if not 0 <= float(weight_decay) < float("inf"):
            raise ValueError("weight_decay must be finite and nonnegative")
        eo_rate = float(learning_rate) * self._no_kd_eo_learning_rate_scale
        if self._no_kd_train_eo and not 0 < eo_rate < float("inf"):
            raise ValueError("Scaled EO learning rate must be finite and positive")
        roles = [
            ("sar_pixel_bottleneck", list(self.sar_patch_embed.parameters())),
            ("sar_transformer_branch", [
                p for block in self.transformer.double_stream
                for p in block.sar.parameters()
            ]),
            ("shared_backbone", [
                p for block in self.transformer.blocks for p in block.parameters()
            ]),
            ("output_and_time", list(self._output_and_time_parameters())),
        ]
        if self._no_kd_train_repa:
            roles.append(("native_repa_projector", list(self.repa_projector.parameters())))
        for name in ("long_skip_projections", "sar_repa_projector", "sar_pixel_skip",
                     "pixel_variance_head"):
            module = getattr(self, name, None)
            if module is not None:
                roles.append((name, list(module.parameters())))
        eo_roles = {"eo_pixel_bottleneck", "eo_transformer_branch"}
        if self._no_kd_train_eo:
            roles.extend([
                ("eo_pixel_bottleneck", list(self.opt_patch_embed.parameters())),
                ("eo_transformer_branch", [
                    p for block in self.transformer.double_stream
                    for p in block.eo.parameters()
                ]),
            ])
        groups = [
            {
                "name": name,
                "params": [p for p in parameters if p.requires_grad],
                "lr": eo_rate if name in eo_roles else float(learning_rate),
                "weight_decay": float(weight_decay),
            }
            for name, parameters in roles
        ]
        grouped = [id(p) for group in groups for p in group["params"]]
        active = {id(p) for p in self.parameters() if p.requires_grad}
        if len(grouped) != len(set(grouped)) or set(grouped) != active:
            raise RuntimeError("no-KD optimizer groups do not match trainable parameters")
        return groups

    def student_parameter_groups(self, *args: Any, **kwargs: Any):
        raise RuntimeError("Use no_kd_parameter_groups for the no-KD student")

    def backbone_config(self) -> dict[str, Any]:
        metadata = super().backbone_config()
        metadata.pop("distillation_endpoint", None)
        trainable = [
            "sar_patch_embed", "double_stream[*].sar", "blocks", "time_in",
            "final_layer.adaLN", "final_layer.proj",
        ]
        frozen = ["opt_patch_embed", "double_stream[*].eo", "final_layer.logvar_proj"]
        if self._no_kd_train_eo:
            trainable.extend(["opt_patch_embed", "double_stream[*].eo"])
            frozen = ["final_layer.logvar_proj"]
        if self._no_kd_train_repa:
            trainable.append("repa_projector")
        else:
            frozen.append("repa_projector")
        metadata.update(
            architecture="ReFlowSARNoKDStudent",
            student_trainability=("sar_eo_shared_and_output_trainable" if self._no_kd_train_eo
                                  else "sar_and_shared_and_output_eo_towers_frozen"),
            training_policy=JOINT_NO_KD_POLICY if self._no_kd_train_eo else NO_KD_POLICY,
            sar_optimizer_group_policy=JOINT_NO_KD_POLICY if self._no_kd_train_eo else NO_KD_POLICY,
            teacher_required=False,
            knowledge_distillation=False,
            train_repa_projector=self._no_kd_train_repa,
            trainable_components=trainable,
            frozen_components=frozen,
        )
        if self.freeze_eo:
            metadata["freeze_eo"] = True
        # Preserve legacy frozen metadata; persist nondefault options so callers
        # can restore the same policy through the model constructor.
        if self._no_kd_train_eo or self._no_kd_eo_learning_rate_scale != 0.1:
            metadata.update(train_eo=self._no_kd_train_eo,
                            eo_learning_rate_scale=self._no_kd_eo_learning_rate_scale)
        return metadata


__all__ = ["NO_KD_POLICY", "JOINT_NO_KD_POLICY", "ReFlowSARNoKDStudent", "pack_sar_condition"]
