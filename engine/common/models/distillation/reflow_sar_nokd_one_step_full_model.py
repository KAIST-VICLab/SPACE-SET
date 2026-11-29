"""The native no-KD SAR pixel student with all executed generator paths open."""
from __future__ import annotations

import math

from reflow_sar_nokd_model import ReFlowSARNoKDStudent

FULL_NO_KD_POLICY = "sar_pixel_all_active_trainable_no_kd_v1"
OLD_GROUP_NAMES = (
    "sar_pixel_bottleneck", "sar_transformer_branch", "shared_backbone",
    "output_and_time", "native_repa_projector",
)
EO_GROUP_NAMES = ("eo_pixel_bottleneck", "eo_transformer_branch")


class ReFlowSARNoKDOneStepFullStudent(ReFlowSARNoKDStudent):
    """Same tensors and forward as the saved student; additionally train EO.

    The unused legacy log-variance head stays frozen. The unconditional SAR
    token stays a buffer. Temporary inference freezes preserve this policy.
    Explicit freeze_eo=True instead preserves frozen EO input/towers from the
    SAR phase; trainable shared/output/time and REPA heads are unchanged.
    """

    def requires_grad_(self, requires_grad=True):
        super().requires_grad_(requires_grad)
        if requires_grad and not self.freeze_eo:
            self.opt_patch_embed.requires_grad_(True)
            for block in self.transformer.double_stream:
                block.eo.requires_grad_(True)
        return self

    def no_kd_parameter_groups(self, learning_rate=5e-5, weight_decay=.01):
        if not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Generator learning rate must be finite and positive")
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Generator weight decay must be finite and nonnegative")
        eo_rate = float(learning_rate) * (self.eo_learning_rate_scale if self.train_eo else 1.0)
        if not math.isfinite(eo_rate) or eo_rate <= 0:
            raise ValueError("Scaled EO learning rate must be finite and positive")
        # Keep every pre-existing group and its parameter order intact. EO
        # groups are appended so the explicit resume can preserve Adam slots.
        roles = [
            ("sar_pixel_bottleneck", list(self.sar_patch_embed.parameters())),
            ("sar_transformer_branch", [p for block in self.transformer.double_stream
                                         for p in block.sar.parameters()]),
            ("shared_backbone", [p for block in self.transformer.blocks for p in block.parameters()]),
            ("output_and_time", list(self._output_and_time_parameters())),
        ]
        if self._no_kd_train_repa:
            roles.append(("native_repa_projector", list(self.repa_projector.parameters())))
        for name in ("long_skip_projections", "sar_repa_projector"):
            module = getattr(self, name, None)
            if module is not None:
                roles.append((name, list(module.parameters())))
        if not self.freeze_eo:
            roles.extend([
                ("eo_pixel_bottleneck", list(self.opt_patch_embed.parameters())),
                ("eo_transformer_branch", [p for block in self.transformer.double_stream
                                            for p in block.eo.parameters()]),
            ])
        groups = [{"name": name, "params": [p for p in parameters if p.requires_grad],
                   "lr": eo_rate if name in EO_GROUP_NAMES else float(learning_rate),
                   "weight_decay": float(weight_decay)}
                  for name, parameters in roles]
        grouped = [id(p) for group in groups for p in group["params"]]
        active = {id(p) for p in self.parameters() if p.requires_grad}
        if len(grouped) != len(set(grouped)) or set(grouped) != active:
            raise RuntimeError("Full one-step optimizer must partition all active generator parameters")
        return groups

    def backbone_config(self):
        metadata = super().backbone_config()
        if self.freeze_eo:
            # The explicit persistent policy keeps the SAR phase's parameter
            # partition even after the curriculum selects the full model class.
            return metadata
        metadata.update(
            student_trainability="sar_eo_shared_and_output_trainable",
            training_policy=FULL_NO_KD_POLICY,
            sar_optimizer_group_policy=FULL_NO_KD_POLICY,
            trainable_components=list(dict.fromkeys([
                *metadata["trainable_components"], "opt_patch_embed", "double_stream[*].eo",
            ])),
            frozen_components=["final_layer.logvar_proj"]
                              + ([] if self._no_kd_train_repa else ["repa_projector"]),
        )
        return metadata
