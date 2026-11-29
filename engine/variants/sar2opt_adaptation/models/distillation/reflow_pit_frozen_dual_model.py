"""PiT continuation with frozen dual inputs by default and explicit joint adaptation."""
from __future__ import annotations

import copy
import math

from reflow_final_pit_birel_contract import birel_backbone_config
from reflow_pit_model import PiTFullModel
from reflow_sar_nokd_one_step_full_model import EO_GROUP_NAMES, OLD_GROUP_NAMES


TRAINABLE_PREFIXES = ("transformer.blocks.", "transformer.time_in.", "pixel_pit.")
ALL_DUAL_TRAINABLE_PREFIXES = (*TRAINABLE_PREFIXES, "opt_patch_embed.",
                               "sar_patch_embed.", "transformer.double_stream.")
ALL_REPA_TRAINABLE_PREFIXES = (*ALL_DUAL_TRAINABLE_PREFIXES, "repa_projector.")
GROUP_NAMES = (*OLD_GROUP_NAMES, *EO_GROUP_NAMES)
FROZEN_DUAL_POLICY = "pit_shared_single_time_and_head_frozen_dual_inputs_repa_v1"
TRAIN_DUAL_POLICY = "pit_shared_time_pit_train_dual_inputs_frozen_repa_v1"
DUAL_BRANCH_TRAINABILITY_KEY = "dual_branch_trainability"
REPA_PROJECTOR_TRAINABILITY_KEY = "repa_projector_trainability"
REPA_PROJECTOR_TRAINABILITY = {
    "version": 1, "trainable": True, "optimizer_group": "native_repa_projector",
    "preserve_optimizer_state": True,
}
_FROZEN_MODULES = ("opt_patch_embed", "sar_patch_embed", "repa_projector")
OPTIONAL_PHASE_C_MODULES = ("sar_pixel_skip", "pixel_variance_head")


def phase_c_optional_modules(model):
    return tuple(name for name in OPTIONAL_PHASE_C_MODULES if hasattr(model, name))


def phase_c_group_names(model, *, include_eo=True):
    """Keep optional Phase-B roles before its already-existing EO roles."""
    return (*OLD_GROUP_NAMES, *phase_c_optional_modules(model), *(EO_GROUP_NAMES if include_eo else ()))


def frozen_dual_trainability(model, requires_grad=True):
    """Enforce the selected parameter partition without detaching operations.

    Frozen parameters remain in the original optimizer groups for exact Adam
    history restoration. Clearing their stale gradients prevents an optimizer
    from updating them if the policy is applied after a previous backward pass.
    """
    if type(requires_grad) is not bool:
        raise TypeError("requires_grad must be a boolean")
    prefixes = (ALL_DUAL_TRAINABLE_PREFIXES if getattr(model, "train_dual_branches", False)
                else TRAINABLE_PREFIXES)
    prefixes = (*prefixes, *(name + "." for name in phase_c_optional_modules(model)))
    if getattr(model, "train_repa_projector", False):
        prefixes = (*prefixes, "repa_projector.")
    for name, parameter in model.named_parameters():
        active = name.startswith(prefixes)
        parameter.requires_grad_(requires_grad and active)
        if not active:
            parameter.grad = None
    return model


def trainable_dual_backbone_config(metadata, *, training_policy=TRAIN_DUAL_POLICY,
                                  optimizer_group_policy="original_seven_groups_with_trainable_dual_inputs"):
    """Describe opt-in trainability without changing source tensor topology."""
    result = copy.deepcopy(metadata)
    result.pop("frozen_dual_policy", None)
    result.update(
        student_trainability="shared_single_blocks_time_embedding_pit_dual_towers_and_input_adapters",
        training_policy=training_policy,
        sar_optimizer_group_policy=optimizer_group_policy,
        train_repa_projector=False, freeze_eo=False,
        freeze_eo_dual_towers=False, freeze_sar_dual_towers=False,
        train_eo_adapter=True, train_eo_dual_towers=True,
        train_sar_adapter=True, train_sar_dual_towers=True,
        eo_learning_rate_scale=1.,
        trainable_components=["blocks", "time_in", "pixel_pit", "opt_patch_embed", "sar_patch_embed",
                              "double_stream[*].eo", "double_stream[*].sar"],
        frozen_components=["repa_projector", "final_layer"],
    )
    result[DUAL_BRANCH_TRAINABILITY_KEY] = {
        "version": 1, "trainable_parameter_prefixes": list(ALL_DUAL_TRAINABLE_PREFIXES),
        "optimizer_groups": list(GROUP_NAMES), "frozen_operations_keep_input_gradients": True,
    }
    return result


def trainable_repa_backbone_config(metadata):
    """Open the existing student projector without changing its optimizer role."""
    result = copy.deepcopy(metadata)
    result["train_repa_projector"] = True
    result["training_policy"] = result["training_policy"].replace("frozen_repa", "train_repa")
    result["student_trainability"] += "_and_repa_projector"
    result["trainable_components"].append("repa_projector")
    result["frozen_components"].remove("repa_projector")
    result[DUAL_BRANCH_TRAINABILITY_KEY]["trainable_parameter_prefixes"] = list(ALL_REPA_TRAINABLE_PREFIXES)
    result[REPA_PROJECTOR_TRAINABILITY_KEY] = copy.deepcopy(REPA_PROJECTOR_TRAINABILITY)
    return result


def optional_phase_c_backbone_config(model, metadata):
    """Describe inherited Phase-B heads without rewriting legacy checkpoints."""
    modules = phase_c_optional_modules(model)
    if not modules:
        return metadata
    result = copy.deepcopy(metadata)
    result["trainable_components"].extend(modules)
    policy_key = DUAL_BRANCH_TRAINABILITY_KEY if model.train_dual_branches else "frozen_dual_policy"
    result[policy_key]["trainable_parameter_prefixes"].extend(name + "." for name in modules)
    result[policy_key]["optimizer_groups"] = list(phase_c_group_names(
        model, include_eo=model.train_dual_branches))
    result["sar_optimizer_group_policy"] = "preserve_source_roles_with_pixel_heads_and_reserved_repa"
    return result


def original_full_backbone_config(model):
    """Reconstruct the exact original bidirectional full100k metadata.

    Birel's historical metadata is built from its frozen-EO baseline, then
    explicitly opens EO. Use a shallow read-only proxy so neither live flags
    nor tensor state are changed while reproducing that ordering and schema.
    """
    proxy = copy.copy(model)
    proxy._no_kd_freeze_eo = True
    proxy._no_kd_train_eo = False
    proxy._no_kd_train_repa = True
    proxy._no_kd_eo_learning_rate_scale = .1
    return birel_backbone_config(PiTFullModel.backbone_config(proxy))


class PiTFrozenDualModel(PiTFullModel):
    """Keep dual inputs frozen unless joint branch adaptation is explicitly enabled.

    No tensors are added, removed or renamed. Frozen tower/projector operations
    retain autograd. Student REPA projection can be opened separately; the
    unused legacy head stays frozen.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if hasattr(self, "long_skip_projections") or hasattr(self, "sar_repa_projector"):
            raise ValueError("Frozen-dual continuation requires the original model without optional skips/SAR REPA")
        self._remember_frozen_policy()
        self.requires_grad_(True)
        self.train(self.training)

    def _remember_frozen_policy(self):
        self._no_kd_freeze_eo = not self.train_dual_branches
        self._no_kd_train_eo = self.train_dual_branches
        self._no_kd_train_repa = self.train_repa_projector
        if self.train_dual_branches:
            self._no_kd_eo_learning_rate_scale = 1.

    @property
    def train_dual_branches(self):
        return getattr(self, "_train_dual_branches", False)

    @property
    def train_repa_projector(self):
        return getattr(self, "_train_repa_projector", False)

    def configure_repa_projector_trainability(self, enabled=True):
        """Train the student projection with both dual branches, retaining its Adam history."""
        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        if enabled and not self.train_dual_branches:
            raise ValueError("Enable dual-branch training before opening the student REPA projector")
        self._train_repa_projector = enabled
        self._remember_frozen_policy()
        frozen_dual_trainability(self)
        return self.train(self.training)

    def configure_dual_branch_trainability(self, enabled=True):
        """Open both adapters/towers while retaining the selected projector policy."""
        if type(enabled) is not bool:
            raise TypeError("enabled must be a boolean")
        if not enabled and self.train_repa_projector:
            raise ValueError("Disable student REPA projector training before freezing the dual branches")
        self._train_dual_branches = enabled
        self._remember_frozen_policy()
        frozen_dual_trainability(self)
        return self.train(self.training)

    def requires_grad_(self, requires_grad=True):
        # This override is also called while base constructors are still adding
        # modules; the name partition naturally handles all existing tensors.
        return frozen_dual_trainability(self, requires_grad)

    def configure_no_kd_trainability(self, train_repa=True, *, train_eo=None,
                                     freeze_eo=None, eo_learning_rate_scale=None):
        super().configure_no_kd_trainability(
            train_repa, train_eo=train_eo, freeze_eo=freeze_eo,
            eo_learning_rate_scale=eo_learning_rate_scale)
        self._remember_frozen_policy()
        return frozen_dual_trainability(self)

    def train(self, mode=True):
        super().train(mode)
        for name in _FROZEN_MODULES:
            module = getattr(self, name, None)
            if module is not None:
                active = self.train_repa_projector if name == "repa_projector" else self.train_dual_branches
                module.train(mode and active)
        transformer = getattr(self, "transformer", None)
        if transformer is not None:
            transformer.double_stream.train(mode and self.train_dual_branches)
            transformer.final_layer.eval()
        return self

    def no_kd_parameter_groups(self, learning_rate=5e-5, weight_decay=.01):
        """Retain all seven roles, including the existing student REPA group."""
        if isinstance(learning_rate, bool) or not math.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("Generator learning rate must be finite and positive")
        if isinstance(weight_decay, bool) or not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError("Generator weight decay must be finite and nonnegative")
        roles = [
            ("sar_pixel_bottleneck", list(self.sar_patch_embed.parameters())),
            ("sar_transformer_branch", [p for block in self.transformer.double_stream
                                        for p in block.sar.parameters()]),
            ("shared_backbone", list(self.transformer.blocks.parameters())),
            ("output_and_time", list(self._output_and_time_parameters())),
            ("native_repa_projector", list(self.repa_projector.parameters())),
            *((name, list(getattr(self, name).parameters())) for name in phase_c_optional_modules(self)),
            ("eo_pixel_bottleneck", list(self.opt_patch_embed.parameters())),
            ("eo_transformer_branch", [p for block in self.transformer.double_stream
                                       for p in block.eo.parameters()]),
        ]
        groups = [{"name": name, "params": parameters,
                   "lr": float(learning_rate), "weight_decay": float(weight_decay)}
                  for name, parameters in roles]
        ids = [id(p) for group in groups for p in group["params"]]
        expected = {id(p) for name, p in self.named_parameters()
                    if not name.startswith("transformer.final_layer.")}
        if (tuple(group["name"] for group in groups) != phase_c_group_names(self)
                or len(ids) != len(set(ids)) or set(ids) != expected):
            raise RuntimeError("Frozen-dual optimizer must retain every original active or reserved tensor exactly once")
        return groups

    def source_backbone_config(self):
        return original_full_backbone_config(self)

    def backbone_config(self):
        metadata = original_full_backbone_config(self)
        metadata.update(
            student_trainability="shared_single_blocks_time_embedding_and_pit_only",
            training_policy=FROZEN_DUAL_POLICY,
            sar_optimizer_group_policy="original_seven_groups_with_frozen_reserved_parameters",
            train_repa_projector=False,
            freeze_eo=True, freeze_eo_dual_towers=True, freeze_sar_dual_towers=True,
            train_eo_adapter=False, train_eo_dual_towers=False,
            train_sar_adapter=False, train_sar_dual_towers=False,
            trainable_components=["blocks", "time_in", "pixel_pit"],
            frozen_components=["opt_patch_embed", "sar_patch_embed", "double_stream[*].eo",
                               "double_stream[*].sar", "repa_projector", "final_layer"],
            frozen_dual_policy={
                "version": 1, "trainable_parameter_prefixes": list(TRAINABLE_PREFIXES),
                "optimizer_groups": list(GROUP_NAMES),
                "frozen_operations_keep_input_gradients": True,
            },
        )
        if self.train_dual_branches:
            metadata = trainable_dual_backbone_config(metadata)
        if self.train_repa_projector:
            metadata = trainable_repa_backbone_config(metadata)
        return optional_phase_c_backbone_config(self, metadata)


__all__ = ["PiTFrozenDualModel", "frozen_dual_trainability", "original_full_backbone_config",
           "TRAINABLE_PREFIXES", "GROUP_NAMES", "FROZEN_DUAL_POLICY", "ALL_DUAL_TRAINABLE_PREFIXES",
           "TRAIN_DUAL_POLICY", "DUAL_BRANCH_TRAINABILITY_KEY", "trainable_dual_backbone_config",
           "ALL_REPA_TRAINABLE_PREFIXES", "REPA_PROJECTOR_TRAINABILITY_KEY",
           "REPA_PROJECTOR_TRAINABILITY", "trainable_repa_backbone_config"]
