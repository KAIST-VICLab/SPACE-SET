"""Training entry point for the dual-stream ReFlowSET pixel adaptation.

The optimization, checkpoint I/O, validation, and Heun solver are inherited
from :mod:`reflow_pixel_train`.  Only the model class and the architecture
metadata differ: SARMAE and noisy-OPT tokens remain separate through all eight
transferred double-stream blocks before the released token-axis merge and
sixteen single-stream blocks.
"""

from __future__ import annotations

import json
from pathlib import Path

from reflow_dual_stream_pixel_model import ReFlowDualStreamPixelDiT
from reflow_pixel_train import MODEL_CONFIG_NAME, ReFlowPixelTrainer


def OfficialSARMAEMultiLayerTokenEncoder(*args, **kwargs):
    """Keep SARMAE optional for raw-SAR trainers inheriting this module."""
    from reflow_sarmae import OfficialSARMAEMultiLayerTokenEncoder as encoder_class

    return encoder_class(*args, **kwargs)


ARCHITECTURE = "ReFlowDualStreamPixelDiT"
ARCHITECTURE_REVISION = (
    "official_sarmae4_p16_reflow_dual_stream_opt_bottleneck_x0_native_repa_v2"
)
ACTIVE_TOPOLOGY = "8_reflow_dual_plus_16_single_token_merge"
INPUT_FUSION = (
    "separate_sarmae_and_opt_p16_token_streams_with_joint_attention_"
    "followed_by_token_axis_merge"
)
TRANSFERRED_COMPONENTS = [
    "time_in",
    "double_stream[*].eo",
    "double_stream[*].sar",
    "blocks",
    "final_layer.norm",
    "final_layer.adaLN",
]
REPA_VARIANT = "intermediate_eo_stream_vs_gt_eo_teacher_tokens"
REPA_CAPTURE = "eo_output_of_selected_double_stream_block"
REPA_TEACHER_TARGET = "clean_gt_eo_dinov3_patch_tokens"
OFFICIAL_SARMAE_MATCHED_FEEDER = "feeders.feeder.SAROptFeeder"
ADAPTED_SARMAE_MATCHED_FEEDER = "feeders.feeder.SAROptSARMAEFeeder"


class ReFlowDualStreamPixelTrainer(ReFlowPixelTrainer):
    """Train the retained EO/SAR dual-stream ReFlowSET pixel topology."""

    MODEL_CLASS = ReFlowDualStreamPixelDiT

    def _build_sarmae_encoder(self, sarmae_dtype):
        """Build the official frozen SARMAE encoder for the dual-stream run."""

        return OfficialSARMAEMultiLayerTokenEncoder(
            self.args.sarmae_checkpoint_path,
            dtype=sarmae_dtype,
            input_size=self.args.sarmae_input_size,
            variant=self.args.sarmae_variant,
            layer_count=self.args.sarmae_num_intermediate_layers,
            layer_indices=self.args.sarmae_layer_indices,
            encoder_microbatch_size=self.args.sarmae_microbatch_size,
        )

    @property
    def model_summary(self):
        model = self.accelerator.unwrap_model(self.model)
        total = sum(parameter.numel() for parameter in model.parameters())
        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )
        transferred = sum(
            parameter.numel() for parameter in model.backbone_parameters()
        )
        sarmae_total = sum(
            parameter.numel() for parameter in self.sarmae_encoder.parameters()
        )
        return (
            f"ReFlowDualStreamPixelDiT params: {total / 1e6:.2f}M\t"
            f"trainable: {trainable / 1e6:.2f}M\t"
            f"transferred dual-stream ReFlow trunk: "
            f"{transferred / 1e6:.2f}M\t"
            f"external frozen SARMAE: {sarmae_total / 1e6:.2f}M\t"
            f"patch: {self.args.patch_size}\tOPT embedding: "
            f"{getattr(model, 'opt_patch_embed_type', 'conv_patch_bottleneck')}\t"
            f"OPT bottleneck dim: "
            f"{model.opt_patch_embed_bottleneck_dim}\tOPT token dim: "
            f"{model.opt_token_dim}\tSARMAE taps: "
            f"{list(self.sarmae_encoder.layer_indices)}\t"
            f"SARMAE concat dim: {self.sarmae_encoder.concatenated_dim}\t"
            "double towers retained: EO+SAR"
            + self.patchgan_summary
        )

    def _randomly_initialized_components(self) -> list[str]:
        components = [
            "sar_input_proj",
            "opt_patch_embed",
            "prediction_head",
        ]
        if self.args.repa_projector_checkpoint is None:
            components.append("repa_projector")
        return components

    def _component_initialization(self) -> dict[str, str]:
        return {
            "sar_input_proj": "fresh",
            "opt_patch_embed": "fresh",
            "prediction_head": "fresh",
            "repa_projector": (
                "fresh"
                if self.args.repa_projector_checkpoint is None
                else "external_checkpoint"
            ),
        }

    def _input_contract(self, split: str) -> dict[str, object]:
        """Describe the radiometry that reaches frozen SARMAE and the EO path."""

        feeder = getattr(self.args, f"{split}_feeder", None)
        feeder_args = getattr(self.args, f"{split}_feeder_args", None) or {}
        if feeder == OFFICIAL_SARMAE_MATCHED_FEEDER:
            return {
                "feeder": feeder,
                "sar_normalization": ("paired_geometry_then_uint8_div_127_5_minus_1"),
                "sar_percentiles": None,
                "sar_output_channels": 3,
                "grayscale_policy": "convert_to_rgb_before_geometry",
                "eo_normalization": "uint8_div_127_5_minus_1",
            }
        if feeder == ADAPTED_SARMAE_MATCHED_FEEDER:
            percentiles = feeder_args.get("sar_percentiles", (1.0, 99.0))
            return {
                "feeder": feeder,
                "sar_normalization": (
                    "paired_geometry_then_per_crop_per_channel_percentile_to_m11"
                ),
                "sar_percentiles": [float(value) for value in percentiles],
                "sar_output_channels": 3,
                "grayscale_policy": "repeat_to_rgb_after_normalization",
                "eo_normalization": "uint8_div_127_5_minus_1",
            }
        return {
            "feeder": feeder,
            "sar_normalization": "feeder_defined",
            "sar_percentiles": feeder_args.get("sar_percentiles"),
            "sar_output_channels": 3,
            "grayscale_policy": "feeder_defined",
            "eo_normalization": "feeder_defined",
        }

    def _model_metadata(self):
        model = self.accelerator.unwrap_model(self.model)
        backbone_config = getattr(model, "backbone_config", None)
        if callable(backbone_config):
            backbone_config = backbone_config()
        elif backbone_config is None:
            backbone_config = {}
        sarmae_provenance = self.sarmae_encoder.provenance()
        sar_input_proj = model.sar_input_proj
        return {
            "architecture": ARCHITECTURE,
            **self._ema_metadata(),
            "architecture_revision": ARCHITECTURE_REVISION,
            "objective": (
                "pixel_x0_parameterized_flow_velocity_mse_plus_"
                "intermediate_eo_stream_repa"
                + (
                    "_plus_dists_vapa"
                    if getattr(self.args, "dists_loss_weight", 0.0) > 0
                    else ""
                )
                + ("_plus_pixelgen_perceptual" if self._pixelgen_enabled() else "")
                + (
                    self._patchgan_objective_suffix()
                    if getattr(self.args, "patchgan_loss_weight", 0.0) > 0
                    else ""
                )
            ),
            "prediction_type": "x0",
            "reflow_model_name_or_path": self.args.reflow_model_name_or_path,
            "reflow_subfolder": self.args.reflow_subfolder,
            "reflow_revision": self.args.reflow_revision,
            "reflow_backbone_config": dict(backbone_config),
            "active_topology": ACTIVE_TOPOLOGY,
            "input_fusion": INPUT_FUSION,
            "dual_stream_towers_retained": True,
            "source_sar_towers_pruned": False,
            "transferred_components": list(TRANSFERRED_COMPONENTS),
            "randomly_initialized_components": (
                self._randomly_initialized_components()
            ),
            "component_initialization": self._component_initialization(),
            "patch_size": self.args.patch_size,
            "opt_patch_embed_type": getattr(
                model, "opt_patch_embed_type", "conv_patch_bottleneck"
            ),
            "opt_patch_embed_bottleneck_dim": (model.opt_patch_embed_bottleneck_dim),
            "opt_token_dim": model.opt_token_dim,
            "sar_input_projection": "linear_sarmae_concat_to_hidden",
            "sar_input_projection_in_dim": sar_input_proj.in_features,
            "sar_input_projection_out_dim": sar_input_proj.out_features,
            "sarmae_feature_dim": model.sarmae_feature_dim,
            "stream_token_dim": model.hidden_size,
            "stream_merge": "token_axis_after_double_stream_blocks",
            "joint_sequence_tokens_per_spatial_token": 2,
            "pixel_patch_dimension": 3 * self.args.patch_size**2,
            "pixel_head": "layer_norm_adaln_plus_linear_patch_projection",
            "detail_head": False,
            "vae": None,
            "text_conditioning": None,
            "sar_encoder_type": "OfficialSARMAEViTIntermediate",
            "sarmae_checkpoint_path": sarmae_provenance["checkpoint_path"],
            "sarmae_checkpoint_format": sarmae_provenance["checkpoint_format"],
            "sarmae_variant": self.sarmae_encoder.variant,
            "sarmae_input_size": self.sarmae_encoder.input_size,
            "sarmae_patch_size": self.sarmae_encoder.patch_size,
            "sarmae_num_intermediate_layers": (self.sarmae_encoder.layer_count),
            "sarmae_layer_indices": list(self.sarmae_encoder.layer_indices),
            "sarmae_single_layer_dim": self.sarmae_encoder.feature_dim,
            "sarmae_dtype": sarmae_provenance["dtype"],
            "sarmae_microbatch_size": self.args.sarmae_microbatch_size,
            "sarmae_encoder_provenance": sarmae_provenance,
            "sarmae_encoder_external": True,
            "sarmae_encoder_frozen": True,
            "sarmae_uses_semantic_projector": False,
            "training_input_contract": self._input_contract("train"),
            "configured_test_input_contract": self._input_contract("test"),
            "training_recipe": self._training_recipe(),
            "freeze_backbone": bool(
                self.args.freeze_backbone or self.args.backbone_lr_scale == 0
            ),
            "flow_path": "x_t=t*x0+(1-t)*gamma*epsilon",
            "gamma": self.args.gamma,
            "flow_timestep_sampling": self.args.flow_timestep_sampling,
            "flow_timestep_eps": self.args.flow_timestep_eps,
            **self._flow_time_metadata(),
            "logit_normal_mean": self.args.logit_normal_mean,
            "logit_normal_std": self.args.logit_normal_std,
            "condition_drop_prob": self.args.condition_drop_prob,
            "data_seed": self.args.seed,
            "train_sampler": "accelerate_seedable_random_sampler",
            "flow_loss": "mse((x0_hat-x_t)/(1-t), (x0-x_t)/(1-t))",
            "stage_initialization_checkpoint": (
                getattr(self, "stage_initialization_checkpoint", None)
            ),
            "stage_initialization_weights": getattr(self, "stage_initialization_weights", "raw"),
            "stage_initialization_mode": (
                "strict_model_weights_only"
                if getattr(self, "stage_initialization_checkpoint", None)
                else None
            ),
            "optimizer_state_reused_from_stage_initialization": (
                False
                if getattr(self, "stage_initialization_checkpoint", None)
                else None
            ),
            **self._dists_metadata(),
            **self._pixelgen_metadata(),
            **self._perceptual_time_metadata(),
            **self._patchgan_metadata(),
            "repa_variant": REPA_VARIANT,
            "repa_capture": REPA_CAPTURE,
            "repa_teacher_target": REPA_TEACHER_TARGET,
            "repa_loss_weight": self.args.repa_loss_weight,
            "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim,
            "repa_projector_architecture": ("linear_silu_linear_silu_linear"),
            "repa_projector_checkpoint": self.args.repa_projector_checkpoint,
            "repa_projector_released_with_reflowset": False,
            "repa_model_name_or_path": self.args.repa_model_name_or_path,
            "repa_revision": self.args.repa_revision,
            "repa_input_size": self.args.repa_input_size,
            "repa_teacher_dtype": self.args.repa_teacher_dtype,
            "repa_microbatch_size": self.args.repa_microbatch_size,
            "repa_timestep_weighting": self.args.repa_timestep_weighting,
            "repa_teacher_frozen": True,
            "repa_teacher_target_no_grad": True,
            "repa_uses_predicted_x0": False,
            **self._inference_metadata(),
            "sway_sampling_coef": getattr(
                self.args, "sway_sampling_coef", None
            ),
            "guidance_scale": self.args.guidance_scale,
            "guidance_interval_min": getattr(self.args, "guidance_interval_min", 0.0),
            "guidance_interval_max": getattr(self.args, "guidance_interval_max", 1.0),
            "guidance_interval_bounds": "inclusive",
        }

    def _validate_checkpoint_metadata(
        self,
        checkpoint_path,
        *,
        for_resume=False,
    ):
        path = Path(checkpoint_path).expanduser()
        config_path = path / MODEL_CONFIG_NAME if path.is_dir() else None
        if config_path is None or not config_path.is_file():
            raise ValueError(
                "A ReFlow dual-stream pixel checkpoint directory must include "
                f"{MODEL_CONFIG_NAME}"
            )
        with config_path.open("r") as file:
            metadata = json.load(file)
        self._validate_ema_checkpoint_metadata(metadata, for_resume=for_resume)
        if metadata.get("architecture") != ARCHITECTURE:
            raise ValueError(f"Checkpoint is not a {ARCHITECTURE} model")

        model = self.accelerator.unwrap_model(self.model)
        sar_input_proj = model.sar_input_proj
        sarmae_provenance = self.sarmae_encoder.provenance()
        expected = {
            "architecture_revision": ARCHITECTURE_REVISION,
            "prediction_type": "x0",
            "patch_size": self.args.patch_size,
            "active_topology": ACTIVE_TOPOLOGY,
            "input_fusion": INPUT_FUSION,
            "dual_stream_towers_retained": True,
            "source_sar_towers_pruned": False,
            "transferred_components": list(TRANSFERRED_COMPONENTS),
            "randomly_initialized_components": (
                self._randomly_initialized_components()
            ),
            "component_initialization": self._component_initialization(),
            # RoPE axes/theta and both active branch geometries are not fully
            # determined by state tensor shapes, so validate the model's own
            # complete topology manifest as well as the state dict.
            "reflow_backbone_config": model.backbone_config(),
            "opt_patch_embed_type": getattr(
                model, "opt_patch_embed_type", "conv_patch_bottleneck"
            ),
            "opt_patch_embed_bottleneck_dim": (model.opt_patch_embed_bottleneck_dim),
            "opt_token_dim": model.opt_token_dim,
            "sar_input_projection": "linear_sarmae_concat_to_hidden",
            "sar_input_projection_in_dim": sar_input_proj.in_features,
            "sar_input_projection_out_dim": sar_input_proj.out_features,
            "sarmae_feature_dim": self.sarmae_encoder.concatenated_dim,
            "stream_token_dim": model.hidden_size,
            "stream_merge": "token_axis_after_double_stream_blocks",
            "joint_sequence_tokens_per_spatial_token": 2,
            "sarmae_layer_indices": list(self.sarmae_encoder.layer_indices),
            "sarmae_num_intermediate_layers": self.sarmae_encoder.layer_count,
            "sarmae_checkpoint_format": sarmae_provenance["checkpoint_format"],
            "sarmae_encoder_provenance": sarmae_provenance,
            "sarmae_encoder_external": True,
            "sarmae_encoder_frozen": True,
            "gamma": self.args.gamma,
            "flow_timestep_eps": self.args.flow_timestep_eps,
            "repa_variant": REPA_VARIANT,
            "repa_capture": REPA_CAPTURE,
            "repa_teacher_target": REPA_TEACHER_TARGET,
            "repa_block": self.args.repa_block,
            "repa_dim": self.args.repa_dim,
            # A model-only test must feed SAR with the same radiometry used for
            # training; a full resume must additionally keep the train feeder.
            "training_input_contract": self._input_contract(
                "train" if for_resume else "test"
            ),
        }
        if for_resume:
            # These settings alter the sampled bridge or the auxiliary
            # objective without necessarily changing any parameter shapes.
            self._validate_perceptual_time_resume(metadata)
            expected.update(
                {
                    "repa_loss_weight": self.args.repa_loss_weight,
                    "repa_model_name_or_path": self.args.repa_model_name_or_path,
                    "repa_revision": self.args.repa_revision,
                    "repa_input_size": self.args.repa_input_size,
                    "repa_teacher_dtype": self.args.repa_teacher_dtype,
                    "repa_timestep_weighting": self.args.repa_timestep_weighting,
                    "flow_timestep_sampling": self.args.flow_timestep_sampling,
                    "logit_normal_mean": self.args.logit_normal_mean,
                    "logit_normal_std": self.args.logit_normal_std,
                    "condition_drop_prob": self.args.condition_drop_prob,
                    "data_seed": self.args.seed,
                    "freeze_backbone": bool(
                        self.args.freeze_backbone or self.args.backbone_lr_scale == 0
                    ),
                    "training_recipe": self._training_recipe(),
                }
            )
            dists_expected = self._dists_metadata()
            if (
                "dists_loss_weight" in metadata
                or dists_expected["dists_loss_weight"] > 0
            ):
                expected.update(dists_expected)
            expected.update(self._pixelgen_resume_metadata(metadata))
            patchgan_expected = self._patchgan_metadata()
            if (
                "patchgan_loss_weight" in metadata
                or patchgan_expected["patchgan_loss_weight"] > 0
            ):
                expected.update(patchgan_expected)
        for key, value in expected.items():
            saved_value = metadata.get(key)
            if key == "training_recipe":
                saved_value = self._training_recipe_for_resume_validation(saved_value)
                value = self._training_recipe_for_resume_validation(value)
            if saved_value != value:
                raise ValueError(
                    f"Checkpoint {key}={metadata.get(key)!r} differs from "
                    f"configured {value!r}"
                )
        return metadata


__all__ = ["ReFlowDualStreamPixelTrainer"]
