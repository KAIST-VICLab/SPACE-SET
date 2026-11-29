"""Configure and evaluate the auxiliary pixel training objectives."""

from __future__ import annotations

import torch

from reflow_mfs import masked_fourier_amplitude_loss_per_sample
from reflow_peak import peak_log_power_excess_per_sample
from reflow_seam import seam_loss_per_sample
from reflow_randpad import paired_randpad
from wavelet_loss import velocity_aware_timestep_weights
from spaceset_core.training.checkpoints import PATCHGAN_ACCELERATE_STATE_NAME


class PixelObjectiveMixin:
    """Configure and evaluate the auxiliary pixel training objectives."""

    def _pixelgen_enabled(self):
        return any(
            float(getattr(self.args, name, 0.0)) > 0
            for name in ("pixelgen_lpips_weight", "pixelgen_dino_weight")
        )

    def _configure_pixelgen_loss(self, network):
        """Allow dedicated stages to share frozen perceptual features with D."""
        return network

    def _perceptual_time_metadata(self):
        return {
            "repa_time_gamma": float(getattr(self.args, "repa_time_gamma", 0.0)),
            "pixelgen_time_gamma": float(getattr(self.args, "pixelgen_time_gamma", 0.0)),
            "perceptual_time_eps": float(getattr(self.args, "perceptual_time_eps", 0.05)),
            "perceptual_time_weighting": "clamped_inverse_one_minus_t",
        }

    def perceptual_time_summary(self):
        settings = self._perceptual_time_metadata()
        return (
            "Perceptual per-sample weights: max(1-t, eps)^(-gamma); "
            f"REPA gamma={settings['repa_time_gamma']:g}, "
            f"LPIPS/DINO gamma={settings['pixelgen_time_gamma']:g}, "
            f"eps={settings['perceptual_time_eps']:g}; no weight normalization"
        )

    def _validate_perceptual_time_resume(self, metadata, *, allow_override=False):
        """Old checkpoints used unit weights; opt-in changes only time factors."""
        defaults = {"repa_time_gamma": 0.0, "pixelgen_time_gamma": 0.0,
                    "perceptual_time_eps": 0.05,
                    "perceptual_time_weighting": "clamped_inverse_one_minus_t"}
        for key, value in self._perceptual_time_metadata().items():
            if allow_override and key != "perceptual_time_weighting":
                continue
            previous = metadata.get(key, defaults[key])
            if previous != value:
                raise ValueError(f"Checkpoint {key}={previous!r} differs from configured {value!r}")

    def _weighted_repa_loss(self, output, timesteps):
        """Keep the original REPA reduction when inverse-time weighting is off."""
        gamma = float(getattr(self.args, "repa_time_gamma", 0.0))
        if gamma == 0.0:
            return self.args.repa_loss_weight * output.loss
        weights = velocity_aware_timestep_weights(
            timesteps, gamma=gamma,
            eps=float(getattr(self.args, "perceptual_time_eps", 0.05)),
            validate_values=False,
        )
        return self.args.repa_loss_weight * (
            output.per_sample.float() * output.timestep_weights.float() * weights
        ).mean()

    def _pixelgen_dino_load_dtype(self):
        """Keep the default pretrained dtype unless an adaptation preserves it."""
        return None

    def _pixelgen_shared_teacher(self):
        """Reuse only the same explicitly pinned frozen DINOv3 artifact."""
        if float(getattr(self.args, "pixelgen_dino_weight", 0.0)) <= 0:
            return None
        teacher = getattr(getattr(self, "repa_loss", None), "teacher", None)
        config = getattr(teacher, "config", None)
        if getattr(config, "model_type", None) != "dinov3_vit":
            return None
        revision = getattr(self.args, "pixelgen_dino_revision", None)
        if (
            not revision
            or revision != getattr(self.args, "repa_revision", None)
            or getattr(self.args, "pixelgen_dino_model_name_or_path", None)
            != getattr(self.args, "repa_model_name_or_path", None)
        ):
            return None
        resolved = getattr(config, "_commit_hash", None)
        if resolved is not None and resolved != revision:
            return None
        return teacher

    def _pixelgen_dino_family(self):
        network = getattr(self, "pixelgen_loss_fn", None)
        model_type = getattr(network, "dino_model_type", None)
        if model_type is not None:
            return "dinov3" if model_type == "dinov3_vit" else "dinov2"
        name = str(getattr(self.args, "pixelgen_dino_model_name_or_path", "facebook/dinov2-base"))
        return "dinov3" if "dinov3" in name.lower() else "dinov2"

    def _pixelgen_metadata(self):
        enabled = self._pixelgen_enabled()
        network = getattr(self, "pixelgen_loss_fn", None)
        provenance = getattr(network, "metadata", None)
        family = self._pixelgen_dino_family()
        is_dinov3 = family == "dinov3"
        return {
            "pixelgen_lpips_weight": float(getattr(self.args, "pixelgen_lpips_weight", 0.0)),
            "pixelgen_dino_weight": float(getattr(self.args, "pixelgen_dino_weight", 0.0)),
            "pixelgen_variant": f"lpips_vgg_and_output_{family}_patch_cosine" if enabled else None,
            "pixelgen_t_min": float(getattr(self.args, "pixelgen_t_min", 0.3)),
            "pixelgen_gate": "t_greater_equal_threshold",
            "pixelgen_reduction": "global_selected_mean_per_microstep_then_accumulation_mean",
            "pixelgen_start_step": int(getattr(self.args, "pixelgen_start_step", 0)),
            "pixelgen_warmup_steps": int(getattr(self.args, "pixelgen_warmup_steps", 500)),
            "pixelgen_dino_model_name_or_path": getattr(self.args, "pixelgen_dino_model_name_or_path", "facebook/dinov2-base"),
            "pixelgen_dino_revision": getattr(self.args, "pixelgen_dino_revision", None),
            "pixelgen_microbatch_size": int(getattr(self.args, "pixelgen_microbatch_size", 1)),
            "pixelgen_feature_checkpointing": bool(getattr(self.args, "pixelgen_feature_checkpointing", True)),
            "pixelgen_lpips_input": "unclamped_rgb_minus_one_to_one",
            "pixelgen_dino_input": (
                "unclamped_rgb_zero_to_one_then_imagenet_normalize_native_resolution"
                if is_dinov3 else
                "unclamped_rgb_zero_to_one_then_imagenet_normalize_then_bicubic_14_over_16"
            ),
            "pixelgen_dino_features": (
                "last_block_normalized_patch_tokens_no_cls_or_registers"
                if is_dinov3 else "last_block_normalized_patch_tokens_no_cls"
            ),
            "pixelgen_dino_resize_align_corners": False,
            "pixelgen_dino_resize_antialias": False,
            "pixelgen_teacher_frozen": enabled,
            "pixelgen_prediction_branch_requires_grad": enabled,
            "pixelgen_target_branch_no_grad": True,
            "pixelgen_vapa_weighting": float(getattr(self.args, "pixelgen_time_gamma", 0.0)) > 0,
            "pixelgen_adaptive_weighting": False,
            "pixelgen_teacher_provenance": provenance() if callable(provenance) else None,
            **({
                "pixelgen_dino_patch_size": 16,
                "pixelgen_dino_shared_with_repa": bool(getattr(network, "dino_shared_with_repa", False)),
            } if is_dinov3 else {}),
        }

    def _pixelgen_resume_metadata(self, saved_metadata):
        # A teacher selection has no effect when both output losses are off.
        # In particular, the running plain stage 1 must remain resumable after
        # its config records DINOv3 for a future perceptual experiment.
        saved_enabled = any(
            float(saved_metadata.get(name, 0.0)) > 0
            for name in ("pixelgen_lpips_weight", "pixelgen_dino_weight")
        )
        expected = (
            self._pixelgen_metadata() if self._pixelgen_enabled() or saved_enabled
            else {"pixelgen_start_step": int(getattr(self.args, "pixelgen_start_step", 0))}
        )
        # Older checkpoints began guidance at step zero. Omit only that
        # default when the field is absent; a delayed schedule must match the
        # checkpoint explicitly, including when both loss weights are zero.
        if "pixelgen_start_step" not in saved_metadata and expected["pixelgen_start_step"] == 0:
            expected.pop("pixelgen_start_step")
        return expected

    def _seam_enabled(self):
        return float(getattr(self.args, "seam_loss_weight", 0.0)) > 0

    def _seam_metadata(self):
        if not self._seam_enabled():
            return {"seam_loss_weight": 0.0}
        return {
            "seam_loss_weight": float(self.args.seam_loss_weight),
            "seam_eta": float(getattr(self.args, "seam_eta", 0.5)),
            "seam_patch_size": int(self.args.patch_size),
            "seam_t_min": float(getattr(self.args, "seam_t_min", 0.3)),
            "seam_start_step": int(getattr(self.args, "seam_start_step", 0)),
            "seam_warmup_steps": int(getattr(self.args, "seam_warmup_steps", 0)),
            "seam_variant": "fit_gt_boundary_l1_plus_jump_v1",
            "seam_input": "unclamped_rgb_zero_to_one",
            "seam_prediction": "raw_generator_x0",
            "seam_target": "paired_gt_eo_detached",
            "seam_reduction": "rgb_l1_sum_then_boundary_pair_mean_then_direction_mean_then_global_selected_microbatch_mean",
            "seam_vapa": False,
            "seam_confidence_weighting": False,
            "seam_inference_application": "unused",
        }

    def _seam_loss(self, prediction, target, timesteps, global_step):
        """FIT Eq.8 on raw clean RGB; same global selected mean as perceptual losses.

        Convert [-1,1] to [0,1] in FP32 without clipping. Neither velocity
        scaling, VAPA, nor the uncertainty head changes this boundary loss.
        """
        zero = prediction.float().sum() * 0.0
        names = ("gradient_match", "jump", "unweighted", "weighted",
                 "selected_fraction", "warmup", "weight_effective")
        start = int(getattr(self.args, "seam_start_step", 0))
        if not self._seam_enabled() or global_step < start:
            return dict.fromkeys(names, zero)
        selected = timesteps >= float(getattr(self.args, "seam_t_min", 0.3))
        local_count = selected.detach().float().sum()
        counts = self.accelerator.reduce(
            torch.stack((local_count, local_count.new_tensor(prediction.shape[0]))),
            reduction="sum",
        )
        if bool(selected.any()):
            per_sample = seam_loss_per_sample(
                prediction[selected].float() * 0.5 + 0.5,
                target[selected].detach().float() * 0.5 + 0.5,
                patch_size=int(self.args.patch_size),
                eta=float(getattr(self.args, "seam_eta", 0.5)),
            )
            scale = self.accelerator.num_processes / counts[0].clamp_min(1)
            gradient_match = per_sample["gradient_match"].sum() * scale
            jump = per_sample["jump"].sum() * scale
            raw = per_sample["total"].sum() * scale
        else:
            gradient_match = jump = raw = zero
        warmup = int(getattr(self.args, "seam_warmup_steps", 0))
        ramp = min(1.0, (global_step + 1 - start) / warmup) if warmup else 1.0
        coefficient = ramp * float(self.args.seam_loss_weight)
        return {
            "gradient_match": gradient_match, "jump": jump,
            "unweighted": raw, "weighted": coefficient * raw,
            "selected_fraction": counts[0] / counts[1].clamp_min(1),
            "warmup": zero.detach().new_tensor(ramp),
            "weight_effective": zero.detach().new_tensor(coefficient),
        }

    def _mfs_enabled(self):
        return float(getattr(self.args, "mfs_loss_weight", 0.0)) > 0

    def _mfs_metadata(self):
        if not self._mfs_enabled():
            return {"mfs_loss_weight": 0.0}
        return {
            "mfs_loss_weight": float(self.args.mfs_loss_weight),
            "mfs_period": int(getattr(self.args, "mfs_period", 16)),
            "mfs_band_half_width": int(getattr(self.args, "mfs_band_half_width", 1)),
            "mfs_t_min": float(getattr(self.args, "mfs_t_min", 0.3)),
            "mfs_start_step": int(getattr(self.args, "mfs_start_step", 0)),
            "mfs_warmup_steps": int(getattr(self.args, "mfs_warmup_steps", 1000)),
            "mfs_variant": "rgb_fft_amplitude_l1_ortho_symmetric_harmonic_bands_v1",
            "mfs_fft_dtype": "float32",
            "mfs_fft_normalization": "ortho",
            "mfs_mask": "periodic_union_rows_columns_inclusive_radius_with_dc_axes",
            "mfs_reduction": "mean_channels_mask_bins_then_global_selected_microbatch_mean",
            "mfs_input": "unclamped_rgb_minus_one_to_one_full_resolution",
            "mfs_target": "paired_gt_eo_detached",
            "mfs_vapa": False,
        }

    def _mfs_loss(self, prediction, target, timesteps, global_step):
        """Globally selected sample mean, including ranks with no eligible rows."""
        zero = prediction.float().sum() * 0.0
        names = ("unweighted", "weighted", "selected_fraction", "warmup", "weight_effective")
        start = int(getattr(self.args, "mfs_start_step", 0))
        if not self._mfs_enabled() or global_step < start:
            return dict.fromkeys(names, zero)
        selected = timesteps >= float(getattr(self.args, "mfs_t_min", 0.3))
        local_count = selected.detach().float().sum()
        counts = self.accelerator.reduce(
            torch.stack((local_count, local_count.new_tensor(prediction.shape[0]))),
            reduction="sum",
        )
        if bool(selected.any()):
            per_sample = masked_fourier_amplitude_loss_per_sample(
                prediction[selected], target[selected],
                period=int(getattr(self.args, "mfs_period", 16)),
                band_half_width=int(getattr(self.args, "mfs_band_half_width", 1)),
            )
            raw = per_sample.sum() * self.accelerator.num_processes / counts[0].clamp_min(1)
        else:
            raw = zero
        warmup = int(getattr(self.args, "mfs_warmup_steps", 1000))
        ramp = min(1.0, (global_step + 1 - start) / warmup) if warmup else 1.0
        coefficient = ramp * float(self.args.mfs_loss_weight)
        return {
            "unweighted": raw, "weighted": coefficient * raw,
            "selected_fraction": counts[0] / counts[1].clamp_min(1),
            "warmup": zero.detach().new_tensor(ramp),
            "weight_effective": zero.detach().new_tensor(coefficient),
        }

    def _peak_enabled(self):
        return float(getattr(self.args, "peak_loss_weight", 0.0)) > 0

    def _peak_metadata(self):
        if not self._peak_enabled():
            return {"peak_loss_weight": 0.0}
        return {
            "peak_loss_weight": float(self.args.peak_loss_weight),
            "peak_period": int(getattr(self.args, "peak_period", 16)),
            "peak_crop_size": int(getattr(self.args, "peak_crop_size", 128)),
            "peak_band_half_width": int(getattr(self.args, "peak_band_half_width", 1)),
            "peak_eps": float(getattr(self.args, "peak_eps", 1e-6)),
            "peak_margin": float(getattr(self.args, "peak_margin", 0.0)),
            "peak_t_min": float(getattr(self.args, "peak_t_min", 0.3)),
            "peak_start_step": int(getattr(self.args, "peak_start_step", 0)),
            "peak_warmup_steps": int(getattr(self.args, "peak_warmup_steps", 1000)),
            "peak_variant": "local_rgb_log_power_gt_excess_hinge_v1",
            "peak_crops": "all_nonoverlapping_tiles_no_resize_no_randomness",
            "peak_preprocessing": "per_tile_per_channel_planar_detrend_then_symmetric_hann",
            "peak_fft_dtype": "float32",
            "peak_fft_normalization": "ortho",
            "peak_mask": "nonzero_harmonic_row_column_band_union_inclusive_radius",
            "peak_zero_frequency_policy": "no_zero_centered_bands_keep_axis_harmonic_points",
            "peak_reduction": "hinge_per_coefficient_then_mean_mask_channels_tiles_then_global_selected_microbatch_mean",
            "peak_input": "unpadded_unclamped_rgb_minus_one_to_one",
            "peak_target": "paired_gt_eo_detached",
            "peak_vapa": False,
        }

    def _peak_loss(self, prediction, target, timesteps, global_step):
        """One-sided GT excess, averaged over eligible examples across ranks."""
        zero = prediction.float().sum() * 0.0
        names = ("unweighted", "weighted", "selected_fraction", "warmup", "weight_effective")
        start = int(getattr(self.args, "peak_start_step", 0))
        if not self._peak_enabled() or global_step < start:
            return dict.fromkeys(names, zero)
        selected = timesteps >= float(getattr(self.args, "peak_t_min", 0.3))
        local_count = selected.detach().float().sum()
        counts = self.accelerator.reduce(
            torch.stack((local_count, local_count.new_tensor(prediction.shape[0]))),
            reduction="sum",
        )
        if bool(selected.any()):
            per_sample = peak_log_power_excess_per_sample(
                prediction[selected], target[selected],
                period=int(getattr(self.args, "peak_period", 16)),
                crop_size=int(getattr(self.args, "peak_crop_size", 128)),
                band_half_width=int(getattr(self.args, "peak_band_half_width", 1)),
                eps=float(getattr(self.args, "peak_eps", 1e-6)),
                margin=float(getattr(self.args, "peak_margin", 0.0)),
            )
            raw = per_sample.sum() * self.accelerator.num_processes / counts[0].clamp_min(1)
        else:
            raw = zero
        warmup = int(getattr(self.args, "peak_warmup_steps", 1000))
        ramp = min(1.0, (global_step + 1 - start) / warmup) if warmup else 1.0
        coefficient = ramp * float(self.args.peak_loss_weight)
        return {
            "unweighted": raw, "weighted": coefficient * raw,
            "selected_fraction": counts[0] / counts[1].clamp_min(1),
            "warmup": zero.detach().new_tensor(ramp),
            "weight_effective": zero.detach().new_tensor(coefficient),
        }

    def _patchgan_real_images(self, clean_eo, prediction, *, global_step):
        """Choose real RGB targets before timestep selection and feature extraction."""
        return clean_eo

    def _patchgan_training_inputs(self, real, fake, sar):
        """Augment once; reuse for detached D inputs and differentiable G inputs."""
        size = int(getattr(self.args, "patchgan_randpad_size", 0))
        if not size:
            return real, fake, sar
        if not self._sar_conditional_patchgan():
            raise ValueError("Paired RandPad requires a SAR-conditional discriminator")
        sar, real, fake = paired_randpad(sar, real, fake, period=size)
        return real, fake, sar

    def _patchgan_uses_condition(self):
        """Forward-call contract, independent of the discriminator architecture."""
        return self._sar_conditional_patchgan()

    def _patchgan_prepare_step(self, global_step):
        """Optional per-update discriminator schedule; existing recipes have none."""
        pass

    def _patchgan_resume_metadata(self, saved_metadata):
        expected = self._patchgan_metadata()
        size = int(getattr(self.args, "patchgan_randpad_size", 0))
        if size or saved_metadata.get("patchgan_randpad_size", 0):
            # Disabling augmentation on an existing augmented run is also a
            # recipe change. Legacy checkpoints without this key mean disabled.
            expected["patchgan_randpad_size"] = size
        return expected

    def _pixelgen_loss(self, prediction, target, timesteps, global_step):
        """PixelGen conditional means with correct unequal-count DDP scaling.

        Every rank participates, including ranks with no selected examples.
        DDP averages gradients, hence each rank multiplies its local sum by
        world size / global selected count. Accumulation averages these global
        microstep means; it is intentionally not a selected mean over the full
        accumulation window. Feature microbatching does not affect reduction.
        """
        zero = prediction.float().sum() * 0.0
        start_step = int(getattr(self.args, "pixelgen_start_step", 0))
        if not self._pixelgen_enabled() or global_step < start_step:
            return {name: zero for name in (
                "lpips", "dino", "weighted_lpips", "weighted_dino",
                "selected_fraction", "warmup",
            )}
        if self.pixelgen_loss_fn is None:
            raise RuntimeError("PixelGen losses are enabled but their frozen teachers are not initialized")
        output = self.pixelgen_loss_fn(
            prediction, target, timesteps,
            threshold=float(getattr(self.args, "pixelgen_t_min", 0.3)),
        )
        selected = output.selected_mask.detach().float().sum()
        counts = self.accelerator.reduce(
            torch.stack((selected, selected.new_tensor(prediction.shape[0]))),
            reduction="sum",
        )
        scale = self.accelerator.num_processes / counts[0].clamp_min(1.0)
        lpips_loss = output.lpips_per_sample.sum() * scale
        dino_loss = output.dino_per_sample.sum() * scale
        time_gamma = float(getattr(self.args, "pixelgen_time_gamma", 0.0))
        lpips_objective, dino_objective = lpips_loss, dino_loss
        if time_gamma > 0:
            weights = velocity_aware_timestep_weights(
                timesteps, gamma=time_gamma,
                eps=float(getattr(self.args, "perceptual_time_eps", 0.05)),
                validate_values=False,
            )
            # The denominator remains the number of selected examples, not
            # sum(weights). Raw metrics above retain their original meaning.
            lpips_objective = (output.lpips_per_sample.float() * weights).sum() * scale
            dino_objective = (output.dino_per_sample.float() * weights).sum() * scale
        warmup_steps = int(getattr(self.args, "pixelgen_warmup_steps", 500))
        ramp = min(1.0, (global_step + 1 - start_step) / warmup_steps) if warmup_steps else 1.0
        return {
            "lpips": lpips_loss,
            "dino": dino_loss,
            "weighted_lpips": ramp * float(getattr(self.args, "pixelgen_lpips_weight", 0.0)) * lpips_objective,
            "weighted_dino": ramp * float(getattr(self.args, "pixelgen_dino_weight", 0.0)) * dino_objective,
            "selected_fraction": counts[0] / counts[1].clamp_min(1.0),
            "warmup": zero.detach().new_tensor(ramp),
        }

    def pixelgen_objective_summary(self):
        if not self._pixelgen_enabled():
            return ""
        time_gamma = float(getattr(self.args, "pixelgen_time_gamma", 0.0))
        time_weighting = (
            f"inverse-time gamma={time_gamma:g}, eps={getattr(self.args, 'perceptual_time_eps', 0.05):g}, unnormalized"
            if time_gamma > 0 else "no VAPA"
        )
        return (
            f" + PixelGen LPIPS-VGG={self.args.pixelgen_lpips_weight:g}"
            f" / output {self._pixelgen_dino_family().replace('dinov', 'DINOv')}={self.args.pixelgen_dino_weight:g}"
            f" (t>={self.args.pixelgen_t_min:g}, global selected mean,"
            f" start_step={getattr(self.args, 'pixelgen_start_step', 0)},"
            f" warmup={self.args.pixelgen_warmup_steps} from start, {time_weighting})"
        )

    def _dists_metadata(self):
        weight = float(getattr(self.args, "dists_loss_weight", 0.0))
        time_gamma = float(getattr(self.args, "dists_time_gamma", 0.0))
        return {
            "dists_loss_weight": weight,
            "dists_loss_type": (
                "torchmetrics_dists_vgg16_vapa"
                if weight > 0 and time_gamma > 0
                else "torchmetrics_dists_vgg16"
                if weight > 0
                else None
            ),
            "dists_loss_space": (
                "clamped_rgb_0_1" if weight > 0 else None
            ),
            "dists_loss_frozen": bool(weight > 0),
            "dists_loss_size": int(
                getattr(self.args, "dists_loss_size", 0)
            ),
            "dists_time_gamma": time_gamma,
            "dists_time_eps": float(
                getattr(
                    self.args,
                    "dists_time_eps",
                    self.args.flow_timestep_eps,
                )
            ),
            "dists_loss_warmup_steps": int(
                getattr(self.args, "dists_loss_warmup_steps", 0)
            ),
            "dists_time_weighting": (
                "max(1-t,eps)^(-gamma)"
                if weight > 0 and time_gamma > 0
                else None
            ),
        }

    def _patchgan_metadata(self):
        weight = float(getattr(self.args, "patchgan_loss_weight", 0.0))
        enabled = weight > 0
        clean_selection_probability = (
            self._training_patchgan_selection_probability()
            if enabled
            else None
        )
        metadata = {
            "patchgan_loss_weight": weight,
            "patchgan_loss_type": (
                "non_saturating_logistic_softplus" if enabled else None
            ),
            "patchgan_discriminator_input": (
                "optical_rgb_only_no_sar_condition" if enabled else None
            ),
            "patchgan_real_source": "clean_eo" if enabled else None,
            "patchgan_fake_source": "predicted_x0" if enabled else None,
            "patchgan_fake_input_range": (
                "straight_through_clamp_minus_one_to_one"
                if enabled
                else None
            ),
            "patchgan_timestep_gate": (
                "flow_t>=clean_t_min" if enabled else None
            ),
            "patchgan_clean_t_min": float(
                getattr(self.args, "patchgan_clean_t_min", 0.8)
            ),
            "patchgan_clean_selection_probability": (
                clean_selection_probability
            ),
            "patchgan_clean_mask_normalization": (
                "inverse_sampling_probability_effective_batch_unbiased"
                if enabled
                else None
            ),
            "patchgan_model_name_or_path": getattr(
                self.args,
                "patchgan_model_name_or_path",
                "stabilityai/stable-diffusion-xl-base-1.0",
            ),
            "patchgan_revision": getattr(
                self.args, "patchgan_revision", None
            ),
            "patchgan_variant": getattr(
                self.args, "patchgan_variant", "fp16"
            ),
            "patchgan_unet_subfolder": getattr(
                self.args, "patchgan_unet_subfolder", "unet"
            ),
            "patchgan_vae_subfolder": getattr(
                self.args, "patchgan_vae_subfolder", "vae"
            ),
            "patchgan_retained_down_blocks": int(
                getattr(self.args, "patchgan_retained_down_blocks", 1)
            ),
            "patchgan_classifier": (
                "per_spatial_token_layernorm_mlp" if enabled else None
            ),
            "patchgan_classifier_hidden_dim": int(
                getattr(self.args, "patchgan_classifier_hidden_dim", 256)
            ),
            "patchgan_sdxl_timestep": int(
                getattr(self.args, "patchgan_sdxl_timestep", 0)
            ),
            "patchgan_microbatch_size": int(
                getattr(self.args, "patchgan_microbatch_size", 1)
            ),
            "patchgan_learning_rate": float(
                getattr(self.args, "patchgan_learning_rate", 1.0e-5)
            ),
            "patchgan_backbone_lr_scale": float(
                getattr(self.args, "patchgan_backbone_lr_scale", 0.1)
            ),
            "patchgan_weight_decay": float(
                getattr(self.args, "patchgan_weight_decay", 0.0)
            ),
            "patchgan_max_grad_norm": float(
                getattr(self.args, "patchgan_max_grad_norm", 1.0)
            ),
            "patchgan_warmup_steps": int(
                getattr(self.args, "patchgan_warmup_steps", 1000)
            ),
            "patchgan_vae_frozen": bool(enabled),
            "patchgan_unet_prefix_frozen": bool(
                enabled
                and (
                    getattr(self.args, "patchgan_freeze_backbone", True)
                    or float(
                        getattr(
                            self.args, "patchgan_backbone_lr_scale", 0.1
                        )
                    )
                    == 0
                )
            ),
            "patchgan_accelerate_state_name": (
                PATCHGAN_ACCELERATE_STATE_NAME if enabled else None
            ),
            "patchgan_best_checkpoint_scope": (
                "generator_only" if enabled else None
            ),
        }
        start_step = int(getattr(self.args, "patchgan_start_step", 0))
        if enabled and (self._sar_conditional_patchgan() or start_step):
            metadata["patchgan_start_step"] = start_step
        if enabled and self._sar_conditional_patchgan():
            num_layers = int(getattr(self.args, "patchgan_num_layers", 3))
            metadata.update({
                "patchgan_discriminator_type": "sar_conditional",
                "patchgan_discriminator_input": "paired_optical_rgb_and_original_sar_rgb_channel_concat",
                "patchgan_condition_source": "paired_sar_before_generator_condition_dropout",
                "patchgan_base_channels": int(getattr(self.args, "patchgan_base_channels", 64)),
                "patchgan_num_layers": num_layers,
                "patchgan_receptive_field": 9 * 2 ** num_layers - 2,
                "patchgan_normalization": "instance_norm_no_running_stats",
                "patchgan_backbone_frozen": bool(
                    getattr(self.args, "patchgan_freeze_backbone", True)
                    or float(getattr(self.args, "patchgan_backbone_lr_scale", 0.1)) == 0
                ),
                "patchgan_classifier": "spatial_conv4x4_logits",
                "patchgan_model_name_or_path": None,
                "patchgan_revision": None,
                "patchgan_variant": None,
                "patchgan_unet_subfolder": None,
                "patchgan_vae_subfolder": None,
                "patchgan_retained_down_blocks": None,
                "patchgan_classifier_hidden_dim": None,
                "patchgan_sdxl_timestep": None,
                "patchgan_vae_frozen": False,
                "patchgan_unet_prefix_frozen": False,
            })
        if enabled and int(getattr(self.args, "patchgan_randpad_size", 0)) > 0:
            metadata.update(
                patchgan_randpad_size=int(self.args.patchgan_randpad_size),
                patchgan_randpad_mode="reflect",
                patchgan_randpad_policy="per_sample_paired_sar_real_fake_same_offsets_reused_d_and_g_v1",
            )
        return metadata
