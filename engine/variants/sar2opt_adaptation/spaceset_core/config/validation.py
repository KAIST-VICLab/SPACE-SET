"""YAML configuration loading and validation for native pixel trainers."""

from __future__ import annotations

import math

import yaml

from spaceset_core.models.opt_patches import resolve_opt_patch_embed_bottleneck_dim
from spaceset_core.sampling import validate_sway_sampling_coef
from spaceset_core.config.arguments import optional_string


def merge_yaml_config(parser, *, allow_raw_sar_p32=False):
    preliminary, _unknown = parser.parse_known_args()
    if preliminary.config:
        with open(preliminary.config, "r") as file:
            defaults = yaml.safe_load(file) or {}
        valid_keys = vars(preliminary).keys()
        unknown = sorted(key for key in defaults if key not in valid_keys)
        if unknown:
            raise KeyError(f"Unknown ReFlow pixel config keys: {unknown}")
        parser.set_defaults(**defaults)
    args = parser.parse_args()

    for name in (
        "reflow_subfolder",
        "reflow_revision",
        "sarmae_checkpoint_path",
        "repa_revision",
        "repa_projector_checkpoint",
        "cache_dir",
        "resume_from_checkpoint",
        "init_from_pixel_checkpoint",
        "checkpoint",
        "tensorboard_log_dir",
        "pixelgen_dino_model_name_or_path",
        "pixelgen_dino_revision",
        "patchgan_model_name_or_path",
        "patchgan_revision",
        "patchgan_variant",
        "patchgan_unet_subfolder",
        "patchgan_vae_subfolder",
    ):
        setattr(args, name, optional_string(getattr(args, name)))
    # YAML scientific notation can arrive as a string; argparse type conversion
    # does not run on parser defaults installed above.
    float_fields = (
        "gamma",
        "logit_normal_mean",
        "logit_normal_std",
        "flow_timestep_eps",
        "condition_drop_prob",
        "repa_loss_weight",
        "learning_rate",
        "backbone_lr_scale",
        "weight_decay",
        "max_grad_norm",
        "guidance_scale",
        "dists_loss_weight",
        "dists_time_gamma",
    )
    for name in float_fields:
        setattr(args, name, float(getattr(args, name)))
    patchgan_float_fields = (
        "patchgan_loss_weight",
        "patchgan_clean_t_min",
        "patchgan_learning_rate",
        "patchgan_backbone_lr_scale",
        "patchgan_weight_decay",
        "patchgan_max_grad_norm",
    )
    pixelgen_float_fields = (
        "pixelgen_lpips_weight",
        "pixelgen_dino_weight",
        "pixelgen_t_min",
    )
    guidance_float_fields = (
        "guidance_interval_min",
        "guidance_interval_max",
    )
    for name in (
        *patchgan_float_fields,
        *pixelgen_float_fields,
        *guidance_float_fields,
        "repa_time_gamma",
        "pixelgen_time_gamma",
        "perceptual_time_eps",
        "ema_decay",
        "force_zero_t_ratio",
    ):
        raw_value = getattr(args, name)
        if isinstance(raw_value, bool):
            parser.error(
                f"--{name.replace('_', '-')} must be a number, not a boolean"
            )
        try:
            value = float(raw_value)
        except (TypeError, ValueError):
            parser.error(f"--{name.replace('_', '-')} must be a number")
        setattr(args, name, value)
    args.dists_time_eps = (
        args.flow_timestep_eps
        if args.dists_time_eps is None
        else float(args.dists_time_eps)
    )
    for name in ("dists_loss_size", "dists_loss_warmup_steps"):
        setattr(args, name, int(getattr(args, name)))
    patchgan_integer_fields = (
        "patchgan_base_channels",
        "patchgan_num_layers",
        "patchgan_start_step",
        "patchgan_retained_down_blocks",
        "patchgan_classifier_hidden_dim",
        "patchgan_sdxl_timestep",
        "patchgan_microbatch_size",
        "patchgan_warmup_steps",
    )
    pixelgen_integer_fields = (
        "pixelgen_start_step",
        "pixelgen_warmup_steps",
        "pixelgen_microbatch_size",
    )
    for name in (*patchgan_integer_fields, *pixelgen_integer_fields):
        raw_value = getattr(args, name)
        option = f"--{name.replace('_', '-')}"
        if isinstance(raw_value, bool) or (
            isinstance(raw_value, float) and not raw_value.is_integer()
        ):
            parser.error(f"{option} must be an integer")
        try:
            value = int(raw_value)
        except (TypeError, ValueError):
            parser.error(f"{option} must be an integer")
        setattr(args, name, value)
    if args.lr_scheduler_num_steps is not None:
        raw_value = args.lr_scheduler_num_steps
        if isinstance(raw_value, bool) or (
            isinstance(raw_value, float) and not raw_value.is_integer()
        ):
            parser.error("--lr-scheduler-num-steps must be an integer")
        try:
            args.lr_scheduler_num_steps = int(raw_value)
        except (TypeError, ValueError):
            parser.error("--lr-scheduler-num-steps must be an integer")
    if args.checkpoints_total_limit is not None:
        args.checkpoints_total_limit = int(args.checkpoints_total_limit)
    if not isinstance(args.save_best_model, bool):
        parser.error("--save-best-model must be a YAML boolean or a CLI toggle")
    try:
        args.sway_sampling_coef = validate_sway_sampling_coef(
            args.sway_sampling_coef
        )
    except (TypeError, ValueError) as error:
        parser.error(str(error))

    if not isinstance(args.use_ema, bool):
        parser.error("--use-ema must be a YAML boolean or a CLI toggle")
    if not math.isfinite(args.ema_decay) or not 0 <= args.ema_decay < 1:
        parser.error("--ema-decay must be finite and in [0, 1)")
    if args.eval_weights not in ("auto", "raw", "ema"):
        parser.error("--eval-weights must be one of: auto, raw, ema")
    if args.init_weights not in ("raw", "ema"):
        parser.error("--init-weights must be one of: raw, ema")

    if args.phase == "test" and not args.checkpoint:
        parser.error("--phase test requires --checkpoint")
    if args.phase == "train" and args.checkpoint:
        parser.error("--checkpoint is test-only; use --resume-from-checkpoint")
    if args.phase == "test" and args.init_from_pixel_checkpoint:
        parser.error("--init-from-pixel-checkpoint is train-only")
    if args.resume_from_checkpoint and args.init_from_pixel_checkpoint:
        parser.error(
            "--resume-from-checkpoint and --init-from-pixel-checkpoint are "
            "mutually exclusive"
        )
    if not isinstance(args.resume_override_learning_rates, bool):
        parser.error("--resume-override-learning-rates must be a YAML boolean or a CLI toggle")
    if args.resume_override_learning_rates and (
        args.phase != "train" or not args.resume_from_checkpoint
    ):
        parser.error("--resume-override-learning-rates requires a train-phase full resume")
    if args.num_iter < 1 and args.phase == "train":
        parser.error("--num-iter must be positive")
    if args.lr_scheduler_num_steps is not None and (
        args.lr_scheduler_num_steps < 1
        or args.lr_scheduler_num_steps < args.num_iter
    ):
        parser.error("--lr-scheduler-num-steps must be positive and at least --num-iter")
    if args.batch_size < 1 or args.test_batch_size < 1:
        parser.error("batch sizes must be positive")
    if args.num_worker < 0:
        parser.error("--num-worker cannot be negative")
    eo_adaptation = getattr(args, "eo_patch_adaptation", False)
    uses_sar_vae = getattr(args, "sar_conditioning", "sarmae") == "reflow_vae"
    uses_raw_sar = getattr(args, "sar_conditioning", "sarmae") == "raw_rgb"
    p32_supported = args.patch_size == 32 and (
        (eo_adaptation is True and uses_sar_vae)
        or (allow_raw_sar_p32 and uses_raw_sar and not eo_adaptation)
    )
    if args.patch_size != 16 and not p32_supported:
        parser.error(
            "the ReFlowSET pixel warm start currently requires --patch-size 16 "
            "to align SARMAE, raw OPT, and DINO patch-token grids"
        )
    uses_sarmae = not (uses_sar_vae or uses_raw_sar)
    if uses_sarmae and not args.sarmae_checkpoint_path:
        parser.error("--sarmae-checkpoint-path is required")
    if uses_sarmae and args.sarmae_input_size != 512:
        parser.error(
            "the adapted SARMAE checkpoint currently requires "
            "--sarmae-input-size 512"
        )
    if uses_sarmae and args.sarmae_num_intermediate_layers != 4:
        parser.error(
            "this PointDiT-style architecture requires exactly four "
            "SARMAE intermediate layers"
        )
    if uses_sarmae and args.sarmae_microbatch_size < 1:
        parser.error("--sarmae-microbatch-size must be positive")
    if args.opt_token_dim != 1024:
        parser.error(
            "the published ReFlowSET hidden width requires "
            "--opt-token-dim 1024"
        )
    try:
        args.opt_patch_embed_bottleneck_dim = resolve_opt_patch_embed_bottleneck_dim(
            args.opt_patch_embed_type, args.opt_patch_embed_bottleneck_dim
        )
    except ValueError as error:
        parser.error(str(error))
    if uses_sarmae and args.sarmae_layer_indices is not None:
        indices = args.sarmae_layer_indices
        if not isinstance(indices, (list, tuple)):
            parser.error("--sarmae-layer-indices must be a YAML list or null")
        if any(isinstance(index, bool) for index in indices):
            parser.error("--sarmae-layer-indices must contain integers")
        try:
            indices = [int(index) for index in indices]
        except (TypeError, ValueError):
            parser.error("--sarmae-layer-indices must contain integers")
        if len(indices) != args.sarmae_num_intermediate_layers:
            parser.error(
                "--sarmae-layer-indices length must equal "
                "--sarmae-num-intermediate-layers"
            )
        if indices != sorted(set(indices)):
            parser.error(
                "--sarmae-layer-indices must be unique and strictly increasing"
            )
        sarmae_depth = 12 if args.sarmae_variant == "base" else 24
        if not all(0 <= index < sarmae_depth for index in indices):
            parser.error(
                "--sarmae-layer-indices must lie within the selected "
                f"SARMAE-{args.sarmae_variant} depth [0, {sarmae_depth - 1}]"
            )
        args.sarmae_layer_indices = indices
    for feeder_args_name in ("train_feeder_args", "test_feeder_args"):
        feeder_args = getattr(args, feeder_args_name)
        if not isinstance(feeder_args, dict):
            parser.error(f"--{feeder_args_name.replace('_', '-')} must be a mapping")
        crop_size = feeder_args.get("crop_size")
        condition_input_size = (
            args.sar_vae_input_size if uses_sar_vae else args.sarmae_input_size
        )
        if crop_size is None or int(crop_size) != condition_input_size:
            parser.error(
                f"{feeder_args_name}.crop_size={crop_size} must equal the "
                f"fixed SAR input size {condition_input_size}"
            )
    if args.gamma <= 0:
        parser.error("--gamma must be positive")
    if args.flow_time_convention not in ("unscaled", "legacy_eps_scaled"):
        parser.error("--flow-time-convention must be unscaled or legacy_eps_scaled")
    if not 0 < args.flow_timestep_eps < 0.5:
        parser.error("--flow-timestep-eps must lie in (0, 0.5)")
    if args.flow_timestep_sampling not in {"uniform", "logit_normal"}:
        parser.error(
            "--flow-timestep-sampling must be 'uniform' or 'logit_normal'"
        )
    if args.logit_normal_std <= 0:
        parser.error("--logit-normal-std must be positive")
    if (
        not math.isfinite(args.force_zero_t_ratio)
        or not 0 <= args.force_zero_t_ratio <= 1
    ):
        parser.error("--force-zero-t-ratio must be finite and in [0, 1]")
    if not 0 <= args.condition_drop_prob < 1:
        parser.error("--condition-drop-prob must lie in [0, 1)")
    if not math.isfinite(args.repa_loss_weight) or args.repa_loss_weight < 0:
        parser.error("--repa-loss-weight must be finite and nonnegative")
    if not 1 <= args.repa_block <= 8:
        parser.error(
            "--repa-block must lie in [1, 8] for the published ReFlowSET trunk"
        )
    if args.repa_dim < 1:
        parser.error("--repa-dim must be positive")
    if args.repa_input_size < 1 or args.repa_microbatch_size < 1:
        parser.error("REPA input and microbatch sizes must be positive")
    if args.repa_loss_weight > 0:
        if args.repa_input_size % args.patch_size:
            parser.error(
                "--repa-input-size must be divisible by --patch-size so the "
                "DINO and DiT patch-token grids align"
            )
        train_crop_size = args.train_feeder_args.get("crop_size")
        if (
            train_crop_size is not None
            and int(train_crop_size) != args.repa_input_size
        ):
            parser.error(
                "REPA resampling would change the patch-token count: "
                f"train_feeder_args.crop_size={train_crop_size} must equal "
                f"repa_input_size={args.repa_input_size}"
            )
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    if args.backbone_lr_scale < 0:
        parser.error("--backbone-lr-scale cannot be negative")
    if args.weight_decay < 0 or args.max_grad_norm < 0:
        parser.error("weight decay and max grad norm cannot be negative")
    if args.gradient_accumulation_steps < 1:
        parser.error("--gradient-accumulation-steps must be positive")
    if not math.isfinite(args.dists_loss_weight) or args.dists_loss_weight < 0:
        parser.error("--dists-loss-weight must be finite and nonnegative")
    if args.dists_loss_size < 0 or 0 < args.dists_loss_size < 32:
        parser.error("--dists-loss-size must be zero or at least 32")
    if not math.isfinite(args.dists_time_gamma) or args.dists_time_gamma < 0:
        parser.error("--dists-time-gamma must be finite and nonnegative")
    if not math.isfinite(args.dists_time_eps) or not 0 < args.dists_time_eps <= 1:
        parser.error("--dists-time-eps must lie in (0, 1]")
    if args.dists_loss_warmup_steps < 0:
        parser.error("--dists-loss-warmup-steps cannot be negative")
    for name in ("repa_time_gamma", "pixelgen_time_gamma"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if not math.isfinite(args.perceptual_time_eps) or not 0 < args.perceptual_time_eps <= 1:
        parser.error("--perceptual-time-eps must lie in (0, 1]")
    # The weight tensor is FP32 even during BF16 model training.
    if max(args.repa_time_gamma, args.pixelgen_time_gamma) * -math.log(args.perceptual_time_eps) > math.log(3.4028234663852886e38):
        parser.error("perceptual inverse-time weights would overflow float32")
    for name in ("pixelgen_lpips_weight", "pixelgen_dino_weight"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            parser.error(f"--{name.replace('_', '-')} must be finite and nonnegative")
    if args.pixelgen_start_step < 0:
        parser.error("--pixelgen-start-step cannot be negative")
    if args.pixelgen_warmup_steps < 0:
        parser.error("--pixelgen-warmup-steps cannot be negative")
    if args.pixelgen_microbatch_size < 1:
        parser.error("--pixelgen-microbatch-size must be positive")
    if not isinstance(args.pixelgen_feature_checkpointing, bool):
        parser.error("--pixelgen-feature-checkpointing must be a boolean")
    if (args.pixelgen_lpips_weight > 0 or args.pixelgen_dino_weight > 0) and (
        not math.isfinite(args.pixelgen_t_min)
        or not 0 <= args.pixelgen_t_min < 1.0
    ):
        parser.error(
            "--pixelgen-t-min must lie in [0, 1) "
            "when PixelGen guidance is enabled"
        )
    if args.pixelgen_dino_weight > 0 and not args.pixelgen_dino_model_name_or_path:
        parser.error("enabled PixelGen DINO requires --pixelgen-dino-model-name-or-path")
    if (
        not math.isfinite(args.patchgan_loss_weight)
        or args.patchgan_loss_weight < 0
    ):
        parser.error("--patchgan-loss-weight must be finite and nonnegative")
    if args.patchgan_discriminator_type not in ("sdxl_optical", "sar_conditional", "dino_multilayer"):
        parser.error("--patchgan-discriminator-type must be sdxl_optical, sar_conditional or dino_multilayer")
    if args.patchgan_base_channels < 1:
        parser.error("--patchgan-base-channels must be positive")
    if args.patchgan_num_layers < 1:
        parser.error("--patchgan-num-layers must be positive")
    if args.patchgan_start_step < 0:
        parser.error("--patchgan-start-step must be a nonnegative integer")
    if not 1 <= args.patchgan_retained_down_blocks <= 3:
        parser.error(
            "--patchgan-retained-down-blocks must lie in [1, 3] for the "
            "SDXL base U-Net"
        )
    if args.patchgan_classifier_hidden_dim < 1:
        parser.error("--patchgan-classifier-hidden-dim must be positive")
    if (
        not math.isfinite(args.patchgan_clean_t_min)
        or args.patchgan_clean_t_min < 0
        or args.patchgan_clean_t_min >= 1.0
    ):
        parser.error(
            "--patchgan-clean-t-min must lie in [0, 1) "
            "so the flow sampler can select adversarial examples"
        )
    if not 0 <= args.patchgan_sdxl_timestep < 1000:
        parser.error("--patchgan-sdxl-timestep must lie in [0, 999]")
    if args.patchgan_microbatch_size < 1:
        parser.error("--patchgan-microbatch-size must be positive")
    if (
        not math.isfinite(args.patchgan_learning_rate)
        or args.patchgan_learning_rate <= 0
    ):
        parser.error("--patchgan-learning-rate must be finite and positive")
    if (
        not math.isfinite(args.patchgan_backbone_lr_scale)
        or args.patchgan_backbone_lr_scale < 0
    ):
        parser.error(
            "--patchgan-backbone-lr-scale must be finite and nonnegative"
        )
    if (
        not math.isfinite(args.patchgan_weight_decay)
        or args.patchgan_weight_decay < 0
    ):
        parser.error("--patchgan-weight-decay must be finite and nonnegative")
    if (
        not math.isfinite(args.patchgan_max_grad_norm)
        or args.patchgan_max_grad_norm < 0
    ):
        parser.error(
            "--patchgan-max-grad-norm must be finite and nonnegative"
        )
    if args.patchgan_warmup_steps < 0:
        parser.error("--patchgan-warmup-steps cannot be negative")
    if not isinstance(args.patchgan_freeze_backbone, bool):
        parser.error("--patchgan-freeze-backbone must be a boolean")
    if args.patchgan_loss_weight > 0 and args.patchgan_discriminator_type == "sdxl_optical":
        required_patchgan_strings = {
            "--patchgan-model-name-or-path": args.patchgan_model_name_or_path,
            "--patchgan-unet-subfolder": args.patchgan_unet_subfolder,
            "--patchgan-vae-subfolder": args.patchgan_vae_subfolder,
        }
        missing = [
            option
            for option, value in required_patchgan_strings.items()
            if not value
        ]
        if missing:
            parser.error(
                "enabled PatchGAN requires nonempty " + ", ".join(missing)
            )
    if args.inference_sampler not in ("heun", "euler"):
        parser.error("--inference-sampler must be 'heun' or 'euler'")
    if args.num_inference_steps < 1:
        parser.error("--num-inference-steps must be positive")
    if args.guidance_scale < 1:
        parser.error("--guidance-scale must be at least 1")
    for name in guidance_float_fields:
        value = getattr(args, name)
        if not math.isfinite(value) or not 0 <= value <= 1:
            parser.error(f"--{name.replace('_', '-')} must be finite and in [0, 1]")
    if args.guidance_interval_min >= args.guidance_interval_max:
        parser.error("--guidance-interval-min must be less than --guidance-interval-max")
    if args.val_len < 0:
        parser.error("--val-len cannot be negative")
    if type(args.val_dists) is not bool:
        parser.error("--val-dists must be a YAML boolean or a CLI toggle")
    if args.log_iter < 1:
        parser.error("--log-iter must be positive")
    if args.tensorboard_flush_secs < 1:
        parser.error("--tensorboard-flush-secs must be positive")
    if args.tensorboard_image_interval < 1:
        parser.error("--tensorboard-image-interval must be positive")
    if args.tensorboard_max_images < 1:
        parser.error("--tensorboard-max-images must be positive")
    if (
        args.checkpoints_total_limit is not None
        and args.checkpoints_total_limit <= 0
    ):
        parser.error("--checkpoints-total-limit must be positive or null")
    return args
