"""Training and validation for the ReFlowSET-initialized pixel DiT."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shutil
import time
import warnings
from contextlib import contextmanager, nullcontext
from pathlib import Path

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import DataLoaderConfiguration, ProjectConfiguration
from diffusers.optimization import get_scheduler
from safetensors.torch import load_model as load_safetensors_model
from torchvision import transforms
from tqdm.auto import tqdm

from reflow_checkpoint_storage import checkpoint_save_lock, fixmod_joint_checkpoint_files, cdiff_checkpoint_files
from reflow_mfs import masked_fourier_amplitude_loss_per_sample
from reflow_peak import peak_log_power_excess_per_sample
from reflow_seam import seam_loss_per_sample
from reflow_randpad import paired_randpad
from reflow_patchgan import (
    SARConditionalPatchDiscriminator,
    SDXLOpticalPatchDiscriminator,
    patchgan_discriminator_loss,
    patchgan_generator_loss,
)
from reflow_pixel_model import (
    ReFlowPixelDiT,
    validate_flow_time_convention,
    x0_to_flow_velocity,
)
from reflow_repa import ReFlowIntermediateRepresentationAlignmentLoss
from utils import ImageQualityMetrics, Test_Report, Train_Report
from wavelet_loss import velocity_aware_timestep_weights

from spaceset_core.training.timesteps import (
    sample_flow_timesteps,
    clean_side_selection_probability,
    clean_side_unbiased_loss_scale,
    gradient_accumulation_backward_scale,
    make_noisy_pixels,
)
from spaceset_core.sampling import (
    SWAY_SAMPLING_MIN_COEF,
    SWAY_SAMPLING_MAX_COEF,
    validate_sway_sampling_coef,
    flow_inference_timesteps,
    heun_sample_x0,
    euler_sample_x0,
    _sample_x0,
)
from spaceset_core.training.checkpoints import (
    MODEL_CONFIG_NAME,
    TRAINING_STATE_NAME,
    MODEL_STATE_NAME,
    PATCHGAN_ACCELERATE_STATE_NAME,
    NUMBERED_CHECKPOINT_PATTERN,
    CHECKPOINT_COMPLETION_FILES,
    ARCHITECTURE_REVISION,
    ACTIVE_TOPOLOGY,
    INPUT_FUSION,
    resume_batch_topology,
    _single_device_resume_rng,
    _resolve_model_state,
    PixelCheckpointMixin,
)
from spaceset_core.training.objectives import PixelObjectiveMixin


def SARMAEMultiLayerTokenEncoder(*args, **kwargs):
    """Load the optional PixelDiT dependency only when building SARMAE."""
    from reflow_sarmae import SARMAEMultiLayerTokenEncoder as encoder_class

    return encoder_class(*args, **kwargs)


def _create_summary_writer(*, log_dir: Path, purge_step: int | None, flush_secs: int):
    """Create TensorBoard lazily so disabled runs need no optional dependency."""

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:  # pragma: no cover - installed in CI/workspace.
        raise RuntimeError(
            "TensorBoard logging was enabled, but tensorboard is not installed. "
            "Install it with `pip install tensorboard`."
        ) from error
    return SummaryWriter(
        log_dir=str(log_dir),
        purge_step=purge_step,
        flush_secs=int(flush_secs),
    )


def _create_dists_network():
    """Construct TorchMetrics DISTS only when the training loss is enabled."""

    try:
        from torchmetrics.functional.image.dists import DISTSNetwork
    except ImportError as error:  # pragma: no cover - dependency is required.
        raise RuntimeError(
            "DISTS training requires torchmetrics with image dependencies"
        ) from error
    return DISTSNetwork()


def dists_reconstruction_loss(
    dists_model,
    prediction: torch.Tensor,
    target: torch.Tensor,
    image_size: int = 0,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Differentiable DISTS with optional per-example VAPA weights."""

    if prediction.shape != target.shape:
        raise ValueError(
            "DISTS prediction and target shapes must match: "
            f"{tuple(prediction.shape)} != {tuple(target.shape)}"
        )
    if prediction.ndim != 4 or prediction.shape[1] != 3:
        raise ValueError(
            "DISTS expects RGB BCHW tensors, got "
            f"shape {tuple(prediction.shape)}"
        )
    if image_size < 0 or 0 < image_size < 32:
        raise ValueError("DISTS image_size must be zero or at least 32")
    # The ReFlow feeder/model contract is RGB [-1,1], while TorchMetrics DISTS
    # expects RGB [0,1] and performs its own ImageNet normalization internally.
    prediction = (prediction.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    target = (target.float() * 0.5 + 0.5).clamp(0.0, 1.0)
    height, width = prediction.shape[-2:]
    if image_size and max(height, width) > image_size:
        scale = image_size / max(height, width)
        resized_shape = (
            max(32, round(height * scale)),
            max(32, round(width * scale)),
        )
        prediction = F.interpolate(
            prediction,
            size=resized_shape,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        target = F.interpolate(
            target,
            size=resized_shape,
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )

    batch_size = prediction.shape[0]
    per_example = dists_model(
        prediction,
        target,
        # TorchMetrics defaults to inference_mode; this flag is required for
        # gradients to reach the generated image through its deep VGG features.
        require_grad=True,
    ).reshape(batch_size, -1).mean(dim=1)

    if sample_weights is not None:
        if sample_weights.ndim != 1 or sample_weights.shape[0] != batch_size:
            raise ValueError(
                "DISTS sample_weights must have shape [B], got "
                f"{tuple(sample_weights.shape)} for B={batch_size}"
            )
        weights = sample_weights.detach().to(per_example)
        if not torch.isfinite(weights).all():
            raise ValueError("DISTS sample_weights must be finite")
        if (weights < 0).any():
            raise ValueError("DISTS sample_weights must be nonnegative")
        per_example = per_example * weights
    return per_example.mean()


def _dtype_from_name(name: str, device: torch.device) -> torch.dtype:
    mapping = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    dtype = mapping[name]
    if device.type == "cpu" and dtype == torch.float16:
        # Half precision CPU vision operators are not generally implemented.
        return torch.float32
    return dtype


class ReFlowPixelTrainer(PixelCheckpointMixin, PixelObjectiveMixin):
    """Fine-tune ReFlowSET's transformer trunk as a raw-pixel x0 model."""

    # Keep the model choice on the trainer class so architecture-specific
    # trainers can reuse the complete optimization, validation, and Heun
    # sampling implementation without copying this constructor.  The default
    # remains the original fused PointDiT adaptation; existing tests that patch
    # ``ReFlowPixelDiT.from_pretrained`` therefore keep working unchanged.
    MODEL_CLASS = ReFlowPixelDiT

    def _build_sarmae_encoder(self, sarmae_dtype):
        """Build the legacy adapted extractor; variants may override this hook."""

        return SARMAEMultiLayerTokenEncoder(
            self.args.sarmae_checkpoint_path,
            dtype=sarmae_dtype,
            input_size=self.args.sarmae_input_size,
            variant=self.args.sarmae_variant,
            layer_count=self.args.sarmae_num_intermediate_layers,
            layer_indices=self.args.sarmae_layer_indices,
            encoder_microbatch_size=self.args.sarmae_microbatch_size,
        )

    def __init__(self, args, data_loader):
        self.args = args
        self.fixmod = None
        if getattr(args, "fixmod_checkpoint", None) and args.phase != "test":
            raise ValueError("fixmod_checkpoint is inference-only; use the dedicated FixMod trainer")
        self.dists_loss_fn = None
        self.pixelgen_loss_fn = None
        self.discriminator = None
        self.discriminator_optimizer = None
        self.patchgan_clean_selection_probability = None
        self.warm_start_summary = None
        self.stage_initialization_checkpoint = None
        self.stage_initialization_weights = "raw"
        self.ema = None
        self.loaded_weights_variant = "raw"
        self.tensorboard_writer = None
        self.tensorboard_log_dir = None
        self._last_tensorboard_image_step = None
        self.current_global_step = 0
        if (
            not math.isfinite(float(args.repa_loss_weight))
            or args.repa_loss_weight < 0
        ):
            raise ValueError("repa_loss_weight must be finite and nonnegative")
        patchgan_loss_weight = float(
            getattr(args, "patchgan_loss_weight", 0.0)
        )
        if not math.isfinite(patchgan_loss_weight) or patchgan_loss_weight < 0:
            raise ValueError(
                "patchgan_loss_weight must be finite and nonnegative"
            )
        if patchgan_loss_weight > 0:
            self.patchgan_clean_selection_probability = self._training_patchgan_selection_probability()
        self.accelerator = Accelerator(
            mixed_precision=args.mixed_precision,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            project_config=ProjectConfiguration(project_dir=args.work_dir),
            dataloader_config=DataLoaderConfiguration(
                use_seedable_sampler=True,
                data_seed=args.seed,
            ),
        )
        expected_world = getattr(args, "resume_target_num_processes", None)
        if expected_world is None:
            expected_world = getattr(args, "sar_distill_num_processes", None)
        if args.phase == "train" and expected_world is not None and self.accelerator.num_processes != expected_world:
            raise ValueError(
                f"Resume expects {expected_world} processes, but the launcher started "
                f"{self.accelerator.num_processes}; use the matching torchrun command"
            )
        self.weight_dtype = torch.float32
        if self.accelerator.mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif self.accelerator.mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16

        if self.accelerator.is_main_process:
            Path(args.work_dir).mkdir(parents=True, exist_ok=True)
        self.accelerator.wait_for_everyone()

        with self.accelerator.local_main_process_first():
            sarmae_dtype = _dtype_from_name(
                args.sarmae_dtype,
                self.accelerator.device,
            )
            self.sarmae_encoder = self._build_sarmae_encoder(sarmae_dtype)
            self.model = self._build_model()
        # SARMAE is a frozen, deterministic feature extractor.  Keep it
        # external to Accelerator/DDP so its 304M parameters are neither
        # synchronized nor duplicated in adapted model checkpoints.
        self.sarmae_encoder.to(self.accelerator.device)
        self.sarmae_encoder.requires_grad_(False).eval()
        if self.sarmae_encoder.patch_size != getattr(self.model, "sar_patch_size", self.model.patch_size):
            raise ValueError(
                "SARMAE and ReFlowPixelDiT patch sizes must match, got "
                f"{self.sarmae_encoder.patch_size} and {self.model.patch_size}"
            )
        init_pixel_checkpoint = getattr(
            args, "init_from_pixel_checkpoint", None
        )
        if args.phase == "train" and init_pixel_checkpoint:
            self._initialize_from_pixel_checkpoint(init_pixel_checkpoint)
        if args.gradient_checkpointing:
            self.model.enable_gradient_checkpointing()
        self._configure_trainable_parameters()

        self.repa_loss = None
        if args.phase == "train" and args.repa_loss_weight > 0:
            teacher_dtype = _dtype_from_name(
                args.repa_teacher_dtype, self.accelerator.device
            )
            with self.accelerator.local_main_process_first():
                self.repa_loss = (
                    ReFlowIntermediateRepresentationAlignmentLoss.from_pretrained(
                        args.repa_model_name_or_path,
                        revision=args.repa_revision,
                        cache_dir=args.cache_dir,
                        torch_dtype=teacher_dtype,
                        local_files_only=args.local_files_only,
                        trust_remote_code=args.repa_trust_remote_code,
                        input_size=args.repa_input_size,
                        timestep_weighting=args.repa_timestep_weighting,
                        microbatch_size=args.repa_microbatch_size,
                        **self._repa_extra_kwargs(),
                    )
                )
            if getattr(self.repa_loss, "student_patch_size", self.repa_loss.patch_size) != self.model.patch_size:
                raise ValueError(
                    "Native ReFlowSET REPA requires the DiT and DINO teacher "
                    "to use the same spatial patch size, got "
                    f"{self.model.patch_size} and {self.repa_loss.patch_size}"
                )
            teacher_config = getattr(self.repa_loss.teacher, "config", None)
            teacher_dim = getattr(teacher_config, "hidden_size", None)
            if teacher_dim is not None and int(teacher_dim) != self.model.repa_dim:
                raise ValueError(
                    "repa_dim must match the DINO teacher hidden size, got "
                    f"{self.model.repa_dim} and {teacher_dim}"
                )
            self.repa_loss.to(self.accelerator.device)

        if args.phase == "train" and patchgan_loss_weight > 0:
            self.discriminator = self._build_patchgan_discriminator()

        self.optimizer = None
        self.lr_scheduler = None
        self.train_data_loader = None
        self.test_data_loader = None
        if args.phase == "test":
            checkpoint_metadata = self._validate_checkpoint_metadata(
                args.checkpoint
            )
            self.stage_initialization_checkpoint = checkpoint_metadata.get(
                "stage_initialization_checkpoint"
            )
            model_state, self.loaded_weights_variant = self._select_checkpoint_weights(
                args.checkpoint,
                checkpoint_metadata,
                requested=getattr(args, "eval_weights", "auto"),
            )
            load_safetensors_model(
                self.model,
                str(model_state),
                strict=True,
                device="cpu",
            )
            self.model.requires_grad_(False).eval()
            self.model, self.test_data_loader = self.accelerator.prepare(
                self.model, data_loader["test"]
            )
        else:
            parameter_groups = self._optimizer_parameter_groups()
            self.optimizer = self._build_optimizer(parameter_groups)
            self.lr_scheduler = self._build_lr_scheduler()
            # A new adversarial stage first restores the generator-only
            # checkpoint. Register the fresh D with Accelerate afterwards so
            # load_state does not request nonexistent model/optimizer #2 files.
            defer_patchgan = self._should_defer_patchgan_preparation()
            if self.discriminator is not None:
                self.discriminator_optimizer = torch.optim.AdamW(
                    self._discriminator_optimizer_parameter_groups(),
                    lr=float(getattr(args, "patchgan_learning_rate", 1.0e-5)),
                    weight_decay=float(getattr(args, "patchgan_weight_decay", 0.0)),
                )
            if self.discriminator is None or defer_patchgan:
                (
                    self.model,
                    self.optimizer,
                    self.train_data_loader,
                    self.test_data_loader,
                ) = self.accelerator.prepare(
                    self.model,
                    self.optimizer,
                    data_loader["train"],
                    data_loader["test"],
                )
            else:
                (
                    self.model,
                    self.discriminator,
                    self.optimizer,
                    self.discriminator_optimizer,
                    self.train_data_loader,
                    self.test_data_loader,
                ) = self.accelerator.prepare(
                    self.model,
                    self.discriminator,
                    self.optimizer,
                    self.discriminator_optimizer,
                    data_loader["train"],
                    data_loader["test"],
                )
            self.accelerator.register_for_checkpointing(self.lr_scheduler)

            if getattr(args, "dists_loss_weight", 0.0) > 0:
                # Serialize cache reads/downloads per node. The fixed network is
                # deliberately external to DDP and the optimizer.
                with self.accelerator.local_main_process_first():
                    self.dists_loss_fn = _create_dists_network()
                self.dists_loss_fn.requires_grad_(False).eval()
                self.dists_loss_fn.to(self.accelerator.device)

            if self._pixelgen_enabled():
                # Frozen loss teachers are external to the generator, DDP and
                # optimizer. Construct them only for this optional training arm.
                from reflow_pixelgen import PixelGenPerceptualLoss

                shared_teacher = self._pixelgen_shared_teacher()
                # Optional frozen teachers must not change the generator's
                # training RNG stream relative to an FM/REPA-only run. Include
                # the active CUDA device as well as the CPU state, and keep
                # device transfer inside the same preservation scope.
                rng_devices = []
                if self.accelerator.device.type == "cuda":
                    device_index = self.accelerator.device.index
                    rng_devices = [
                        torch.cuda.current_device() if device_index is None else device_index
                    ]
                with self.accelerator.local_main_process_first(), torch.random.fork_rng(devices=rng_devices):
                    self.pixelgen_loss_fn = PixelGenPerceptualLoss.from_pretrained(
                        enable_lpips=getattr(args, "pixelgen_lpips_weight", 0.0) > 0,
                        enable_dino=getattr(args, "pixelgen_dino_weight", 0.0) > 0,
                        dino_model_name_or_path=args.pixelgen_dino_model_name_or_path,
                        revision=args.pixelgen_dino_revision,
                        cache_dir=args.cache_dir,
                        local_files_only=args.local_files_only,
                        microbatch_size=args.pixelgen_microbatch_size,
                        feature_checkpointing=args.pixelgen_feature_checkpointing,
                        base_patch_size=16,
                        dino_teacher=shared_teacher,
                        torch_dtype=self._pixelgen_dino_load_dtype(),
                    )
                    self.pixelgen_loss_fn.dino_shared_with_repa = shared_teacher is not None
                    # Device-only transfer: changing the wrapper dtype would
                    # also change the shared REPA teacher's BF16 parameters.
                    self.pixelgen_loss_fn.to(self.accelerator.device).eval()
                    self.pixelgen_loss_fn = self._configure_pixelgen_loss(self.pixelgen_loss_fn)

        self._initialize_fixmod()
        self._initialize_cdiff()
        self.metrics = ImageQualityMetrics(
            device=self.accelerator.device,
            full_metrics=args.full_val_metrics,
            compute_dists=getattr(args, "val_dists", False),
        )
        self.resume_global_step = 0
        self.resume_epoch = 0
        self.resume_step_in_epoch = 0
        self.best_psnr = float("-inf")
        self.best_epoch = 0
        if args.phase == "train" and args.resume_from_checkpoint:
            self._resume(args.resume_from_checkpoint)
        if args.phase == "train" and defer_patchgan:
            self.discriminator, self.discriminator_optimizer = self.accelerator.prepare(
                self.discriminator, self.discriminator_optimizer
            )
        if args.phase == "train":
            self._initialize_ema(args.resume_from_checkpoint)
        self.current_global_step = self.resume_global_step
        self._write_model_config()
        self._initialize_tensorboard()

    def _initialize_cdiff(self):
        """Optional confidence training is provided by the VAE trainer mixin."""
        self.confidence_head = None
        self.confidence_optimizer = None

    def _initialize_fixmod(self):
        """Load optional final-RGB postprocessing outside the generator/optimizer."""
        checkpoint = getattr(self.args, "fixmod_checkpoint", None)
        if not checkpoint:
            if getattr(self.args, "fixmod_wavelet_color_fix", False):
                raise ValueError("Wavelet color fix requires a joint FixMod checkpoint or --fixmod-checkpoint")
            return
        from reflow_fixmod import TinyEOFixMod

        # Module construction must not perturb validation noise or caller RNG.
        devices = []
        if self.accelerator.device.type == "cuda":
            index = self.accelerator.device.index
            devices = [torch.cuda.current_device() if index is None else index]
        with torch.random.fork_rng(devices=devices):
            self.fixmod = TinyEOFixMod.from_pretrained(
                checkpoint, device=self.accelerator.device, dtype=torch.float32,
            ).requires_grad_(False).eval()
        metadata = self._fixmod_inference_metadata()
        if self.accelerator.is_main_process:
            (Path(self.args.work_dir) / "fixmod_inference.json").write_text(
                json.dumps(metadata, indent=2) + "\n"
            )
        self.accelerator.print(
            f"{type(self.fixmod).__name__}: {Path(checkpoint).expanduser().resolve()} "
            "(frozen FP32, once after final sampling)"
        )
        if metadata["wavelet_color_fix"]["enabled"]:
            self.accelerator.print(
                "Wavelet color fix: raw generated EO reference, "
                f"levels={metadata['wavelet_color_fix']['levels']}, "
                f"strength={metadata['wavelet_color_fix']['strength']} (inference only)"
            )
        if metadata["provenance_differences"]:
            self.accelerator.print(
                "FixMod training/inference provenance differs: "
                + ", ".join(metadata["provenance_differences"])
                + "; see fixmod_inference.json for the actual settings."
            )

    def _fixmod_inference_metadata(self, *, sampler=None):
        if getattr(self, "fixmod", None) is None:
            return {"enabled": False}
        trained = self.fixmod.checkpoint_metadata
        source = Path(self.args.checkpoint).expanduser().resolve()
        config_path = source / MODEL_CONFIG_NAME
        current = {
            "source_checkpoint": str(source),
            "source_model_config_sha256": (
                hashlib.sha256(config_path.read_bytes()).hexdigest()
                if config_path.is_file() else None
            ),
            "source_weights_variant": self.loaded_weights_variant,
            "sampling": {
                "sampler": sampler or getattr(self.args, "sampler", None)
                or getattr(self.args, "inference_sampler", "heun"),
                **{key: getattr(self.args, key, default) for key, default in (
                    ("num_inference_steps", None), ("gamma", None),
                    ("flow_time_convention", "unscaled"), ("flow_timestep_eps", None),
                    ("sway_sampling_coef", None), ("guidance_scale", None),
                    ("guidance_interval_min", 0.0), ("guidance_interval_max", 1.0),
                )},
            },
        }
        differences = [key for key, value in current.items()
                       if key != "sampling" and key in trained and trained[key] != value]
        differences.extend(
            f"sampling.{key}" for key, value in current["sampling"].items()
            if key in trained.get("sampling", {}) and trained["sampling"][key] != value
        )
        return {
            "enabled": True,
            "checkpoint": str(Path(self.args.fixmod_checkpoint).expanduser().resolve()),
            "application": "once_after_final_sampling_and_cfg",
            "teacher_forced_predictions_processed": False,
            "sampling_trajectory_processed": False,
            "dtype": "float32",
            "trainable": False,
            "training_provenance": trained,
            "inference_provenance": current,
            "provenance_differences": differences,
            "wavelet_color_fix": {
                "enabled": bool(getattr(self.args, "fixmod_wavelet_color_fix", False)),
                "algorithm": "undecimated_binomial3x3_replicate_dilation_powers_of_two",
                "reference": "raw_generated_eo_before_fixmod",
                "levels": int(getattr(self.args, "fixmod_wavelet_levels", 5)),
                "strength": float(getattr(self.args, "fixmod_wavelet_strength", 1.0)),
                "application": "once_after_fixmod",
                "uses_gt": False,
                "trainable": False,
            },
        }

    @torch.no_grad()
    def _postprocess_generated(self, generated):
        """Process terminal RGB only; no clipping or changes to the flow path."""
        fixed, color_fixed = self._postprocess_generated_stages(generated)
        return fixed if color_fixed is None else color_fixed

    @torch.no_grad()
    def _postprocess_generated_stages(self, generated):
        """Return FixMod and optional color-corrected outputs from one F call."""
        color_enabled = bool(getattr(getattr(self, "args", None), "fixmod_wavelet_color_fix", False))
        if getattr(self, "fixmod", None) is None:
            if color_enabled:
                raise ValueError("Wavelet color fix requires a loaded FixMod")
            return generated, None
        with torch.autocast(device_type=generated.device.type, enabled=False):
            fixed = self.fixmod(generated.float())
        if fixed.shape != generated.shape or not torch.isfinite(fixed).all():
            raise RuntimeError("TinyEOFixMod must return finite RGB with unchanged shape")
        color_fixed = None
        if color_enabled:
            from reflow_wavelet_color import wavelet_color_fix

            color_fixed = wavelet_color_fix(
                fixed, generated, levels=getattr(self.args, "fixmod_wavelet_levels", 5),
                strength=getattr(self.args, "fixmod_wavelet_strength", 1.0),
            )
        return fixed, color_fixed

    def _joint_fixmod_training_prediction(self, prediction, flow_t, global_step):
        return prediction

    # ------------------------------------------------------------------ #
    # TensorBoard                                                         #
    # ------------------------------------------------------------------ #
    def _initialize_tensorboard(self):
        if (
            getattr(self.args, "phase", "train") != "train"
            or not bool(getattr(self.args, "tensorboard", False))
        ):
            return
        configured = getattr(self.args, "tensorboard_log_dir", None)
        log_dir = (
            Path(configured).expanduser()
            if configured
            else Path(self.args.work_dir) / "tensorboard"
        )
        self.tensorboard_log_dir = log_dir
        if not self.accelerator.is_main_process:
            return
        log_dir.mkdir(parents=True, exist_ok=True)
        purge_step = (
            self.resume_global_step + 1
            if getattr(self.args, "resume_from_checkpoint", None)
            else None
        )
        self.tensorboard_writer = _create_summary_writer(
            log_dir=log_dir,
            purge_step=purge_step,
            flush_secs=int(getattr(self.args, "tensorboard_flush_secs", 30)),
        )
        self.accelerator.print(f"TensorBoard events: {log_dir}")
        step = self.resume_global_step
        self.tensorboard_writer.add_text("run/model_summary", self.model_summary, step)
        metadata = json.dumps(self._model_metadata(), indent=2, default=str)
        self.tensorboard_writer.add_text(
            "run/model_config",
            f"```json\n{metadata}\n```",
            step,
        )
        self.tensorboard_writer.add_text(
            "validation/image_layout",
            "Left to right: SAR | ground-truth EO | generated EO",
            step,
        )
        self.tensorboard_writer.flush()

    def _tensorboard_add_scalars(self, values, global_step):
        writer = self.tensorboard_writer
        if writer is None:
            return
        for tag, value in values.items():
            scalar = float(value)
            if math.isfinite(scalar):
                writer.add_scalar(tag, scalar, int(global_step))
        writer.flush()

    def _tensorboard_add_validation_images(self, images):
        writer = self.tensorboard_writer
        if writer is None or not bool(
            getattr(self.args, "tensorboard_log_images", True)
        ):
            return
        step = int(self.current_global_step)
        interval = int(getattr(self.args, "tensorboard_image_interval", 500))
        if (
            self._last_tensorboard_image_step is not None
            and step - self._last_tensorboard_image_step < interval
        ):
            return
        max_images = int(getattr(self.args, "tensorboard_max_images", 1))
        writer.add_images(
            "validation/sar__ground_truth_eo__generated_eo",
            images[:max_images],
            step,
        )
        self._last_tensorboard_image_step = step

    def close_tensorboard(self):
        """Flush and close the main-process event writer, if enabled."""

        writer = self.tensorboard_writer
        if writer is not None:
            writer.flush()
            writer.close()
            self.tensorboard_writer = None

    # ------------------------------------------------------------------ #
    # Model and optimization                                              #
    # ------------------------------------------------------------------ #
    def _configure_trainable_parameters(self):
        self.model.requires_grad_(True)
        if self.args.freeze_backbone or self.args.backbone_lr_scale == 0:
            for parameter in self.model.backbone_parameters():
                parameter.requires_grad_(False)
        if self.args.repa_loss_weight == 0:
            for parameter in self.model.repa_projector_parameters():
                parameter.requires_grad_(False)

    @staticmethod
    def _trainable(parameters):
        return [parameter for parameter in parameters if parameter.requires_grad]

    def _build_optimizer(self, parameter_groups):
        """Generator optimizer hook; existing recipes retain ordinary AdamW."""
        return torch.optim.AdamW(
            parameter_groups, lr=self.args.learning_rate, weight_decay=self.args.weight_decay,
        )

    def _optimizer_parameter_groups(self):
        adapters = self._trainable(self.model.adapter_parameters())
        backbone = self._trainable(self.model.backbone_parameters())
        repa_projector = self._trainable(
            self.model.repa_projector_parameters()
        )
        groups = []
        if adapters:
            groups.append({
                "params": adapters,
                "lr": self.args.learning_rate,
                "name": "pixel_adapters",
            })
        if backbone:
            groups.append({
                "params": backbone,
                "lr": self.args.learning_rate * self.args.backbone_lr_scale,
                "name": "reflow_backbone",
            })
        if repa_projector:
            groups.append({
                "params": repa_projector,
                "lr": self.args.learning_rate,
                "name": "native_repa_projector",
            })
        ids = [id(parameter) for group in groups for parameter in group["params"]]
        if len(ids) != len(set(ids)):
            raise RuntimeError("Optimizer parameter groups overlap")
        expected = {
            id(parameter)
            for parameter in self.model.parameters()
            if parameter.requires_grad
        }
        if set(ids) != expected:
            missing = len(expected - set(ids))
            extra = len(set(ids) - expected)
            raise RuntimeError(
                "Optimizer groups do not partition trainable parameters: "
                f"missing={missing}, extra={extra}"
            )
        if not groups:
            raise ValueError("No trainable ReFlow pixel parameters remain")
        return groups

    def _build_patchgan_discriminator(self):
        """Construct a training-only discriminator; subclasses may supply features."""
        args = self.args
        if getattr(args, "patchgan_discriminator_type", None) == "dino_multilayer":
            raise ValueError("dino_multilayer requires the dedicated one-step DINO GAN trainer")
        if self._sar_conditional_patchgan():
            return SARConditionalPatchDiscriminator(
                base_channels=int(getattr(args, "patchgan_base_channels", 64)),
                num_layers=int(getattr(args, "patchgan_num_layers", 3)),
                microbatch_size=int(getattr(args, "patchgan_microbatch_size", 1)),
                backbone_trainable=(
                    not bool(getattr(args, "patchgan_freeze_backbone", True))
                    and float(getattr(args, "patchgan_backbone_lr_scale", 0.1)) > 0
                ),
                validate_input_values=False,
            )
        else:
            # Only the SDXL VAE encoder and the requested UNet prefix survive
            # construction.  Text encoders, the VAE decoder, and the remainder
            # of the 2.6B-parameter UNet are never moved to a training device or
            # included in a checkpoint.
            with self.accelerator.local_main_process_first():
                return (
                    SDXLOpticalPatchDiscriminator.from_pretrained(
                        getattr(
                            args,
                            "patchgan_model_name_or_path",
                            "stabilityai/stable-diffusion-xl-base-1.0",
                        ),
                        revision=getattr(args, "patchgan_revision", None),
                        variant=getattr(args, "patchgan_variant", "fp16"),
                        unet_subfolder=getattr(
                            args, "patchgan_unet_subfolder", "unet"
                        ),
                        vae_subfolder=getattr(
                            args, "patchgan_vae_subfolder", "vae"
                        ),
                        num_down_blocks=int(
                            getattr(args, "patchgan_retained_down_blocks", 1)
                        ),
                        classifier_hidden_dim=int(
                            getattr(args, "patchgan_classifier_hidden_dim", 256)
                        ),
                        fixed_timestep=int(
                            getattr(args, "patchgan_sdxl_timestep", 0)
                        ),
                        microbatch_size=int(
                            getattr(args, "patchgan_microbatch_size", 1)
                        ),
                        # The trainer bounds both real and fake RGB once below
                        # and checks the resulting scalar losses. Avoid extra
                        # full-image finite/range reductions inside every SDXL
                        # discriminator microbatch on the hot path.
                        validate_input_values=False,
                        backbone_trainable=(
                            not bool(
                                getattr(args, "patchgan_freeze_backbone", True)
                            )
                            and float(
                                getattr(
                                    args, "patchgan_backbone_lr_scale", 0.1
                                )
                            )
                            > 0
                        ),
                        cache_dir=args.cache_dir,
                        local_files_only=args.local_files_only,
                        # Load the transient full SDXL sources in the training
                        # storage dtype. The discriminator constructor upcasts
                        # only its retained trainable U-Net prefix and MLP.
                        torch_dtype=self.weight_dtype,
                    )
                )


    def _sar_conditional_patchgan(self):
        return getattr(self.args, "patchgan_discriminator_type", "sdxl_optical") == "sar_conditional"

    def _should_defer_patchgan_preparation(self):
        """Architecture-specific resume hooks may add a fresh discriminator."""
        return False

    def _patchgan_objective_suffix(self):
        return (
            "_plus_sar_conditional_patchgan_clean_t"
            if self._sar_conditional_patchgan()
            else "_plus_optical_sdxl_patchgan_clean_t"
        )

    def _discriminator_optimizer_parameter_groups(self):
        if self.discriminator is None:
            return []
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        classifier = self._trainable(discriminator.classifier_parameters())
        backbone = self._trainable(discriminator.backbone_parameters())
        learning_rate = float(
            getattr(self.args, "patchgan_learning_rate", 1.0e-5)
        )
        groups = []
        if classifier:
            groups.append(
                {
                    "params": classifier,
                    "lr": learning_rate,
                    "name": "patchgan_conv_classifier" if self._sar_conditional_patchgan() else "patchgan_mlp_classifier",
                }
            )
        if backbone:
            groups.append(
                {
                    "params": backbone,
                    "lr": learning_rate
                    * float(
                        getattr(
                            self.args, "patchgan_backbone_lr_scale", 0.1
                        )
                    ),
                    "name": "patchgan_conditional_backbone" if self._sar_conditional_patchgan() else "patchgan_sdxl_unet_prefix",
                }
            )
        ids = [
            id(parameter)
            for group in groups
            for parameter in group["params"]
        ]
        if len(ids) != len(set(ids)):
            raise RuntimeError("PatchGAN optimizer parameter groups overlap")
        expected = {
            id(parameter)
            for parameter in discriminator.parameters()
            if parameter.requires_grad
        }
        if set(ids) != expected:
            raise RuntimeError(
                "PatchGAN optimizer groups do not partition trainable "
                f"parameters: missing={len(expected - set(ids))}, "
                f"extra={len(set(ids) - expected)}"
            )
        if not groups:
            raise ValueError("No trainable PatchGAN parameters remain")
        return groups

    @contextmanager
    def _frozen_discriminator_for_generator(self):
        """Freeze D weights while preserving gradients to its RGB input.

        The unwrapped module is intentional: this second forward does not
        produce discriminator gradients and must not register a second DDP
        reducer pass.  The regular discriminator update still goes through the
        prepared wrapper.
        """

        if self.discriminator is None:
            raise RuntimeError("PatchGAN discriminator is not initialized")
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        parameters = list(discriminator.parameters())
        requires_grad = [parameter.requires_grad for parameter in parameters]
        try:
            for parameter in parameters:
                parameter.requires_grad_(False)
            yield discriminator
        finally:
            for parameter, required in zip(parameters, requires_grad):
                parameter.requires_grad_(required)

    def _set_training_mode(self):
        self.model.train()
        self.sarmae_encoder.eval()
        if self.repa_loss is not None:
            self.repa_loss.eval()
        if self.dists_loss_fn is not None:
            self.dists_loss_fn.eval()
        if getattr(self, "pixelgen_loss_fn", None) is not None:
            self.pixelgen_loss_fn.eval()
        if self.discriminator is not None:
            self.discriminator.train()

    @torch.no_grad()
    def _encode_sar_tokens(
        self,
        sar_images: torch.Tensor,
        *,
        target_height: int,
        target_width: int,
    ) -> torch.Tensor:
        """Extract frozen condition tokens at the model's SAR spatial stride."""

        model = self.accelerator.unwrap_model(self.model)
        patch_size = getattr(model, "sar_patch_size", model.patch_size)
        if target_height % patch_size or target_width % patch_size:
            raise ValueError(
                f"OPT size {(target_height, target_width)} must be divisible by "
                f"patch_size={patch_size}"
            )
        self.sarmae_encoder.eval()
        sar_tokens, sar_grid = self.sarmae_encoder(sar_images)
        expected_grid = (
            target_height // patch_size,
            target_width // patch_size,
        )
        if tuple(sar_grid) != expected_grid:
            raise ValueError(
                "SARMAE and OPT patch grids differ: "
                f"SARMAE={tuple(sar_grid)}, OPT={expected_grid}"
            )
        expected_shape = (
            sar_images.shape[0],
            expected_grid[0] * expected_grid[1],
            self.sarmae_encoder.concatenated_dim,
        )
        if tuple(sar_tokens.shape) != expected_shape:
            raise RuntimeError(
                "SARMAE returned an invalid token shape: expected "
                f"{expected_shape}, got {tuple(sar_tokens.shape)}"
            )
        return sar_tokens.detach()

    @property
    def patchgan_summary(self):
        # A few metadata-only callers construct a lightweight trainer via
        # ``__new__`` without running the heavyweight SDXL/SARMAE initializer.
        # Keep the dormant summary just as robust as the rest of the optional
        # PatchGAN surface in that case.
        if getattr(self, "discriminator", None) is None:
            return ""
        discriminator = self.accelerator.unwrap_model(self.discriminator)
        total = sum(
            parameter.numel() for parameter in discriminator.parameters()
        )
        trainable = sum(
            parameter.numel()
            for parameter in discriminator.parameters()
            if parameter.requires_grad
        )
        if self._sar_conditional_patchgan():
            return (
                f"\tSAR-conditional PatchGAN params: {total / 1e6:.2f}M"
                f" (trainable {trainable / 1e6:.2f}M)"
                f"\tinput: paired SAR + EO RGB"
                f"\tclean gate: t >= {getattr(self.args, 'patchgan_clean_t_min', 0.8):g}"
            )
        return (
            f"\tSDXL optical PatchGAN params: {total / 1e6:.2f}M"
            f" (trainable {trainable / 1e6:.2f}M)"
            f"\tretained down blocks: "
            f"{getattr(self.args, 'patchgan_retained_down_blocks', 1)}"
            f"\tclean gate: t >= "
            f"{getattr(self.args, 'patchgan_clean_t_min', 0.8):g}"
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
            f"ReFlowPixelDiT params: {total / 1e6:.2f}M\t"
            f"trainable: {trainable / 1e6:.2f}M\t"
            f"transferred ReFlow trunk: {transferred / 1e6:.2f}M\t"
            f"external frozen SARMAE: {sarmae_total / 1e6:.2f}M\t"
            f"patch: {self.args.patch_size}\tOPT embedding: "
            f"{getattr(model, 'opt_patch_embed_type', 'conv_patch_bottleneck')}\t"
            f"OPT bottleneck dim: "
            f"{model.opt_patch_embed_bottleneck_dim}\tOPT token dim: "
            f"{model.opt_token_dim}\tSARMAE taps: "
            f"{list(self.sarmae_encoder.layer_indices)}\t"
            f"SARMAE concat dim: {self.sarmae_encoder.concatenated_dim}"
            + self.patchgan_summary
        )

    # ------------------------------------------------------------------ #
    # Model construction and learning rate schedules                     #
    # ------------------------------------------------------------------ #
    def _build_model(self):
        """Build the student; dedicated architectures may use a local checkpoint."""
        args = self.args
        return self.MODEL_CLASS.from_pretrained(
            args.reflow_model_name_or_path,
            reflow_subfolder=args.reflow_subfolder,
            sarmae_feature_dim=self.sarmae_encoder.concatenated_dim,
            sarmae_layer_indices=self.sarmae_encoder.layer_indices,
            patch_size=args.patch_size,
            opt_token_dim=args.opt_token_dim,
            opt_patch_embed_type=getattr(args, "opt_patch_embed_type", "conv_patch_bottleneck"),
            opt_patch_embed_bottleneck_dim=args.opt_patch_embed_bottleneck_dim,
            revision=args.reflow_revision, cache_dir=args.cache_dir,
            local_files_only=args.local_files_only, torch_dtype=torch.float32,
            repa_block=args.repa_block, repa_dim=args.repa_dim,
            repa_projector_checkpoint=args.repa_projector_checkpoint,
            **self._model_extra_kwargs(),
        )

    def _model_extra_kwargs(self):
        return {}

    def _repa_extra_kwargs(self):
        return {}

    def _build_lr_scheduler(self):
        return get_scheduler(
            self.args.lr_scheduler, optimizer=self.optimizer,
            num_warmup_steps=self.args.num_warmup,
            num_training_steps=self._lr_scheduler_num_steps(),
        )

    def _lr_scheduler_num_steps(self):
        configured = getattr(self.args, "lr_scheduler_num_steps", None)
        return int(self.args.num_iter if configured is None else configured)

    # ------------------------------------------------------------------ #
    # Training                                                            #
    # ------------------------------------------------------------------ #
    def _training_timestep_sampling(self, global_step):
        """Distribution for the next update, after ``global_step`` completed updates."""
        return self.args.flow_timestep_sampling

    def _sample_training_timesteps(self, batch_size, global_step):
        """Time-sampling hook; interval objectives can retain a second time."""
        return sample_flow_timesteps(
            batch_size, self.accelerator.device,
            sampling=self._training_timestep_sampling(global_step),
            logit_mean=self.args.logit_normal_mean, logit_std=self.args.logit_normal_std,
            terminal_eps=self.args.flow_timestep_eps,
            force_zero_t_ratio=getattr(self.args, "force_zero_t_ratio", 0.0),
            flow_time_convention=getattr(self.args, "flow_time_convention", "unscaled"),
        )

    def _training_pixel_dtype(self):
        """Storage dtype for the sampled training path (autocast is separate)."""
        return self.weight_dtype

    def _make_training_noisy_pixels(self, clean, noise, flow_t):
        """Construct the GT bridge; rollout trainers can instead start at noise."""
        return make_noisy_pixels(clean, noise, flow_t, gamma=self.args.gamma)

    def _training_repa_output(self, projected, target, flow_t):
        """Align one call's features, or aggregate calls in a rollout trainer."""
        return self.repa_loss.align_projected_tokens(projected, target, flow_t)

    def _flow_matching_loss(self, prediction, clean, noisy, flow_t,
                            predicted_velocity, target_velocity, *, global_step):
        """Default FM remains unchanged; subclasses may supervise interval flow."""
        return F.mse_loss(predicted_velocity.float(), target_velocity.float())

    def _training_patchgan_loss_weight(self, global_step):
        return float(getattr(self.args, "patchgan_loss_weight", 0.0))

    def _training_patchgan_selection_probability(self):
        """Probability used by both runtime GAN reduction and saved metadata."""
        return clean_side_selection_probability(
            sampling=getattr(self.args, "flow_timestep_sampling", "uniform"),
            clean_t_min=getattr(self.args, "patchgan_clean_t_min", .8),
            terminal_eps=getattr(self.args, "flow_timestep_eps", .05),
            logit_mean=getattr(self.args, "logit_normal_mean", 0.),
            logit_std=getattr(self.args, "logit_normal_std", 1.),
            force_zero_t_ratio=getattr(self.args, "force_zero_t_ratio", 0.),
            flow_time_convention=getattr(self.args, "flow_time_convention", "unscaled"),
        )

    def _patchgan_generator_loss(self, fake_logits):
        return patchgan_generator_loss(fake_logits, check_finite=False)

    def _patchgan_generator_terms(self, fake_logits, timesteps, input_rows):
        """Return the selected-sample raw metric and the generator objective."""
        raw_loss = self._patchgan_generator_loss(fake_logits)
        return raw_loss, raw_loss

    def _patchgan_discriminator_loss(self, real_logits, fake_logits):
        return patchgan_discriminator_loss(real_logits, fake_logits, check_finite=False)

    def _patchgan_discriminator_loss_weight(self, global_step):
        # Existing recipes weight only G's adversarial objective. Dedicated
        # profiles may explicitly opt in to weighting the D objective too.
        return 1.0

    def _generator_loss_for_backward(self, base_loss, weighted_patchgan_generator, *, global_step):
        """Compose the optimization objective; raw component logging stays unchanged.

        The default retains the existing objective exactly. Explicit continuation
        trainers can normalize the complete non-GAN sum here, after all timestep
        weights and auxiliary losses, without changing the discriminator update.
        """
        return base_loss + weighted_patchgan_generator

    def _training_auxiliary_model_kwargs(self, sar_images, *, global_step, clean_eo=None):
        """Prepare optional targets from original SAR before the DiT forward.

        Frozen VAE condition tokens need not carry raw pixels; evaluation
        never invokes this training-only hook.
        """
        return {}

    def _training_bridge_model_kwargs(self, noise, flow_t):
        """Expose the original sampled noise to training-only teacher hooks.

        The default is empty so existing objectives and model calls are unchanged.
        At nonzero bridge times, reconstructing this noise from low-precision
        mixed pixels can change an endpoint teacher's input.
        """
        return {}

    def _training_model_output(self, noisy_eo, flow_t, *, sar_tokens,
                               condition_keep_mask, return_repa_projection, **model_kwargs):
        """Architecture-specific teachers may supervise the same student forward."""
        return self.model(noisy_eo, flow_t, sar_tokens=sar_tokens,
                          condition_keep_mask=condition_keep_mask,
                          return_repa_projection=return_repa_projection, **model_kwargs)

    def _training_extra_loss(self, reference_loss, global_step):
        return reference_loss.detach().new_zeros(())

    def _record_generator_gradient_diagnostics(self, grad_norm):
        """Optional detached diagnostics after clipping, before the optimizer step."""
        pass

    def _before_generator_optimizer_step(self, global_step):
        """Optional gradient policy after backward and before global clipping."""
        pass

    def _generator_auxiliary_loss(self, prediction, target, *, global_step):
        """Optional output loss and batch-mean scalars for a dedicated stage.

        Return ``(weighted_loss, scalar_dict)`` or ``None``. Scalar keys and
        eligibility must agree on every rank; values are detached and logged
        as sample-weighted means over the same interval as the main losses.
        ``target`` retains the loader's float32 GT; the hook moves it to the
        prediction device if needed, avoiding premature bf16 quantization.
        The default leaves existing training recipes unchanged.
        """
        return None

    def _training_extra_log_scalars(self, global_step):
        return {}

    def train(self, train_log, global_step, epoch):
        self._set_training_mode()
        report = Train_Report()
        component_examples = 0
        total_sum = 0.0
        fm_sum = 0.0
        repa_sum = 0.0
        weighted_repa_sum = 0.0
        dists_sum = 0.0
        weighted_dists_sum = 0.0
        auxiliary_sums = {}
        auxiliary_examples = 0
        pixelgen_enabled = self._pixelgen_enabled()
        cdiff_enabled = bool(getattr(self.args, "cdiff_loss", False))
        uknow_enabled = cdiff_enabled and getattr(self.args, "cdiff_variant", "literal") == "uknow_beta_nll"
        flow_loss_tag = (
            "train/loss_cdiff_rf" if getattr(self.args, "pit_cdiff_rf", False)
            else "train/loss_uknow_beta_nll" if uknow_enabled
            else "train/loss_cdiff" if cdiff_enabled else "train/loss_flow_matching"
        )
        pixelgen_names = (
            "lpips", "dino", "weighted_lpips", "weighted_dino",
            "selected_fraction", "warmup",
        )
        pixelgen_sums = dict.fromkeys(pixelgen_names, 0.0)
        mfs_enabled = self._mfs_enabled()
        mfs_names = ("unweighted", "weighted", "selected_fraction", "warmup", "weight_effective")
        mfs_sums = dict.fromkeys(mfs_names, 0.0)
        peak_enabled = self._peak_enabled()
        peak_names = ("unweighted", "weighted", "selected_fraction", "warmup", "weight_effective")
        peak_sums = dict.fromkeys(peak_names, 0.0)
        seam_enabled = self._seam_enabled()
        seam_names = ("gradient_match", "jump", "unweighted", "weighted",
                      "selected_fraction", "warmup", "weight_effective")
        seam_sums = dict.fromkeys(seam_names, 0.0)
        patchgan_selected_examples = 0.0
        patchgan_seen_examples = 0.0
        patchgan_generator_sum = 0.0
        weighted_patchgan_generator_sum = 0.0
        patchgan_discriminator_sum = 0.0
        patchgan_real_logit_sum = 0.0
        patchgan_fake_logit_sum = 0.0
        # Count eligible rows across the accumulation window. A globally empty
        # window must not move D through stale Adam momentum or weight decay.
        patchgan_window_selected = torch.zeros((), device=self.accelerator.device)
        start = time.time()
        start_batch = self.resume_step_in_epoch
        train_data_loader = self.train_data_loader
        # Set the native SpaceNet epoch before any resumed iterator prefetches.
        dataset_epoch = getattr(getattr(train_data_loader, "dataset", None), "set_augmentation_epoch", None)
        if dataset_epoch is not None:
            dataset_epoch(epoch - 1)
        if start_batch:
            train_data_loader = self.accelerator.skip_first_batches(
                train_data_loader,
                start_batch,
            )
            # The skip applies exactly once: the next call begins a fresh epoch.
            self.resume_step_in_epoch = 0
        set_epoch = getattr(train_data_loader, "set_epoch", None)
        if callable(set_epoch):
            # Set this on the possibly wrapped skip-loader: a new DataLoaderShard
            # otherwise starts at epoch zero and changes the resumed permutation.
            set_epoch(epoch - 1)
        progress = tqdm(
            enumerate(train_data_loader, start=start_batch),
            total=len(self.train_data_loader),
            initial=start_batch,
            disable=not self.accelerator.is_local_main_process,
            desc=f"ReFlow pixel train epoch {epoch}",
        )
        accumulation_models = [self.model]
        if self.discriminator is not None:
            accumulation_models.append(self.discriminator)
        if getattr(self, "fixmod_optimizer", None) is not None:
            accumulation_models.append(self.fixmod)
        if getattr(self, "confidence_optimizer", None) is not None:
            accumulation_models.append(self.confidence_head)
        for batch_index, (sar_images, eo_images) in progress:
            grad_norm = None
            discriminator_grad_norm = None
            backward_scale = gradient_accumulation_backward_scale(
                batch_index,
                total_batches=len(self.train_data_loader),
                accumulation_steps=self.args.gradient_accumulation_steps,
            )
            with self.accelerator.accumulate(*accumulation_models):
                # Preserve the loader's raw float32 [-1,1] SAR values until the
                # frozen SARMAE converts each microbatch to its storage dtype.
                # Extraction intentionally happens before DiT autocast and its
                # result is reused for both conditioning and CFG dropout.
                sar_images = sar_images.to(
                    self.accelerator.device,
                    dtype=torch.float32,
                    non_blocking=True,
                )
                clean_eo = eo_images.to(
                    self.accelerator.device,
                    dtype=self._training_pixel_dtype(),
                    non_blocking=True,
                )
                sar_tokens = self._encode_sar_tokens(
                    sar_images,
                    target_height=clean_eo.shape[-2],
                    target_width=clean_eo.shape[-1],
                )
                target_repa_tokens = None
                if self.repa_loss is not None:
                    # Native ReFlowSET preserves the loader's float32 GT through
                    # RGB/ImageNet preprocessing and extracts frozen targets
                    # before the differentiable DiT forward.  Keeping a
                    # separate copy here avoids both premature bf16 rounding and
                    # teacher temporaries overlapping retained DiT activations.
                    clean_eo_for_repa = eo_images.to(
                        self.accelerator.device,
                        dtype=torch.float32,
                        non_blocking=True,
                    )
                    target_repa_tokens = self.repa_loss.encode_target(
                        clean_eo_for_repa
                    )
                auxiliary_model_kwargs = self._training_auxiliary_model_kwargs(
                    sar_images, global_step=global_step, clean_eo=eo_images,
                )
                batch_size = clean_eo.shape[0]
                flow_t = self._sample_training_timesteps(batch_size, global_step)
                noise = torch.randn_like(clean_eo)
                noisy_eo = self._make_training_noisy_pixels(clean_eo, noise, flow_t)
                dists_loss_weight = float(
                    getattr(self.args, "dists_loss_weight", 0.0)
                )
                dists_warmup_steps = int(
                    getattr(self.args, "dists_loss_warmup_steps", 0)
                )
                dists_ramp = (
                    min(1.0, (global_step + 1) / dists_warmup_steps)
                    if dists_warmup_steps > 0
                    else 1.0
                )
                effective_dists_loss_weight = (
                    dists_loss_weight * dists_ramp
                )
                patchgan_loss_weight = self._training_patchgan_loss_weight(global_step)
                patchgan_warmup_steps = int(
                    getattr(self.args, "patchgan_warmup_steps", 1000)
                )
                patchgan_start_step = int(getattr(self.args, "patchgan_start_step", 0))
                patchgan_stage_step = max(0, global_step + 1 - patchgan_start_step)
                patchgan_ramp = (
                    min(1.0, patchgan_stage_step / patchgan_warmup_steps)
                    if patchgan_warmup_steps > 0
                    else 1.0
                )
                effective_patchgan_loss_weight = (
                    patchgan_loss_weight * patchgan_ramp
                )

                with self.accelerator.autocast():
                    condition_keep_mask = None
                    if self.args.condition_drop_prob > 0:
                        condition_keep_mask = (
                            torch.rand(batch_size, device=sar_images.device)
                            >= self.args.condition_drop_prob
                        )
                    model_output = self._training_model_output(
                        noisy_eo,
                        flow_t,
                        sar_tokens=sar_tokens,
                        condition_keep_mask=condition_keep_mask,
                        return_repa_projection=self.repa_loss is not None,
                        **auxiliary_model_kwargs,
                        **self._training_bridge_model_kwargs(noise, flow_t),
                        **({
                            "return_confidence_context": True,
                            "confidence_context": getattr(self.args, "cdiff_context", "final_eo_tokens"),
                        } if cdiff_enabled else {}),
                    )
                    if cdiff_enabled:
                        predicted_x0, projected_repa_tokens, confidence_context = model_output
                    elif self.repa_loss is None:
                        predicted_x0 = model_output
                        projected_repa_tokens = None
                    else:
                        predicted_x0, projected_repa_tokens = model_output
                    predicted_velocity = x0_to_flow_velocity(
                        predicted_x0,
                        noisy_eo,
                        flow_t,
                        eps=self.args.flow_timestep_eps,
                    )
                    target_velocity = x0_to_flow_velocity(
                        clean_eo,
                        noisy_eo,
                        flow_t,
                        eps=self.args.flow_timestep_eps,
                    )
                    if cdiff_enabled:
                        fm_loss = self._cdiff_flow_loss(
                            predicted_velocity, target_velocity, confidence_context,
                            grid_size=(clean_eo.shape[-2] // self.args.patch_size,
                                       clean_eo.shape[-1] // self.args.patch_size),
                            **({"timestep": flow_t}
                               if getattr(self.args, "cdiff_head", "linear_patch") == "frozen_rgb_conv" else {}),
                        )
                    else:
                        fm_loss = self._flow_matching_loss(
                            predicted_x0, clean_eo, noisy_eo, flow_t,
                            predicted_velocity, target_velocity, global_step=global_step,
                        )
                    # The flow field and its FM supervision remain raw. Only
                    # output-space objectives see the jointly corrected x0.
                    output_x0 = self._joint_fixmod_training_prediction(predicted_x0, flow_t, global_step)
                    repa_raw = fm_loss.detach().new_zeros(())
                    weighted_repa = fm_loss.detach().new_zeros(())
                    if self.repa_loss is not None:
                        assert projected_repa_tokens is not None
                        assert target_repa_tokens is not None
                        repa_output = self._training_repa_output(
                            projected_repa_tokens,
                            target_repa_tokens,
                            flow_t,
                        )
                        repa_raw = repa_output.unweighted_loss
                        weighted_repa = self._weighted_repa_loss(repa_output, flow_t)
                    dists_raw = fm_loss.detach().new_zeros(())
                    weighted_dists = fm_loss.detach().new_zeros(())
                    if dists_loss_weight > 0:
                        if self.dists_loss_fn is None:
                            raise RuntimeError(
                                "DISTS loss is enabled but its frozen VGG16 "
                                "network was not initialized"
                            )
                        dists_time_weights = (
                            velocity_aware_timestep_weights(
                                flow_t,
                                gamma=float(
                                    getattr(
                                        self.args,
                                        "dists_time_gamma",
                                        0.0,
                                    )
                                ),
                                eps=float(
                                    getattr(
                                        self.args,
                                        "dists_time_eps",
                                        self.args.flow_timestep_eps,
                                    )
                                ),
                                # The sampler already constructs finite times
                                # inside the valid bridge interval.
                                validate_values=False,
                            )
                        )
                        dists_raw = dists_reconstruction_loss(
                            self.dists_loss_fn,
                            output_x0,
                            clean_eo,
                            image_size=int(
                                getattr(self.args, "dists_loss_size", 0)
                            ),
                            sample_weights=dists_time_weights,
                        )
                        weighted_dists = (
                            effective_dists_loss_weight * dists_raw
                        )
                    base_loss = fm_loss + weighted_repa + weighted_dists
                    if getattr(self, "fixmod_optimizer", None) is not None:
                        # Keep the DDP F graph connected in ineligible windows;
                        # the separate F optimizer skips those windows entirely.
                        base_loss = base_loss + output_x0.sum() * 0.0
                    if pixelgen_enabled:
                        pixelgen_terms = self._pixelgen_loss(
                            output_x0, eo_images.to(
                                device=predicted_x0.device, dtype=torch.float32
                            ), flow_t, global_step,
                        )
                        base_loss = (
                            base_loss
                            + pixelgen_terms["weighted_lpips"]
                            + pixelgen_terms["weighted_dino"]
                        )
                    if seam_enabled:
                        seam_terms = self._seam_loss(
                            predicted_x0, eo_images.to(
                                device=predicted_x0.device, dtype=torch.float32
                            ), flow_t, global_step,
                        )
                        base_loss = base_loss + seam_terms["weighted"]
                    if mfs_enabled:
                        mfs_terms = self._mfs_loss(
                            output_x0, eo_images.to(device=predicted_x0.device, dtype=torch.float32),
                            flow_t, global_step,
                        )
                        base_loss = base_loss + mfs_terms["weighted"]
                    if peak_enabled:
                        peak_terms = self._peak_loss(
                            output_x0,
                            eo_images.to(device=predicted_x0.device, dtype=torch.float32),
                            flow_t, global_step,
                        )
                        base_loss = base_loss + peak_terms["weighted"]

                    base_loss = base_loss + self._training_extra_loss(fm_loss, global_step)
                    auxiliary = self._generator_auxiliary_loss(
                        output_x0, eo_images, global_step=global_step,
                    )
                    if auxiliary is not None:
                        auxiliary_loss, auxiliary_logs = auxiliary
                        base_loss = base_loss + auxiliary_loss
                        if auxiliary_sums and auxiliary_sums.keys() != auxiliary_logs.keys():
                            raise ValueError("Auxiliary loss scalar keys changed during a log interval")
                        for name, value in auxiliary_logs.items():
                            value = torch.as_tensor(value, device=output_x0.device).detach().float()
                            if value.numel() != 1:
                                raise ValueError(f"Auxiliary log {name} must be a scalar")
                            auxiliary_sums[name] = auxiliary_sums.get(name, 0.0) + batch_size * value.reshape(())
                        auxiliary_examples += batch_size

                patchgan_generator_raw = fm_loss.detach().new_zeros(())
                weighted_patchgan_generator = fm_loss.detach().new_zeros(())
                patchgan_discriminator_raw = fm_loss.detach().new_zeros(())
                patchgan_reduced = fm_loss.detach().new_zeros(6)
                if patchgan_loss_weight > 0:
                    if (
                        self.discriminator is None
                        or self.discriminator_optimizer is None
                    ):
                        raise RuntimeError(
                            "PatchGAN loss is enabled but the discriminator "
                            "and its optimizer were not initialized"
                        )

                    clean_t_min = float(
                        getattr(self.args, "patchgan_clean_t_min", 0.8)
                    )
                    clean_side_mask = (flow_t >= clean_t_min) & (
                        global_step >= patchgan_start_step
                    )
                    local_selected = clean_side_mask.sum().to(
                        device=flow_t.device, dtype=torch.float32
                    )
                    patchgan_window_selected += local_selected.detach()
                    # The prepared drop-last loader gives every DDP rank the
                    # same local batch size. Avoid an otherwise redundant
                    # count all-reduce on every accumulation microstep; the
                    # selected-count stats are reduced once below.
                    global_batch_size = local_selected.new_tensor(
                        float(batch_size * self.accelerator.num_processes)
                    )
                    # Every rank executes one prepared-discriminator forward and
                    # backward on every accumulation microstep.  A rank with no
                    # clean-side rows uses a zero-weighted dummy row; this keeps
                    # DDP reducer call counts aligned and also flushes gradients
                    # accumulated under no_sync at a sync boundary.
                    real_images = self._patchgan_real_images(
                        clean_eo, output_x0, global_step=global_step,
                    )
                    input_rows = clean_side_mask if bool(clean_side_mask.any()) else slice(0, 1)
                    real_for_patchgan = real_images[input_rows]
                    fake_for_patchgan = output_x0[input_rows]
                    sar_for_patchgan = sar_images[input_rows].detach()
                    real_for_patchgan = real_for_patchgan.clamp(-1.0, 1.0)
                    # SDXL's VAE contract is RGB [-1,1].  The pixel DiT head is
                    # intentionally unbounded, so use a straight-through clamp:
                    # VAE forward values stay valid while adversarial gradients
                    # are not erased for a temporarily out-of-range prediction.
                    bounded_fake_for_patchgan = fake_for_patchgan.clamp(
                        -1.0, 1.0
                    )
                    fake_for_patchgan = fake_for_patchgan + (
                        bounded_fake_for_patchgan - fake_for_patchgan
                    ).detach()
                    self._patchgan_prepare_step(global_step)
                    real_for_patchgan, fake_for_patchgan, sar_for_patchgan = self._patchgan_training_inputs(
                        real_for_patchgan, fake_for_patchgan, sar_for_patchgan,
                    )
                    if self.patchgan_clean_selection_probability is None:
                        raise RuntimeError(
                            "PatchGAN clean-side selection probability was "
                            "not initialized"
                        )
                    local_loss_scale = clean_side_unbiased_loss_scale(
                        local_selected,
                        global_batch_size,
                        selection_probability=(
                            self.patchgan_clean_selection_probability
                        ),
                        num_processes=self.accelerator.num_processes,
                    )

                    with self.accelerator.autocast():
                        discriminator_inputs = torch.cat(
                            (
                                real_for_patchgan.detach(),
                                fake_for_patchgan.detach(),
                            ),
                            dim=0,
                        )
                        if self._patchgan_uses_condition():
                            # Both labels use the identical paired SAR from the
                            # feeder, before the generator's CFG dropout.
                            discriminator_logits = self.discriminator(
                                discriminator_inputs,
                                torch.cat((sar_for_patchgan, sar_for_patchgan), dim=0),
                            )
                        else:
                            discriminator_logits = self.discriminator(discriminator_inputs)
                        discriminator_batch = real_for_patchgan.shape[0]
                        real_logits = discriminator_logits[
                            :discriminator_batch
                        ]
                        fake_logits_for_discriminator = discriminator_logits[
                            discriminator_batch:
                        ]
                        patchgan_discriminator_raw = (
                            self._patchgan_discriminator_loss(
                                real_logits,
                                fake_logits_for_discriminator,
                            )
                        )
                        patchgan_discriminator_backward = (
                            local_loss_scale * patchgan_discriminator_raw
                            * self._patchgan_discriminator_loss_weight(global_step)
                        )
                    patchgan_discriminator_backward_for_accumulation = (
                        backward_scale * patchgan_discriminator_backward
                    )
                    if not torch.isfinite(
                        patchgan_discriminator_backward_for_accumulation
                    ):
                        raise FloatingPointError(
                            "Non-finite PatchGAN discriminator loss at global "
                            f"step {global_step}"
                        )
                    self.accelerator.backward(
                        patchgan_discriminator_backward_for_accumulation
                    )
                    patchgan_max_grad_norm = float(
                        getattr(self.args, "patchgan_max_grad_norm", 1.0)
                    )
                    if (
                        self.accelerator.sync_gradients
                        and patchgan_max_grad_norm > 0
                    ):
                        discriminator_grad_norm = (
                            self.accelerator.clip_grad_norm_(
                                self.discriminator.parameters(),
                                patchgan_max_grad_norm,
                            )
                        )
                    step_discriminator = True
                    if self.accelerator.sync_gradients:
                        global_window_selected = self.accelerator.reduce(
                            patchgan_window_selected, reduction="sum"
                        )
                        step_discriminator = bool(global_window_selected > 0)
                        patchgan_window_selected.zero_()
                    if step_discriminator:
                        self.discriminator_optimizer.step()
                    self.discriminator_optimizer.zero_grad(set_to_none=True)

                    with (
                        self._frozen_discriminator_for_generator() as frozen_d,
                        self.accelerator.autocast(),
                    ):
                        fake_logits_for_generator = (
                            frozen_d(fake_for_patchgan, sar_for_patchgan)
                            if self._patchgan_uses_condition()
                            else frozen_d(fake_for_patchgan)
                        )
                        patchgan_generator_raw, patchgan_generator_objective = self._patchgan_generator_terms(
                            fake_logits_for_generator, flow_t, input_rows,
                        )
                        weighted_patchgan_generator = (
                            effective_patchgan_loss_weight
                            * local_loss_scale
                            * patchgan_generator_objective
                        )

                    local_patchgan_stats = torch.stack(
                        (
                            local_selected,
                            local_selected
                            * patchgan_discriminator_raw.detach().float(),
                            local_selected
                            * patchgan_generator_raw.detach().float(),
                            local_selected * real_logits.detach().float().mean(),
                            local_selected
                            * fake_logits_for_discriminator.detach().float().mean(),
                            local_selected
                            * fake_logits_for_generator.detach().float().mean(),
                        )
                    )
                    global_patchgan_stats = self.accelerator.reduce(
                        local_patchgan_stats, reduction="sum"
                    )
                    patchgan_reduced = torch.cat(
                        (
                            global_patchgan_stats[:1],
                            global_patchgan_stats[1:]
                            / global_patchgan_stats[0].clamp_min(1.0),
                        )
                    )

                with self.accelerator.autocast():
                    loss = base_loss + weighted_patchgan_generator
                    backward_loss = self._generator_loss_for_backward(
                        base_loss, weighted_patchgan_generator, global_step=global_step,
                    )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        "Non-finite ReFlow pixel loss at global step "
                        f"{global_step}"
                    )
                if not torch.isfinite(backward_loss):
                    raise FloatingPointError(
                        f"Non-finite generator backward objective at global step {global_step}"
                    )
                reduced = self.accelerator.gather(
                    torch.stack(
                        (
                            loss.detach(),
                            fm_loss.detach(),
                            repa_raw.detach(),
                            weighted_repa.detach(),
                            dists_raw.detach(),
                            weighted_dists.detach(),
                            weighted_patchgan_generator.detach(),
                        )
                    ).reshape(1, 7)
                ).mean(dim=0)
                if pixelgen_enabled:
                    pixelgen_reduced = self.accelerator.gather(
                        torch.stack([
                            pixelgen_terms[name].detach() for name in pixelgen_names
                        ]).reshape(1, len(pixelgen_names))
                    ).mean(dim=0)
                if mfs_enabled:
                    mfs_reduced = self.accelerator.gather(
                        torch.stack([mfs_terms[name].detach() for name in mfs_names]).reshape(1, len(mfs_names))
                    ).mean(dim=0)
                if peak_enabled:
                    peak_reduced = self.accelerator.gather(
                        torch.stack([peak_terms[name].detach() for name in peak_names]).reshape(1, len(peak_names))
                    ).mean(dim=0)
                if seam_enabled:
                    seam_reduced = self.accelerator.gather(
                        torch.stack([seam_terms[name].detach() for name in seam_names]).reshape(1, len(seam_names))
                    ).mean(dim=0)
                self.accelerator.backward(backward_scale * backward_loss)
                if self.accelerator.sync_gradients:
                    self._before_generator_optimizer_step(global_step)
                if (
                    self.accelerator.sync_gradients
                    and self.args.max_grad_norm > 0
                ):
                    if cdiff_enabled:
                        grad_norm = self._clip_cdiff_gradients()
                    else:
                        grad_norm = self.accelerator.clip_grad_norm_(
                            self.model.parameters(), self.args.max_grad_norm
                        )
                if self.accelerator.sync_gradients:
                    self._record_generator_gradient_diagnostics(grad_norm)
                self.optimizer.step()
                if (
                    self.accelerator.sync_gradients
                    and not self.accelerator.optimizer_step_was_skipped
                ):
                    self.lr_scheduler.step()
                if (
                    getattr(self, "ema", None) is not None
                    and self.accelerator.sync_gradients
                    and not getattr(
                        self.optimizer,
                        "step_was_skipped",
                        self.accelerator.optimizer_step_was_skipped,
                    )
                ):
                    # A skipped discriminator step does not invalidate a
                    # successful generator update in optional PatchGAN runs.
                    self.ema.update(self.accelerator.unwrap_model(self.model))
                if getattr(self, "fixmod_optimizer", None) is not None:
                    self._step_joint_fixmod()
                if getattr(self, "confidence_optimizer", None) is not None:
                    self._step_cdiff()
                self.optimizer.zero_grad(set_to_none=True)

            if self.accelerator.is_main_process:
                examples = batch_size * self.accelerator.num_processes
                report.update(examples, reduced[0].item())
                component_examples += examples
                total_sum += examples * reduced[0].item()
                fm_sum += examples * reduced[1].item()
                repa_sum += examples * reduced[2].item()
                weighted_repa_sum += examples * reduced[3].item()
                dists_sum += examples * reduced[4].item()
                weighted_dists_sum += examples * reduced[5].item()
                if pixelgen_enabled:
                    for index, name in enumerate(pixelgen_names):
                        pixelgen_sums[name] += examples * pixelgen_reduced[index].item()
                if mfs_enabled:
                    for index, name in enumerate(mfs_names):
                        mfs_sums[name] += examples * mfs_reduced[index].item()
                if peak_enabled:
                    for index, name in enumerate(peak_names):
                        peak_sums[name] += examples * peak_reduced[index].item()
                if seam_enabled:
                    for index, name in enumerate(seam_names):
                        seam_sums[name] += examples * seam_reduced[index].item()
                if patchgan_loss_weight > 0:
                    selected_examples = patchgan_reduced[0].item()
                    patchgan_seen_examples += examples
                    patchgan_selected_examples += selected_examples
                    patchgan_discriminator_sum += (
                        selected_examples * patchgan_reduced[1].item()
                    )
                    patchgan_generator_sum += (
                        selected_examples * patchgan_reduced[2].item()
                    )
                    patchgan_real_logit_sum += (
                        selected_examples * patchgan_reduced[3].item()
                    )
                    patchgan_fake_logit_sum += (
                        selected_examples * patchgan_reduced[5].item()
                    )
                    weighted_patchgan_generator_sum += (
                        examples * reduced[6].item()
                    )
            if not self.accelerator.sync_gradients:
                # Numbered/latest checkpoint code is deliberately below this
                # guard, so saved step_in_epoch offsets are always optimizer
                # (and accumulation) boundaries and are safe to resume from.
                continue
            global_step += 1
            self.current_global_step = global_step
            self.current_step_in_epoch = batch_index + 1

            should_log = (
                global_step % self.args.log_iter == 0
                or global_step >= self.args.num_iter
                or batch_index + 1 >= len(self.train_data_loader)
            )
            # All ranks enter the confidence metric reduction at the same step.
            cdiff_scalars = self._cdiff_log_scalars() if cdiff_enabled and should_log else {}
            extra_scalars = self._training_extra_log_scalars(global_step) if should_log else {}
            if should_log and auxiliary_sums:
                auxiliary_names = sorted(auxiliary_sums)
                auxiliary_totals = torch.stack([
                    loss.detach().new_tensor(auxiliary_examples, dtype=torch.float32),
                    *(auxiliary_sums[name] for name in auxiliary_names),
                ])
                auxiliary_totals = self.accelerator.reduce(auxiliary_totals, reduction="sum")
                extra_scalars.update({
                    name: (auxiliary_totals[index + 1] / auxiliary_totals[0]).item()
                    for index, name in enumerate(auxiliary_names)
                })
                auxiliary_sums = {}
                auxiliary_examples = 0
            if self.accelerator.is_main_process and should_log:
                elapsed = max(time.time() - start, 1.0e-12)
                train_scalars = {
                    "train/loss_total": total_sum / component_examples,
                    flow_loss_tag: fm_sum / component_examples,
                    "train/repa_unweighted": repa_sum / component_examples,
                    "train/repa_weighted": weighted_repa_sum / component_examples,
                    "train/examples_per_second_global": component_examples / elapsed,
                    "train/epoch": epoch,
                }
                train_scalars.update(cdiff_scalars)
                train_scalars.update(extra_scalars)
                if getattr(self, "ema", None) is not None:
                    train_scalars["train/ema_updates"] = self.ema.num_updates
                if dists_loss_weight > 0:
                    train_scalars.update(
                        {
                            "train/dists_vapa_unweighted": (
                                dists_sum / component_examples
                            ),
                            "train/dists_vapa_weighted": (
                                weighted_dists_sum / component_examples
                            ),
                            "train/dists_weight_effective": (
                                effective_dists_loss_weight
                            ),
                        }
                    )
                if pixelgen_enabled:
                    train_scalars.update({
                        f"train/pixelgen_{name}": value / component_examples
                        for name, value in pixelgen_sums.items()
                    })
                if getattr(self, "fixmod_optimizer", None) is not None:
                    train_scalars.update(getattr(self, "_fixmod_last_stats", {}))
                    train_scalars["optimizer/fixmod_learning_rate"] = self.fixmod_optimizer.param_groups[0]["lr"]
                if mfs_enabled:
                    train_scalars.update({
                        f"train/mfs_{name}": value / component_examples
                        for name, value in mfs_sums.items()
                    })
                if peak_enabled:
                    train_scalars.update({
                        f"train/peak_{name}": value / component_examples
                        for name, value in peak_sums.items()
                    })
                if seam_enabled:
                    train_scalars.update({
                        f"train/seam_{name}": value / component_examples
                        for name, value in seam_sums.items()
                    })
                if patchgan_loss_weight > 0:
                    train_scalars["train/patchgan_randpad_size"] = int(getattr(self.args, "patchgan_randpad_size", 0))
                if patchgan_loss_weight > 0:
                    selected_denominator = max(
                        patchgan_selected_examples, 1.0
                    )
                    train_scalars.update(
                        {
                            "train/patchgan_generator_unweighted": (
                                patchgan_generator_sum
                                / selected_denominator
                            ),
                            "train/patchgan_generator_weighted": (
                                weighted_patchgan_generator_sum
                                / component_examples
                            ),
                            "train/patchgan_discriminator": (
                                patchgan_discriminator_sum
                                / selected_denominator
                            ),
                            "train/patchgan_discriminator_weighted": (
                                patchgan_discriminator_sum / selected_denominator
                                * self._patchgan_discriminator_loss_weight(global_step)
                            ),
                            "train/patchgan_real_logit": (
                                patchgan_real_logit_sum
                                / selected_denominator
                            ),
                            "train/patchgan_fake_logit": (
                                patchgan_fake_logit_sum
                                / selected_denominator
                            ),
                            "train/patchgan_clean_selected_fraction": (
                                patchgan_selected_examples
                                / max(patchgan_seen_examples, 1.0)
                            ),
                            "train/patchgan_clean_selected_examples": (
                                patchgan_selected_examples
                            ),
                            "train/patchgan_weight_effective": (
                                effective_patchgan_loss_weight
                            ),
                        }
                    )
                if grad_norm is not None:
                    train_scalars["optimizer/gradient_norm_before_clip"] = grad_norm
                if discriminator_grad_norm is not None:
                    train_scalars[
                        "optimizer/patchgan_gradient_norm_before_clip"
                    ] = discriminator_grad_norm
                for index, group in enumerate(self.optimizer.param_groups):
                    name = str(group.get("name", index)).replace("/", "_")
                    train_scalars[f"learning_rate/{name}"] = group["lr"]
                if self.discriminator_optimizer is not None:
                    for index, group in enumerate(
                        self.discriminator_optimizer.param_groups
                    ):
                        name = str(group.get("name", index)).replace("/", "_")
                        train_scalars[f"learning_rate/{name}"] = group["lr"]
                if self.accelerator.device.type == "cuda":
                    gib = 1024**3
                    train_scalars.update(
                        {
                            "system/gpu_memory_allocated_gib": (
                                torch.cuda.memory_allocated(self.accelerator.device)
                                / gib
                            ),
                            "system/gpu_memory_reserved_gib": (
                                torch.cuda.memory_reserved(self.accelerator.device)
                                / gib
                            ),
                            "system/gpu_max_memory_allocated_gib": (
                                torch.cuda.max_memory_allocated(
                                    self.accelerator.device
                                )
                                / gib
                            ),
                        }
                    )
                self._tensorboard_add_scalars(train_scalars, global_step)
                lr_parts = ", ".join(
                    f"{group.get('name', index)}={group['lr']:.3g}"
                    for index, group in enumerate(self.optimizer.param_groups)
                )
                if self.discriminator_optimizer is not None:
                    discriminator_lr_parts = ", ".join(
                        f"{group.get('name', index)}={group['lr']:.3g}"
                        for index, group in enumerate(
                            self.discriminator_optimizer.param_groups
                        )
                    )
                    lr_parts = f"{lr_parts}, {discriminator_lr_parts}"
                components = (
                    ""
                    if not component_examples
                    else (
                        f"\t{'U-Know beta-NLL' if uknow_enabled else 'FM'}: {fm_sum / component_examples:.6f}"
                        f"\tREPA: {repa_sum / component_examples:.6f}"
                        f"\tweighted REPA: "
                        f"{weighted_repa_sum / component_examples:.6f}"
                    )
                )
                if dists_loss_weight > 0 and component_examples:
                    components += (
                        f"\tDISTS VAPA: {dists_sum / component_examples:.6f}"
                        f"\tweighted DISTS: "
                        f"{weighted_dists_sum / component_examples:.6f}"
                        f"\tDISTS weight: "
                        f"{effective_dists_loss_weight:.6g}/"
                        f"{dists_loss_weight:.6g}"
                    )
                if pixelgen_enabled and component_examples:
                    components += "\tPixelGen " + " ".join(
                        f"{name}={value / component_examples:.6f}"
                        for name, value in pixelgen_sums.items()
                    )
                if mfs_enabled and component_examples:
                    components += "\tMFS " + " ".join(
                        f"{name}={value / component_examples:.6f}"
                        for name, value in mfs_sums.items()
                    )
                if peak_enabled and component_examples:
                    components += "\tPeak " + " ".join(
                        f"{name}={value / component_examples:.6f}"
                        for name, value in peak_sums.items()
                    )
                if seam_enabled and component_examples:
                    components += "\tSeam " + " ".join(
                        f"{name}={value / component_examples:.6f}"
                        for name, value in seam_sums.items()
                    )
                if patchgan_loss_weight > 0 and component_examples:
                    selected_denominator = max(
                        patchgan_selected_examples, 1.0
                    )
                    components += (
                        f"\tPatchGAN G: "
                        f"{patchgan_generator_sum / selected_denominator:.6f}"
                        f"\tweighted PatchGAN G: "
                        f"{weighted_patchgan_generator_sum / component_examples:.6f}"
                        f"\tPatchGAN D: "
                        f"{patchgan_discriminator_sum / selected_denominator:.6f}"
                        f"\tclean-selected: "
                        f"{int(patchgan_selected_examples)}/"
                        f"{int(patchgan_seen_examples)}"
                        f"\tPatchGAN weight: "
                        f"{effective_patchgan_loss_weight:.6g}/"
                        f"{patchgan_loss_weight:.6g}"
                    )
                components += "".join(
                    f"\t{name.removeprefix('train/')}: {float(value):.6g}"
                    for name, value in extra_scalars.items()
                )
                train_log.write(
                    f"Iter[{global_step}/{self.args.num_iter}]\t"
                    + report.result_str(
                        self.optimizer.param_groups[0]["lr"],
                        elapsed,
                    )
                    + components
                    + f"\tlrs: {lr_parts}"
                )
                report = Train_Report()
                component_examples = 0
                total_sum = fm_sum = repa_sum = weighted_repa_sum = 0.0
                dists_sum = weighted_dists_sum = 0.0
                pixelgen_sums = dict.fromkeys(pixelgen_names, 0.0)
                mfs_sums = dict.fromkeys(mfs_names, 0.0)
                peak_sums = dict.fromkeys(peak_names, 0.0)
                seam_sums = dict.fromkeys(seam_names, 0.0)
                patchgan_selected_examples = patchgan_seen_examples = 0.0
                patchgan_generator_sum = 0.0
                weighted_patchgan_generator_sum = 0.0
                patchgan_discriminator_sum = 0.0
                patchgan_real_logit_sum = patchgan_fake_logit_sum = 0.0
                start = time.time()

            # Experiment-specific validation may use optimizer-update cadence
            # rather than epochs. Invoke only at a completed accumulation
            # boundary, before checkpoints capture the updated best metrics.
            after_update = getattr(self, "_after_training_update", None)
            if after_update is not None:
                after_update(global_step, epoch)

            if (
                ((self.args.save_iter and global_step % self.args.save_iter == 0)
                 or global_step in getattr(self.args, "checkpoint_milestone_steps", []))
                and global_step < self.args.num_iter
            ):
                self.save_training_state(
                    os.path.join(
                        self.args.work_dir, f"checkpoint-{global_step}"
                    ),
                    global_step,
                    epoch,
                    step_in_epoch=batch_index + 1,
                )
            if global_step >= self.args.num_iter:
                self.save_training_state(
                    os.path.join(self.args.work_dir, "latest"),
                    global_step,
                    epoch,
                    step_in_epoch=batch_index + 1,
                )
                return global_step
            # The main LFA protocol ends at a saved milestone before the native
            # scheduler horizon. Return after all ranks have finished that save.
            if global_step == getattr(self.args, "main_stop_at", None):
                return global_step
        return global_step

    # ------------------------------------------------------------------ #
    # Pixel-flow validation                                               #
    # ------------------------------------------------------------------ #
    def _validation_noise(self, shape, batch_index):
        if getattr(self.args, "spacenet6_space_set", False):
            if shape[0] != 1:
                raise ValueError("SpaceNet6 validation requires one tile per rank batch")
            index = batch_index * self.accelerator.num_processes + self.accelerator.process_index
            generator = torch.Generator(device="cpu").manual_seed(self.args.seed + index)
            return torch.randn(shape, generator=generator, dtype=torch.float32).to(self.accelerator.device)
        generator = torch.Generator(device=self.accelerator.device)
        generator.manual_seed(
            self.args.seed
            + 100_003 * self.accelerator.process_index
            + batch_index
        )
        return torch.randn(
            shape,
            generator=generator,
            device=self.accelerator.device,
            dtype=self.weight_dtype,
        )

    def _save_image(self, sar, generated_eo, eo, index, *, log_tensorboard=True):
        path = Path(self.args.work_dir) / "reflow_pixel_results"
        path.mkdir(parents=True, exist_ok=True)
        # Each rank saves its validation shard using distinct batch indices.
        global_batch_index = (
            index * self.accelerator.num_processes
            + self.accelerator.process_index
        )
        grids = torch.cat((sar, eo, generated_eo), dim=-1)
        grids = (grids.detach().float().cpu() * 0.5 + 0.5).clamp(0, 1)
        if log_tensorboard and self.accelerator.is_main_process and index == 0:
            self._tensorboard_add_validation_images(grids)
        for sample_index, image in enumerate(grids):
            suffix = "" if len(grids) == 1 else f"_{sample_index:03}"
            transforms.ToPILImage()(image).save(
                path / f"{global_batch_index:04}{suffix}.png"
            )
        return grids

    def val(self, test_log, epoch, val_len=100, *, global_step=None):
        with self._ema_scope():
            return self._val_with_current_weights(
                test_log, epoch, val_len, global_step=global_step
            )

    def _validation_sample(self, model, sar_tokens, *, batch_index, **kwargs):
        """Sampling hook retaining deterministic validation inputs for cascades."""
        sampler = {"heun": heun_sample_x0, "euler": euler_sample_x0}[
            getattr(self.args, "inference_sampler", "heun")]
        return sampler(model, sar_tokens, **kwargs)

    def _validation_uncertainty_enabled(self, batch_index):
        """Architecture-specific diagnostics may restrict the saved examples."""
        return bool(getattr(self.args, "validation_uncertainty", False))

    def _val_with_current_weights(self, test_log, epoch, val_len=100, *, global_step=None):
        if global_step is not None:
            self.current_global_step = int(global_step)
        distribution_metrics = bool(getattr(self.args, "val_distribution_metrics", False))
        if distribution_metrics:
            # All ranks accumulate only actual test rows. TorchMetrics merges
            # distributed statistics once at compute(), never per batch.
            self.metrics._ensure_distribution_metrics()
            self.metrics.fid_fn.reset()
            self.metrics.inception_score_fn.reset()
        self.model.eval()
        if getattr(self, "fixmod", None) is not None:
            self.fixmod.eval()
        sampler_name = getattr(self.args, "inference_sampler", "heun")
        validation_images = []
        uncertainty_images = []
        uncertainty_minmax_images = []
        image_budget = (
            int(getattr(self.args, "tensorboard_max_images", 1))
            if self.accelerator.is_main_process
            and getattr(self, "tensorboard_writer", None) is not None
            and getattr(self.args, "tensorboard_log_images", True)
            else 0
        )
        metric_names = (
            "psnr", "ssim", "scc", "lpips", "fid", "is_mean", "is_std"
        )
        if getattr(self.args, "val_dists", False):
            metric_names += ("dists",)
        totals = torch.zeros(
            len(metric_names) + 1,
            device=self.accelerator.device,
            dtype=torch.float64,
        )
        local_val_len = (
            len(self.test_data_loader)
            if val_len is None or val_len <= 0
            else math.ceil(val_len / self.accelerator.num_processes)
        )
        progress = tqdm(
            enumerate(self.test_data_loader),
            total=min(local_val_len, len(self.test_data_loader)),
            disable=not self.accelerator.is_local_main_process,
            desc=f"ReFlow pixel validation ({sampler_name}, {self.args.num_inference_steps} steps)",
        )
        for batch_index, (sar_images, eo_images) in progress:
            if batch_index >= local_val_len:
                break
            sar_images = sar_images.to(
                self.accelerator.device,
                dtype=torch.float32,
                non_blocking=True,
            )
            batch_size = sar_images.shape[0]
            if eo_images.shape[0] != batch_size:
                raise ValueError(
                    "SAR and OPT validation batches must have equal size, got "
                    f"{batch_size} and {eo_images.shape[0]}"
                )
            height, width = eo_images.shape[-2:]
            initial_noise = self._validation_noise(
                (batch_size, 3, height, width), batch_index
            )
            sar_tokens = self._encode_sar_tokens(
                sar_images,
                target_height=height,
                target_width=width,
            )
            uncertainty = (self._validation_uncertainty_capture(sar_tokens)
                           if self._validation_uncertainty_enabled(batch_index) else None)
            with torch.no_grad(), self.accelerator.autocast():
                generated = self._validation_sample(
                    uncertainty if uncertainty is not None else self.model,
                    sar_tokens,
                    batch_index=batch_index,
                    height=height,
                    width=width,
                    num_inference_steps=self.args.num_inference_steps,
                    gamma=self.args.gamma,
                    timestep_eps=self.args.flow_timestep_eps,
                    guidance_scale=self.args.guidance_scale,
                    flow_time_convention=getattr(self.args, "flow_time_convention", "unscaled"),
                    initial_noise=initial_noise,
                    sway_sampling_coef=getattr(
                        self.args, "sway_sampling_coef", None
                    ),
                    guidance_interval_min=getattr(self.args, "guidance_interval_min", 0.0),
                    guidance_interval_max=getattr(self.args, "guidance_interval_max", 1.0),
                    **({"step_callback": uncertainty.step_callback} if uncertainty is not None else {}),
                )
            generated = self._postprocess_generated(generated)
            eo_images = eo_images.to(
                self.accelerator.device, dtype=generated.dtype
            )
            # Accelerate pads the last distributed batch. With test batch 1,
            # rank 1 would otherwise count image 0 twice for a 627-image split.
            # All ranks still run the forward pass (DDP may synchronize there).
            if (
                self.accelerator.num_processes > 1
                and getattr(self.args, "test_batch_size", None) == 1
                and batch_index * self.accelerator.num_processes
                + self.accelerator.process_index >= len(self.test_data_loader.dataset)
            ):
                continue
            metrics = self.metrics.calculate_metrics(eo_images, generated)
            if distribution_metrics:
                self.metrics.update_distribution_metrics(eo_images, generated)
            for metric_index, name in enumerate(metric_names):
                totals[metric_index] += metrics[name] * batch_size
            totals[-1] += batch_size
            grids = self._save_image(
                sar_images, generated, eo_images, batch_index, log_tensorboard=False
            )
            if uncertainty is not None:
                panels = self._save_uncertainty_images(
                    sar_images, generated, eo_images, batch_index, uncertainty.record,
                )
                if image_budget > 0:
                    uncertainty_images.append(panels["fixed"][:image_budget])
                    uncertainty_minmax_images.append(panels["minmax"][:image_budget])
            if image_budget > 0:
                # Collect across batches so test_batch_size=1 still logs the
                # requested number of fixed validation examples in one event.
                selected_grids = grids[:image_budget]
                validation_images.append(selected_grids)
                image_budget -= len(selected_grids)

        totals = self.accelerator.reduce(totals, reduction="sum")
        num_examples = totals[-1].item()
        if num_examples == 0:
            raise ValueError("The ReFlow pixel validation loader is empty")
        averages = {
            name: (totals[index] / num_examples).item()
            for index, name in enumerate(metric_names)
        }
        if distribution_metrics:
            averages.update(self.metrics.compute_distribution_metrics())
        # Expose globally reduced metrics to experiment-specific selection hooks.
        self.last_validation_metrics = {**averages, "num_examples": int(num_examples)}
        if self.accelerator.is_main_process:
            if validation_images:
                self._tensorboard_add_validation_images(torch.cat(validation_images))
            if uncertainty_images:
                self._tensorboard_add_uncertainty_images(
                    torch.cat(uncertainty_images), torch.cat(uncertainty_minmax_images),
                )
            report = Test_Report()
            report.update(1, averages)
            test_log.write(
                f"Validation sampling: {sampler_name}, "
                f"steps={self.args.num_inference_steps}, CFG={self.args.guidance_scale:g}\n"
            )
            if getattr(self, "fixmod", None) is not None:
                refiner_name = type(self.accelerator.unwrap_model(self.fixmod)).__name__
                test_log.write(f"Final generated EO and metrics include {refiner_name} postprocessing.\n")
            test_log.write(f"Validation examples: {int(num_examples)}\n")
            test_log.write(f"Epoch[{epoch}]\t" + report.result_str())
            validation_scalars = {
                "validation/psnr": averages["psnr"],
                "validation/num_examples": num_examples,
                "validation/inference_steps": self.args.num_inference_steps,
                "validation/sampler_euler": float(sampler_name == "euler"),
                "validation/guidance_scale": self.args.guidance_scale,
            }
            if self._ema_enabled() or self._evaluation_weights_variant() == "ema":
                validation_scalars["validation/weights_ema"] = float(
                    self._evaluation_weights_variant() == "ema"
                )
            if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
                validation_scalars["validation/epoch"] = epoch
            if self.args.full_val_metrics:
                for name in ("ssim", "scc", "lpips"):
                    validation_scalars[f"validation/{name}"] = averages[name]
            if getattr(self.args, "val_dists", False):
                validation_scalars["validation/dists"] = averages["dists"]
            if distribution_metrics:
                for name in ("fid", "is_mean", "is_std"):
                    validation_scalars[f"validation/{name}"] = averages[name]
            self._tensorboard_add_scalars(
                validation_scalars,
                self.current_global_step,
            )
        return averages["psnr"]
