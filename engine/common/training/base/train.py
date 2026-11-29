"""Training / validation loop for C-DiffSET.

The :class:`Trainer` fine-tunes a pretrained Stable Diffusion U-Net for
SAR-to-EO translation. The paper model is trained in one stage by default.
An optional ``epsilon`` stage is also provided to create the 8-in/4-out
warm-start checkpoint expected by the originally released config.

Two architectural modifications are made to the pretrained U-Net (see paper,
Sec. III-C):

    * ``conv_in``  : 4 -> 8 channels, to concatenate the SAR latent with the
      noisy EO latent (duplicated weights scaled by 0.5).
    * ``conv_out`` : 4 -> 5 channels, where the extra channel predicts the raw
      spatial variance used by the confidence-guided diffusion (C-Diff) loss
      (its weights are zero-initialized for stable optimization).
"""

import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from torchvision import transforms
from tqdm import tqdm

from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration
from diffusers import AutoencoderKL, DDPMScheduler, DDIMScheduler, UNet2DConditionModel
from diffusers.optimization import get_scheduler
from transformers import CLIPTextModel, CLIPTokenizer

from utils import ImageQualityMetrics, Train_Report, Test_Report


def softmax_inverse(x):
    """Inverse of SoftPlus at ``x``; used to offset the initial variance."""
    return math.log(math.exp(x) - 1)


class Trainer:
    def __init__(self, args, data_loader):
        self.args = args
        self.train_data_loader = data_loader['train']
        self.test_data_loader = data_loader['test']

        # ---- Accelerator ------------------------------------------------
        self.accelerator_project_config = ProjectConfiguration(project_dir=args.work_dir)
        self.accelerator = Accelerator(
            mixed_precision=args.mixed_precision,
            project_config=self.accelerator_project_config,
        )
        if self.accelerator.is_main_process and args.work_dir is not None:
            os.makedirs(args.work_dir, exist_ok=True)

        # Resolve weight dtype from the mixed-precision setting.
        self.weight_dtype = torch.float32
        if self.accelerator.mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif self.accelerator.mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16

        # ---- Model ------------------------------------------------------
        # 1) Load frozen VAE / text encoder + the pretrained U-Net.
        self.load_checkpoint()

        # 2) Expand conv_in to 8 channels (SAR latent | noisy EO latent).
        if self.unet.config["in_channels"] == 4:
            self.replace_unet_conv_in()

        # 3) Optionally warm-start from an 8-in/4-out SAR-conditioned U-Net.
        # The paper itself initializes directly from SD 2.1; accelerator_path
        # is therefore optional rather than a prerequisite.
        if self.args.accelerator_path:
            self.load_conditioned_unet(self.args.accelerator_path)

        # 4) Prepare text conditioning and confidence hyper-parameters.
        self.init_text_prompt()

        # 5) The paper model adds a fifth confidence/variance channel.  The
        # optional epsilon stage deliberately remains 8-in/4-out so its
        # checkpoint can be supplied as accelerator_path in a later run.
        if self.args.training_stage == 'confidence':
            self.init_confidence()
            if self.unet.config["out_channels"] == 4:
                self.replace_unet_conv_out()
            if self.unet.config["out_channels"] != 5:
                raise ValueError(
                    'confidence training requires a 5-channel U-Net output, '
                    f'got {self.unet.config["out_channels"]}'
                )
        elif self.unet.config["out_channels"] != 4:
            raise ValueError(
                'epsilon warm-start training requires a 4-channel U-Net output, '
                f'got {self.unet.config["out_channels"]}'
            )
        if (self.args.training_stage == 'epsilon'
                and self.args.prediction_type != 'epsilon'):
            raise ValueError(
                'epsilon warm-start training requires prediction_type=epsilon'
            )

        # Test checkpoints contain the final architecture (8-in/5-out for the
        # confidence model). Load only model weights: optimizer/scheduler state
        # is irrelevant for evaluation and would consume several extra GB.
        if self.args.phase == 'test':
            self.load_trained_unet(self.args.checkpoint)

        # ---- Optimizer / LR scheduler ----------------------------------
        self.optimizer = torch.optim.AdamW(
            self.unet.parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )
        self.lr_scheduler = get_scheduler(
            self.args.lr_scheduler,
            optimizer=self.optimizer,
            # AcceleratedScheduler advances once per process when batches are
            # sharded (split_batches=False). Scale the underlying schedule so
            # warmup and cosine decay still span the requested global steps.
            num_warmup_steps=(
                self.args.num_warmup * self.accelerator.num_processes
            ),
            num_training_steps=(
                self.args.num_iter * self.accelerator.num_processes
            ),
        )

        # ---- Metrics / inference scheduler -----------------------------
        self.metrics = ImageQualityMetrics(
            device=self.accelerator.device,
            full_metrics=self.args.full_val_metrics,
        )
        self.num_inference_steps = self.args.num_inference_steps
        self.inference_scheduler.set_timesteps(self.num_inference_steps,
                                               device=self.accelerator.device)

        (self.unet, self.optimizer, self.lr_scheduler,
         self.train_data_loader, self.test_data_loader) = self.accelerator.prepare(
            self.unet, self.optimizer, self.lr_scheduler,
            self.train_data_loader, self.test_data_loader,
        )

    # ------------------------------------------------------------------ #
    # Model construction                                                 #
    # ------------------------------------------------------------------ #
    def load_checkpoint(self):
        """Load the frozen VAE / CLIP text encoder and the pretrained U-Net."""
        noise_scheduler_config = DDPMScheduler.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="scheduler").config
        noise_scheduler_config['prediction_type'] = self.args.prediction_type
        self.noise_scheduler = DDPMScheduler.from_config(noise_scheduler_config)
        self.inference_scheduler = DDIMScheduler.from_config(noise_scheduler_config)

        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="text_encoder")
        self.vae = AutoencoderKL.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="vae")
        self.unet = UNet2DConditionModel.from_pretrained(
            self.args.pretrained_model_name_or_path, subfolder="unet")

        self.text_encoder.to(self.accelerator.device, dtype=self.weight_dtype)
        self.vae.to(self.accelerator.device, dtype=self.weight_dtype)
        # Keep trainable parameters in fp32. Accelerator applies autocast for
        # mixed precision; directly storing trainable AdamW parameters in fp16
        # can cause gradient-unscale errors and unstable optimizer updates.
        self.unet.to(self.accelerator.device, dtype=torch.float32)

        # Only the U-Net is trained.
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        self.unet.requires_grad_(False)

    def init_text_prompt(self):
        """Pre-compute the fixed CLIP embedding used as text conditioning.

        Following the paper (Sec. III-C), the generic prompt
        "electro-optical image" is used as a stable semantic anchor, rather
        than a null prompt.
        """
        prompt = "electro-optical image"
        text_inputs = self.tokenizer(
            prompt, padding="do_not_pad", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt").to(self.accelerator.device)
        self.text_embed = self.text_encoder(
            text_inputs.input_ids)[0].detach().clone().to(self.accelerator.device)

    def replace_unet_conv_in(self):
        """Expand ``conv_in`` from 4 to 8 input channels.

        The original weights are duplicated across the two latent groups and
        scaled by 0.5 so that the activation magnitude is preserved.
        """
        old_conv_in = self.unet.conv_in
        if old_conv_in.groups != 1:
            raise ValueError('Grouped conv_in is not supported')
        _weight = old_conv_in.weight.detach().clone()   # [320, 4, 3, 3]
        _bias = old_conv_in.bias.detach().clone()       # [320]
        _weight = _weight.repeat((1, 2, 1, 1)) * 0.5    # [320, 8, 3, 3]

        new_conv_in = nn.Conv2d(
            old_conv_in.in_channels * 2,
            old_conv_in.out_channels,
            kernel_size=old_conv_in.kernel_size,
            stride=old_conv_in.stride,
            padding=old_conv_in.padding,
            dilation=old_conv_in.dilation,
            bias=old_conv_in.bias is not None,
            padding_mode=old_conv_in.padding_mode,
            device=_weight.device,
            dtype=_weight.dtype,
        )
        new_conv_in.weight = nn.Parameter(_weight)
        new_conv_in.bias = nn.Parameter(_bias)
        self.unet.conv_in = new_conv_in
        self.unet.register_to_config(in_channels=old_conv_in.in_channels * 2)

    def replace_unet_conv_out(self):
        """Expand ``conv_out`` from 4 to 5 output channels.

        The 5th channel predicts the raw spatial variance; its weights/bias are
        zero-initialized so training starts from the standard L2 objective.
        """
        old_conv_out = self.unet.conv_out
        if old_conv_out.out_channels != 4 or old_conv_out.groups != 1:
            raise ValueError('Expected an ungrouped 4-channel conv_out')
        _weight = old_conv_out.weight.detach().clone()  # [4, 320, 3, 3]
        _bias = old_conv_out.bias.detach().clone()      # [4]
        _weight = torch.cat(
            [_weight, _weight.new_zeros((1, *_weight.shape[1:]))], dim=0
        )                                                        # [5, 320, 3, 3]
        _bias = torch.cat(
            [_bias, _bias.new_zeros((1,))], dim=0
        )                                                        # [5]

        new_conv_out = nn.Conv2d(
            old_conv_out.in_channels,
            5,
            kernel_size=old_conv_out.kernel_size,
            stride=old_conv_out.stride,
            padding=old_conv_out.padding,
            dilation=old_conv_out.dilation,
            bias=old_conv_out.bias is not None,
            padding_mode=old_conv_out.padding_mode,
            device=_weight.device,
            dtype=_weight.dtype,
        )
        new_conv_out.weight = nn.Parameter(_weight)
        new_conv_out.bias = nn.Parameter(_bias)
        self.unet.conv_out = new_conv_out
        self.unet.register_to_config(out_channels=5)

    def load_conditioned_unet(self, checkpoint_path):
        """Load an Accelerate 8-in/4-out U-Net checkpoint.

        ``checkpoint_path`` may be the ``model.safetensors`` file itself or
        an Accelerate state directory (for example ``.../lastest``).  A final
        confidence checkpoint is 8-in/5-out and is intentionally rejected
        because it is not the warm-start model expected here.
        """
        if os.path.isdir(checkpoint_path):
            checkpoint_path = os.path.join(checkpoint_path, 'model.safetensors')
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f'accelerator_path does not contain model.safetensors: {checkpoint_path}'
            )

        state_dict = load_file(checkpoint_path)
        conv_in_weight = state_dict.get('conv_in.weight')
        conv_out_weight = state_dict.get('conv_out.weight')
        if conv_in_weight is None or conv_out_weight is None:
            raise ValueError(
                'accelerator_path is not a C-DiffSET U-Net state dict: '
                'conv_in.weight/conv_out.weight are missing'
            )
        if conv_in_weight.shape[1] != 8 or conv_out_weight.shape[0] != 4:
            raise ValueError(
                'accelerator_path must be an 8-in/4-out warm-start U-Net, '
                f'got {conv_in_weight.shape[1]}-in/{conv_out_weight.shape[0]}-out'
            )
        self.unet.load_state_dict(state_dict, strict=True)

    def load_trained_unet(self, checkpoint_path):
        """Load a final U-Net checkpoint whose shape matches this run's stage."""
        if os.path.isdir(checkpoint_path):
            checkpoint_path = os.path.join(checkpoint_path, 'model.safetensors')
        if not os.path.isfile(checkpoint_path):
            raise FileNotFoundError(
                f'checkpoint does not contain model.safetensors: {checkpoint_path}'
            )

        state_dict = load_file(checkpoint_path)
        conv_in_weight = state_dict.get('conv_in.weight')
        conv_out_weight = state_dict.get('conv_out.weight')
        if conv_in_weight is None or conv_out_weight is None:
            raise ValueError(
                'checkpoint is not a C-DiffSET U-Net state dict: '
                'conv_in.weight/conv_out.weight are missing'
            )

        expected_in = self.unet.conv_in.in_channels
        expected_out = self.unet.conv_out.out_channels
        actual_in = conv_in_weight.shape[1]
        actual_out = conv_out_weight.shape[0]
        if actual_in != expected_in or actual_out != expected_out:
            raise ValueError(
                'checkpoint architecture does not match the configured '
                f'training_stage: expected {expected_in}-in/{expected_out}-out, '
                f'got {actual_in}-in/{actual_out}-out'
            )
        self.unet.load_state_dict(state_dict, strict=True)

    def init_confidence(self):
        """Initialize variance bounds and the SoftPlus offset (initial var = 1)."""
        self.min_var = 1e-6
        self.max_var = 10
        initial_var = 1
        self.init_var_offset = softmax_inverse(initial_var - self.min_var)

    def decode_vae_latents(self, latents):
        """Decode scheduler latents using the frozen VAE parameter dtype."""
        # Diffusers' DDIM scheduler may promote fp16 latents to fp32 when the
        # prepared U-Net returns fp32 outputs. The frozen VAE itself is fp16,
        # so cast explicitly before its first convolution.
        latents = (
            latents / self.vae.config.scaling_factor
        ).to(device=self.accelerator.device, dtype=self.weight_dtype)
        return self.vae.decode(latents).sample

    # ------------------------------------------------------------------ #
    # Checkpoint / visualization helpers                                 #
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, epoch):
        self.accelerator.save_state(os.path.join(self.args.work_dir, f"epoch-{epoch}"))

    def save_best_model(self):
        self.accelerator.save_state(os.path.join(self.args.work_dir, 'best'))

    def save_image(self, sar, gen_eo, eo, var, idx):
        """Save a 2x2 grid: (SAR | EO) over (variance | generated EO)."""
        path = os.path.join(self.args.work_dir, 'results')
        os.makedirs(path, exist_ok=True)

        gt_image = torch.cat((sar, eo), dim=-1)
        generated_image = torch.cat((var, gen_eo), dim=-1)
        generated_image = torch.cat((gt_image, generated_image), dim=-2) * 0.5 + 0.5
        generated_images = generated_image.detach().cpu().clamp(0, 1)

        # Keep the batch dimension until here. ``squeeze(0)`` only worked for
        # test_batch_size=1 and passed a 4-D tensor to PIL for larger batches.
        for sample_idx, image in enumerate(generated_images):
            if len(generated_images) == 1:
                filename = f'{idx:04}.tif'
            else:
                filename = f'{idx:04}_{sample_idx:03}.tif'
            transforms.ToPILImage()(image).save(os.path.join(path, filename))

    # ------------------------------------------------------------------ #
    # Training                                                           #
    # ------------------------------------------------------------------ #
    def train(self, train_log, global_step):
        self.unet.requires_grad_(True)
        self.unet.train()
        report = Train_Report()
        start = time.time()

        progress_bar = tqdm(
            enumerate(self.train_data_loader),
            total=len(self.train_data_loader),
            disable=not self.accelerator.is_local_main_process,
            desc='Train',
        )
        for idx, (sar_imgs, eo_imgs) in progress_bar:
            with self.accelerator.accumulate(self.unet):
                # ---- Encode images to the shared latent space -----------
                with torch.no_grad():
                    sar_imgs = sar_imgs.to(self.accelerator.device, dtype=self.weight_dtype)
                    eo_imgs = eo_imgs.to(self.accelerator.device, dtype=self.weight_dtype)
                    batch_size = sar_imgs.shape[0]
                    sar_latents = self.vae.encode(sar_imgs).latent_dist.mean * self.vae.config.scaling_factor
                    gt_eo_latents = self.vae.encode(eo_imgs).latent_dist.mean * self.vae.config.scaling_factor
                    text_embed = self.text_embed.repeat((batch_size, 1, 1))

                    # Forward diffusion: add noise to the EO latent.
                    timesteps = torch.randint(
                        0, self.noise_scheduler.config.num_train_timesteps,
                        (batch_size,), device=gt_eo_latents.device).long()
                    noise = torch.randn_like(gt_eo_latents)
                    noisy_latents = self.noise_scheduler.add_noise(gt_eo_latents, noise, timesteps)

                    alphas_cumprod = self.noise_scheduler.alphas_cumprod.to(
                        self.accelerator.device, dtype=self.weight_dtype)
                    sqrt_alpha_prod = (alphas_cumprod[timesteps] ** 0.5).flatten()

                # Condition on the SAR latent via channel concatenation.
                cat_latents = torch.cat([sar_latents, noisy_latents], dim=1)  # [B, 8, h, w]

                if self.args.prediction_type == "sample":
                    target = gt_eo_latents
                elif self.args.prediction_type == "epsilon":
                    target = noise
                else:
                    raise ValueError(f"Unknown prediction type {self.args.prediction_type}")

                # ---- Predict noise (+ confidence in the paper stage) ----
                model_pred = self.unet(cat_latents, timesteps, text_embed).sample
                if self.args.training_stage == 'confidence':
                    noise_pred = model_pred[:, :-1]
                    var = model_pred[:, -1].unsqueeze(1)
                    var = F.softplus(var + self.init_var_offset) + self.min_var
                    var = torch.clamp(var, self.min_var, self.max_var)

                    # Confidence-guided diffusion (C-Diff) loss.
                    var = var.expand_as(target)
                    log_likelihood = -0.5 * (
                        (target - noise_pred) ** 2 / var
                        + torch.log(var)
                        + math.log(2 * math.pi)
                    )
                    weight = var.detach() ** sqrt_alpha_prod.view(-1, 1, 1, 1)
                    loss = -torch.mean(log_likelihood * weight)
                else:
                    # Optional warm-start stage: standard SD epsilon MSE.
                    loss = F.mse_loss(
                        model_pred.float(), target.float(), reduction='mean'
                    )

                reduced_loss = self.accelerator.gather(
                    loss.detach().reshape(1)
                ).mean()

                self.accelerator.backward(loss)
                self.optimizer.step()
                self.lr_scheduler.step()
                self.optimizer.zero_grad()

                if self.accelerator.is_main_process:
                    report.update(batch_size, reduced_loss.item())

            global_step += 1

            # ---- Logging / checkpointing --------------------------------
            should_log = (
                global_step % self.args.log_iter == 0
                or idx == len(self.train_data_loader) - 1
            )
            if self.accelerator.is_main_process and should_log:
                lr = self.optimizer.state_dict()['param_groups'][0]['lr']
                period_time = time.time() - start
                train_log.write(f'Iter[{global_step}/{self.args.num_iter}]\t'
                                + report.result_str(lr, period_time))
                start = time.time()
                report.__init__()

            if (self.args.save_iter
                    and global_step % self.args.save_iter == 0
                    and global_step < self.args.num_iter):
                self.accelerator.save_state(
                    os.path.join(self.args.work_dir, f'checkpoint-{global_step}'))

            if global_step >= self.args.num_iter:
                if self.accelerator.is_main_process and report.num_examples:
                    lr = self.optimizer.state_dict()['param_groups'][0]['lr']
                    period_time = time.time() - start
                    train_log.write(f'Iter[{global_step}/{self.args.num_iter}]\t'
                                    + report.result_str(lr, period_time))
                self.accelerator.save_state(os.path.join(self.args.work_dir, 'lastest'))
                return global_step

        return global_step

    # ------------------------------------------------------------------ #
    # Validation                                                         #
    # ------------------------------------------------------------------ #
    def val(self, test_log, epoch, val_len=100):
        self.unet.requires_grad_(False)
        self.unet.eval()
        metric_names = (
            'psnr', 'ssim', 'scc', 'lpips', 'fid', 'is_mean', 'is_std'
        )
        metric_totals = torch.zeros(
            len(metric_names) + 1,
            device=self.accelerator.device,
            dtype=torch.float64,
        )
        # The prepared validation loader is sharded. Interpret positive
        # val_len as the approximate total number of batches across all
        # processes; a non-positive value evaluates each rank's full shard.
        if val_len is None or val_len <= 0:
            local_val_len = len(self.test_data_loader)
        else:
            local_val_len = math.ceil(
                val_len / self.accelerator.num_processes
            )

        progress_bar = tqdm(
            enumerate(self.test_data_loader),
            total=min(local_val_len, len(self.test_data_loader)),
            disable=not self.accelerator.is_local_main_process,
            desc='Validation',
        )
        for idx, (sar_imgs, eo_imgs) in progress_bar:
            if idx >= local_val_len:
                break
            with torch.no_grad():
                B, C, H, W = sar_imgs.shape
                sar_imgs = sar_imgs.to(self.accelerator.device, dtype=self.weight_dtype)
                sar_latents = self.vae.encode(sar_imgs).latent_dist.mean * self.vae.config.scaling_factor
                eo_imgs = eo_imgs.to(self.accelerator.device, dtype=self.weight_dtype)
                eo_latents = torch.randn_like(sar_latents)
                text_embed = self.text_embed.repeat((B, 1, 1))

                # ---- DDIM reverse process ------------------------------
                timesteps = self.inference_scheduler.timesteps
                for i, t in enumerate(timesteps):
                    unet_input = torch.cat([sar_latents, eo_latents], dim=1)
                    model_pred = self.unet(
                        unet_input, t, encoder_hidden_states=text_embed
                    ).sample
                    if self.args.training_stage == 'confidence':
                        noise_pred = model_pred[:, :4]
                    else:
                        noise_pred = model_pred
                    eo_latents = self.inference_scheduler.step(
                        noise_pred, t, eo_latents).prev_sample

                    # Capture the confidence/variance map at the midpoint step.
                    if (self.args.training_stage == 'confidence'
                            and i == len(timesteps) // 2):
                        var = model_pred[:, -1].unsqueeze(1)

                # ---- Post-process the variance map for visualization ----
                if self.args.training_stage == 'confidence':
                    var = F.softplus(var + self.init_var_offset) + self.min_var
                    var = torch.clamp(var, self.min_var, self.max_var)
                    var_min = var.amin(dim=(1, 2, 3), keepdim=True)
                    var_max = var.amax(dim=(1, 2, 3), keepdim=True)
                    var = (var - var_min) / (var_max - var_min + 1e-8) * 2.0 - 1.0
                else:
                    var = torch.zeros_like(eo_latents[:, :1])
                var = F.interpolate(var, size=(H, W), mode='bicubic')
                var = var.repeat(1, 3, 1, 1)

                eo_generated = self.decode_vae_latents(eo_latents)
                metrics = self.metrics.calculate_metrics(eo_imgs, eo_generated)
                for metric_idx, metric_name in enumerate(metric_names):
                    metric_totals[metric_idx] += metrics[metric_name] * B
                metric_totals[-1] += B
                if self.accelerator.is_main_process:
                    self.save_image(sar_imgs, eo_generated, eo_imgs, var, idx)

        metric_totals = self.accelerator.reduce(metric_totals, reduction='sum')
        num_examples = metric_totals[-1].item()
        if num_examples == 0:
            raise ValueError('The validation data loader is empty.')
        averages = {
            name: (metric_totals[idx] / num_examples).item()
            for idx, name in enumerate(metric_names)
        }

        if self.accelerator.is_main_process:
            report = Test_Report()
            report.update(1, averages)
            test_log.write(f'Epoch[{epoch}]\t' + report.result_str())
        return averages['psnr']
