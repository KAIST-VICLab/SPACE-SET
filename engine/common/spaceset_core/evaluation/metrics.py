"""Image quality metrics on the native validation split."""

from __future__ import annotations

import torch
import torch.nn.functional as F
import lpips
from pytorch_fid import fid_score
from torchmetrics.image import (
    PeakSignalNoiseRatio,
    StructuralSimilarityIndexMeasure,
    SpatialCorrelationCoefficient,
)
from torchmetrics.image.fid import FrechetInceptionDistance
from torchmetrics.image.inception import InceptionScore


class ImageQualityMetrics:
    """Wraps the image-quality metrics reported in the paper.

    Images produced by the feeder and VAE decoder use the [-1, 1] range, so
    metric inputs are converted back to [0, 1].
    """

    def __init__(self, device='cuda', fid_real_images_path=None,
                 full_metrics=True, legacy_cdiffset_lpips_input=False,
                 lpips_backbone='vgg', compute_dists=False):
        self.device = device
        self.full_metrics = full_metrics
        self.compute_dists = bool(compute_dists)
        self.legacy_cdiffset_lpips_input = bool(
            legacy_cdiffset_lpips_input
        )
        if lpips_backbone not in {'vgg', 'alex'}:
            raise ValueError(
                "LPIPS backbone must be 'vgg' or 'alex', got "
                f"{lpips_backbone!r}"
            )
        self.lpips_backbone = lpips_backbone

        # Compute PSNR for each image before reducing the batch.  With the
        # torchmetrics default ``dim=None``, squared errors are pooled across
        # the complete batch before the logarithm, so changing evaluation
        # batch size changes the reported value.  Reducing C/H/W first makes
        # this the conventional mean of per-image PSNR values and keeps the
        # trainer's sample-weighted batch aggregation exact.
        self.psnr = PeakSignalNoiseRatio(
            data_range=1.0,
            dim=(1, 2, 3),
            reduction='elementwise_mean',
        ).to(device)
        self.ssim = None
        self.scc = None
        self.lpips_fn = None
        self.dists_fn = None
        self.fid_fn = None
        self.inception_score_fn = None
        if full_metrics:
            self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
            self.scc = SpatialCorrelationCoefficient().to(device)

        # FID requires a directory of real images.
        self.fid_real_images_path = fid_real_images_path

    def denormalize(self, img):
        """Map an image to the [0, 1] range used for metric computation."""
        # Accumulating 512x512 squared errors in fp16 can overflow to infinity
        # even when every pixel is finite, which makes PSNR report ``-inf``.
        # Metrics should be accumulated in fp32 regardless of training dtype.
        return (img.float() * 0.5 + 0.5).clamp(0, 1)

    def denormalize_and_convert(self, img):
        """Denormalize and convert to uint8 (required by Inception Score)."""
        img = self.denormalize(img)
        return (img * 255).to(torch.uint8)

    def calculate_psnr(self, real_images, generated_images):
        value = self.psnr(
            self.denormalize(generated_images), self.denormalize(real_images)
        ).clone()
        # Trainers perform their own sample-weighted reduction across batches
        # and ranks, so each torchmetrics module must return a batch-local value.
        self.psnr.reset()
        return value

    def calculate_ssim(self, real_images, generated_images):
        value = self.ssim(
            self.denormalize(generated_images), self.denormalize(real_images)
        ).clone()
        self.ssim.reset()
        return value

    def calculate_scc(self, real_images, generated_images):
        value = self.scc(
            self.denormalize(generated_images), self.denormalize(real_images)
        ).clone()
        self.scc.reset()
        return value

    def calculate_lpips(
        self,
        real_images,
        generated_images,
        resize_size=0,
    ):
        if real_images.shape != generated_images.shape:
            raise ValueError(
                "LPIPS requires matching real/generated shapes, got "
                f"{tuple(real_images.shape)} and "
                f"{tuple(generated_images.shape)}"
            )
        if real_images.ndim != 4 or real_images.shape[1] != 3:
            raise ValueError(
                "LPIPS requires RGB BCHW tensors, got "
                f"shape {tuple(real_images.shape)}"
            )
        if (
            not torch.isfinite(real_images).all()
            or not torch.isfinite(generated_images).all()
        ):
            raise ValueError("LPIPS inputs must contain only finite values")
        if resize_size < 0 or 0 < resize_size < 32:
            raise ValueError("LPIPS resize_size must be zero or at least 32")
        if self.lpips_fn is None:
            # LPIPS constructs the selected pretrained feature trunk on first
            # use and may download its weights. Keep it out of startup paths
            # that do not request full validation metrics.
            self.lpips_fn = lpips.LPIPS(
                net=self.lpips_backbone,
                version='0.1',
                pretrained=True,
                lpips=True,
                spatial=False,
                pnet_rand=False,
                pnet_tune=False,
                eval_mode=True,
                verbose=False,
            ).to(self.device)
            self.lpips_fn.requires_grad_(False).eval()
        if self.legacy_cdiffset_lpips_input:
            # Reproduce the public C-DiffSET evaluator exactly. Its
            # ``denormalize`` used x + 0.5 (rather than x * 0.5 + 0.5) and
            # then passed the resulting [0, 1] tensors to LPIPS as though they
            # were already in [-1, 1]. This is intentionally non-standard and
            # is available only as an opt-in paper-comparison protocol.
            legacy_generated = (generated_images.float() + 0.5).clamp(0, 1)
            legacy_real = (real_images.float() + 0.5).clamp(0, 1)
            if resize_size:
                legacy_generated = F.interpolate(
                    legacy_generated,
                    size=(resize_size, resize_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
                legacy_real = F.interpolate(
                    legacy_real,
                    size=(resize_size, resize_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                )
            return self.lpips_fn(
                legacy_generated,
                legacy_real,
                normalize=False,
            ).mean()
        # Standard LPIPS contract: RGB BCHW directly in [-1, 1] with
        # normalize=False. Clamp the nominal model/VAE image domain because a
        # decoder or unconstrained pixel head can overshoot it slightly.
        standard_generated = generated_images.float().clamp(-1, 1)
        standard_real = real_images.float().clamp(-1, 1)
        if resize_size:
            standard_generated = F.interpolate(
                standard_generated,
                size=(resize_size, resize_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            standard_real = F.interpolate(
                standard_real,
                size=(resize_size, resize_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return self.lpips_fn(
            standard_generated,
            standard_real,
            normalize=False,
        ).mean()

    @torch.no_grad()
    def calculate_dists(self, real_images, generated_images):
        """Return mean per-image DISTS without affecting training state."""
        if real_images.shape != generated_images.shape:
            raise ValueError(
                "DISTS requires matching real/generated shapes, got "
                f"{tuple(real_images.shape)} and {tuple(generated_images.shape)}"
            )
        if real_images.ndim != 4 or real_images.shape[1] != 3:
            raise ValueError(
                "DISTS requires RGB BCHW tensors, got "
                f"shape {tuple(real_images.shape)}"
            )
        if not torch.isfinite(real_images).all() or not torch.isfinite(generated_images).all():
            raise ValueError("DISTS inputs must contain only finite values")
        if self.dists_fn is None:
            from torchmetrics.functional.image.dists import DISTSNetwork

            # VGG and DISTS construct random parameters before loading their
            # pretrained weights. Keep that initialization on CPU and restore
            # its RNG so the first validation does not change training noise.
            with torch.random.fork_rng(devices=[]), torch.device('cpu'):
                network = DISTSNetwork(load_weights=True)
                network.float().requires_grad_(False).eval()
            self.dists_fn = network.to(self.device)
        device = torch.device(self.device)
        with torch.autocast(device_type=device.type, enabled=False):
            generated = self.denormalize(generated_images).to(device)
            real = self.denormalize(real_images).to(device)
            return self.dists_fn(generated, real, require_grad=False).mean()

    def calculate_fid(self, generated_images_path):
        if not self.fid_real_images_path:
            raise ValueError("Path to real images for FID calculation not provided.")
        return fid_score.calculate_fid_given_paths(
            [self.fid_real_images_path, generated_images_path],
            batch_size=50, device=self.device, dims=2048,
        )

    def calculate_inception_score(self, generated_images):
        if self.inception_score_fn is None:
            self.inception_score_fn = InceptionScore().to(self.device)
        gen_images_uint8 = self.denormalize_and_convert(generated_images)
        value = self.inception_score_fn(gen_images_uint8)
        self.inception_score_fn.reset()
        return value

    def _ensure_distribution_metrics(self):
        """Lazily construct full-dataset FID and Inception Score modules."""
        if not self.full_metrics:
            raise RuntimeError(
                "Distribution metrics require full_metrics=True"
            )
        try:
            if self.fid_fn is None:
                self.fid_fn = FrechetInceptionDistance(
                    feature=2048, normalize=False
                ).to(self.device)
            if self.inception_score_fn is None:
                self.inception_score_fn = InceptionScore(
                    splits=10, normalize=False
                ).to(self.device)
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "FID and Inception Score require torch-fidelity. "
                "Install it with `pip install torch-fidelity`."
            ) from error

    def update_distribution_metrics(self, real_images, generated_images):
        """Accumulate dataset-level Inception statistics for one batch."""
        if not self.full_metrics:
            return
        self._ensure_distribution_metrics()
        real_uint8 = self.denormalize_and_convert(real_images)
        generated_uint8 = self.denormalize_and_convert(generated_images)
        self.fid_fn.update(real_uint8, real=True)
        self.fid_fn.update(generated_uint8, real=False)
        self.inception_score_fn.update(generated_uint8)

    def compute_distribution_metrics(self):
        """Compute FID/IS once from all accumulated validation batches."""
        self._ensure_distribution_metrics()
        fid = self.fid_fn.compute()
        # TorchMetrics InceptionScore stores one feature tensor per update
        # with dist_reduce_fx=None, so compute() all-gathers EACH list entry.
        # After removing DDP padding, 627 rows on two ranks produce 314 vs
        # 313 entries: the extra collective deadlocks. Coalesce local batches
        # first so every rank gathers one tensor (unequal row counts are OK).
        self.inception_score_fn.features = [
            torch.cat(self.inception_score_fn.features, dim=0)
        ]
        is_mean, is_std = self.inception_score_fn.compute()
        self.fid_fn.reset()
        self.inception_score_fn.reset()
        return {
            'fid': fid.item(),
            'is_mean': is_mean.item(),
            'is_std': is_std.item(),
        }

    def calculate_metrics(self, real_images, generated_images, generated_images_path=None):
        """Compute batch metrics, including DISTS only when explicitly enabled."""
        metrics = {'psnr': self.calculate_psnr(real_images, generated_images).item()}
        if self.full_metrics:
            metrics.update({
                'ssim': self.calculate_ssim(real_images, generated_images).item(),
                'scc': self.calculate_scc(real_images, generated_images).item(),
                'lpips': self.calculate_lpips(real_images, generated_images).item(),
            })
        else:
            metrics.update({'ssim': 0, 'scc': 0, 'lpips': 0})
        if self.compute_dists:
            metrics['dists'] = self.calculate_dists(real_images, generated_images).item()

        # FID and IS are nonlinear dataset-level metrics. Pixel validation
        # accumulates them with ``update_distribution_metrics`` and computes
        # them once after the final batch instead of averaging batch values.
        metrics['is_mean'] = 0
        metrics['is_std'] = 0

        if generated_images_path:
            metrics['fid'] = self.calculate_fid(generated_images_path).item()
        else:
            metrics['fid'] = 0

        return metrics
