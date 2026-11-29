"""Paired CFG-last/CFG1 validation from the same three student evaluations."""
from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torchvision import transforms
from tqdm import tqdm

import reflow_pixel_train as base_training
from reflow_pit_frozen_dual_unroll_cfg_last_model import sample_euler2_cfg_last


def _independent_distribution_metrics(metrics):
    """Clone accumulator bookkeeping while sharing frozen feature networks.

    Deepcopy keeps TorchMetrics' wrapped update/compute methods bound to the
    new accumulators. The memo prevents copying any perceptual or Inception
    network. Copying the containing wrapper also supports lightweight metric
    fixtures whose reset methods own plain Python accumulator lists.
    """
    accumulators = (metrics.fid_fn, metrics.inception_score_fn)
    memo = {}
    for value in vars(metrics).values():
        if isinstance(value, torch.nn.Module) and all(value is not item for item in accumulators):
            memo[id(value)] = value
    for accumulator in accumulators:
        if isinstance(accumulator, torch.nn.Module):
            for child in accumulator.children():
                memo[id(child)] = child
    return copy.deepcopy(metrics, memo)


def _compute_distribution_metrics(metrics, seed):
    # IS randomly assigns the globally gathered rows to splits. Use identical
    # splits for both comparisons and all ranks without changing training RNG.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        return metrics.compute_distribution_metrics()


class CFGLastValidationMixin:
    """Keep guided metrics as the primary result used by existing best hooks."""

    def _paired_validation_sampling(self, scale):
        return {
            "steps": 2, "nfe": 3 if scale > 1. else 2, "reference_nfe": 2,
            "label": f"CFG-last {scale:g}",
            "description": f"first CFG=1, last CFG={scale:g}",
            "shared_input": "midpoint/noise",
        }

    def _paired_validation_outputs(self, sar_tokens, initial_noise, scale):
        return sample_euler2_cfg_last(self.model, sar_tokens, initial_noise, scale)

    def _save_cfg1_reference_image(self, sar, generated, eo, index):
        path = Path(self.args.work_dir) / "reflow_pixel_results" / "cfg1_reference"
        path.mkdir(parents=True, exist_ok=True)
        global_index = index * self.accelerator.num_processes + self.accelerator.process_index
        grids = torch.cat((sar, eo, generated), dim=-1)
        grids = (grids.detach().float().cpu() * .5 + .5).clamp(0, 1)
        for sample_index, image in enumerate(grids):
            suffix = "" if len(grids) == 1 else f"_{sample_index:03}"
            transforms.ToPILImage()(image).save(path / f"{global_index:04}{suffix}.png")
        return grids

    def _tensorboard_add_cfg1_validation_images(self, images):
        writer = getattr(self, "tensorboard_writer", None)
        if writer is None or not getattr(self.args, "tensorboard_log_images", True):
            return
        step = int(self.current_global_step)
        previous = getattr(self, "_last_tensorboard_cfg1_image_step", None)
        if previous is not None and step - previous < int(getattr(self.args, "tensorboard_image_interval", 500)):
            return
        writer.add_images(
            "validation_cfg1/sar__ground_truth_eo__generated_eo",
            images[:int(getattr(self.args, "tensorboard_max_images", 1))], step,
        )
        self._last_tensorboard_cfg1_image_step = step

    @torch.no_grad()
    def _val_with_current_weights(self, test_log, epoch, val_len=100, *, global_step=None):
        if global_step is not None:
            self.current_global_step = int(global_step)
        distribution_metrics = bool(getattr(self.args, "val_distribution_metrics", False))
        reference_metrics = None
        if distribution_metrics:
            self.metrics._ensure_distribution_metrics()
            self.metrics.fid_fn.reset()
            self.metrics.inception_score_fn.reset()
            reference_metrics = _independent_distribution_metrics(self.metrics)
        self.model.eval()
        if getattr(self, "fixmod", None) is not None:
            self.fixmod.eval()
        scale = float(self.args.guidance_scale)
        sampling = self._paired_validation_sampling(scale)
        nfe, steps = sampling["nfe"], sampling["steps"]
        metric_names = ("psnr", "ssim", "scc", "lpips", "fid", "is_mean", "is_std")
        if getattr(self.args, "val_dists", False):
            metric_names += ("dists",)
        totals = torch.zeros((2, len(metric_names) + 1), device=self.accelerator.device, dtype=torch.float64)
        local_val_len = (len(self.test_data_loader) if val_len is None or val_len <= 0
                         else math.ceil(val_len / self.accelerator.num_processes))
        image_budget = (
            int(getattr(self.args, "tensorboard_max_images", 1))
            if self.accelerator.is_main_process and getattr(self, "tensorboard_writer", None) is not None
            and getattr(self.args, "tensorboard_log_images", True) else 0
        )
        validation_images, reference_images = [], []
        progress = tqdm(
            enumerate(self.test_data_loader), total=min(local_val_len, len(self.test_data_loader)),
            disable=not self.accelerator.is_local_main_process,
            desc=f"ReFlow Euler{steps} validation ({nfe} NFE; {sampling['label']} / CFG1)",
        )
        for batch_index, (sar_images, eo_images) in progress:
            if batch_index >= local_val_len:
                break
            sar_images = sar_images.to(self.accelerator.device, dtype=torch.float32, non_blocking=True)
            batch_size = sar_images.shape[0]
            if eo_images.shape[0] != batch_size:
                raise ValueError("SAR and OPT validation batches must have equal size")
            height, width = eo_images.shape[-2:]
            initial_noise = self._validation_noise((batch_size, 3, height, width), batch_index)
            sar_tokens = self._encode_sar_tokens(sar_images, target_height=height, target_width=width)
            with self.accelerator.autocast():
                outputs = self._paired_validation_outputs(sar_tokens, initial_noise, scale)
            guided = self._postprocess_generated(outputs.guided)
            reference = self._postprocess_generated(outputs.conditional)
            eo_images = eo_images.to(self.accelerator.device, dtype=guided.dtype)
            # Every rank still executes the same DDP forwards. Discard only the
            # padded last test row before either branch's metrics/images.
            if (self.accelerator.num_processes > 1 and getattr(self.args, "test_batch_size", None) == 1
                    and batch_index * self.accelerator.num_processes + self.accelerator.process_index
                    >= len(self.test_data_loader.dataset)):
                continue
            for branch_index, generated in enumerate((guided, reference)):
                values = self.metrics.calculate_metrics(eo_images, generated)
                for metric_index, name in enumerate(metric_names):
                    totals[branch_index, metric_index] += values[name] * batch_size
                totals[branch_index, -1] += batch_size
            if distribution_metrics:
                self.metrics.update_distribution_metrics(eo_images, guided)
                reference_metrics.update_distribution_metrics(eo_images, reference)
            grids = self._save_image(sar_images, guided, eo_images, batch_index, log_tensorboard=False)
            reference_grids = self._save_cfg1_reference_image(sar_images, reference, eo_images, batch_index)
            if image_budget > 0:
                selected = grids[:image_budget]
                validation_images.append(selected)
                reference_images.append(reference_grids[:len(selected)])
                image_budget -= len(selected)

        totals = self.accelerator.reduce(totals, reduction="sum")
        num_examples = totals[0, -1].item()
        if num_examples == 0:
            raise ValueError("The ReFlow pixel validation loader is empty")
        if totals[1, -1].item() != num_examples:
            raise RuntimeError("Guided and CFG1 validation example counts differ")
        results = [
            {name: (totals[branch_index, index] / num_examples).item()
             for index, name in enumerate(metric_names)}
            for branch_index in (0, 1)
        ]
        if distribution_metrics:
            # All ranks execute these collective computations in this order.
            results[0].update(_compute_distribution_metrics(self.metrics, self.args.seed))
            results[1].update(_compute_distribution_metrics(reference_metrics, self.args.seed))
        guided_metrics, cfg1_metrics = results
        self.last_validation_metrics = {**guided_metrics, "num_examples": int(num_examples)}
        self.last_cfg1_validation_metrics = {**cfg1_metrics, "num_examples": int(num_examples)}
        if self.accelerator.is_main_process:
            if validation_images:
                self._tensorboard_add_validation_images(torch.cat(validation_images))
                self._tensorboard_add_cfg1_validation_images(torch.cat(reference_images))
            if test_log is not None:
                test_log.write(
                    f"Validation sampling: euler, steps={steps}, {sampling['description']}, "
                    f"NFE={nfe}; paired CFG1 reference reuses the same {sampling['shared_input']}.\n"
                )
                test_log.write(f"Validation examples: {int(num_examples)}\n")
                for label, values in ((sampling["label"], guided_metrics), ("CFG1 reference", cfg1_metrics)):
                    report = base_training.Test_Report()
                    report.update(1, values)
                    test_log.write(f"Epoch[{epoch}] {label}\t" + report.result_str())
            scalars = {}
            for prefix, values, branch_scale, branch_nfe in (
                    ("validation", guided_metrics, scale, nfe),
                    ("validation_cfg1", cfg1_metrics, 1., sampling["reference_nfe"])):
                scalars.update({
                    f"{prefix}/psnr": values["psnr"], f"{prefix}/num_examples": num_examples,
                    f"{prefix}/inference_steps": steps, f"{prefix}/sampler_euler": 1.,
                    f"{prefix}/guidance_scale": branch_scale, f"{prefix}/nfe": branch_nfe,
                })
                if isinstance(epoch, (int, float)) and not isinstance(epoch, bool):
                    scalars[f"{prefix}/epoch"] = epoch
                if self.args.full_val_metrics:
                    scalars.update({f"{prefix}/{name}": values[name] for name in ("ssim", "scc", "lpips")})
                if getattr(self.args, "val_dists", False):
                    scalars[f"{prefix}/dists"] = values["dists"]
                if distribution_metrics:
                    scalars.update({f"{prefix}/{name}": values[name] for name in ("fid", "is_mean", "is_std")})
            if self._ema_enabled() or self._evaluation_weights_variant() == "ema":
                for prefix in ("validation", "validation_cfg1"):
                    scalars[f"{prefix}/weights_ema"] = float(self._evaluation_weights_variant() == "ema")
            self._tensorboard_add_scalars(scalars, self.current_global_step)
        return guided_metrics["psnr"]


__all__ = ["CFGLastValidationMixin"]
