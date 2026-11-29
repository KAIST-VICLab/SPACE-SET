"""Detached, count-weighted diagnostics for the explicit PiT C-Diff RF arm."""
from __future__ import annotations

import torch

from reflow_pit_cdiff import PIT_CDIFF_RF_VARIANT, pit_cdiff_rf_config, pit_cdiff_rf_exponent


GROUPS = ("all", "t0_025", "t025_05", "t05_075", "t075_1", "condition_kept", "condition_dropped")
FIELDS = ("q_mean", "q_x0_mean", "residual_weight", "raw_fm_mse", "exponent",
          "lower_clamp_fraction", "upper_clamp_fraction")


class PiTCdiffStatistics:
    def __init__(self, device, *, variant=PIT_CDIFF_RF_VARIANT):
        self.variant = pit_cdiff_rf_config(variant=variant)["variant"]
        self.raw = torch.zeros(len(GROUPS), 1 + len(FIELDS), device=device, dtype=torch.float64)
        # count, mean of sampled per-batch q percentiles, NLL sum, grad count,
        # global pre-clip norm, clip count, head post-clip norm.
        self.extra = torch.zeros(10, device=device, dtype=torch.float64)

    @torch.no_grad()
    def add(self, prediction, target, variance, times, keep, loss):
        q = variance.detach().float()
        times = times.detach().float().reshape(-1)
        batch = q.shape[0]
        exponent = pit_cdiff_rf_exponent(times, variant=self.variant)
        values = torch.stack((
            q.mean((1, 2, 3)),
            q.mean((1, 2, 3)) * (1 - times).clamp_min(.05).square(),
            q.pow(exponent[:, None, None, None] - 1).mean((1, 2, 3)),
            (prediction.detach().float() - target.detach().float()).square().mean((1, 2, 3)),
            exponent, (q <= 1e-6).float().mean((1, 2, 3)),
            (q >= 10).float().mean((1, 2, 3))), dim=1)
        keep = keep.detach().to(times).reshape(batch) > 0
        masks = torch.stack((torch.ones_like(keep), times < .25,
                             (times >= .25) & (times < .5),
                             (times >= .5) & (times < .75), times >= .75,
                             keep, ~keep)).double()
        self.raw[:, 0].add_(masks.sum(1))
        self.raw[:, 1:].add_(masks @ values.double())
        # Bounded deterministic sample: no RNG consumed, no full-image sort.
        flat = q.flatten()
        sampled = flat[::max(1, (flat.numel() + 8191) // 8192)]
        quantiles = torch.quantile(sampled, sampled.new_tensor([.05, .5, .95]))
        self.extra[0].add_(batch)
        self.extra[1:4].add_(quantiles.double() * batch)
        self.extra[4].add_(loss.detach().double() * batch)

    @torch.no_grad()
    def add_gradients(self, model, global_norm, clip_limit):
        head = model.pixel_variance_head
        squares = [p.grad.detach().float().square().sum() for p in head.parameters()
                   if p.grad is not None]
        if not squares:
            raise RuntimeError("PiT C-Diff RF variance head received no gradients")
        self.extra[5].add_(1)
        if global_norm is not None:
            value = torch.as_tensor(global_norm, device=self.raw.device).detach().double()
            self.extra[6].add_(value)
            self.extra[7].add_((value > clip_limit).double())
        self.extra[8].add_(torch.stack(squares).sum().sqrt().double())
        self.extra[9].add_(sum(int(p.grad is not None) for p in head.parameters()))

    @staticmethod
    def metrics(raw, extra):
        rows, other = raw.detach().cpu().tolist(), extra.detach().cpu().tolist()
        result = {}
        for group, row in zip(GROUPS, rows):
            count, *sums = row
            result[f"{group}/examples"] = count
            # Empty buckets explicitly report zero examples; no fabricated mean.
            if count:
                result.update({f"{group}/{key}": value / count
                               for key, value in zip(FIELDS, sums)})
        if other[0]:
            for name, value in zip(("q_sampled_batch_p05_mean", "q_sampled_batch_p50_mean",
                                    "q_sampled_batch_p95_mean", "nll"), other[1:5]):
                result[name] = value / other[0]
        if other[5]:
            result.update(gradient_norm_before_clip=other[6] / other[5],
                          gradient_clip_fraction=other[7] / other[5],
                          head_gradient_norm_after_clip=other[8] / other[5],
                          head_parameters_with_grad=other[9] / other[5])
        return result
