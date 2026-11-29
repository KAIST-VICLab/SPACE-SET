"""One checkpointed cosine clock for the PixRestore generator and discriminator."""
from __future__ import annotations

import math

import torch


def cosine_factor(step, start_step, end_step, min_ratio):
    """A clamped half cosine, with exact boundary values and no restart."""
    if step <= start_step:
        return 1.0
    if step >= end_step:
        return min_ratio
    progress = (step - start_step) / (end_step - start_step)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


class PixRestoreCosineLR(torch.optim.lr_scheduler.LambdaLR):
    """Keep the source's single scheduler file while scheduling both optimizers.

    The discriminator is attached after full-state restore. Its optimizer owns
    its Adam slots and remains independently checkpointed by Accelerate.
    """

    CONTRACT_FIELDS = (
        "cosine_start_step", "cosine_end_step", "cosine_min_ratio",
        "cosine_discriminator_base_lrs",
    )

    def __init__(self, optimizer, *, start_step, end_step, min_ratio,
                 discriminator_base_lrs):
        if (type(start_step) is not int or type(end_step) is not int
                or not 0 <= start_step < end_step):
            raise ValueError("Cosine origin/end must be increasing integer steps")
        if isinstance(min_ratio, bool) or not math.isfinite(min_ratio) or not 0 <= min_ratio <= 1:
            raise ValueError("Cosine minimum ratio must be finite and in [0, 1]")
        d_bases = list(discriminator_base_lrs)
        if not d_bases or any(not math.isfinite(rate) or rate <= 0 for rate in d_bases):
            raise ValueError("Discriminator base learning rates must be finite and positive")
        self.cosine_start_step = start_step
        self.cosine_end_step = end_step
        self.cosine_min_ratio = float(min_ratio)
        self.cosine_discriminator_base_lrs = d_bases
        self._discriminator_optimizer = None
        self._loaded_native_state = False
        super().__init__(optimizer, lr_lambda=lambda step: self.factor(step))

    def factor(self, step):
        return cosine_factor(step, self.cosine_start_step, self.cosine_end_step, self.cosine_min_ratio)

    def state_dict(self):
        state = super().state_dict()
        state.pop("_discriminator_optimizer", None)
        state.pop("_loaded_native_state", None)
        return state

    def load_state_dict(self, state_dict):
        fields_present = [name in state_dict for name in self.CONTRACT_FIELDS]
        if any(fields_present):
            if not all(fields_present):
                raise ValueError("Incomplete saved PixRestore cosine scheduler contract")
            for name in self.CONTRACT_FIELDS:
                if state_dict[name] != getattr(self, name):
                    raise ValueError(f"Saved PixRestore cosine scheduler differs for {name}")
        # LambdaLR reloads counters and base rates but function lambdas are
        # recreated from the immutable stage contract above.
        super().load_state_dict(dict(state_dict))
        self._loaded_native_state = all(fields_present)

    def bind_optimizers(self, discriminator_optimizer, generator_base_lrs):
        """Set current rates immediately without taking an optimizer/scheduler step."""
        g_bases = list(generator_base_lrs)
        g_groups = self.optimizer.param_groups
        d_groups = discriminator_optimizer.param_groups
        if not (len(g_bases) == len(g_groups) == len(self.lr_lambdas)):
            raise ValueError("Generator scheduler and optimizer group counts differ")
        if len(d_groups) != len(self.cosine_discriminator_base_lrs):
            raise ValueError("Discriminator scheduler and optimizer group counts differ")
        if any(not math.isfinite(rate) or rate <= 0 for rate in g_bases):
            raise ValueError("Generator base learning rates must be finite and positive")
        self.base_lrs = g_bases
        factor = self.factor(self.last_epoch)
        self._last_lr = [base * factor for base in g_bases]
        for group, base, rate in zip(g_groups, g_bases, self._last_lr):
            group.update(initial_lr=base, lr=rate)
        self._discriminator_optimizer = discriminator_optimizer
        self._sync_discriminator()

    def _sync_discriminator(self):
        if self._discriminator_optimizer is None:
            return
        factor = self.factor(self.last_epoch)
        for group, base in zip(self._discriminator_optimizer.param_groups,
                               self.cosine_discriminator_base_lrs):
            group.update(initial_lr=base, lr=base * factor)

    def step(self, epoch=None):
        super().step(epoch)
        self._sync_discriminator()
