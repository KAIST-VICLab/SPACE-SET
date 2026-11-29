"""Validate explicit constant-LR horizon extensions without resetting training."""
from __future__ import annotations


def validate_sar_distill_horizon(saved_recipe, requested_recipe, *, allow_extension=False):
    """Allow only an explicitly requested increase of both absolute endpoints.

    Callers must separately compare every non-horizon recipe field. A constant
    scheduler has no horizon-dependent decay, so restoring its complete state
    preserves the saved LR and update count when the endpoint increases.
    """
    endpoints = []
    for label, recipe in (("saved", saved_recipe), ("requested", requested_recipe)):
        if not isinstance(recipe, dict):
            raise ValueError(f"Missing {label} SAR distillation training recipe")
        end = recipe.get("num_iter")
        scheduler_end = recipe.get("lr_scheduler_num_steps")
        if (type(end) is not int or type(scheduler_end) is not int
                or end <= 0 or scheduler_end != end):
            raise ValueError(f"The {label} training and scheduler endpoints must be equal positive integers")
        endpoints.append(end)
    saved_end, requested_end = endpoints
    if saved_end == requested_end:
        return
    if not allow_extension:
        raise ValueError("Preserve the same --steps value on resume, or explicitly use "
                         "--sar-distill-extend-training-horizon to increase the endpoint")
    if requested_end <= saved_end:
        raise ValueError("SAR distillation horizon extension must increase the saved endpoint")
    for recipe in (saved_recipe, requested_recipe):
        if recipe.get("lr_scheduler") != "constant" or recipe.get("num_warmup") != 0:
            raise ValueError("SAR distillation horizon extension requires constant LR with zero warmup")
