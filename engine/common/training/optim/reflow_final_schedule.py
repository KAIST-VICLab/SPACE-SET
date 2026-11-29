"""Absolute optimizer-update boundaries for the final 150K curriculum."""
from bisect import bisect_right


MIXED_T0_PROBABILITY = 0.1
CONTRACT_VERSION = 3
DINO_GAN_PROFILE = "pixrestore_sn_leakyrelu02_layer_sum_bce_soft_targets_v1"
# Only the full-generator one-step phase (90K-150K) overrides these G weights.
ONE_STEP_LOSS_WEIGHTS = {
    "repa_loss_weight": 0.5,
    "pixelgen_lpips_weight": 0.5,
    "pixelgen_dino_weight": 0.5,
    "patchgan_loss_weight": 0.5,
}

BOUNDARIES = (0, 20000, 40000, 60000, 70000, 80000, 90000, 100000, 150000)
STAGE_NAMES = ("eo_stage1", "eo_stage2", "eo_stage3", "sar_stage1",
               "sar_stage2", "sar_stage3", "mixed_t0", "fixed_t0_cosine")


def stage_at(completed_steps):
    """Describe the NEXT update; checkpoints are labeled with stage_at(step-1)."""
    if type(completed_steps) is not int or not 0 <= completed_steps <= BOUNDARIES[-1]:
        raise ValueError("completed_steps must be an integer in [0, 150000]")
    index = min(bisect_right(BOUNDARIES, completed_steps) - 1, 7)
    return {
        "index": index, "name": STAGE_NAMES[index],
        "start": BOUNDARIES[index], "end": BOUNDARIES[index + 1],
        "sampling": "logit_normal" if index in (0, 3) else "uniform",
        "perceptual": index not in (0, 3), "gan": index in (2, 5, 6, 7),
        "zero_probability": 1.0 if index == 7 else MIXED_T0_PROBABILITY if index == 6 else 0.0,
        "clean_t_min": 0.0 if index >= 6 else 0.3,
        "pixelgen_start": 20000 if index < 3 else 70000,
        "gan_start": 40000 if index < 3 else 80000,
        "inference_steps": 1 if index >= 6 else 4,
    }



def validation_epoch_interval(completed_steps):
    """Use ten epochs through mixed-t0, two after fixed-t0 updates begin."""
    stage = stage_at(max(0, completed_steps - 1))
    return 2 if stage["name"] == "fixed_t0_cosine" else 10

def compatible_contract(saved, expected, *, phase, global_step):
    """Only resume native PixRestore heads with the exact same training recipe.

    Versions 1/2 used ordinary Linear/SiLU heads and a different GAN objective.
    Accepting those as equivalent would silently change a trained experiment.
    """
    # Missing in old v3 checkpoints means the original baseline. Normalize
    # copies only; enabled and disabled checkpoint recipes cannot be mixed.
    def normalized(contract):
        if not isinstance(contract, dict):
            return contract
        contract = dict(contract)
        if isinstance(contract.get("recipe"), dict):
            contract["recipe"] = dict(contract["recipe"])
            contract["recipe"].setdefault("pixel_detailer", False)
        return contract
    saved, expected = normalized(saved), normalized(expected)
    limits = {"eo": (0, 60000), "sar": (60000, 90000), "full": (90000, 150000)}
    return (isinstance(saved, dict) and expected.get("version") == CONTRACT_VERSION
            and expected.get("dino_gan_profile") == DINO_GAN_PROFILE
            and type(global_step) is int and phase in limits
            and limits[phase][0] <= global_step <= limits[phase][1]
            and (saved == expected or (
                # Earlier v3 runs are unchanged until the first full update.
                global_step <= 90000 and "one_step_loss_weights" not in saved
                and expected.get("one_step_loss_weights") == ONE_STEP_LOSS_WEIGHTS
                and {**saved, "one_step_loss_weights": ONE_STEP_LOSS_WEIGHTS} == expected)))
