"""Independent 60k EO / 60k SAR curriculum; legacy runs keep their own clocks."""
from __future__ import annotations

import copy
from bisect import bisect_right
from pathlib import Path

from reflow_main150k_batch import batch_sizes_for_args

MARKER = "main150k_curriculum"
PROFILE = "pit_dinov3_sat_60k_60k_30k_uncond_gan_constlr_v3"
BOUNDARIES = (0, 20000, 40000, 60000, 80000, 100000, 120000, 150000)
STAGE_NAMES = ("eo_stage1", "eo_stage2", "eo_stage3", "sar_stage1",
               "sar_stage2", "sar_stage3", "two_step_adaptation")
PHASE_LIMITS = {"eo": (0, 60000), "sar": (60000, 120000), "full": (120000, 150000)}
PHASE_BATCH_SIZES = {"eo": 8, "sar": 8, "full": 4}
PHASE_ACCUMULATION_STEPS = {"eo": 1, "sar": 1, "full": 2}
# Keep the native checkpoint clock layout; its multiplier is fixed at one.
LR_CLOCK_WINDOWS = {"eo": (40000, 60000), "sar": (100000, 120000)}
EMA_POLICY = "stage3_only_initialize_from_raw_at_gan_start_v1"
EMA_START_STEPS = {"eo": 40000, "sar": 100000}
EMA_PHASE_TRANSITION = "preserve_raw_optimizer_disable_ema_until_new_phase_stage3"


def configure_ept_appearance(args):
    power2 = getattr(args, "ept_appearance_power2", False)
    fork = getattr(args, "ept_allow_power2_fork", False)
    if type(power2) is not bool or type(fork) is not bool:
        raise TypeError("EPT appearance and fork flags must be boolean")
    if getattr(args, "spacenet6_space_set", False):
        from reflow_spacenet6_protocol import appearance_for_profile, validate_data_args
        validate_data_args(args)
        appearance = appearance_for_profile(getattr(args, "spacenet6_qxs_profile", False))
        if power2 or fork or args.pixelgen_time_gamma != appearance["pixelgen_time_gamma"]:
            raise ValueError("SpaceNet6 EPT/SPA requires its profile's appearance exponents")
        args.ept_gan_time_gamma = appearance["generator_gan_time_gamma"]
        return
    if fork and not power2:
        raise ValueError("The EPT 20k fork requires --ept-appearance-power2")
    if power2:
        if (args.final_phase != "eo" or not args.resume_from_checkpoint
                or getattr(args, "final_source_checkpoint", None) or getattr(args, "pit_cdiff_rf", False)):
            raise ValueError("Power-2 appearance requires a native baseline EPT fork or a power-2 EPT resume")
        if args.pixelgen_time_gamma not in (1., 2.):
            raise ValueError("Power-2 appearance replaces the EPT perceptual time exponent 1 with 2")
        args.pixelgen_time_gamma = 2.
    args.ept_gan_time_gamma = 2. if power2 else 0.


def stage_at(completed_steps):
    if type(completed_steps) is not int or not 0 <= completed_steps <= 150000:
        raise ValueError("completed_steps must be an integer in [0,150000]")
    index = min(bisect_right(BOUNDARIES, completed_steps) - 1, 6)
    phase = "eo" if index < 3 else "sar" if index < 6 else "full"
    return dict(index=index, name=STAGE_NAMES[index], phase=phase,
                start=BOUNDARIES[index], end=BOUNDARIES[index + 1],
                sampling="logit_normal" if index in (0, 3) else "uniform",
                perceptual=index not in (0, 3), gan=index in (2, 5, 6),
                pixelgen_start=20000 if phase == "eo" else 80000,
                gan_start=40000 if phase == "eo" else 100000,
                clean_t_min=.3, zero_probability=0., inference_steps=4 if index < 6 else 2)


def kd_contract(args):
    from reflow_main150k_sare_state import config_from_args, kd_enabled_from_args
    result = {
        "enabled": True, "version": 1, "block": args.repa_block,
        "weight": getattr(args, "main_kd_weight", 1.),
        "warmup_steps": getattr(args, "main_kd_warmup_steps", 1000),
        "microbatch_size": getattr(args, "main_kd_microbatch_size", 1),
        "start_step": 60000, "end_step": 120000,
        "loss": "raw_token_mse_fixed_batch_mean",
        "student_feature": "post_joint_dual_sar_tokens_before_repa_projector",
        "teacher_feature": "post_joint_dual_sar_tokens_before_repa_projector",
        "teacher": "frozen_main150k_PiTEOModel_EO60000",
        "teacher_weights": getattr(args, "main_kd_teacher_weights", "ema"),
        "teacher_input": "sar_vae_posterior_mean_pack2_bn_original_projection",
        "same_augmented_sar": True, "same_noisy_eo": True,
        "same_timestep": True, "same_cfg_keep_mask": True,
        "projector": "none", "timestep_weighting": "none",
        "teacher_stop_gradient": True, "teacher_training_only": True,
        "cfg_keep_mask": True, "presence_mask": True,
        "reduction": "fixed_original_batch_mean",
    }
    sare = config_from_args(args)
    if sare is not None:
        result.update(same_augmented_sar=False,
                      student_sar_perturbation="phase_b_only_" + sare["variant"],
                      teacher_sar_perturbation="none_original_observation_after_paired_geometry")
    if not kd_enabled_from_args(args):
        result.update(enabled=False, weight=0., ablation="disabled_teacher_and_kd_loss_v1")
    return result


def make_contract(args, recipe):
    from reflow_final_pit_contract import pit_config_from_args
    from reflow_main150k_sare_state import config_from_args
    from reflow_sar_pixel_skip import config_from_args as pixel_skip_config_from_args
    from reflow_pit_cdiff import config_from_args as pit_cdiff_config_from_args
    from reflow_main150k_joint_eo import config_from_args as joint_eo_config_from_args
    result = {
        "version": 1, "profile": PROFILE,
        "boundaries": list(BOUNDARIES), "stages": list(STAGE_NAMES),
        "phase_limits": {k: list(v) for k, v in PHASE_LIMITS.items()},
        "phase_batch_sizes": batch_sizes_for_args(args, validate_topology=False),
        "lr_clock_windows": {k: list(v) for k, v in LR_CLOCK_WINDOWS.items()},
        "learning_rate_schedule": {"type": "constant", "generator": 5e-5,
                                   "discriminator": 5e-5, "warmup_steps": 0},
        "recipe": copy.deepcopy(recipe), "sar_dual_kd": kd_contract(args),
        "ab_gan": {"discriminator": "pixrestore_dino_multilayer", "condition": None,
                   "input": "eo_only", "real_source": "clean_eo"},
        "pit_config": pit_config_from_args(args),
        "ema_phase_transition": EMA_PHASE_TRANSITION,
        "ema_policy": {"name": EMA_POLICY, "start_steps": dict(EMA_START_STEPS),
                       "before_stage3": "no_shadow_raw_validation",
                       "initialization": "current_raw_before_first_gan_update"},
        "ema_decay": getattr(args, "ema_decay", .999),
    }
    sare = config_from_args(args)
    if sare is not None:
        result["sar_speckle"] = sare
    skip = pixel_skip_config_from_args(args)
    if skip is not None:
        result["sar_pixel_skip"] = skip
    cdiff = pit_cdiff_config_from_args(args)
    if cdiff is not None:
        result["pit_cdiff_rf"] = cdiff
    joint_eo = joint_eo_config_from_args(args)
    if joint_eo is not None:
        result["main_joint_eo"] = joint_eo
    if getattr(args, "spacenet6_space_set", False):
        from reflow_spacenet6_protocol import LFA_END, appearance_for_profile, space_batch_contract
        result["spacenet6_appearance"] = dict(appearance_for_profile(getattr(args, "spacenet6_qxs_profile", False)))
        if getattr(args, "spacenet6_effective_batch", 16) == 64:
            result["spacenet6_batch"] = copy.deepcopy(space_batch_contract(
                64, args.train_feeder, getattr(args, "spacenet6_microbatch", None),
                getattr(args, "spacenet6_qxs_profile", False)))
        result["boundaries"][-1] = LFA_END
        result["phase_limits"]["full"][1] = LFA_END
    if getattr(args, "ept_appearance_power2", False):
        result["ept_appearance_power2"] = {
            "fork_step": 20000, "pixelgen_time_gamma": args.pixelgen_time_gamma,
            "generator_gan_time_gamma": args.ept_gan_time_gamma, "epsilon": args.perceptual_time_eps,
            "discriminator_time_gamma": 0., "clean_t_min": args.pixelgen_t_min,
        }
    return result


def build_contract(args):
    from reflow_final_train import RECIPE_KEYS
    recipe = {key: copy.deepcopy(getattr(args, key, None)) for key in RECIPE_KEYS}
    return make_contract(args, recipe)


def validate_checkpoint(path, args, *, transition=False):
    import json
    path = Path(path)
    return validate_source(json.loads((path / "reflow_pixel_model_config.json").read_text()),
                           json.loads((path / "training_state.json").read_text()),
                           build_contract(args), phase=args.final_phase, transition=transition,
                           allow_baseline_source=getattr(args, "sar_speckle_allow_baseline_source", False),
                           allow_cdiff_loss_transition=getattr(args, "pit_cdiff_allow_loss_transition", False),
                           allow_ept_power2_fork=getattr(args, "ept_allow_power2_fork", False))


def _cdiff_loss_transition_view(metadata, state, contract, *, phase, transition):
    """Validate an exact B100000 v1 -> v2 fork without changing source files.

    Only the loss descriptor may differ. All parameter/state loading remains
    the ordinary native resume, and every other recipe field is still checked.
    """
    from reflow_pit_cdiff import PIT_CDIFF_RF_BETA1_VARIANT, pit_cdiff_rf_config
    old = pit_cdiff_rf_config()
    new = pit_cdiff_rf_config(variant=PIT_CDIFF_RF_BETA1_VARIANT)
    if (transition or phase != "sar" or metadata.get("final_phase") != "sar"
            or type(state.get("global_step")) is not int or state["global_step"] != 100000
            or contract.get("pit_cdiff_rf") != new):
        raise ValueError("PiT C-Diff loss transition requires native SAR100000 v1 -> beta1/full-scale v2")
    recorded = (metadata.get("pit_cdiff_rf"),
                metadata.get("reflow_backbone_config", {}).get("pit_cdiff_rf_config"),
                metadata.get(MARKER, {}).get("pit_cdiff_rf"))
    if any(value != old for value in recorded):
        raise ValueError("PiT C-Diff loss transition requires the exact original v1 loss in every source record")
    source_contract = copy.deepcopy(contract)
    source_contract["pit_cdiff_rf"] = old
    for key in (MARKER, "final_curriculum", "training_recipe"):
        if key in metadata and metadata[key] != source_contract:
            raise ValueError("PiT C-Diff loss transition may change only the loss variant, not another recipe field")
    result = copy.deepcopy(metadata)
    result["pit_cdiff_rf"] = copy.deepcopy(new)
    result["reflow_backbone_config"]["pit_cdiff_rf_config"] = copy.deepcopy(new)
    for key in (MARKER, "final_curriculum", "training_recipe"):
        if key in result:
            result[key]["pit_cdiff_rf"] = copy.deepcopy(new)
    result["pit_cdiff_loss_transition"] = {
        "policy": "native_B100000_v1_to_beta1_full_v2_preserve_training_state",
        "source_variant": old["variant"], "target_variant": new["variant"],
        "global_step": 100000,
    }
    return result


def validate_source(metadata, state, contract, *, phase, transition=False, allow_baseline_source=False,
                    allow_cdiff_loss_transition=False, allow_ept_power2_fork=False):
    from reflow_main150k_sare_state import baseline_contract, enabled_kd_contract, validate_metadata
    from reflow_main150k_joint_eo import validate_source_policy, source_contract
    if type(allow_cdiff_loss_transition) is not bool:
        raise TypeError("allow_cdiff_loss_transition must be a boolean")
    if allow_cdiff_loss_transition:
        metadata = _cdiff_loss_transition_view(metadata, state, contract, phase=phase, transition=transition)
    if type(allow_ept_power2_fork) is not bool:
        raise TypeError("allow_ept_power2_fork must be boolean")
    power2 = "ept_appearance_power2" in contract
    if allow_ept_power2_fork:
        if (not power2 or phase != "eo" or transition or metadata.get("final_phase") != "eo"
                or type(state.get("global_step")) is not int or state["global_step"] != 20000):
            raise ValueError("An explicit power-2 fork requires the native baseline EO20000 checkpoint")
        # Validate the unmodified source as its exact original recipe, then use
        # the destination contract for every checkpoint written by this run.
        contract = copy.deepcopy(contract)
        contract.pop("ept_appearance_power2")
        contract["recipe"]["pixelgen_time_gamma"] = 1.
    if power2:
        step = state.get("global_step")
        if phase != "eo" or transition or type(step) is not int or step < 20000:
            raise ValueError("Power-2 appearance requires a native EO checkpoint at or after 20000")
        if any(metadata.get(key) != contract for key in
               (MARKER, "training_recipe", "final_curriculum")):
            raise ValueError("Power-2 EPT source differs from the expected checkpoint contract")
        source_path = metadata.get("stage_initialization_checkpoint")
        if allow_ept_power2_fork and source_path is not None:
            raise ValueError("The baseline EO20000 fork source must be the original EPT run")
        if not allow_ept_power2_fork and (not isinstance(source_path, str) or not Path(source_path).is_absolute()):
            raise ValueError("A native power-2 resume requires its recorded EO20000 source path")
    joint_eo = contract.get("main_joint_eo")
    validate_source_policy(metadata, joint_eo, transition=transition)
    expected_phase = "eo" if transition else phase
    expected_sare = contract.get("sar_speckle")
    source_sare = metadata.get(MARKER, {}).get("sar_speckle")
    branching = (allow_baseline_source and expected_sare is not None and source_sare is None
                 and expected_phase == "eo" and metadata.get("final_phase") == "eo")
    expected_skip = contract.get("sar_pixel_skip")
    recorded_skip = metadata.get("sar_pixel_skip")
    backbone_skip = metadata.get("reflow_backbone_config", {}).get("sar_pixel_skip_config")
    source_skip = metadata.get(MARKER, {}).get("sar_pixel_skip")
    if transition and expected_skip is not None:
        if not branching or any(value is not None for value in (recorded_skip, backbone_skip, source_skip)):
            raise ValueError("A new SAR pixel skip requires an explicit baseline A60000 transition")
    elif any(value != expected_skip for value in (recorded_skip, backbone_skip, source_skip)):
        raise ValueError("Checkpoint SAR pixel skip architecture/contract differs")
    expected_cdiff = contract.get("pit_cdiff_rf")
    recorded_cdiff = (metadata.get("pit_cdiff_rf"),
                      metadata.get("reflow_backbone_config", {}).get("pit_cdiff_rf_config"),
                      metadata.get(MARKER, {}).get("pit_cdiff_rf"))
    if transition and expected_cdiff is not None:
        if (phase != "sar" or metadata.get("final_phase") != "eo"
                or any(value is not None for value in recorded_cdiff)):
            raise ValueError("A new PiT C-Diff RF head requires an explicit baseline A60000 transition")
    elif any(value != expected_cdiff for value in recorded_cdiff):
        raise ValueError("Checkpoint PiT C-Diff RF architecture/contract differs")
    validate_metadata(metadata, None if branching else expected_sare)
    if branching:
        contract = baseline_contract(contract)
        if transition:
            contract.pop("sar_pixel_skip", None)
    elif transition:
        # KD has not run in A. Only the explicit A60000 -> B conversion may
        # replace its recorded future KD recipe with the dedicated off arm.
        # Native B resumes must retain their exact enabled/disabled contract.
        contract = enabled_kd_contract(contract)
    if transition and expected_cdiff is not None:
        contract = copy.deepcopy(contract)
        contract.pop("pit_cdiff_rf", None)
    if transition and joint_eo is not None:
        contract = source_contract(contract)
    compatible = metadata.get(MARKER) == contract
    if not transition:
        compatible = compatible or is_legacy_pre_gan(metadata, state, contract, phase=phase)
    if not compatible or metadata.get("final_phase") != expected_phase:
        raise ValueError("Require the exact native DINOv3-SAT main150k curriculum and phase")
    step = state.get("global_step")
    low, high = PHASE_LIMITS[expected_phase]
    if type(step) is not int or not low <= step <= high:
        raise ValueError("Checkpoint step lies outside its native curriculum phase")
    if transition and (phase != "sar" or step != 60000):
        raise ValueError("SAR conversion requires the completed native EO60000 checkpoint")
    validate_ema_state(metadata, state)
    return metadata


def is_legacy_pre_gan(metadata, state, contract, *, phase):
    """Allow only the early from-step-zero EMA policy to be corrected in place.

    Raw parameters, optimizer, RNG and all numerical training settings must
    match. EMA was an inference-only shadow, so discarding that early history
    does not alter the already completed generator updates.
    """
    step = state.get("global_step")
    if (phase not in EMA_START_STEPS or metadata.get("final_phase") != phase
            or type(step) is not int
            or not PHASE_LIMITS[phase][0] <= step < EMA_START_STEPS[phase]):
        return False
    old = metadata.get(MARKER)
    if not isinstance(old, dict) or "ema_policy" in old or "ema_policy" in metadata:
        return False
    expected = copy.deepcopy(contract)
    expected.pop("ema_policy", None)
    expected["ema_phase_transition"] = "preserve_raw_optimizer_reset_ema_for_new_topology"
    old = copy.deepcopy(old)
    # eval_weights historically lived outside RECIPE_KEYS; tolerate its
    # explicit spelling only when it records the same intended correction.
    if old.get("recipe", {}).get("eval_weights") == "ema":
        old["recipe"].pop("eval_weights")
    if expected.get("recipe", {}).get("eval_weights") == "auto":
        expected["recipe"].pop("eval_weights")
    return old == expected


def validate_ema_state(metadata, state):
    """Validate the checkpoint's scheduled EMA metadata without loading tensors.

    Boundary snapshots (40k/100k) precede the first GAN update and contain no
    EMA. Legacy early checkpoints are readable only for the explicit raw-state
    correction; validate_source additionally checks the complete recipe.
    """
    phase, step = metadata.get("final_phase"), state.get("global_step")
    if phase not in EMA_START_STEPS or type(step) is not int:
        raise ValueError("EMA policy requires an EO/SAR checkpoint and integer global_step")
    start = EMA_START_STEPS[phase]
    low, high = PHASE_LIMITS[phase]
    if not low <= step <= high:
        raise ValueError("EMA checkpoint step lies outside its native phase")
    if metadata.get("weights_variant", "raw") != "raw":
        raise ValueError("Full resume requires raw model weights paired with optimizer state")
    native = metadata.get("ema_policy") == EMA_POLICY
    if not native:
        if (metadata.get("ema_policy") is not None
                or metadata.get(MARKER, {}).get("ema_policy") is not None
                or not step < start or not metadata.get("ema_enabled", False)
                or metadata.get("ema_decay") != .999):
            raise ValueError("Legacy EMA history is correctable only before the first GAN stage")
        return {"enabled": False, "pending": True, "legacy": True, "start": start}
    enabled = step > start
    expected = {"ema_enabled": enabled, "ema_pending": not enabled,
                "ema_scheduled_start_step": start, "ema_decay": .999,
                "ema_start_step": start if enabled else None,
                "ema_validation_weights": "ema" if enabled else "raw"}
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"Scheduled EMA metadata differs at step {step}: {key}")
    updates = metadata.get("ema_num_updates")
    if type(updates) is not int or not 0 <= updates <= max(0, step - start):
        raise ValueError("Scheduled EMA update history exceeds completed GAN updates")
    return {"enabled": enabled, "pending": not enabled, "legacy": False, "start": start}
