"""Independent 60k EO / 60k SAR curriculum; legacy runs keep their own clocks."""
from __future__ import annotations

import copy
from bisect import bisect_right

from reflow_main150k_batch import (
    batch_sizes_for_args, SAR2OPT_MATCHED_BATCH64_KEY,
    sar2opt_matched_batch64_enabled, sar2opt_matched_batch64_policy,
    sar2opt_matched_batch64_from_contract, validate_sar2opt_matched_batch64_state,
)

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
EO_STREAM_TRAINING_KEY = "sar_eo_stream_training"
SPA_TIMESTEP_ABLATION_KEY = "spa_timestep_ablation"
SPA_BOTH_OFF_SETTINGS = {"pixelgen_time_gamma": 0., "pixelgen_t_min": 0., "patchgan_clean_t_min": 0.}


def eo_checkpointing_options(args):
    """Historical Phase-B recomputation of the trainable EO tower only."""
    enabled = getattr(args, "main_eo_gradient_checkpointing", False)
    start = getattr(args, "main_eo_gradient_checkpointing_start_step", None)
    if type(enabled) is not bool:
        raise ValueError("main_eo_gradient_checkpointing must be a boolean")
    if not enabled:
        if start is not None:
            raise ValueError("EO checkpoint start requires EO gradient checkpointing")
        return {}
    if (args.final_phase != "sar" or not getattr(args, "main_train_eo_stream", False)
            or getattr(args, "main_dual_stream_gradient_checkpointing", False)):
        raise ValueError("EO-only checkpointing requires joint EO training in Phase B with dual-block checkpointing off")
    if start is not None and (type(start) is not int or not 60000 <= start < 120000):
        raise ValueError("EO gradient checkpointing start step must be in 60000..119999")
    return {"main_eo_gradient_checkpointing": True, "main_eo_gradient_checkpointing_start_step": start}


def eo_stream_training_policy(args):
    """Opt-in Phase-B joint EO adaptation; old frozen recipes stay identical."""
    enabled = getattr(args, "main_train_eo_stream", False)
    if type(enabled) is not bool:
        raise ValueError("main_train_eo_stream must be a boolean")
    if not enabled:
        return None
    if getattr(args, "final_phase", None) != "sar":
        raise ValueError("Joint EO stream training is supported only in Phase B")
    return {
        "version": 1, "phase": "sar", "train_eo": True, "freeze_eo": False,
        "components": ["opt_patch_embed", "transformer.double_stream[*].eo"],
        "learning_rate_scale": 1.0, "learning_rate": 5e-5,
        "source": "native_EO60000_raw", "optimizer_state": "preserve_source_by_parameter_name",
        "teacher": "unchanged_frozen_EO60000_EMA",
    }


def stage_at(completed_steps, *, spa_timestep_ablation="canonical"):
    if type(completed_steps) is not int or not 0 <= completed_steps <= 150000:
        raise ValueError("completed_steps must be an integer in [0,150000]")
    index = min(bisect_right(BOUNDARIES, completed_steps) - 1, 6)
    phase = "eo" if index < 3 else "sar" if index < 6 else "full"
    both_off = spa_timestep_ablation == "both-off" and 60000 <= completed_steps <= 120000
    return dict(index=index, name=STAGE_NAMES[index], phase=phase,
                start=BOUNDARIES[index], end=BOUNDARIES[index + 1],
                sampling="logit_normal" if index in (0, 3) else "uniform",
                perceptual=index not in (0, 3), gan=index in (2, 5, 6),
                pixelgen_start=20000 if phase == "eo" else 80000,
                gan_start=40000 if phase == "eo" else 100000,
                clean_t_min=0. if both_off else .3,
                zero_probability=0., inference_steps=4 if index < 6 else 2)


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
    if sar2opt_matched_batch64_enabled(args):
        result[SAR2OPT_MATCHED_BATCH64_KEY] = sar2opt_matched_batch64_policy()
    eo_policy = eo_stream_training_policy(args)
    if eo_policy is not None:
        result[EO_STREAM_TRAINING_KEY] = eo_policy
    if getattr(args, "main_spa_timestep_ablation", "canonical") == "both-off":
        result[SPA_TIMESTEP_ABLATION_KEY] = {"mode": "both-off", **SPA_BOTH_OFF_SETTINGS}
    if getattr(args, "main_dual_stream_gradient_checkpointing", False):
        result["dual_stream_gradient_checkpointing"] = True
        start = getattr(args, "main_dual_stream_checkpoint_start_step", None)
        if start is not None:
            result["dual_stream_checkpoint_start_step"] = start
    result.update(eo_checkpointing_options(args))
    return result


def build_contract(args):
    from reflow_final_train import RECIPE_KEYS
    recipe = {key: copy.deepcopy(getattr(args, key, None)) for key in RECIPE_KEYS}
    return make_contract(args, recipe)


def validate_checkpoint(path, args, *, transition=False):
    import json
    from pathlib import Path
    path = Path(path)
    return validate_source(json.loads((path / "reflow_pixel_model_config.json").read_text()),
                           json.loads((path / "training_state.json").read_text()),
                           build_contract(args), phase=args.final_phase, transition=transition,
                           allow_baseline_source=getattr(args, "sar_speckle_allow_baseline_source", False),
                           checkpoint_path=path)


def _validate_ept_ablation_transition(checkpoint_path, metadata, state, target):
    from reflow_qxs_ept_timestep_ablation_train import (
        MARKER as EPT_MARKER, _normalized_recipe, validate_native_checkpoint,
    )
    if checkpoint_path is None:
        raise ValueError("EPT Phase-B conversion requires its complete checkpoint directory")
    saved, cursor = validate_native_checkpoint(checkpoint_path, for_resume=True)
    if saved != metadata or cursor != state or cursor["global_step"] != 60000 or not saved["ema_enabled"]:
        raise ValueError("Require the completed weighting-off EPT60000 with raw student and EMA teacher weights")
    ept = saved[EPT_MARKER]
    recipe = {k: ept["recipe"].get(k) for k in target["recipe"]}
    if (_normalized_recipe(recipe) != _normalized_recipe(target["recipe"])
            or ept["pit_config"] != target["pit_config"]
            or saved.get("ept_gan_threshold") != .3
            or ept.get("timestep_threshold") != {"perceptual": .3, "gan": .3, "comparison": "greater_equal"}
            or ept["recipe"].get("patchgan_clean_t_min") != .3
            or saved.get("perceptual_time_weighting") != "none"):
        raise ValueError("EPT60000 source PiT, timestep settings or shared training recipe differs")
    return saved


def validate_source(metadata, state, contract, *, phase, transition=False, allow_baseline_source=False,
                    checkpoint_path=None):
    from reflow_main150k_sare_state import baseline_contract, enabled_kd_contract, validate_metadata
    expected_phase = "eo" if transition else phase
    if SPA_TIMESTEP_ABLATION_KEY in contract:
        if phase != "sar" or contract[SPA_TIMESTEP_ABLATION_KEY] != {"mode": "both-off", **SPA_BOTH_OFF_SETTINGS}:
            raise ValueError("The both-off timestep ablation requires its Phase-B recipe")
        if transition:
            if "qxs_ept_tw_off_thr03" in metadata:
                return _validate_ept_ablation_transition(checkpoint_path, metadata, state, contract)
            # Phase A was trained with the canonical weighting and threshold.
            # Compare the source's immutable recipe before the Phase-B change.
            contract = copy.deepcopy(contract)
            contract.pop(SPA_TIMESTEP_ABLATION_KEY)
            contract["recipe"]["pixelgen_time_gamma"] = 1.
        elif (any(metadata.get(k) != v for k, v in SPA_BOTH_OFF_SETTINGS.items())
              or metadata.get("pixelgen_vapa_weighting") is not False
              or metadata.get("perceptual_time_weighting") != "none"
              or metadata.get("patchgan_clean_selection_probability") != 1.):
            raise ValueError("Native both-off resume requires all timesteps at unit weight")
    if contract.get("dual_stream_gradient_checkpointing"):
        if phase != "sar":
            raise ValueError("Dual-stream checkpointing is restricted to Phase B")
        if transition:
            contract = copy.deepcopy(contract)
            contract.pop("dual_stream_gradient_checkpointing")
            contract.pop("dual_stream_checkpoint_start_step", None)
        elif metadata.get("dual_stream_gradient_checkpointing") is not True:
            raise ValueError("Native resume must retain dual-stream gradient checkpointing")
        elif metadata.get("dual_stream_checkpoint_start_step") != contract.get("dual_stream_checkpoint_start_step"):
            raise ValueError("Native resume must retain the dual-stream checkpoint start step")
    if contract.get("main_eo_gradient_checkpointing"):
        start_key = "main_eo_gradient_checkpointing_start_step"
        if transition:
            contract = copy.deepcopy(contract)
            contract.pop("main_eo_gradient_checkpointing")
            contract.pop(start_key)
        elif (metadata.get("main_eo_gradient_checkpointing") is not True
              or metadata.get(start_key) != contract[start_key]
              or metadata.get("dual_stream_gradient_checkpointing")):
            raise ValueError("Native resume must retain the EO-only gradient checkpointing mode and start step")
    elif not transition and metadata.get("main_eo_gradient_checkpointing"):
        raise ValueError("Native resume must retain EO-only gradient checkpointing")
    eo_policy = contract.get(EO_STREAM_TRAINING_KEY)
    if eo_policy is not None:
        from types import SimpleNamespace
        expected_policy = eo_stream_training_policy(SimpleNamespace(main_train_eo_stream=True, final_phase=phase))
        if eo_policy != expected_policy:
            raise ValueError("Joint EO stream training policy differs from same-LR Phase B")
        if transition:
            if metadata.get(MARKER, {}).get(EO_STREAM_TRAINING_KEY) is not None:
                raise ValueError("Joint EO training must branch the original EO60000 source")
            contract = copy.deepcopy(contract)
            contract.pop(EO_STREAM_TRAINING_KEY)
        else:
            backbone = metadata.get("reflow_backbone_config", {})
            if (metadata.get(EO_STREAM_TRAINING_KEY) != eo_policy
                    or metadata.get("freeze_eo_branch") is not False
                    or backbone.get("train_eo") is not True
                    or backbone.get("freeze_eo", False) is not False
                    or backbone.get("eo_learning_rate_scale") != 1.0):
                raise ValueError("Native resume must retain trainable EO stream at the same learning rate")
    matched64 = sar2opt_matched_batch64_from_contract(contract)
    if matched64:
        if phase != "sar":
            raise ValueError("SAR2Opt matched batch64 is a Phase-B-only experiment")
        validate_sar2opt_matched_batch64_state(state, source=transition)
        if transition:
            if (metadata.get("final_phase") != "eo" or state.get("global_step") != 60000
                    or SAR2OPT_MATCHED_BATCH64_KEY in metadata.get(MARKER, {})):
                raise ValueError("Matched batch64 may branch only the original SAR2Opt EO60000")
            contract = copy.deepcopy(contract)
            contract.pop(SAR2OPT_MATCHED_BATCH64_KEY)
    expected_sare = contract.get("sar_speckle")
    source_sare = metadata.get(MARKER, {}).get("sar_speckle")
    branching = (allow_baseline_source and expected_sare is not None and source_sare is None
                 and expected_phase == "eo" and metadata.get("final_phase") == "eo")
    expected_skip = contract.get("sar_pixel_skip")
    recorded_skip = metadata.get("sar_pixel_skip")
    backbone_skip = metadata.get("reflow_backbone_config", {}).get("sar_pixel_skip_config")
    source_skip = metadata.get(MARKER, {}).get("sar_pixel_skip")
    if transition and expected_skip is not None:
        if (phase != "sar" or metadata.get("final_phase") != "eo"
                or (expected_sare is not None and not branching)
                or any(value is not None for value in (recorded_skip, backbone_skip, source_skip))):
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
    elif transition:
        # KD has not run in A. Only the explicit A60000 -> B conversion may
        # replace its recorded future KD recipe with the dedicated off arm.
        # Native B resumes must retain their exact enabled/disabled contract.
        contract = enabled_kd_contract(contract)
    if transition:
        # These scratch Phase-B modules are absent from the canonical EO donor,
        # regardless of the student's SAR augmentation policy.
        contract.pop("sar_pixel_skip", None)
        contract.pop("pit_cdiff_rf", None)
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
