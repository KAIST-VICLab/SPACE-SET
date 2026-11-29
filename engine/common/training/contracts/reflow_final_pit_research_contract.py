"""Versioned, opt-in Muon / long-skip / SARATR experiments on the PiT curriculum."""
from __future__ import annotations

import copy
import math

from reflow_final_pit_contract import build_pit_contract, compatible_pit_contract

RESEARCH_KEY = "pit_research"
RESEARCH_OPTIONS = (
    "generator_optimizer", "muon_lr_scale", "muon_momentum", "muon_ns_steps",
    "long_skip", "long_skip_layout", "sar_repa", "sar_repa_block", "sar_repa_weight", "sar_repa_warmup_steps",
    "saratr_repo_path", "saratr_checkpoint", "saratr_checkpoint_sha256", "saratr_microbatch_size",
    "saratr_variant", "saratr_feature_mode",
    "sar_repa_teacher", "sarmae_repa_checkpoint", "sarmae_repa_checkpoint_sha256",
    "sarmae_repa_microbatch_size", "eo_train_sar", "sar_repa_start_step",
    "sar_train_eo", "sar_freeze_eo", "sar_eo_lr_scale", "repa_decoupling", "repa_decoupling_weight",
    "repa_decoupling_warmup_steps", "repa_decoupling_max_tokens",
    "sar_eo_relation", "sar_eo_relation_weight",
)

EO_OPTIMIZATION_DEFAULTS = {
    "train_sar": False, "scope": "eo_sar_input_projection_and_dual_towers",
}

JOINT_OPTIMIZATION_DEFAULTS = {
    "enabled": False, "freeze_eo": False, "eo_lr_scale": .1,
    "scope": "sar_and_full_eo_input_and_dual_towers",
    "full_phase": "preserve_joint_eo_lr_scale",
}
REPA_DECOUPLING_DEFAULTS = {
    "enabled": False, "weight": .01, "warmup_steps": 1000, "max_tokens": 256,
    "loss": "token_l2_spatial_centered_linear_cka_fixed_batch_mean",
    "inputs": "separate_eo_sar_projector_outputs",
    "sampling": "shared_evenly_spaced_spatial_tokens",
    "cfg_keep_mask": True, "start_step": 60000, "end_step": 150000,
}


SAR_EO_RELATION_DEFAULTS = {
    "enabled": False, "weight": .5,
    "loss": "token_l2_cosine_gram_offdiagonal_mse_fixed_batch_mean",
    "inputs": "pre_joint_sar_adapter_vs_frozen_clean_gt_eo_adapter",
    "sampling": "all_spatial_tokens", "projector": "none",
    "teacher_stop_gradient": True, "cfg_keep_mask": True,
    "timestep_weighting": "none", "warmup_steps": 0,
    "start_step": 60000, "end_step": 150000,
}


def research_config_from_args(args):
    teacher = getattr(args, "sar_repa_teacher", "saratr")
    if teacher not in ("saratr", "sarmae"):
        raise ValueError("sar_repa_teacher must be saratr or sarmae")
    saratr_variant = getattr(args, "saratr_variant", "base")
    if saratr_variant not in ("base", "large"):
        raise ValueError("saratr_variant must be base or large")
    feature_mode = getattr(args, "saratr_feature_mode", "encoder")
    if feature_mode not in ("encoder", "decoder_content_sum"):
        raise ValueError("saratr_feature_mode must be encoder or decoder_content_sum")
    if teacher != "saratr" and feature_mode != "encoder":
        raise ValueError("saratr_feature_mode=decoder_content_sum requires sar_repa_teacher=saratr")
    if getattr(args, "sar_train_eo", False) and getattr(args, "sar_freeze_eo", False):
        raise ValueError("sar_train_eo and sar_freeze_eo are mutually exclusive")
    optimizer = getattr(args, "generator_optimizer", "adamw")
    if optimizer not in ("adamw", "muon"):
        raise ValueError("generator_optimizer must be adamw or muon")
    for key in ("long_skip", "sar_repa", "eo_train_sar", "sar_train_eo", "sar_freeze_eo", "repa_decoupling", "sar_eo_relation"):
        if type(getattr(args, key, False)) is not bool:
            raise ValueError(f"{key} must be true or false")
    sar_start = getattr(args, "sar_repa_start_step", 60000)
    if type(sar_start) is not int or sar_start not in (0, 60000):
        raise ValueError("sar_repa_start_step must be 0 or 60000")
    if (sar_start == 0 and getattr(args, "sar_repa", False)
            and not getattr(args, "eo_train_sar", False)):
        raise ValueError("SAR REPA from step0 requires eo_train_sar=true")
    skip_layout = getattr(args, "long_skip_layout", "paired_midpoint")
    if skip_layout not in ("paired_midpoint", "tail_mirror"):
        raise ValueError("long_skip_layout must be paired_midpoint or tail_mirror")
    for key, default, allow_zero in (("muon_ns_steps", 5, False), ("sar_repa_block", 4, False),
                                      ("sar_repa_warmup_steps", 1000, True),
                                      ("saratr_microbatch_size", 1, False),
                                      ("sarmae_repa_microbatch_size", 1, False),
                                      ("repa_decoupling_warmup_steps", 1000, True),
                                      ("repa_decoupling_max_tokens", 256, False)):
        value = getattr(args, key, default)
        if type(value) is not int or value < (0 if allow_zero else 1):
            raise ValueError(f"{key} must be a {'nonnegative' if allow_zero else 'positive'} integer")
    for key, default in (("muon_lr_scale", 1.), ("muon_momentum", .95), ("sar_repa_weight", .1),
                         ("sar_eo_lr_scale", .1), ("repa_decoupling_weight", .01),
                         ("sar_eo_relation_weight", .5)):
        value = getattr(args, key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if getattr(args, "muon_ns_steps", 5) >= 100:
        raise ValueError("muon_ns_steps must be in [1, 99]")
    if getattr(args, "muon_momentum", .95) >= 1:
        raise ValueError("muon_momentum must be less than one")
    if getattr(args, "sar_repa_block", 4) > 8:
        raise ValueError("sar_repa_block must select one of the eight dual-stream blocks")
    if getattr(args, "repa_decoupling_max_tokens", 256) < 2:
        raise ValueError("repa_decoupling_max_tokens must be at least two")
    if getattr(args, "repa_decoupling", False):
        if not getattr(args, "sar_repa", False):
            raise ValueError("repa_decoupling requires active SAR REPA")
        eo_weight = getattr(args, "repa_loss_weight", 0.)
        if (isinstance(eo_weight, bool) or not isinstance(eo_weight, (int, float))
                or not math.isfinite(eo_weight) or eo_weight <= 0):
            raise ValueError("repa_decoupling requires positive native EO REPA weight")
        if getattr(args, "repa_mode", "repa") != "repa":
            raise ValueError("repa_decoupling requires native EO REPA, not iREPA")
    if getattr(args, "sar_eo_relation", False):
        if getattr(args, "final_phase", None) not in ("sar", "full"):
            raise ValueError("sar_eo_relation requires the SAR or full conversion phase")
        if not getattr(args, "sar_freeze_eo", False) or getattr(args, "sar_train_eo", False):
            raise ValueError("sar_eo_relation requires sar_freeze_eo=true and sar_train_eo=false")
        if getattr(args, "sar_repa", False) or getattr(args, "repa_decoupling", False):
            raise ValueError("sar_eo_relation requires sar_repa=false and repa_decoupling=false")
    result = {
        "version": 1,
        "sar_eo_relation": {**SAR_EO_RELATION_DEFAULTS,
                            "enabled": getattr(args, "sar_eo_relation", False),
                            "weight": float(getattr(args, "sar_eo_relation_weight", .5))},
        "eo_optimization": {**EO_OPTIMIZATION_DEFAULTS,
                            "train_sar": getattr(args, "eo_train_sar", False)},
        "joint_optimization": {**JOINT_OPTIMIZATION_DEFAULTS,
                               "enabled": getattr(args, "sar_train_eo", False),
                               "freeze_eo": getattr(args, "sar_freeze_eo", False),
                               "full_phase": ("preserve_eo_freeze" if getattr(args, "sar_freeze_eo", False)
                                              else JOINT_OPTIMIZATION_DEFAULTS["full_phase"]),
                               "eo_lr_scale": float(getattr(args, "sar_eo_lr_scale", .1))},
        "repa_decoupling": {**REPA_DECOUPLING_DEFAULTS,
                            "start_step": sar_start,
                            "enabled": getattr(args, "repa_decoupling", False),
                            "weight": float(getattr(args, "repa_decoupling_weight", .01)),
                            "warmup_steps": getattr(args, "repa_decoupling_warmup_steps", 1000),
                            "max_tokens": getattr(args, "repa_decoupling_max_tokens", 256)},
        "optimizer": {"name": optimizer, "muon_lr_scale": float(getattr(args, "muon_lr_scale", 1.)),
                      "momentum": float(getattr(args, "muon_momentum", .95)),
                      "ns_steps": getattr(args, "muon_ns_steps", 5),
                      "scaling": "match_rms_adamw_0.2_sqrt_max_dimension",
                      "selection": "hidden_linear_allowlist_v1", "other_parameters": "adamw",
                      "discriminator": "adamw"},
        "long_skip": {"enabled": getattr(args, "long_skip", False),
                      "routing": ("dual_outputs_to_reversed_single_pair_midpoints"
                                  if getattr(args, "long_skip", False) and skip_layout == "paired_midpoint"
                                  else "dual_outputs_to_mirrored_last_single_inputs"),
                      "fusion": "separate_eo_sar_concat_linear",
                      "initialization": "identity_current_zero_skip"},
        "sar_repa": {"enabled": getattr(args, "sar_repa", False),
                     "feature_mode": feature_mode if teacher == "saratr" else "encoder_last",
                     "block": getattr(args, "sar_repa_block", 4),
                     "dim": 1024 if teacher == "sarmae" else {"base": 512, "large": 768}[saratr_variant],
                     "weight": float(getattr(args, "sar_repa_weight", .1)),
                     "start_step": sar_start, "end_step": 150000,
                     "warmup_steps": getattr(args, "sar_repa_warmup_steps", 1000),
                     "microbatch_size": getattr(args, "sarmae_repa_microbatch_size" if teacher == "sarmae"
                                                else "saratr_microbatch_size", 1),
                     "loss": "patch_cosine_fixed_batch_mean_cfg_keep_mask",
                     "teacher": ("SARMAE_ViT_L16_official_last_block" if teacher == "sarmae"
                                 else f"SARATR-X-v2_itpn_{saratr_variant}_jiaquan_simple_1200"),
                     "teacher_training_only": True},
    }
    return result


def resolve_teacher_artifacts(args):
    """Hash local assets for training/preflight without creating any network."""
    if not getattr(args, "sar_repa", False):
        return None
    if getattr(args, "sar_repa_teacher", "saratr") == "sarmae":
        cached = getattr(args, "_sarmae_repa_artifacts", None)
        if cached is None:
            from reflow_sarmae_repa import inspect_sarmae_repa_artifacts
            if not getattr(args, "sarmae_repa_checkpoint", None):
                raise ValueError("SARMAE REPA requires --sarmae-repa-checkpoint (official ViT-L weights)")
            cached = inspect_sarmae_repa_artifacts(
                args.sarmae_repa_checkpoint,
                expected_checkpoint_sha256=getattr(args, "sarmae_repa_checkpoint_sha256", None),
            )
            args._sarmae_repa_artifacts = cached
        return cached
    cached = getattr(args, "_saratr_artifacts", None)
    if cached is None:
        from reflow_saratr import inspect_saratr_artifacts
        if not getattr(args, "saratr_repo_path", None) or not getattr(args, "saratr_checkpoint", None):
            raise ValueError("SAR REPA requires --saratr-repo-path and --saratr-checkpoint. "
                             "Run prepare_saratr_source.py for public code; obtain the official "
                             "pretrained checkpoint separately. Use --sar-repa false for teacher-free ablations.")
        cached = inspect_saratr_artifacts(
            args.saratr_repo_path, args.saratr_checkpoint,
            variant=getattr(args, "saratr_variant", "base"),
            feature_mode=getattr(args, "saratr_feature_mode", "encoder"),
            expected_checkpoint_sha256=getattr(args, "saratr_checkpoint_sha256", None),
        )
        args._saratr_artifacts = cached
    variant = getattr(args, "saratr_variant", "base")
    if (cached.get("feature_dim") != {"base": 512, "large": 768}[variant]
            or cached.get("model_id") != f"saratr_x_v2_itpn_{variant}_jiaquan_simple"):
        raise ValueError("SARATR artifact variant differs from the configured encoder/projector")
    from reflow_saratr import _base_metadata
    expected_path = _base_metadata(variant=variant,
                                  feature_mode=getattr(args, "saratr_feature_mode", "encoder"))["feature_path"]
    if cached.get("feature_path") != expected_path:
        raise ValueError("SARATR artifact feature mode differs from the configured REPA target")
    return cached


def build_research_contract(base_contract, args):
    result = build_pit_contract(base_contract, args)
    result[RESEARCH_KEY] = research_config_from_args(args)
    if result[RESEARCH_KEY]["sar_repa"]["enabled"]:
        if getattr(args, "phase", "train") != "train" and getattr(args, "checkpoint", None):
            # Inference only needs the learned projector/skip architecture and
            # saved provenance, never external SAR teacher files or weights.
            import json
            from pathlib import Path
            metadata = json.loads((Path(args.checkpoint) / "reflow_pixel_model_config.json").read_text())
            result[RESEARCH_KEY]["sar_repa"]["artifacts"] = copy.deepcopy(
                metadata["final_curriculum"][RESEARCH_KEY]["sar_repa"]["artifacts"])
        else:
            if getattr(args, "sar_repa_teacher", "saratr") == "sarmae":
                from reflow_sarmae_repa import sarmae_repa_artifact_contract as artifact_contract
            else:
                from reflow_saratr import saratr_artifact_contract as artifact_contract
            result[RESEARCH_KEY]["sar_repa"]["artifacts"] = artifact_contract(resolve_teacher_artifacts(args))
    return result


def compatible_research_contract(saved, expected, *, phase, global_step, import_eo60k=False):
    if not isinstance(expected, dict) or RESEARCH_KEY not in expected or not isinstance(saved, dict):
        return False
    if import_eo60k:
        if (phase, global_step) != ("eo", 60000):
            return False
        # Explicit experiment fork may change only these opt-in extensions.
        # All data, losses, PiT dimensions and original curriculum remain strict.
        previous_skip = saved.get(RESEARCH_KEY, {}).get("long_skip", {})
        if previous_skip.get("enabled", False) and previous_skip != expected[RESEARCH_KEY]["long_skip"]:
            # Equal tensor shapes do not make learned skips interchangeable:
            # an import cannot remove them or move them to different blocks.
            return False
        saved, expected = copy.deepcopy(saved), copy.deepcopy(expected)
        saved.pop(RESEARCH_KEY, None)
        expected.pop(RESEARCH_KEY, None)
    elif RESEARCH_KEY not in saved:
        return False
    else:
        # Old research checkpoints predate these disabled-by-default extensions.
        # Only missing sections acquire exact disabled defaults. Explicit fields,
        # including inactive weights/scales, remain immutable on native resume.
        saved, expected = copy.deepcopy(saved), copy.deepcopy(expected)
        for contract in (saved, expected):
            research = contract.get(RESEARCH_KEY)
            if not isinstance(research, dict):
                return False
            research.setdefault("eo_optimization", copy.deepcopy(EO_OPTIMIZATION_DEFAULTS))
            if not isinstance(research["eo_optimization"], dict):
                return False
            research.setdefault("joint_optimization", copy.deepcopy(JOINT_OPTIMIZATION_DEFAULTS))
            joint = research["joint_optimization"]
            if not isinstance(joint, dict):
                return False
            joint.setdefault("freeze_eo", False)
            sar = research.get("sar_repa")
            if isinstance(sar, dict):
                sar.setdefault("start_step", 60000)
                sar.setdefault("feature_mode", "encoder_last" if str(sar.get("teacher", "")).startswith("SARMAE") else "encoder")
            research.setdefault("repa_decoupling", copy.deepcopy(REPA_DECOUPLING_DEFAULTS))
            research.setdefault("sar_eo_relation", copy.deepcopy(SAR_EO_RELATION_DEFAULTS))
    return compatible_pit_contract(saved, expected, phase=phase, global_step=global_step)
