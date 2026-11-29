"""Main training recipes and their locally produced full-state checkpoints."""

import json
from pathlib import Path

from .config import ROOT


DATASETS = ("qxs", "sar2opt")
STAGES = ("ept", "spa", "lfa1", "lfa2")
_ROW_NAMES = dict(zip(STAGES, ("EPT", "SPA", "LFA_1step", "LFA_2step")))
_END_STEP = {"ept": 60000, "spa": 120000, "lfa1": 130000, "lfa2": 130000}
PARENT = {"ept": None, "spa": "ept", "lfa1": "spa", "lfa2": "spa"}
_LFA_MARKER = {
    ("QXSLAB_SAROPT", "lfa1"): "qxs_ufm_1step_phase_c",
    ("QXSLAB_SAROPT", "lfa2"): "qxs_ufm_2step_phase_c",
    ("SAR2OPT", "lfa1"): "main150k_cdiff_one_step_phase_c",
    ("SAR2OPT", "lfa2"): "main150k_cdiff_phase_c",
}


def _checkpoint(stage):
    return f"{stage}/milestones/checkpoint-{_END_STEP[stage]}"


def export_recipes():
    """Create a main-only catalogue from the recorded training arguments."""
    rows = json.loads((ROOT / "experiments/recipes.json").read_text())["experiments"]
    by_id = {row["id"]: row for row in rows}
    result = []
    for dataset in DATASETS:
        feeder_args = by_id[f"main/{dataset}/SPA"]["argv"]
        for stage in STAGES:
            row = by_id[f"main/{dataset}/{_ROW_NAMES[stage]}"]
            step = {key: row[key] for key in ("id", "dataset", "entrypoint", "lineage", "nproc")}
            args = list(row["argv"])
            args[args.index("--work-dir") + 1] = "${OUTPUT}/" + stage
            # A native EO-to-SAR conversion compares the complete feeder recipe,
            # including the literal paths. All stages use the released split lists.
            for flag in ("--train-feeder-args", "--test-feeder-args"):
                if flag not in args:
                    args.extend([flag, feeder_args[feeder_args.index(flag) + 1]])
                index = args.index(flag) + 1
                args[index] = args[index].replace("${REFLOWSET}/splits/", "${SPLITS}/")
            step["prerequisites"] = []
            if parent := PARENT[stage]:
                source = "${OUTPUT}/" + _checkpoint(parent)
                flags = ("--final-source-checkpoint", "--main-kd-teacher-checkpoint") if stage == "spa" else (
                    "--source-checkpoint", "--teacher-checkpoint", "--resume-from-checkpoint")
                for flag in flags:
                    args[args.index(flag) + 1] = source
                step["prerequisites"] = [source]
            if stage.startswith("lfa"):
                args.extend(["--main-stop-at", str(_END_STEP[stage])])
            step.update(stage=stage, argv=args, checkpoint={"path": _checkpoint(stage), "step": _END_STEP[stage]})
            if any("${PAPER}" in arg or "${CHECKPOINTS}" in arg for arg in args):
                raise ValueError(f"Unexpected external training checkpoint in {row['id']}")
            result.append(step)
    return {"schema_version": 1, "experiments": result}


def load_main_recipes():
    path = ROOT / "experiments/main.json"
    catalogue = json.loads(path.read_text()) if path.exists() else export_recipes()
    return {(row["id"].split("/")[1], row["stage"]): row for row in catalogue["experiments"]}


def completed_checkpoint(step, output, *, data_root=None):
    """Check native milestone files, stage identity, and saved optimizer/EMA progress."""
    stage = step["stage"]
    path = Path(output) / step["checkpoint"]["path"]
    ranks = step["nproc"]
    required = [
        "reflow_pixel_model_config.json", "training_state.json", "ema_state.json",
        "model.safetensors", "model_1.safetensors", "ema.safetensors",
        "optimizer.bin", "optimizer_1.bin", "custom_checkpoint_0.pkl",
        *(f"random_states_{rank}.pkl" for rank in range(ranks)),
    ]
    if stage == "spa" or (stage.startswith("lfa") and step["dataset"] == "QXSLAB_SAROPT"):
        required.extend(f"sare_rng_state_{rank}.pt" for rank in range(ranks))
    for name in required:
        file = path / name
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"Missing full training checkpoint file: {file}")
    state = json.loads((path / "training_state.json").read_text())
    meta = json.loads((path / "reflow_pixel_model_config.json").read_text())
    ema = json.loads((path / "ema_state.json").read_text())
    if not all(isinstance(record, dict) for record in (state, meta, ema)):
        raise ValueError(f"Invalid checkpoint metadata: {path}")
    end_step = step["checkpoint"]["step"]
    phase = {"ept": "eo", "spa": "sar", "lfa1": "full", "lfa2": "full"}[stage]
    feeder = {"QXSLAB_SAROPT": "feeders.feeder.QXSFeeder",
              "SAR2OPT": "feeders.feeder.SAROptFeeder"}[step["dataset"]]
    marker = _LFA_MARKER.get((step["dataset"], stage))
    curriculum = meta.get("main150k_curriculum")
    recipe = curriculum.get("recipe") if isinstance(curriculum, dict) else None
    start = ema.get("start_step")
    updates = ema.get("num_updates")
    args = step["argv"]
    batch = int(args[args.index("--batch-size") + 1])
    accumulation = int(args[args.index("--gradient-accumulation-steps") + 1])
    if (state.get("global_step") != end_step or state.get("num_processes") != ranks
            or state.get("batch_size") != batch or state.get("gradient_accumulation_steps") != accumulation
            or meta.get("final_phase") != phase or meta.get("weights_variant") != "raw"
            or meta.get("checkpoint_scope") == "model_only"
            or not isinstance(recipe, dict) or recipe.get("train_feeder") != feeder
            or (marker and not isinstance(meta.get(marker), dict)) or meta.get("ema_enabled") is not True
            or type(start) is not int or type(updates) is not int or start + updates != end_step
            or start != meta.get("ema_start_step") or updates != meta.get("ema_num_updates")):
        raise ValueError(f"Full checkpoint does not match {step['id']} at step {end_step}: {path}")
    if data_root is not None:
        args = recipe.get("train_feeder_args")
        recorded = args.get("dataroot") if isinstance(args, dict) else None
        expected = (Path(data_root) / step["dataset"]).resolve()
        if not isinstance(recorded, str) or Path(recorded).resolve() != expected:
            raise ValueError(f"{path} was trained on {recorded!r}; requested dataset directory is {expected}")
    return path
