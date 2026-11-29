"""Launch the additional dataset curricula from their native entry points."""

import os
from pathlib import Path
import subprocess
import sys

from .config import ROOT


STAGES = ("latent", "ept", "spa", "lfa2")
ENTRYPOINTS = {
    "sar2eo": ROOT / "engine/datasets/sareo/sar2eo_pipeline.py",
    "spacenet6": ROOT / "engine/datasets/spacenet6/run.py",
}


def available():
    return tuple(name for name, entry in ENTRYPOINTS.items() if entry.is_file())


def canonical_name(name):
    return "sar2eo" if name == "sareo" else name


def run(args):
    dataset = args.dataset
    if args.run_dir is None:
        runs = args.runs or Path(os.environ.get("SPACESET_RUNS", ROOT / "runs"))
        output = runs / dataset
    else:
        output = args.run_dir
    command = [sys.executable, str(ENTRYPOINTS[dataset])]
    if dataset == "sar2eo":
        mode = {"plan": "--dry-run", "check": "--check", "train": "--run"}[args.action]
        stage = "two-step" if args.stage == "lfa2" else args.stage
        command.extend([mode, "--final-stage", "two-step", "--stage", stage])
        data_option = "--root"
    else:
        command.extend([args.action, "--stage", args.stage])
        data_option = "--data"
    command.extend(["--run-dir", str(output.expanduser().resolve()), "--gpus", args.gpus])
    data = args.data
    if data is None:
        subdir = Path("sar2eo" if dataset == "sar2eo" else "GeoSET/spacenet6")
        if os.environ.get("SPACESET_DATA"):
            data = Path(os.environ["SPACESET_DATA"]) / subdir
        elif dataset == "sar2eo" and os.environ.get("SAR2EO_ROOT"):
            data = Path(os.environ["SAR2EO_ROOT"])
        else:
            data = ROOT / "data" / subdir
            legacy = ROOT / "datasets" / subdir
            if not data.exists() and legacy.is_dir():
                data = legacy
    command.extend([data_option, str(data.expanduser().resolve())])
    if args.resume:
        command.append("--resume")
    env = os.environ.copy()
    for key, path in (("HF_HOME", args.hf_home), ("TORCH_HOME", args.torch_home)):
        value = path or env.get("SPACESET_" + key)
        if value:
            env[key] = str(Path(value).expanduser().resolve())
    return subprocess.run(command, env=env).returncode
