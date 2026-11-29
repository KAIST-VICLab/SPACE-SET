"""Train the SPACE-SET curricula using locally produced checkpoints."""

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from . import dataset_training
from .config import ROOT, locations, render
from .main_recipes import DATASETS, PARENT, STAGES, completed_checkpoint, load_main_recipes
from .runner import prepare_stage


def selected_stages(stage):
    if stage == "all":
        return STAGES
    parent = PARENT[stage]
    return (*selected_stages(parent), stage) if parent else (stage,)


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    additional = dataset_training.available()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list", help="list the available datasets and stages")
    for name, help_text in (
        ("plan", "show stage order and local input/output paths"),
        ("check", "validate inputs before training"),
        ("train", "run the selected training curriculum on two GPUs"),
    ):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("--dataset", type=dataset_training.canonical_name,
                             choices=(*DATASETS, *additional), required=True)
        stages = ("all", *STAGES, "latent") if additional else ("all", *STAGES)
        command.add_argument("--stage", choices=stages, default="all")
        command.add_argument("--data", type=Path, help="dataset root (see README for layout)")
        outputs = command.add_mutually_exclusive_group()
        outputs.add_argument("--runs", type=Path, help="parent of the per-dataset output directories")
        if additional:
            outputs.add_argument("--run-dir", type=Path, help="exact experiment directory for " + ", ".join(additional))
            command.add_argument("--resume", action="store_true", help="resume native training for " + ", ".join(additional))
        command.add_argument("--hf-home", type=Path, help="Hugging Face cache root")
        command.add_argument("--torch-home", type=Path, help="Torch cache root")
        command.add_argument("--gpus", help="two physical GPU indices, for example 0,1")
    args = parser.parse_args(argv)
    if args.action != "list":
        is_additional = args.dataset in additional
        supported = dataset_training.STAGES if is_additional else STAGES
        if args.stage != "all" and args.stage not in supported:
            parser.error(f"{args.dataset} supports --stage all, " + ", ".join(supported))
        if not is_additional and (getattr(args, "run_dir", None) or getattr(args, "resume", False)):
            parser.error(f"{args.dataset} uses --runs and automatically reuses completed stages")
        if is_additional and args.gpus is None:
            args.gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1")
            if args.action != "train" and not args.gpus:
                args.gpus = "0,1"
    if getattr(args, "gpus", None) is not None:
        devices = args.gpus.split(",")
        if len(devices) != 2 or not all(d.isdecimal() for d in devices) or len(set(map(int, devices))) != 2:
            parser.error("--gpus requires two distinct nonnegative indices, e.g. 0,1")
    return args


@contextmanager
def training_lock(output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".train.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another training process is using {output}") from error
        yield


def require_cuda(gpus):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus)
    probe = subprocess.run([sys.executable, "-c",
                            "import torch, sys; sys.exit(0 if torch.cuda.device_count() == 2 else 1)"],
                           env=env)
    if probe.returncode:
        raise ValueError(f"training requires two visible CUDA GPUs (CUDA_VISIBLE_DEVICES={gpus!r})")


def describe(step, settings, stage):
    inputs = render(step["prerequisites"], settings)
    upstream = ", ".join(inputs) if inputs else "upstream pretrained models"
    checkpoint = settings["OUTPUT"] / step["checkpoint"]["path"]
    print(f"{stage}: {upstream} -> {checkpoint}", flush=True)
    return checkpoint


def check_stages(recipes, dataset, stages, settings, gpus):
    with tempfile.TemporaryDirectory(prefix="spaceset-check-") as tmp:
        for stage in stages:
            step = recipes[dataset, stage]
            describe(step, settings, stage)
            parent = PARENT[stage]
            future = False
            if parent:
                source = recipes[dataset, parent]
                future = not (settings["OUTPUT"] / source["checkpoint"]["path"]).exists()
                if not future:
                    completed_checkpoint(source, settings["OUTPUT"], data_root=settings["DATA"])
            runtime = Path(tmp) / stage
            runtime.mkdir()
            prepare_stage(step, runtime, settings, gpus, dry=True, future=future, archive_inputs=False)
            suffix = f"; input will be produced by {parent}" if future else ""
            print(f"OK {dataset}/{stage}{suffix}", flush=True)


def train_stages(recipes, dataset, stages, settings, gpus):
    output = settings["OUTPUT"]
    for name in ("DATA", "HF_HOME", "TORCH_HOME", "REFLOW_MODEL", "DINO_SAT"):
        if output.is_relative_to(settings[name]):
            raise ValueError(f"training output lies inside {name}: {output}")
    checked_cuda = False
    with training_lock(output):
        for stage in stages:
            step = recipes[dataset, stage]
            checkpoint = describe(step, settings, stage)
            if checkpoint.exists():
                completed_checkpoint(step, output, data_root=settings["DATA"])
                print(f"Using completed {dataset}/{stage}", flush=True)
                continue
            work = output / stage
            if work.exists() and any(work.iterdir()):
                raise ValueError(f"unfinished {stage} output in {work}. To restart this stage, "
                                 "move its directory aside and run the same command again.")
            if not checked_cuda:
                require_cuda(gpus)
                checked_cuda = True
            runtimes = output / ".runtime"
            runtimes.mkdir(exist_ok=True)
            runtime = Path(tempfile.mkdtemp(dir=runtimes, prefix=stage + "-"))
            try:
                prepare_stage(step, runtime, settings, gpus, dry=False, future=False, archive_inputs=False)
            finally:
                if not (runtime / "launch.json").exists():
                    shutil.rmtree(runtime)
            completed_checkpoint(step, output, data_root=settings["DATA"])
            print(f"Completed {dataset}/{stage}", flush=True)


def main(argv=None):
    args = parse_args(argv)
    if args.action == "list":
        for dataset in DATASETS:
            for stage in STAGES:
                print(f"{dataset}/{stage}")
        for dataset in dataset_training.available():
            for stage in dataset_training.STAGES:
                print(f"{dataset}/{stage}")
        return 0
    if args.dataset in dataset_training.available():
        return dataset_training.run(args)
    recipes = load_main_recipes()
    overrides = {key: path.expanduser().resolve() for key, path in
                 (("DATA", args.data), ("RUNS", args.runs), ("HF_HOME", args.hf_home),
                  ("TORCH_HOME", args.torch_home)) if path is not None}
    settings = locations(ROOT / "paths.example.json", overrides=overrides)
    settings.pop("PAPER", None)
    settings.pop("CHECKPOINTS", None)
    settings["SPLITS"] = ROOT / "engine" / "ReFlowSET" / "splits"
    settings["OUTPUT"] = (settings["RUNS"] / args.dataset).resolve()
    gpus = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES", "0,1")
    stages = selected_stages(args.stage)
    try:
        if args.action == "plan":
            for stage in stages:
                describe(recipes[args.dataset, stage], settings, stage)
        elif args.action == "check":
            check_stages(recipes, args.dataset, stages, settings, args.gpus)
        else:
            train_stages(recipes, args.dataset, stages, settings, gpus)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Training setup failed: {error}", file=sys.stderr)
        return 1
    return 0
