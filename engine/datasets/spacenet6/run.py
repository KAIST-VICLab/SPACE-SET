"""Run the 181 GeoSET256 SpaceNet6 curriculum and its published-protocol evaluation."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO))
from engine.runtime import SAT_REVISION, materialize
from engine.datasets.spacenet6.pixel.geoset_assets import check_eval_assets

SOURCE_REV = "59c965b0bbcdad00ec46cdf871fe998d6c4b30ec"
BASELINE = "reflowset/step_0040000"
# Public name, native name, checkpoint relative to the outer run, updates, per-rank batch, accumulation.
STAGES = {
    "latent": ("reflowset", BASELINE, "0 -> 40000", 32, 1),
    "ept": ("ept", "space_set/eo/milestones/checkpoint-60000", "0 -> 60000", 32, 1),
    "spa": ("spa", "space_set/sar/milestones/checkpoint-120000", "60000 -> 120000", 32, 1),
    "lfa2": ("lfa", "space_set/full/milestones/checkpoint-130000", "120000 -> 130000", 16, 2),
}


def path_env(name, default):
    return Path(os.environ.get(name) or default).expanduser().resolve()


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "check", "train", "eval"))
    parser.add_argument("--data", type=Path, default=REPO / "datasets/GeoSET/spacenet6",
                        help="SpaceNet6 directory containing chips/{train,test}{A,B}")
    parser.add_argument("--run-dir", type=Path, default=REPO / "runs/spacenet6",
                        help="Outer run containing reflowset/, space_set/ and evaluation/")
    parser.add_argument("--gpus", default="0,1", help="Two distinct GPU indices")
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--resume", action="store_true", help="Continue the selected native run")
    args = parser.parse_args(argv)
    gpus = args.gpus.split(",")
    if len(gpus) != 2 or not all(gpu.isdecimal() for gpu in gpus) or len(set(map(int, gpus))) != 2:
        parser.error("SpaceNet6 requires two distinct GPU indices, e.g. --gpus 0,1")
    args.gpus = ",".join(str(int(gpu)) for gpu in gpus)
    args.data = args.data.expanduser().resolve()
    args.run_dir = args.run_dir.expanduser().resolve()
    args.geoset = path_env("GEOSET_REPO", args.data.parent / f"source-{SOURCE_REV}")
    args.split_root = args.geoset / "splits/spacenet6"
    args.dino_repo = path_env("GEOSET_DINO_REPO", args.data.parent / "dinov3-6876159a")
    args.dino_weights = path_env("GEOSET_DINO_WEIGHTS", args.data.parent / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    return args


def pixel_teacher():
    hf_home = path_env("HF_HOME", Path.home() / ".cache/huggingface")
    default = hf_home / "hub/models--facebook--dinov3-vitl16-pretrain-sat493m/snapshots" / SAT_REVISION
    # The native resume contract records the chosen snapshot path verbatim.
    return Path(os.environ.get("SPACESET_DINO_SAT") or default).expanduser().absolute()


def prepare_pixel(runtime, args):
    """Apply the 181 SpaceNet6 additions in a private instance of the shared paper trainer."""
    hf_home = path_env("HF_HOME", Path.home() / ".cache/huggingface")
    paths = {"DATA": args.data.parent, "OUTPUT": args.run_dir,
             "HF_HOME": hf_home, "TORCH_HOME": path_env("TORCH_HOME", Path.home() / ".cache/torch")}
    paths["DINO_SAT"] = pixel_teacher()
    materialize("qxs", runtime, paths)
    for file in (HERE / "pixel").glob("*.py"):
        shutil.copyfile(file, runtime / file.name)
    shutil.copytree(HERE / "pixel/overrides", runtime, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


@contextmanager
def pipeline_lock(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    with (args.run_dir / "pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another SpaceNet6 pipeline owns {args.run_dir / 'pipeline.lock'}") from None
        if args.action == "train" and not args.resume:
            if args.stage == "all":
                used = any(p.name != "pipeline.lock" for p in args.run_dir.iterdir())
            else:
                native_dir = Path(STAGES[args.stage][1]).parent
                if args.stage != "latent":
                    native_dir = native_dir.parent
                directory = args.run_dir / native_dir
                used = directory.exists() and any(directory.iterdir())
            if used:
                raise SystemExit(f"Run already contains output for {args.stage}. Use --resume to continue {args.run_dir}")
        yield


def run(args, stages):
    if args.action != "eval" and any(stage != "latent" for stage in stages):
        for name in ("config.json", "preprocessor_config.json", "model.safetensors"):
            asset = pixel_teacher() / name
            if not asset.is_file() or not asset.stat().st_size:
                raise FileNotFoundError(f"Missing pixel-stage DINOv3-SAT input: {asset}")
    if args.stage == "all" or args.action == "eval":
        check_eval_assets(args.geoset, args.dino_repo, args.dino_weights)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if args.action == "check" else args.gpus,
               CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", NO_ALBUMENTATIONS_UPDATE="1")
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("PYTHONUNBUFFERED", "1")
    torchrun = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    baseline = [str(HERE / "latent/train_spacenet6.py"), "--data-root", str(args.data),
                "--split-root", str(args.split_root), "--output-dir", str(args.run_dir / "reflowset")]
    if args.action != "eval" and "latent" in stages:
        subprocess.run([sys.executable, *baseline, "--check"], env=env, check=True)
        if args.action == "train" and not (args.run_dir / BASELINE / "model_index.json").is_file():
            subprocess.run([*torchrun, *baseline, *(["--resume"] if args.resume else [])], env=env, check=True)
    if args.action != "eval" and stages == ["latent"]:
        return
    with tempfile.TemporaryDirectory(prefix="spaceset-spacenet6-") as temp:
        runtime = Path(temp)
        prepare_pixel(runtime, args)
        # The native evaluation imports custom diffusers components from the exact same runtime.
        env["PYTHONPATH"] = os.pathsep.join([str(runtime / "ReFlowSET/src"), str(runtime),
                                            *filter(None, [env.get("PYTHONPATH")])])
        if args.action != "eval":
            for stage in stages:
                if stage == "latent":
                    continue
                subprocess.run([sys.executable, "reflow_spacenet6_space_launch.py", "--phase", STAGES[stage][0],
                                "--check" if args.action == "check" else "--run",
                                "--protocol", "geoset256", "--split-root", str(args.split_root),
                                "--effective-batch", "64", "--qxs-profile", "--gpus", args.gpus,
                                "--work-dir", str(args.run_dir / "space_set"), "--data-root", str(args.data),
                                "--reflow-model", str(args.run_dir / BASELINE)], cwd=runtime, env=env, check=True)
        if args.action == "eval" or (args.action == "train" and args.stage == "all"):
            for stage in stages:
                method, endpoint = STAGES[stage][:2]
                subprocess.run([*torchrun, "evaluate_geoset_spacenet6.py", "--stage", method,
                                "--checkpoint", str(args.run_dir / endpoint), "--data-root", str(args.data),
                                "--geoset-repo", str(args.geoset), "--dino-repo", str(args.dino_repo),
                                "--dino-weights", str(args.dino_weights),
                                "--output-dir", str(args.run_dir / "evaluation" / method)],
                               cwd=runtime, env=env, check=True)


def main(argv=None):
    args = options(argv)
    stages = list(STAGES) if args.stage == "all" else [args.stage]
    if args.action == "plan":
        print(f"GeoSET SpaceNet6 256x256 | {args.data} | official splits {args.split_root}")
        for stage in stages:
            method, checkpoint, updates, batch, accumulation = STAGES[stage]
            print(f"{stage}: {updates}; 2 GPUs x {batch} x accumulation {accumulation} = 64; {args.run_dir / checkpoint}")
        print(f"GeoSET test evaluation: 495 pairs; results in {args.run_dir / 'evaluation'}")
    elif args.action == "check":
        run(args, stages)
    else:
        with pipeline_lock(args):
            run(args, stages)


if __name__ == "__main__":
    main()
