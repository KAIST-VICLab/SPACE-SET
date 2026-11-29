"""Train the native 256px SAR2EO latent and pixel models in order on two or four GPUs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
from types import SimpleNamespace
import sys

PROJECT = Path(__file__).resolve().parent
REPOSITORY = PROJECT.parents[2]
CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")).expanduser() / "hub"
REFLOW_SRC = PROJECT.parent / "reflowset"
STAGES = ("latent", "ept", "spa", "two-step")
PARENT = {"ept": "latent", "spa": "ept", "two-step": "spa"}
LVD = "facebook/dinov3-vitl16-pretrain-lvd1689m"
SAT = "facebook/dinov3-vitl16-pretrain-sat493m"
SAT_REVISION = "f692fa42da72c6797b67cd73494a168d1120d3ee"
VAE_REVISION = "d38604f02a11747ce51bd97c0f9dd842e7c86d14"
LVD_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"


def snapshot(repo, revision):
    return CACHE / ("models--" + repo.replace("/", "--")) / "snapshots" / revision


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--run", action="store_true", help="train the selected stage(s)")
    modes.add_argument("--check", action="store_true", help="verify inputs without training (default)")
    modes.add_argument("--dry-run", action="store_true", help="print resolved torchrun commands without requiring assets")
    modes.add_argument("--prepare-models", action="store_true", help="fetch missing VAE and DINO assets from Hugging Face")
    p.add_argument("--root", "--data-root", type=Path, default=Path(os.environ.get(
        "SAR2EO_ROOT", REPOSITORY / "datasets/sar2eo")), help="directory containing SAR-EO/ and splits/")
    p.add_argument("--split-dir", type=Path)
    p.add_argument("--run-dir", type=Path, default=REPOSITORY / "runs/sar2eo", help="directory for checkpoints from all four stages")
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--final-stage", choices=("two-step",), default="two-step",
                   help="LFA branch for the 130k SAR-EO experiment")
    p.add_argument("--gpus", default="0,1", help="two or four distinct physical CUDA indices (default: 0,1)")
    p.add_argument("--batch-size", type=int, help="per GPU, must preserve global batch 64 via accumulation")
    p.add_argument("--pit-checkpoint-stage", action="append", choices=("none", "ept", "spa", "two-step"),
                   help="override native QXS checkpointing for two-GPU pixel training (repeat stage names, or use none)")
    p.add_argument("--workers", type=int, default=4, help="DataLoader workers per rank")
    p.add_argument("--max-updates", type=int, help="stop and save after this many additional updates of a single stage")
    p.add_argument("--resume", action="store_true", help="continue the last checkpoint or start the next stage")
    p.add_argument("--vae", type=Path, default=snapshot("JeonghyeokDo/ReFlowSET", VAE_REVISION) / "qxs-saropt/vae")
    p.add_argument("--dino-lvd", type=Path, default=snapshot(LVD, LVD_REVISION))
    p.add_argument("--dino-sat", type=Path, default=snapshot(SAT, SAT_REVISION))
    p.add_argument("--reflow-src", type=Path, default=REFLOW_SRC, help="official ReFlowSET repository with scripts/train.py")
    a = p.parse_args(argv)
    indices = a.gpus.split(",")
    a.world_size = len(indices)
    if (a.world_size not in (2, 4) or not all(i.isdigit() for i in indices)
            or len(set(map(int, indices))) != a.world_size):
        p.error("--gpus requires two or four distinct nonnegative GPU indices")
    if a.pit_checkpoint_stage and a.world_size != 2:
        p.error("--pit-checkpoint-stage is for two-GPU training")
    if a.pit_checkpoint_stage and "none" in a.pit_checkpoint_stage and len(a.pit_checkpoint_stage) != 1:
        p.error("--pit-checkpoint-stage none cannot be combined with a stage name")
    if a.max_updates is not None and (a.max_updates < 1 or a.stage == "all"):
        p.error("--max-updates requires a positive limit and a single --stage")
    per_rank = 64 // a.world_size
    if a.batch_size is not None and (a.batch_size < 1 or per_rank % a.batch_size):
        p.error(f"--batch-size must divide {per_rank} to preserve global batch 64")
    if a.workers < 0:
        p.error("--workers cannot be negative")
    for name in ("root", "run_dir", "vae", "dino_lvd", "dino_sat", "reflow_src"):
        setattr(a, name, getattr(a, name).expanduser().resolve())
    a.split_dir = (a.split_dir or a.root / "splits").expanduser().resolve()
    return a


def prepare_models(a):
    from huggingface_hub import snapshot_download
    for repo, revision, path in ((LVD, LVD_REVISION, a.dino_lvd), (SAT, SAT_REVISION, a.dino_sat)):
        if all((path / name).is_file() for name in ("config.json", "preprocessor_config.json", "model.safetensors")):
            continue
        location = {"cache_dir": str(CACHE)} if path == snapshot(repo, revision) else {"local_dir": str(path)}
        snapshot_download(repo, revision=revision, **location,
                          allow_patterns=["config.json", "preprocessor_config.json", "model.safetensors"])
    if not all((a.vae / name).is_file() for name in ("config.json", "diffusion_pytorch_model.safetensors")):
        # Hub paths contain the arm name. Resolve each blob into the exact requested VAE folder.
        from huggingface_hub import hf_hub_download
        import shutil
        a.vae.mkdir(parents=True, exist_ok=True)
        for name in ("config.json", "diffusion_pytorch_model.safetensors"):
            src = Path(hf_hub_download("JeonghyeokDo/ReFlowSET", f"qxs-saropt/vae/{name}",
                                       revision=VAE_REVISION, cache_dir=str(CACHE)))
            dest = a.vae / name
            if dest.is_file() and src.samefile(dest):
                continue
            temp = dest.with_suffix(".downloading")
            shutil.copyfile(src, temp)
            os.replace(temp, dest)
    print("Available model directories:", a.vae, a.dino_lvd, a.dino_sat, sep="\n")


def environment(a):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=a.gpus, CUDA_DEVICE_ORDER="PCI_BUS_ID", PYTHONUNBUFFERED="1",
               NO_ALBUMENTATIONS_UPDATE="1", TOKENIZERS_PARALLELISM="false")
    return env


def stages(a):
    return STAGES if a.stage == "all" else (a.stage,)


def stage_batch(a, stage):
    if a.batch_size is not None:
        return a.batch_size
    if a.world_size == 2:
        # The published QXS two-step run switched from 32 × 1 to 16 × 2 at SPA → LFA.
        return 16 if stage == "two-step" else 32
    return 8 if stage == "two-step" else 16


def train_command(a, stage, resume=False):
    batch = stage_batch(a, stage)
    command = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nnodes=1",
               f"--nproc-per-node={a.world_size}"]
    if stage == "latent":
        command += [PROJECT / "sar2eo_latent.py", "--vae", a.vae, "--dino-lvd", a.dino_lvd,
                    "--reflow-src", a.reflow_src]
    else:
        if stage == "two-step":
            command += [PROJECT / "sar2eo_l2p_two.py"]
        else:
            command += [PROJECT / "sar2eo_l2p_ab.py", "--stage", stage]
        command += ["--world-size", a.world_size, "--reflow", a.run_dir / "latent/pipeline", "--dino-sat", a.dino_sat,
                    "--eval-list", a.split_dir / "monitor_train256.txt"]
        if a.pit_checkpoint_stage is not None and stage in ("ept", "spa", "two-step"):
            command += ["--pixel-checkpointing", "pit-only" if stage in a.pit_checkpoint_stage else "none"]
    command += ["--root", a.root, "--train-list", a.split_dir / "train.txt", "--run-dir", a.run_dir,
                "--batch-size", batch, "--accum", 64 // (a.world_size * batch), "--workers", a.workers]
    if a.max_updates is not None:
        command += ["--max-updates", a.max_updates]
    if resume:
        command += ["--resume"]
    return list(map(str, command))


def endpoint(a, stage):
    if stage == "latent":
        return a.run_dir / "latent/pipeline/sar2eo_export.json"
    if stage == "two-step":
        return a.run_dir / "two_step/checkpoint-130000/training_state.json"
    step = 60000 if stage == "ept" else 120000
    return a.run_dir / stage / f"milestones/checkpoint-{step}/training_state.json"


# The bundled trainer defers the optional OmegaConf CLI import. The bundled
# transformer additionally supports EO-tower recomputation (disabled for latent).
# Only these two byte-verified changes are equivalent to the original Token recipe.
SOURCE_EQUIVALENTS = {
    # Same integration, with the modification notice required by the upstream license.
    "3728afc6ba81291800ac1993460332379fa3a754f90768aab645f843f7e0fe65":
        "9f5049b856a2064864d77c6ab9ed9ff92912cb1b099f034f1c568bbecd189a99",
    "f09b5942060b1ea784c672ae3c719f51bd32ced42c8a6106a043779a2e259f75":
        "9f5049b856a2064864d77c6ab9ed9ff92912cb1b099f034f1c568bbecd189a99",
    "1af9241c5cd833e4d6188d1d9bd370a971baf3ab70c2fe3f9fe4b2ce944e0500":
        "8ec658cb866a20437c07b832760858964bb12e6891db4919c14625b417fc52ce",
}


def latent_source_identity(root):
    """Compare legacy source paths and relocated checkouts by their training code."""
    files = [root / "configs/qxs_saropt.yaml", root / "scripts/train.py"]
    package = root / "src/reflowset"
    if not (package / "transformer_reflowset.py").is_file():
        raise FileNotFoundError(package / "transformer_reflowset.py")
    files.extend(sorted(package.rglob("*.py")))
    manifest = {}
    for path in files:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest[str(path.relative_to(root))] = SOURCE_EQUIVALENTS.get(digest, digest)
    return "sha256:" + hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


# This is the fingerprint of the entire archived 193 manifest, including its
# absolute source path, inputs, topology and split. It was checked against the
# original train.py, architecture, package and YAML before moving the code here.
AUDITED_193_MANIFEST = "65590a54b35da3c1b50d6043baf9dc5a0a823f223bfc01c9f9439d27798efd3d"
AUDITED_193_SOURCE = "sha256:d72c0fa299d31b9122e40c0688a9316e423d37b65346ecabb8252884c8911ea2"


def recorded_source_identity(manifest):
    source = manifest["reflow_src"]
    path = Path(source)
    if not path.is_absolute():
        return source
    if path.exists():
        return latent_source_identity(path)
    encoded = json.dumps(manifest, sort_keys=True).encode()
    if hashlib.sha256(encoded).hexdigest() == AUDITED_193_MANIFEST:
        return AUDITED_193_SOURCE
    raise FileNotFoundError(f"Cannot establish the training source recorded at {path}")


def validate_stage_inputs(a, stage, *, write=True):
    """Reject a stale completed stage when resuming a run under different inputs."""
    batch = stage_batch(a, stage)
    contract = {"stage": stage, "root": str(a.root), "world": a.world_size, "batch": batch,
                "train_sha256": hashlib.sha256((a.split_dir / "train.txt").read_bytes()).hexdigest()}
    if stage == "latent":
        contract.update(vae=str(a.vae), dino_lvd=str(a.dino_lvd), reflow_src=latent_source_identity(a.reflow_src))
    else:
        contract.update(dino_sat=str(a.dino_sat), monitor_sha256=hashlib.sha256(
            (a.split_dir / "monitor_train256.txt").read_bytes()).hexdigest())
    path = a.run_dir / f"{stage}.inputs.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if stage == "latent":
            previous["reflow_src"] = recorded_source_identity(previous)
        if previous == contract:
            return
        # The train split, pretrained assets and per-rank RNG streams must stay the same.
        if not a.resume or dict(previous, batch=batch) != contract:
            raise ValueError(f"{stage} input manifest differs from {path}")
        if endpoint(a, stage).is_file():
            return  # The completed artifact still belongs to its original batch configuration.
        if stage != "latent" and any((a.run_dir / stage.replace("-", "_")).rglob("training_state.json")):
            raise ValueError(f"Resume the existing {stage} checkpoint with per-GPU batch {previous['batch']}")
    if not write:
        return
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contract, indent=2) + "\n")
    tmp.replace(path)


def preflight(a):
    from prepare_sar2eo import verify_split_files
    errors = []
    chosen = stages(a)
    try:
        verify_split_files(a.split_dir, create_monitor=False)
    except (ValueError, OSError, RuntimeError) as e:
        errors.append(str(e))
    if any(stage != "latent" for stage in chosen) and not (a.split_dir / "monitor_train256.txt").is_file():
        errors.append("missing monitor_train256.txt; run prepare_sar2eo.py")
    train_list = a.split_dir / "train.txt"
    if train_list.is_file():
        from sar2eo_data import Sar2eoDataset
        try:
            data = Sar2eoDataset(a.root, train_list)
            _ = data[0]
        except (ValueError, OSError, RuntimeError) as e:
            errors.append(str(e))
    elif not (a.root / "SAR-EO").is_dir():
        errors.append(f"missing imagery directory {a.root / 'SAR-EO'}")
    models = []
    if "latent" in chosen:
        models += [(a.vae, ("config.json", "diffusion_pytorch_model.safetensors")),
                   (a.dino_lvd, ("config.json", "preprocessor_config.json", "model.safetensors"))]
        if not (a.reflow_src / "scripts/train.py").is_file():
            errors.append(f"missing full ReFlowSET source: {a.reflow_src}")
    if any(stage != "latent" for stage in chosen):
        models.append((a.dino_sat, ("config.json", "preprocessor_config.json", "model.safetensors")))
    for path, names in models:
        if not all((path / name).is_file() for name in names):
            errors.append(f"missing model files at {path}; see --prepare-models")
    if any(stage != "latent" for stage in chosen) and endpoint(a, "latent").is_file():
        from sar2eo_l2p_ab import check_latent_export
        try:
            check_latent_export(SimpleNamespace(reflow=endpoint(a, "latent").parent,
                                                root=a.root, train_list=train_list))
        except (ValueError, KeyError, OSError) as error:
            errors.append(str(error))
    if a.stage not in ("all", "latent"):
        previous = PARENT[a.stage]
        if not endpoint(a, previous).is_file():
            errors.append(f"missing {previous} handoff at {endpoint(a, previous)}")
        record = a.run_dir / f"{previous}.inputs.json"
        if record.is_file():
            try:
                inputs = json.loads(record.read_text())
                if (Path(inputs["root"]).resolve() != a.root
                        or inputs["train_sha256"] != hashlib.sha256(train_list.read_bytes()).hexdigest()):
                    errors.append(f"Requested data and split differ from the recorded {previous} inputs: {record}")
            except (KeyError, ValueError, OSError) as error:
                errors.append(str(error))
    return errors


def main():
    a = parse_args()
    if a.prepare_models:
        prepare_models(a)
        return 0
    env = environment(a)
    if a.dry_run:
        for stage in stages(a):
            print(f"CUDA_VISIBLE_DEVICES={a.gpus} " + shlex.join(train_command(a, stage, a.resume)))
        return 0
    errors = preflight(a)
    if errors:
        print("\n".join("  * " + msg for msg in errors), file=sys.stderr)
        return 2
    if not a.run:
        for stage in stages(a):
            validate_stage_inputs(a, stage, write=False)
        print("Input and model preflight passed. Use --run to train.")
        return 0
    a.run_dir.mkdir(parents=True, exist_ok=True)
    with (a.run_dir / ".pipeline.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another launcher is training in {a.run_dir}")
        for stage in stages(a):
            validate_stage_inputs(a, stage)
            if endpoint(a, stage).is_file():
                if not a.resume:
                    raise SystemExit(f"{stage} already completed in {a.run_dir}; pass --resume")
                print(f"Completed {stage}, continuing.")
                continue
            command = train_command(a, stage, a.resume)
            print(f"[{stage}] {shlex.join(command)}", flush=True)
            # torchrun keeps ownership if the launcher dies while workers are still saving.
            subprocess.run(command, env=env, check=True, pass_fds=(lock.fileno(),))
            if a.max_updates is None and not endpoint(a, stage).is_file():
                raise SystemExit(f"Stage {stage} finished without its endpoint: {endpoint(a, stage)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
