"""Exercise the native parser, dataset readers and checkpoint transition on CPU."""
import importlib
import inspect
import json
import os
from pathlib import Path
import sys


def require(path):
    path = Path(path)
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(path)


def check_assets(dataset):
    arm = {"QXSLAB_SAROPT": "qxs-saropt", "SAR2OPT": "sar2opt"}[dataset]
    base = Path(os.environ["REFLOW_MODEL"]) / arm
    for part in ("transformer", "vae"):
        for name in ("config.json", "diffusion_pytorch_model.safetensors"):
            require(base / part / name)
    split = Path(os.environ["REFLOWSET"]) / "splits" / arm
    root = Path(os.environ["DATA"]) / dataset
    for partition in ("train", "test"):
        entries = (split / f"{partition}_eo_list.txt").read_text().splitlines()
        if not entries:
            raise ValueError(f"empty {partition} split")
        for name in entries:
            eo = root / name
            sar_folder = "sar_256_oc_0.2" if arm == "qxs-saropt" else partition + "A"
            sar = root / sar_folder / Path(*Path(name).parts[1:])
            require(eo)
            require(sar)


def check_native(entry, argv, future):
    mod = importlib.import_module(entry.stem)
    if entry.stem == "reflow_qxs_dmd2_train":
        from reflow_qxs_dmd2_launch import file_hash
        from reflow_qxs_dmd2_model import student_schedule
        config = json.loads(Path(argv[argv.index("--config")+1]).read_text())
        student_schedule(config)
        for name, digest in config["source_sha256"].items():
            asset = Path(config["snapshot"]) / "qxs-saropt" / name
            if file_hash(asset) != digest:
                raise ValueError(f"DMD2 source digest differs from the recorded recipe: {asset}")
        split = Path(config["split_root"]) / "train_eo_list.txt"
        mod.PairStream(config["data_root"], split, config["seed"], 0, config["world_size"], 1).next()
        return
    for name in ("config.json", "model.safetensors"):
        require(Path(os.environ["DINO_SAT"]) / name)
    for name in ("vgg16-397923af.pth", "weights-inception-2015-12-05-6726825d.pth"):
        require(Path(os.environ["TORCH_HOME"]) / "hub/checkpoints" / name)
    if entry.stem == "reflow_latent_spa_train":
        mod.main([*argv, "--check"])
        return
    if entry.stem == "reflow_qxs_sar_first_main":
        args = mod.build_args(argv[argv.index("--stage")+1], Path(argv[argv.index("--root")+1]))
    elif hasattr(mod, "parse_training_args"):
        args = mod.parse_training_args(argv=argv)
    else:
        args = mod.merge_yaml_config(argv=argv)
    # Some historical args address a pinned Hub revision directly even when the
    # profile also supplies explicit local model directories.
    for prefix in ("reflow", "sar_vae", "repa", "pixelgen_dino"):
        repo_id = getattr(args, prefix + "_model_name_or_path", None)
        if repo_id not in {"JeonghyeokDo/ReFlowSET", "facebook/dinov3-vitl16-pretrain-sat493m"}:
            continue
        revision = getattr(args, prefix + "_revision")
        # Phase-C workers rebuild the backbone from their source checkpoint;
        # their shared parser still exposes unused, unpinned Hub defaults.
        if revision is None:
            continue
        hub = Path(os.environ["HF_HUB_CACHE"]) / ("models--" + repo_id.replace("/", "--"))
        subfolder = getattr(args, prefix + "_subfolder", "") or ""
        model = hub / "snapshots" / revision / subfolder
        require(model / "config.json")
        require(model / ("diffusion_pytorch_model.safetensors" if subfolder else "model.safetensors"))
    for split in ("train", "test"):
        name = getattr(args, f"{split}_feeder")
        module, cls = name.rsplit(".", 1)
        dataset = getattr(importlib.import_module(module), cls)(**getattr(args, f"{split}_feeder_args"))
        sar, eo = dataset[0]
        if sar.shape != eo.shape:
            raise ValueError(f"{split} paired image shape mismatch: {sar.shape}, {eo.shape}")

    if future:
        return
    if entry.stem == "reflow_main150k_ab_main":
        checkpoint = args.final_source_checkpoint or args.resume_from_checkpoint
        if checkpoint:
            from reflow_main150k_ab_contract import validate_checkpoint
            validate_checkpoint(checkpoint, args, transition=bool(args.final_source_checkpoint))
    source = getattr(args, "source_checkpoint", None)
    if source and hasattr(mod, "validate_phase_b_source"):
        mod.validate_phase_b_source(source)
    if source and hasattr(mod, "validate_source_checkpoint"):
        validate = mod.validate_source_checkpoint
        if "args" in inspect.signature(validate).parameters:
            validate(source, args)
        else:
            validate(source)
    if hasattr(mod, "make_contract"):
        params = inspect.signature(mod.make_contract).parameters
        if "recipe" in params and params["recipe"].default is inspect.Parameter.empty:
            mod.build_contract(args)
        else:
            mod.make_contract(args)


if __name__ == "__main__":
    dataset, phase, entry, *argv = sys.argv[1:]
    sys.argv = [entry, *argv]
    check_assets(dataset)
    check_native(Path(entry), argv, future=phase=="future")
