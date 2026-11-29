"""Portable QXS-SAROPT dataset variant of the unchanged DINOv3-SAT main curriculum."""
from __future__ import annotations

import argparse
import copy
import hashlib
from pathlib import Path
import subprocess
import sys

import reflow_main150k_launch as main_launch
from reflow_main150k_batch import qxs_batch_sizes

ROOT = Path(__file__).resolve().parent
REFLOW_REPO = "JeonghyeokDo/ReFlowSET"
REFLOW_REVISION = "d38604f02a11747ce51bd97c0f9dd842e7c86d14"
DINO_REPO = "facebook/dinov3-vitl16-pretrain-sat493m"
DINO_REVISION = "f692fa42da72c6797b67cd73494a168d1120d3ee"
SPLITS = {
    "train": (16001, "80489fba906b7e2cb1f21ad05b3306351750b11982824ffa7b3ec952c28dce8d"),
    "test": (3999, "bee3faadf537dfab8ec1dc94b6655ea4628c50d80335fe6e87c2787d7fc5d474"),
}


def audit_dataset(data_root, split_root):
    """Read every pair's header; preserve the released split and native geometry."""
    from PIL import Image
    data_root, split_root = Path(data_root).resolve(), Path(split_root).resolve()
    seen = set()
    summary = {}
    for split, (count, checksum) in SPLITS.items():
        listing = split_root / f"{split}_eo_list.txt"
        entries = listing.read_text().splitlines()
        normalized = ("\n".join(entries) + "\n").encode()
        if len(entries) != count or hashlib.sha256(normalized).hexdigest() != checksum:
            raise ValueError(f"Use the unchanged released QXS {split} split ({count} pairs): {listing}")
        for entry in entries:
            relative = Path(entry)
            if (relative.is_absolute() or ".." in relative.parts
                    or relative.parts[0] != "opt_256_oc_0.2" or entry in seen):
                raise ValueError(f"Invalid or overlapping QXS pair: {entry}")
            seen.add(entry)
            for folder, modes in (("opt_256_oc_0.2", ("RGB",)), ("sar_256_oc_0.2", ("L", "RGB"))):
                path = data_root / folder / Path(*relative.parts[1:])
                with Image.open(path) as image:
                    if image.size != (256, 256) or image.mode not in modes or image.format != "PNG":
                        raise ValueError(f"Expected native 256x256 QXS PNG, modes {modes}: {path}; got {image.size}/{image.mode}")
        summary[split] = count
    return summary


def resolve_snapshot(local_path, repo, revision, patterns, *, cache_dir=None, download=False):
    if local_path is not None:
        path = Path(local_path).expanduser().resolve()
        if not path.is_dir():
            raise ValueError(f"Local model snapshot does not exist: {path}")
        return path
    from huggingface_hub import snapshot_download
    try:
        return Path(snapshot_download(repo_id=repo, revision=revision, allow_patterns=patterns,
                                      cache_dir=cache_dir, local_files_only=not download)).resolve()
    except Exception as error:
        raise ValueError(f"Cannot resolve {repo}@{revision}. Run --prepare-assets first, or supply its local model directory. {error}") from error


def build_manifest(*, data_root, split_root, dino_model, reflow_model, work_dir,
                   source_arm="qxs-saropt", effective_batch_size=64):
    """Reuse canonical objectives with native256 data and a QXS batch policy."""
    manifest = main_launch.read_manifest(main_launch.DEFAULT_CONFIG)
    data_root, split_root, dino_model, reflow_model, work_dir = (
        Path(value).expanduser().resolve() for value in (data_root, split_root, dino_model, reflow_model, work_dir))
    if source_arm not in ("qxs-saropt", "sar2opt"):
        raise ValueError("source_arm must be qxs-saropt or sar2opt")
    data = dict(dataroot=str(data_root), load_size=256, crop_size=256)
    overrides = {
        "train_feeder": "feeders.feeder.QXSFeeder",
        "test_feeder": "feeders.feeder.QXSFeeder",
        "train_feeder_args": {**data, "listroot": str(split_root / "train_eo_list.txt"),
                              "center_crop": False, "hflip": True, "vflip": True,
                              "rot": True, "seeded_augmentation": True},
        "test_feeder_args": {**data, "listroot": str(split_root / "test_eo_list.txt")},
        "sar_vae_input_size": 256, "sarmae_input_size": 256, "repa_input_size": 256,
        "reflow_model_name_or_path": str(reflow_model),
        "reflow_subfolder": f"{source_arm}/transformer", "reflow_revision": None,
        "sar_vae_model_name_or_path": str(reflow_model),
        "sar_vae_subfolder": f"{source_arm}/vae", "sar_vae_revision": None,
        "repa_model_name_or_path": str(dino_model), "repa_revision": None,
        "pixelgen_dino_model_name_or_path": str(dino_model), "pixelgen_dino_revision": None,
    }
    phase_overrides = {phase: copy.deepcopy(overrides) for phase in main_launch.PHASES}
    # C reconstructs its student/teacher from B. It has only a raw-SAR carrier,
    # so its parser correctly exposes no SAR VAE options.
    phase_overrides["full"] = {key: value for key, value in phase_overrides["full"].items()
                               if not key.startswith("sar_vae_")}
    manifest.update(
        work_dir=str(work_dir), dino_local_snapshot=str(dino_model),
        phase_batch_sizes=qxs_batch_sizes(effective_batch_size),
        phase_overrides=phase_overrides,
        dataset_description=(f"QXS-SAROPT: native256, SAR grayscale replicated to RGB, EO RGB; "
                             f"train16001/test3999; public {source_arm} ReFlowSET initialization."),
    )
    return manifest


def get_parser():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="QXSLAB_SAROPT directory containing opt_256_oc_0.2 and sar_256_oc_0.2")
    parser.add_argument("--split-root", type=Path, default=Path("__SPACESET_REFLOWSET__/splits/qxs-saropt"))
    parser.add_argument("--work-dir", type=Path,
                        default=ROOT / "work_dir/qxs_pit_dinosat_main150k_ab32_c16_constlr5e5_ema999_dwd01")
    parser.add_argument("--effective-batch-size", type=int, choices=(16, 64), default=64,
                        help="QXS default64: A/B batch32 x2 GPUs; C batch16 x2 GPUs xaccumulation2. Use16 for legacy runs.")
    parser.add_argument("--dino-model", type=Path, help="Local SAT493M HF snapshot; otherwise use the HF cache")
    parser.add_argument("--reflow-model", type=Path,
                        help="Local ReFlowSET HF snapshot root containing qxs-saropt/{transformer,vae}")
    parser.add_argument("--source-arm", choices=("qxs-saropt", "sar2opt"), default="qxs-saropt")
    parser.add_argument("--cache-dir", type=Path, help="HF model cache for --prepare-assets and cache lookup")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--resume", help="latest or a complete checkpoint from this QXS output root")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-assets", action="store_true", help="Download/cache the pinned model assets, then exit without training")
    mode.add_argument("--check", action="store_true", help="Read-only CPU data/assets/config validation")
    mode.add_argument("--dry-run", action="store_true", help="Validate and print runnable phase commands without training")
    return parser


def main(argv=None):
    options = get_parser().parse_args(argv)
    print("Checking QXS train/test pairs, native sizes and channels...", flush=True)
    counts = audit_dataset(options.data_root, options.split_root)
    print(f"QXS pairs verified: train={counts['train']}, test={counts['test']}; native256.", flush=True)
    patterns = [f"{options.source_arm}/{component}/{filename}"
                for component in ("transformer", "vae")
                for filename in ("config.json", "diffusion_pytorch_model.safetensors")]
    reflow = resolve_snapshot(options.reflow_model, REFLOW_REPO, REFLOW_REVISION, patterns,
                              cache_dir=options.cache_dir, download=options.prepare_assets)
    dino = resolve_snapshot(options.dino_model, DINO_REPO, DINO_REVISION,
                            ["config.json", "preprocessor_config.json", "model.safetensors"],
                            cache_dir=options.cache_dir, download=options.prepare_assets)
    manifest = build_manifest(data_root=options.data_root, split_root=options.split_root,
                              dino_model=dino, reflow_model=reflow, work_dir=options.work_dir,
                              source_arm=options.source_arm, effective_batch_size=options.effective_batch_size)
    main_launch.validate_assets(manifest)
    if options.prepare_assets:
        print(f"Model assets ready. ReFlowSET: {reflow}\nDINOv3-SAT: {dino}\nNo training started; next run --check or omit the mode flag to train.", flush=True)
        return 0
    return main_launch.run_experiment(options, manifest)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"QXS main150k: {error}", file=sys.stderr)
        raise SystemExit(2)
