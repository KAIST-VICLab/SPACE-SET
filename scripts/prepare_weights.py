"""Download and verify the pretrained assets for a SPACE-SET curriculum."""
import argparse
import hashlib
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from spaceset import ROOT, SNAPSHOTS, locations


# Digests of the required files at the revisions pinned in SNAPSHOTS.
FILES = {
    "REFLOW_MODEL": {
        "qxs-saropt/transformer/config.json": "89c185072ccd11f882a039f2611895e95145712ff045611b748823ec173f2568",
        "qxs-saropt/transformer/diffusion_pytorch_model.safetensors": "4a549f999d19044f73cb62943dbfbc45fbd48cc0350b7670cb279fb10a3f4f1e",
        "sar2opt/transformer/config.json": "3102742497ae45df64b543bc2045e97dc3692cf0e67da9762f3883e47df8a6f2",
        "sar2opt/transformer/diffusion_pytorch_model.safetensors": "14d5a1aaf41a32d2077c33f9aa19d356ac07611bb4d9d1f7c4ea61b9f6630481",
        **{f"{arm}/vae/{file}": digest for arm in ("qxs-saropt", "sar2opt") for file, digest in (
            ("config.json", "79dedc8a316dd233dfc5411ad445dafcc790610049335f298468b506fc159ecd"),
            ("diffusion_pytorch_model.safetensors", "c69bfd7e39b3c26f044905d93f87c5730ae533bf77526ee863ac9c6463948a32"))},
    },
    "DINO_SAT": {
        "config.json": "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
        "preprocessor_config.json": "75df1d1f640a714fc160a5041554c5624e5d0cc4c81af2ca7695725f2c9d8c01",
        "model.safetensors": "4e6356d992c1301b5e7c275f465e47296c5c4ad17052e262b29fc21e82ccc698",
    },
    "DINO_LVD": {
        "config.json": "135ecd23e34a70b6fbed8b083fdecb319b7e3a54e3d849258bbe4ddcf1783bb5",
        "preprocessor_config.json": "960c41d1f3a7778b936365769a2d90550b318a6c0a53a0296957adacfe5e0dd7",
        "model.safetensors": "dcb2e45127cccbf1601e5f42fef165eea275c8e5213197e8dcf3f48822718179",
    },
}


def snapshot_files(dataset):
    # The two extra datasets train their own latent transformer using just the VAE.
    prefixes = {"qxs": "qxs-saropt/", "sar2opt": "sar2opt/",
                "sar2eo": "qxs-saropt/vae/", "spacenet6": "sar2opt/vae/"}
    prefix = prefixes.get(dataset, "")
    selection = {"REFLOW_MODEL": {name: digest for name, digest in FILES["REFLOW_MODEL"].items()
                                  if name.startswith(prefix)},
                 "DINO_SAT": FILES["DINO_SAT"]}
    if dataset in ("sar2eo", "spacenet6", "all"):
        selection["DINO_LVD"] = FILES["DINO_LVD"]
    return selection


def verify(file, expected):
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {file}")


def link_available(source, dest):
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        dest.symlink_to(source.resolve(strict=True))
    except FileExistsError:
        if not dest.is_file():
            raise


def prepare_snapshot(paths, key, files):
    from huggingface_hub import snapshot_download
    repo, revision = SNAPSHOTS[key]
    cache = paths["HF_HOME"] / "hub"
    canonical = cache / f"models--{repo}" / "snapshots" / revision
    model = paths[key]
    missing = []
    for name, digest in files.items():
        local, hub = model / name, canonical / name
        if model != canonical and local.is_file():
            verify(local, digest)
            link_available(local, hub)
        if not hub.is_file():
            missing.append(name)
    if missing:
        snapshot_download(repo.replace("--", "/", 1), revision=revision,
                          cache_dir=cache, allow_patterns=missing)
    for name, digest in files.items():
        hub = canonical / name
        verify(hub, digest)
        if model != canonical:
            link_available(hub, model / name)
    print(f"Verified {key} at {model}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=ROOT / "paths.local.json")
    parser.add_argument("--dataset", choices=("qxs", "sar2opt", "sar2eo", "spacenet6", "all"),
                        help="select one curriculum or all four (default: QXS and SAR2Opt)")
    args = parser.parse_args()
    paths = locations(args.profile.absolute())
    for key, files in snapshot_files(args.dataset).items():
        prepare_snapshot(paths, key, files)
    from torch.hub import download_url_to_file
    downloads = [
        ("checkpoints", "https://download.pytorch.org/models/vgg16-397923af.pth"),
        ("checkpoints", "https://github.com/toshas/torch-fidelity/releases/download/v0.2.0/weights-inception-2015-12-05-6726825d.pth"),
    ]
    if args.dataset in ("spacenet6", "all"):
        downloads += [
            ("checkpoints", "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"),
            ("pyiqa", "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/DISTS_weights-f5e65c96.pth"),
        ]
    for subdir, url in downloads:
        target = paths["TORCH_HOME"] / "hub" / subdir
        target.mkdir(parents=True, exist_ok=True)
        dest = target / url.rsplit("/", 1)[1]
        if dest.is_file():
            print(f"Found {dest.name}")
            continue
        with tempfile.TemporaryDirectory(dir=target) as tmp:
            partial = Path(tmp) / dest.name
            download_url_to_file(url, str(partial), hash_prefix=dest.stem.rsplit("-", 1)[1])
            partial.replace(dest)


if __name__ == "__main__":
    main()
