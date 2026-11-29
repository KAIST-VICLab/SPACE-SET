"""Prepare and verify the GeoSET SAR2EO benchmark from the official E3Diff release."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from sar2eo_data import read_manifest, sar_path_for


GEOSET_COMMIT = "59c965b0bbcdad00ec46cdf871fe998d6c4b30ec"
GEOSET = f"https://github.com/KAIST-VICLab/GeoSET/blob/{GEOSET_COMMIT}"
SPLIT_URL = f"https://raw.githubusercontent.com/KAIST-VICLab/GeoSET/{GEOSET_COMMIT}/splits/sar2eo"
E3DIFF = "https://github.com/DeepSARRS/E3Diff"
BAIDU = "https://pan.baidu.com/s/1N6ynB-au7FO8of7rljBIGw?pwd=gn72"
SOURCE_INFO = (
    f"Official imagery: E3Diff ({E3DIFF}), Baidu Netdisk {BAIDU}, extraction code gn72. "
    "Download SAR-EO.part1.rar through SAR-EO.part7.rar into the same directory. "
    "Pass --archive /path/to/SAR-EO.part1.rar for local extraction. "
    f"Data protocol: {GEOSET}/docs/DATASETS.md"
)

SPLITS = {
    "train.txt": (68151, "7f8d01021174caa292c3996c822db34089338404d0eccf964162bf6340df84c1"),
    "test.txt": (21260, "7bd1583df52f478b90f1f88649ff0d61631f9aba48e9cc769075f87f2fcc5434"),
    "test_first4000.txt": (4000, "fc9c4747377b2e5081fdf8edf0d59839442b9e052a3deb88da2194deb1d3bdd8"),
}
ALL_FILES_SHA256 = "30a4c9c9f3ccc653ab88a38d483860969bb8ca3113a506ba8615e0e3034393f2"
FIRST4000_FILES_SHA256 = "fc4f298ee0e65d2b36c676df3494db81b27f723f54f91dd9cbb18f9d33f6cca3"


def verify_split_files(directory, fetch=False, *, create_monitor=True):
    directory = Path(directory)
    lists = {}
    for name, (count, digest) in SPLITS.items():
        path = directory / name
        if fetch and not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=directory) as tmp:
                staged = Path(tmp) / name
                with urlopen(f"{SPLIT_URL}/{name}", timeout=60) as response, staged.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if hashlib.sha256(staged.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Downloaded split has unexpected SHA-256: {name}")
                staged.replace(path)
        if not path.is_file():
            raise FileNotFoundError(f"{path} missing. Use --fetch-splits to obtain the official lists.")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected split SHA-256: {path}. Expected {digest}")
        lists[name] = read_manifest(path)
        if len(lists[name]) != count:
            raise ValueError(f"Expected {count} entries in {path}")
    if lists["test.txt"][:4000] != lists["test_first4000.txt"]:
        raise ValueError("test_first4000.txt does not match the prefix of test.txt")
    train = lists["train.txt"]
    monitor = [train[i * (len(train) - 1) // 255] for i in range(256)]
    monitor_bytes = ("\n".join(monitor) + "\n").encode("ascii")
    monitor_path = directory / "monitor_train256.txt"
    if monitor_path.exists():
        if monitor_path.read_bytes() != monitor_bytes:
            raise ValueError(f"Monitoring manifest differs from evenly spaced train entries: {monitor_path}")
    elif create_monitor:
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            staged = Path(tmp) / monitor_path.name
            staged.write_bytes(monitor_bytes)
            staged.replace(monitor_path)
    return lists


def paired_files(eo_paths):
    return {p for eo in eo_paths for p in (eo, sar_path_for(eo))}


def verify_images(root, splits):
    """Reproduce GeoSET's 'sha256sum | sha256sum' including the path sort and spacing."""
    root = Path(root)
    expected = paired_files(splits["train.txt"] + splits["test.txt"])
    subset = paired_files(splits["test_first4000.txt"])
    actual = {p.relative_to(root).as_posix() for modality in ("EO", "SAR")
              for fold in ("train", "validation")
              for p in (root / "SAR-EO" / modality / fold).glob("*.png")}
    if expected != actual:
        missing, extra = expected - actual, actual - expected
        raise ValueError(f"Wrong SAR2EO inventory at {root}: {len(missing)} missing, {len(extra)} extra. "
                         f"Examples: missing={sorted(missing)[:2]}, extra={sorted(extra)[:2]}. {SOURCE_INFO}")
    total_hash, subset_hash = hashlib.sha256(), hashlib.sha256()
    for name in sorted(expected):
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        line = f"{digest}  {name.removeprefix('SAR-EO/')}\n".encode("ascii")
        total_hash.update(line)
        if name in subset:
            subset_hash.update(line)
    if total_hash.hexdigest() != ALL_FILES_SHA256 or subset_hash.hexdigest() != FIRST4000_FILES_SHA256:
        raise ValueError(f"SAR2EO image contents differ from the release: all={total_hash.hexdigest()}, "
                         f"first4000={subset_hash.hexdigest()}")


def extract_archive(first, root, splits):
    first, root = Path(first).resolve(), Path(root).resolve()
    if first.name != "SAR-EO.part1.rar":
        raise ValueError("Pass the first volume, SAR-EO.part1.rar")
    volumes = [first.with_name(f"SAR-EO.part{i}.rar") for i in range(1, 8)]
    missing = [str(p) for p in volumes if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing archive volumes: {missing}. {SOURCE_INFO}")
    if sum(p.stat().st_size for p in volumes) != 7186526021:
        raise ValueError("The seven archive volumes must total 7,186,526,021 bytes")
    dest = root / "SAR-EO"
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"{dest} already exists. Omit --archive to validate the existing dataset.")
    unrar = shutil.which("unrar-nonfree") or shutil.which("unrar")
    sevenzip = shutil.which("7zz") or shutil.which("7z")
    if not unrar:
        # Some 7-Zip builds list RAR5 but can only read its uncompressed entries.
        probe = [sevenzip, "x", "-so", str(first), "SAR-EO/EO/train/Gotcha159271.png"] if sevenzip else None
        if not probe or subprocess.run(probe, stdout=subprocess.DEVNULL,
                                       stderr=subprocess.DEVNULL).returncode:
            raise RuntimeError("Install unrar or 7-Zip with the RAR5 decompression codec to extract SAR-EO.")
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".sar2eo-", dir=root) as tmp:
        staging = Path(tmp)
        patterns = [f"SAR-EO/{modality}/{fold}/*.png" for modality in ("EO", "SAR")
                    for fold in ("train", "validation")]
        if unrar:
            subprocess.run([unrar, "x", "-idq", "-o-", str(first), *patterns, str(staging) + "/"],
                           check=True)
        else:
            subprocess.run([sevenzip, "x", "-y", "-bb0", f"-o{staging}", str(first), *patterns],
                           check=True)
        if any(p.is_symlink() for p in (staging / "SAR-EO").rglob("*")):
            raise ValueError("Unexpected symbolic link in the extracted release")
        verify_images(staging, splits)
        (staging / "SAR-EO").rename(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=SOURCE_INFO)
    parser.add_argument("--data-root", type=Path, help="dataset directory containing SAR-EO")
    parser.add_argument("--split-dir", type=Path, help="default: <data-root>/splits")
    parser.add_argument("--fetch-splits", action="store_true", help="fetch missing GeoSET manifests")
    parser.add_argument("--splits-only", action="store_true", help="validate manifests only")
    parser.add_argument("--archive", type=Path, help="extract all seven local RAR volumes from part1")
    parser.add_argument("--source", action="store_true", help="print the official download details")
    args = parser.parse_args()
    if args.source:
        print(SOURCE_INFO)
        return
    if args.data_root is None:
        parser.error("--data-root is required to prepare or verify a dataset")
    if args.splits_only and args.archive:
        parser.error("--archive cannot be used with --splits-only")
    try:
        splits = verify_split_files(args.split_dir or args.data_root / "splits", args.fetch_splits)
        print("Verified official split manifests: train=68151, test=21260, test_first4000=4000", flush=True)
        if args.splits_only:
            return
        if args.archive:
            extract_archive(args.archive, args.data_root, splits)
        else:
            verify_images(args.data_root, splits)
        print(f"Verified all 178822 PNGs and the official 4000-pair subset at {args.data_root}")
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
