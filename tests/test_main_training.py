"""Regressions for training the main experiments in a new user's directories."""

import os
from pathlib import Path
import pickle
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    ("dataset", "eo_dir", "sar_dir"),
    [("QXSFeeder", "opt_256_oc_0.2", "sar_256_oc_0.2"), ("SAROptFeeder", "testB", "testA")],
)
def test_test_pairs_under_training_directory(tmp_path, monkeypatch, dataset, eo_dir, sar_dir):
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    from engine.common.feeders import feeder
    from PIL import Image

    # It is valid for the user's checkout and original filenames to repeat
    # words used in the split and modality directory names.
    image_root = tmp_path / eo_dir / "data"
    filename = f"sample-{eo_dir}.png"
    for folder, pixel in [(eo_dir, 255), (sar_dir, 0)]:
        directory = image_root / folder
        directory.mkdir(parents=True)
        Image.new("RGB", (4, 4), color=(pixel,) * 3).save(directory / filename)
    split = tmp_path / "training" / "test_eo_list.txt"
    split.parent.mkdir()
    split.write_text(f"{eo_dir}/{filename}\n")
    pairs = getattr(feeder, dataset)(str(image_root), str(split), load_size=4, crop_size=4)
    assert pairs.split == "test"
    sar, eo = pairs[0]
    assert sar.max() < 0 and eo.min() > 0


def test_legacy_split_directory_and_absolute_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("NO_ALBUMENTATIONS_UPDATE", "1")
    from engine.common.feeders.feeder import SAROptFeeder

    root = tmp_path / "trainB-volume"
    eo = root / "trainB" / "tile.png"
    split = tmp_path / "test-workspace" / "train" / "pairs.pkl"
    split.parent.mkdir(parents=True)
    split.write_bytes(pickle.dumps([str(eo)]))
    pairs = SAROptFeeder(str(root), str(split))
    assert pairs.split == "train"
    assert pairs.eo_paths == [str(eo)]
    assert pairs.sar_paths == [str(root / "trainA" / "tile.png")]


@pytest.mark.parametrize("dataset", ["qxs", "sar2opt"])
def test_main_plan_is_available_without_datasets_or_checkpoints(tmp_path, dataset):
    run_root = tmp_path / "runs"
    empty_data = tmp_path / "data"
    command = [sys.executable, str(ROOT / "train.py"), "plan", "--dataset", dataset,
               "--stage", "lfa2", "--data", str(empty_data), "--runs", str(run_root)]
    env = dict(os.environ, SPACESET_PAPER=str(tmp_path / "absent"), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1")
    completed = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    rows = completed.stdout.splitlines()
    assert [row.partition(":")[0] for row in rows] == ["ept", "spa", "lfa2"]
    dataset_root = run_root / dataset
    for row, stage, step in zip(rows, ("ept", "spa", "lfa2"), (60000, 120000, 130000)):
        milestone = dataset_root / stage / "milestones" / f"checkpoint-{step}"
        assert row.endswith(str(milestone))
    assert not run_root.exists()


@pytest.mark.parametrize("dataset", ["qxs", "sar2opt"])
def test_main_handoffs_reuse_the_native_milestones(dataset, tmp_path):
    from spaceset.config import render
    from spaceset.main_recipes import load_main_recipes
    from spaceset.main_training import selected_stages

    root = tmp_path / dataset
    recipes = load_main_recipes()
    stages = selected_stages("all")
    assert stages == ("ept", "spa", "lfa1", "lfa2")
    assert {stage for _, stage in recipes} == set(stages)
    assert not recipes[dataset, "ept"]["prerequisites"]
    for stage, parent, flags in [
        ("spa", "ept", ("--final-source-checkpoint", "--main-kd-teacher-checkpoint")),
        ("lfa1", "spa", ("--source-checkpoint", "--teacher-checkpoint", "--resume-from-checkpoint")),
        ("lfa2", "spa", ("--source-checkpoint", "--teacher-checkpoint", "--resume-from-checkpoint")),
    ]:
        recipe = recipes[dataset, stage]
        parent_output = root / recipes[dataset, parent]["checkpoint"]["path"]
        source = render(recipe["prerequisites"], {"OUTPUT": root})
        assert source == [str(parent_output)]
        args = recipe["argv"]
        for flag in flags:
            assert render(args[args.index(flag) + 1], {"OUTPUT": root}) == str(parent_output)
        assert render(args[args.index("--work-dir") + 1], {"OUTPUT": root}) == str(root / stage)
        if stage.startswith("lfa"):
            assert args[args.index("--main-stop-at") + 1] == "130000"


def test_incomplete_ept_is_preserved_before_cuda_probe(tmp_path, monkeypatch):
    from spaceset import main_training

    runs = tmp_path / "runs"
    work = runs / "qxs" / "ept"
    work.mkdir(parents=True)
    previous = work / "train.log"
    previous.write_text("interrupted")
    monkeypatch.setattr(main_training, "require_cuda", lambda _: pytest.fail("Unexpected GPU probe"))
    status = main_training.main(["train", "--dataset", "qxs", "--stage", "lfa2",
                                 "--data", str(tmp_path / "data"), "--runs", str(runs)])
    assert status == 1
    assert previous.read_text() == "interrupted"
    assert not (runs / "qxs" / "spa").exists()
