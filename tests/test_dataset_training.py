"""Exercise the developer checkout's additional training entry points."""

from pathlib import Path
import subprocess
import sys

import pytest

from spaceset import dataset_training, main_training


@pytest.mark.parametrize(
    ("dataset", "native_args", "data_flag"),
    [
        ("sareo", ["--run", "--final-stage", "two-step", "--stage", "two-step"], "--root"),
        ("spacenet6", ["train", "--stage", "lfa2"], "--data"),
    ],
)
def test_resume_passes_native_directory_and_cache(tmp_path, monkeypatch, dataset, native_args, data_flag):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SPACESET_HF_HOME", "hf")
    calls = []

    def record(command, env):
        calls.append((command, env))
        return subprocess.CompletedProcess(command, 17)

    monkeypatch.setattr(dataset_training.subprocess, "run", record)
    status = main_training.main(["train", "--dataset", dataset, "--stage", "lfa2",
                                 "--data", "data", "--run-dir", "old", "--resume",
                                 "--gpus", "4,5", "--torch-home", "torch"])
    assert status == 17
    [(command, env)] = calls
    name = dataset_training.canonical_name(dataset)
    assert command == [
        sys.executable, str(dataset_training.ENTRYPOINTS[name]), *native_args,
        "--run-dir", str(tmp_path / "old"), "--gpus", "4,5", data_flag, str(tmp_path / "data"), "--resume",
    ]
    assert env["HF_HOME"] == str(tmp_path / "hf")
    assert env["TORCH_HOME"] == str(tmp_path / "torch")


@pytest.mark.parametrize("dataset", ["sar2eo", "spacenet6"])
def test_native_plan_creates_no_run(tmp_path, dataset):
    root = Path(__file__).resolve().parents[1]
    runs = tmp_path / "runs"
    result = subprocess.run([sys.executable, str(root / "train.py"), "plan", "--dataset", dataset,
                             "--runs", str(runs), "--data", str(tmp_path / "data"), "--gpus", "0,1"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert str(runs / dataset) in result.stdout
    assert not runs.exists()


@pytest.mark.parametrize(("dataset", "stage"), [("sar2eo", "lfa1"), ("qxs", "latent")])
def test_reject_stage_from_other_curriculum(dataset, stage):
    with pytest.raises(SystemExit) as error:
        main_training.parse_args(["plan", "--dataset", dataset, "--stage", stage])
    assert error.value.code == 2


def test_training_respects_visible_device_count(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(SystemExit) as error:
        main_training.parse_args(["train", "--dataset", "sar2eo"])
    assert error.value.code == 2
    assert main_training.parse_args(["plan", "--dataset", "sar2eo"]).gpus == "0,1"


@pytest.mark.parametrize(("dataset", "directory"), [("sar2eo", "sar2eo"), ("spacenet6", "GeoSET/spacenet6")])
def test_plan_resolves_shared_data_directory(tmp_path, monkeypatch, dataset, directory, capfd):
    monkeypatch.setenv("SPACESET_DATA", str(tmp_path))
    assert main_training.main(["plan", "--dataset", dataset]) == 0
    assert str(tmp_path / directory) in capfd.readouterr().out
