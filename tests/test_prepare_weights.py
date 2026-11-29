"""Check model selection without downloading gated weights."""

import pytest

from scripts.prepare_weights import FILES, snapshot_files


@pytest.mark.parametrize(("dataset", "arm", "latent"), [
    ("qxs", "qxs-saropt", False), ("sar2opt", "sar2opt", False),
    ("sar2eo", "qxs-saropt", True), ("spacenet6", "sar2opt", True),
])
def test_selected_reflow_and_dino_files(dataset, arm, latent):
    files = snapshot_files(dataset)
    assert ("DINO_LVD" in files) == latent
    assert files["DINO_SAT"] == FILES["DINO_SAT"]
    components = {name.rsplit("/", 1)[0] for name in files["REFLOW_MODEL"]}
    assert components == ({f"{arm}/vae"} if latent else {f"{arm}/vae", f"{arm}/transformer"})


def test_all_weights_include_backbones_and_both_dino_teachers():
    assert snapshot_files("all") == FILES
    assert snapshot_files(None).keys() == {"REFLOW_MODEL", "DINO_SAT"}
