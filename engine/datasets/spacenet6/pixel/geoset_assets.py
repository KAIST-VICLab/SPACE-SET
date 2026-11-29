"""Inputs shared by the SpaceNet6 preflight and the official GeoSET scoring adapter."""
import hashlib
from importlib.util import find_spec

OFFICIAL_EVALUATOR_SHA = "eac32d2f466597738cff633f14c16a4ec26c77a538fe2736a7a04de1200fc9ee"
DINO_SHA = "eadcf0ffc02418b6c22a885ea1a7aaeeef84fbf0f5bb4d0b7d1d36e68a964f48"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def verify_scorer(scorer, weights):
    for path, expected in ((scorer, OFFICIAL_EVALUATOR_SHA), (weights, DINO_SHA)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing official GeoSET scoring input: {path}")
        if digest(path) != expected:
            raise ValueError(f"Unexpected SHA-256 for GeoSET scoring input: {path}")


def check_eval_assets(repo, dino_repo, weights):
    scorer = repo / "scripts/evaluate.py"
    verify_scorer(scorer, weights)
    if not (dino_repo / "dinov3/hub/backbones.py").is_file():
        raise FileNotFoundError(f"Missing DINOv3 evaluation checkout: {dino_repo}")
    for module in ("pyiqa", "lpips", "pytorch_fid", "torchmetrics"):
        if find_spec(module) is None:
            raise ModuleNotFoundError(f"GeoSET scoring requires {module} in this Python environment")
