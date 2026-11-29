"""Resolve experiment settings and relocate recipe parameters."""

import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOTS = {
    "REFLOW_MODEL": ("JeonghyeokDo--ReFlowSET", "d38604f02a11747ce51bd97c0f9dd842e7c86d14"),
    "DINO_SAT": ("facebook--dinov3-vitl16-pretrain-sat493m", "f692fa42da72c6797b67cd73494a168d1120d3ee"),
    "DINO_LVD": ("facebook--dinov3-vitl16-pretrain-lvd1689m", "ea8dc2863c51be0a264bab82070e3e8836b02d51"),
}
TOKEN = re.compile(r"\$\{([A-Z_][A-Z_0-9]*)\}")


def render(value, bindings):
    if isinstance(value, str):
        return TOKEN.sub(lambda m: str(bindings[m[1]]), value)
    if isinstance(value, list):
        return [render(item, bindings) for item in value]
    if isinstance(value, dict):
        return {key: render(item, bindings) for key, item in value.items()}
    return value


def locations(profile, *, overrides=None):
    defaults = json.loads((ROOT / "paths.example.json").read_text())
    if profile.exists() or profile != ROOT / "paths.local.json":
        defaults.update(json.loads(profile.read_text()))
    bindings = {}
    overrides = overrides or {}
    for key, value in defaults.items():
        path = Path(overrides.get(key, os.environ.get(f"SPACESET_{key}", value))).expanduser()
        bindings[key] = (profile.parent / path).resolve()
    for key, (name, revision) in SNAPSHOTS.items():
        default = bindings["HF_HOME"] / "hub" / f"models--{name}" / "snapshots" / revision
        bindings[key] = Path(os.getenv(f"SPACESET_{key}", bindings.get(key, default))).expanduser().resolve()
    bindings["PYTHON"] = Path(sys.executable)
    if "PAPER" in bindings:
        bindings["CHECKPOINTS"] = bindings["PAPER"].parent
    return bindings
