"""Resolve versioned trainer sources into the import paths recorded by checkpoints."""

from __future__ import annotations

import json
from pathlib import Path

ENGINE = Path(__file__).resolve().parent
# A standalone distribution uses recipe names for the same native source profiles.
ARCHIVE_PROFILES = {"qxs": "L181", "sar2opt_ept": "L193C", "sar2opt_adaptation": "L182Q"}
# Archived trainers use top-level Python imports and resolve configuration files
# relative to their entry points. Keep that on-disk API in each isolated run.
LEGACY_MODULE_DIRS = frozenset({
    "checkpoints", "data", "evaluation", "launchers", "models", "objectives", "training",
})


def lineage_sources(lineage: str, root: Path = ENGINE) -> dict[Path, Path]:
    """Map runtime paths to source files, selecting the lineage's overrides."""
    profiles = json.loads((root / "lineages.json").read_text())
    if lineage not in profiles:
        lineage = ARCHIVE_PROFILES.get(lineage, lineage)
    if lineage not in profiles:
        raise ValueError(f"Unknown lineage {lineage!r}. Available: {', '.join(profiles)}")
    profile = profiles[lineage]
    common = root / "common"
    sources = {}
    for directory in (common, root / "ReFlowSET"):
        for source in sorted(directory.rglob("*")):
            rel = source.relative_to(common if directory == common else root)
            if not source.is_file() or "__pycache__" in rel.parts or rel.suffix == ".pyc":
                continue
            if rel.parts[0] in LEGACY_MODULE_DIRS:
                rel = Path(rel.name)
            if rel in sources:
                raise ValueError(f"Duplicate runtime path {rel}: {sources[rel]} and {source}")
            sources[rel] = source

    # A stale manifest should fail at selection time, before writing any files.
    for name in profile["exclude"]:
        del sources[Path(name)]
    for name, override in profile["overrides"].items():
        rel = Path(name)
        if rel not in sources:
            raise ValueError(f"{lineage} overrides missing source {rel}")
        source = root / override
        if not source.is_file():
            raise FileNotFoundError(source)
        sources[rel] = source
    return sources
