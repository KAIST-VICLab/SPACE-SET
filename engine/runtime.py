"""Prepare private, movable copies of the paper trainers and their matching sources."""

from __future__ import annotations

import ast
import functools
import io
import json
from pathlib import Path
import re
import shlex
import sys
import tokenize

from .sources import lineage_sources

ROOT = Path(__file__).resolve().parent
MARKER = re.compile(r"__SPACESET_([A-Z_]+)__")
REFLOW_REVISION = "d38604f02a11747ce51bd97c0f9dd842e7c86d14"
SAT_REVISION = "f692fa42da72c6797b67cd73494a168d1120d3ee"
LVD_REVISION = "ea8dc2863c51be0a264bab82070e3e8836b02d51"
SNAPSHOTS = {
    ("models--JeonghyeokDo--ReFlowSET", REFLOW_REVISION): "REFLOW_MODEL",
    ("models--facebook--dinov3-vitl16-pretrain-sat493m", SAT_REVISION): "DINO_SAT",
    ("models--facebook--dinov3-vitl16-pretrain-lvd1689m", LVD_REVISION): "DINO_LVD",
}


@functools.lru_cache(maxsize=1)
def _paper_paths():
    table = json.loads((ROOT / "run_paths.json").read_text())
    return sorted(table.items(), key=lambda item: -len(item[0]))


def relocate_metadata(value, paths):
    """Rebase known archived inputs in a private JSON copy, preserving native field types.

    Only absolute paths to known paper runs, dataset/split trees, and pinned
    model snapshots are changed. HF repository identifiers and unknown revisions
    retain their original meaning. PAPER is the directory containing main/, supp/, etc.
    """
    if isinstance(value, list):
        return [relocate_metadata(item, paths) for item in value]
    if isinstance(value, dict):
        return {k: relocate_metadata(v, paths) for k, v in value.items()}
    if not isinstance(value, str) or not value.startswith("/"):
        return value
    parts = value.split("/")
    if "snapshots" in parts:
        i = parts.index("snapshots")
        if 0 < i < len(parts) - 1:
            key = SNAPSHOTS.get((parts[i-1], parts[i+1]))
            if key and key in paths:
                return "/".join([str(paths[key]).rstrip("/"), *parts[i+2:]])
    for dataset in ("QXSLAB_SAROPT", "SAR2OPT"):
        if dataset in parts and "DATA" in paths:
            i = parts.index(dataset)
            legacy_data_volume = len(parts) > 2 and re.fullmatch(r"data[0-9]+", parts[1]) and i == 3
            if i and (parts[i-1] in {"dataset", "datasets"} or legacy_data_volume):
                return "/".join([str(paths["DATA"]).rstrip("/"), *parts[i:]])
    if "ReFlowSET" in parts and "REFLOWSET" in paths:
        i = parts.index("ReFlowSET")
        if parts[i+1:i+2] == ["splits"]:
            return "/".join([str(paths["REFLOWSET"]).rstrip("/"), *parts[i+1:]])
    if "PAPER" in paths and ("sar2eo_runs" in parts or "work_dir" in parts):
        parts = parts[parts.index("sar2eo_runs" if "sar2eo_runs" in parts else "work_dir")+1:]
        if parts[:1] == ["ablations"]:
            parts = parts[1:]
        relative = "/".join(parts)
        for original, paper_id in _paper_paths():
            if relative == original or relative.startswith(original.rstrip("/") + "/"):
                root = paths["PAPER"]
                if paper_id.startswith("${CHECKPOINTS}/"):
                    root = paths.get("CHECKPOINTS", Path(root).parent)
                    paper_id = paper_id.removeprefix("${CHECKPOINTS}/")
                return str(root).rstrip("/") + "/" + paper_id + relative[len(original):]
    return value


def _replace(text, bindings):
    return MARKER.sub(lambda m: bindings[m[1]], text)


def _render(text, suffix, bindings):
    """Substitute archived path defaults using the target language's quoting rules."""
    if not MARKER.search(text):
        return text
    if suffix == ".py":
        tokens = []
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.STRING and MARKER.search(token.string):
                value = ast.literal_eval(token.string)
                token = token._replace(string=repr(_replace(value, bindings)))
            tokens.append(token)
        return tokenize.untokenize(tokens)
    if suffix in {".yaml", ".yml"}:
        lines = []
        for line in text.splitlines(keepends=True):
            if MARKER.search(line):
                prefix, separator, value = line.rstrip("\r\n").partition(": ")
                if not separator or not value.startswith("__SPACESET_"):
                    raise ValueError(f"Unsupported YAML path template in {prefix!r}")
                # A JSON string is a valid quoted YAML scalar.
                line = prefix + separator + json.dumps(_replace(value, bindings)) + "\n"
            lines.append(line)
        return "".join(lines)
    if suffix == ".sh":
        keys = sorted(set(MARKER.findall(text)))
        declarations = "".join(f"SPACESET_BIND_{key}={shlex.quote(bindings[key])}\n" for key in keys)
        first, newline, body = text.partition("\n")
        return first + newline + declarations + MARKER.sub(lambda m: "${SPACESET_BIND_"+m[1]+"}", body)
    return _replace(text, bindings)


def materialize(lineage, destination, paths=None):
    """Write one isolated source tree into a new or empty destination; return its absolute path."""
    sources = lineage_sources(lineage)
    target = Path(destination).expanduser().resolve()
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"Runtime directory must be new or empty: {target}")
    paths = paths or {}
    bindings = {
        "DATA": target / "datasets", "PAPER": target / "checkpoints" / "paper",
        "OUTPUT": target / "outputs", "HF_HOME": target / "cache" / "huggingface",
        "TORCH_HOME": target / "cache" / "torch", "PYTHON": Path(sys.executable),
        **paths, "ENGINE": target, "REFLOWSET": target / "ReFlowSET",
    }
    for (repo, rev), key in SNAPSHOTS.items():
        bindings.setdefault(key, Path(bindings["HF_HOME"]) / "hub" / repo / "snapshots" / rev)
    bindings = {key: str(Path(path).expanduser().absolute()) for key, path in bindings.items()
                if path is not None}
    # Render before touching the destination so an invalid template cannot
    # leave a partially prepared source tree.
    files = [(rel, source, _render(source.read_text(), source.suffix, bindings))
             for rel, source in sources.items()]
    target.mkdir(parents=True, exist_ok=True)
    for rel, source, content in files:
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)
        if source.suffix == ".sh":
            dest.chmod(0o755)
    return target
