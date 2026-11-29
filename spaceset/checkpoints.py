"""Stage portable metadata and native checkpoint files for the historical trainers."""

import errno
import json
import os
from pathlib import Path
import shutil


def input_view(source, view, bindings, redirect, *, include=None, symlink_tensors=False):
    """Give the trainer relocated metadata alongside the exact original weight files."""
    from engine.runtime import relocate_metadata
    view.mkdir(parents=True, exist_ok=True)
    for item in source.iterdir():
        if (include is not None and item.name not in include) or not item.is_file():
            continue
        dest = view / item.name
        if item.suffix == ".json":
            value = relocate_metadata(json.loads(item.read_text()), bindings)
            dest.write_text(json.dumps(redirect(value), indent=2) + "\n")
        elif symlink_tensors:
            dest.symlink_to(item.resolve(strict=True))
        elif not dest.exists():
            # Several native trainers require regular files. Hard-link read-only
            # inputs on the same volume, falling back to independent regular copies.
            try:
                os.link(item.resolve(), dest)
            except OSError as exc:
                if exc.errno != errno.EXDEV:
                    raise
                shutil.copyfile(item, dest)


def checkpoint_views(bindings, stage_dir, command):
    # Source paths commonly appear twice (raw generator and EMA teacher). Both must
    # resolve to the same directory for native transition and optimizer contracts.
    inputs = {}
    flags = {item for item in command if item.startswith("--") and item.endswith("-checkpoint")}
    for opt, val in zip(command, command[1:]):
        if opt not in flags or not os.path.isabs(val):
            continue
        source = Path(val)
        if not (source / "reflow_pixel_model_config.json").is_file():
            continue
        src = source.resolve()
        if src not in inputs:
            inputs[src] = stage_dir / "inputs" / str(len(inputs)) / source.name

    def redirect(value):
        if isinstance(value, dict):
            return {k: redirect(v) for k, v in value.items()}
        if isinstance(value, list):
            return [redirect(v) for v in value]
        if isinstance(value, str) and os.path.isabs(value):
            view = inputs.get(Path(value).resolve())
            return str(view) if view else value
        return value

    for source, view in inputs.items():
        input_view(source, view, bindings, redirect)
    return [redirect(arg) if i and command[i-1] in flags else arg for i, arg in enumerate(command)]
