"""Publish independent, permanent copies of completed ReFlow checkpoints.

The caller must hold the training run's shared checkpoint-save lock throughout
this operation. This helper deliberately does not acquire that lock again.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

from reflow_checkpoint_storage import fixmod_joint_checkpoint_files, cdiff_checkpoint_files


_REQUIRED_FILES = (
    "model.safetensors",
    "optimizer.bin",
    "custom_checkpoint_0.pkl",
    "random_states_0.pkl",
    "reflow_pixel_model_config.json",
    "training_state.json",
)


def _completed_step(directory: Path) -> int | None:
    """Check full-state files and small JSON metadata without loading tensors."""
    if directory.is_symlink():
        raise ValueError(f"Checkpoint directory must not be a symlink: {directory}")
    if not directory.is_dir():
        return None
    required = list(_REQUIRED_FILES)
    for name in required:
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"Checkpoint files must not be symlinks: {path}")
        if not path.is_file() or path.stat().st_size == 0:
            return None
    try:
        state = json.loads((directory / "training_state.json").read_text())
        metadata = json.loads((directory / "reflow_pixel_model_config.json").read_text())
    except (json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(state, dict) or not isinstance(metadata, dict):
        return None
    step = state.get("global_step")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        return None
    if metadata.get("checkpoint_scope") == "model_only":
        return None
    processes = state.get("num_processes", 1)
    if isinstance(processes, bool) or not isinstance(processes, int) or processes < 1:
        return None
    required.extend(f"random_states_{rank}.pkl" for rank in range(processes))
    if metadata.get("ema_enabled", False):
        required.extend(("ema.safetensors", "ema_state.json"))
    if metadata.get("patchgan_loss_weight", 0.0) > 0:
        required.extend(("model_1.safetensors", "optimizer_1.bin"))
    try:
        required.extend(fixmod_joint_checkpoint_files(metadata))
        required.extend(cdiff_checkpoint_files(metadata))
    except (TypeError, ValueError):
        return None
    for name in required:
        path = directory / name
        if path.is_symlink():
            raise ValueError(f"Checkpoint files must not be symlinks: {path}")
        if not path.is_file() or path.stat().st_size == 0:
            return None
    return step


def _file_sizes(directory: Path) -> dict[str, int]:
    """Reject linked/special entries so a copy cannot escape the checkpoint."""
    sizes = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Checkpoint entries must not be symlinks: {path}")
        if path.is_file():
            sizes[str(path.relative_to(directory))] = path.stat().st_size
        elif not path.is_dir():
            raise ValueError(f"Checkpoint contains a non-regular entry: {path}")
    return sizes


def archive_checkpoint(
    work_dir: str | os.PathLike[str],
    step: int,
    *,
    source_directory: str | os.PathLike[str] | None = None,
) -> Path | None:
    """Copy a completed checkpoint to ``milestones/checkpoint-<step>``.

    Return ``None`` if the source is not yet complete or its saved global step
    does not match. A valid existing milestone is returned unchanged, even if
    its original numbered checkpoint has since been pruned. An invalid existing
    milestone is never overwritten.

    ``source_directory`` may select an immediate child of this work directory,
    such as ``latest`` at the final training step. All files, including optimizer,
    scheduler, and every rank's RNG state, are copied independently with copy2.
    Future source overwrites therefore cannot mutate the archived checkpoint.
    A temporary sibling directory is validated and atomically renamed only when
    the entire copy is complete. The caller already holds the shared save lock.
    """
    if isinstance(step, bool) or not isinstance(step, int) or step < 1:
        raise ValueError("Milestone step must be a positive integer")
    root = Path(work_dir).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"work_dir must be a directory: {root}")
    milestones = root / "milestones"
    if milestones.is_symlink():
        raise ValueError(f"Milestone directory must not be a symlink: {milestones}")
    destination = milestones / f"checkpoint-{step}"
    if destination.exists() or destination.is_symlink():
        if _completed_step(destination) != step:
            raise ValueError(f"Existing milestone is incomplete or has a different step: {destination}")
        _file_sizes(destination)
        return destination

    source = root / f"checkpoint-{step}" if source_directory is None else Path(source_directory).expanduser()
    if not source.is_absolute() and source.parent == Path("."):
        source = root / source
    if source.is_symlink() or source.parent.resolve() != root:
        raise ValueError(f"Source must be an ordinary immediate child of work_dir: {source}")
    if _completed_step(source) != step:
        return None
    original_sizes = _file_sizes(source)
    milestones.mkdir(exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".checkpoint-{step}-", dir=milestones))
    try:
        shutil.copytree(source, temporary, copy_function=shutil.copy2, dirs_exist_ok=True)
        if _completed_step(temporary) != step or _file_sizes(temporary) != original_sizes:
            raise RuntimeError(f"Copied milestone failed completeness verification: {temporary}")
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Milestone appeared while copying; refusing to overwrite: {destination}")
        temporary.rename(destination)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return destination
