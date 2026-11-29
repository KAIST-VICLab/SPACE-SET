"""Coordinate checkpoint disk usage across independent training processes."""

from __future__ import annotations

import fcntl
import math
from contextlib import contextmanager
from collections.abc import Mapping
from os import PathLike
from pathlib import Path
from typing import Iterator


def cdiff_checkpoint_files(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """Training-only confidence model/Adam files must be saved together with G."""
    contract = metadata.get("cdiff")
    if contract is None:
        return ()
    if not isinstance(contract, Mapping) or type(contract.get("enabled")) is not bool:
        raise ValueError("cdiff must contain a boolean enabled field")
    if not contract["enabled"]:
        return ()
    joint = metadata.get("fixmod_joint")
    adversarial = metadata.get("patchgan_loss_weight", 0.0)
    has_joint = isinstance(joint, Mapping) and joint.get("enabled", False)
    expected_index = 1
    if adversarial > 0 or has_joint:
        # The explicit wrapup layout is G=0, SAR D=1, FixMod=2, Conv variance=3.
        # In particular, merely changing a legacy head's index does not opt it
        # into an otherwise unsupported GAN or FixMod recipe.
        if (isinstance(adversarial, bool) or not isinstance(adversarial, (int, float))
                or not math.isfinite(adversarial) or adversarial <= 0
                or metadata.get("patchgan_discriminator_type") != "sar_conditional"
                or not has_joint
                or type(contract.get("format_version")) is not int or contract["format_version"] != 3
                or contract.get("variant") != "uknow_beta_nll"
                or contract.get("head") != "frozen_rgb_projection_time_conv"):
            raise ValueError("C-Diff confidence checkpoints cannot share the discriminator/FixMod model index; "
                             "only the SAR GAN + FixMod + U-Know Conv wrapup uses index 3")
        if _fixmod_joint_index(metadata) != 2:
            raise ValueError("C-Diff wrapup requires joint FixMod at model and optimizer index 2")
        expected_index = 3
    for field in ("model_index", "optimizer_index"):
        if type(contract.get(field)) is not int or contract[field] != expected_index:
            raise ValueError(f"C-Diff {field} must be {expected_index}, after its preceding training modules")
    return (f"model_{expected_index}.safetensors", f"optimizer_{expected_index}.bin")


def fixmod_joint_checkpoint_files(metadata: Mapping[str, object]) -> tuple[str, ...]:
    """Return additional files needed for a resumable joint FixMod checkpoint.

    FixMod is registered after the existing generator and optional discriminator,
    preserving their Accelerate file indices. Its standalone export is also part
    of a completed save, because evaluation applies it after final sampling.
    Reject an ambiguous index instead of mistaking discriminator files for the
    new module's state. No tensor libraries are needed for storage checks.
    """
    expected_index = _fixmod_joint_index(metadata)
    if expected_index is None:
        return ()
    # Also reject an old confidence index that would collide with D or FixMod.
    # This is intentionally one-way: cdiff_checkpoint_files calls only the
    # private FixMod validator, so the two public helpers cannot recurse.
    cdiff_checkpoint_files(metadata)
    return (
        f"model_{expected_index}.safetensors",
        f"optimizer_{expected_index}.bin",
        "fixmod.safetensors",
        "fixmod_config.json",
    )


def _fixmod_joint_index(metadata: Mapping[str, object]) -> int | None:
    """Validate the FixMod part without consulting the confidence contract."""
    joint = metadata.get("fixmod_joint")
    if joint is None:
        return None
    if not isinstance(joint, Mapping) or type(joint.get("enabled")) is not bool:
        raise ValueError("fixmod_joint must contain a boolean enabled field")
    if not joint["enabled"]:
        return None
    if type(joint.get("format_version")) is not int or joint["format_version"] not in (1, 2):
        raise ValueError("Unsupported joint FixMod checkpoint format")
    if joint["format_version"] == 2 and joint.get("architecture") != "residual_unet":
        raise ValueError("Joint FixMod format 2 requires architecture residual_unet")
    for field in ("width", "num_blocks"):
        if type(joint.get(field)) is not int or joint[field] < 1:
            raise ValueError(f"Joint FixMod {field} must be a positive integer")
    expected_index = 2 if metadata.get("patchgan_loss_weight", 0.0) > 0 else 1
    for field in ("model_index", "optimizer_index"):
        if type(joint.get(field)) is not int or joint[field] != expected_index:
            raise ValueError(
                f"Joint FixMod {field} must be {expected_index}, after the "
                "generator and any enabled discriminator"
            )
    return expected_index


@contextmanager
def checkpoint_save_lock(lock_path: str | PathLike[str] | None) -> Iterator[None]:
    """Serialize an entire save-and-prune transaction using a shared file.

    ``None`` leaves existing behavior unchanged. Independent runs must use the
    same path and hold this context until their new checkpoint is complete and
    retention has finished. The lock is advisory: it coordinates cooperating
    writers and does not reserve space against unrelated disk usage.

    Keep the lock file after releasing it. Unlinking or replacing it could let
    a new writer lock a different inode while another writer waits on the old
    one. Closing the descriptor also releases the kernel lock if a process
    exits, so a leftover file is not a stale held lock.
    """
    if lock_path is None:
        yield
        return

    path = Path(lock_path).expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
