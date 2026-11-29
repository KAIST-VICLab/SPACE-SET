"""Explicit one-to-two-rank continuation without changing saved checkpoints.

These helpers depend only on loader geometry and RNG state, and are also used
by the VAE one-step trainer. Changing world size preserves the optimizer budget
and effective batch, but does not promise bitwise-identical training.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import random

import numpy as np
import torch


def _integer(value, name, *, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def sar_distill_resume_topology(
    state, metadata, *, num_processes, batch_size, accumulation_steps,
    batches_per_epoch, allow_transition=False,
):
    """Validate saved geometry and map a completed rank-local batch cursor.

    A one-rank batch-8/accumulation-2 run becomes a two-rank batch-8/
    accumulation-1 run. The prepared loader drops its final unpaired batch.
    Native resumes must retain all geometry; only explicit 1 -> 2 is allowed.
    """
    world = _integer(num_processes, "num_processes")
    batch = _integer(batch_size, "batch_size")
    accum = _integer(accumulation_steps, "accumulation_steps")
    total = _integer(batches_per_epoch, "batches_per_epoch")
    recipe = metadata.get("training_recipe", {})
    old_world = _integer(state.get("num_processes", 1), "saved num_processes")
    old_batch = _integer(state.get("batch_size", batch), "saved batch_size")
    old_accum = _integer(state.get("gradient_accumulation_steps",
                                   recipe.get("gradient_accumulation_steps")),
                         "saved gradient_accumulation_steps")
    old_total = _integer(state.get("batches_per_epoch", total), "saved batches_per_epoch")
    old_cursor = _integer(state.get("step_in_epoch", old_total), "saved step_in_epoch", minimum=0)
    if old_cursor > old_total:
        raise ValueError("Saved batch cursor is outside the source train loader")
    if old_cursor != old_total and old_cursor % old_accum:
        raise ValueError("Source batch cursor must be an optimizer-step boundary")
    if old_batch != batch:
        raise ValueError("Resume requires unchanged per-device batch_size")
    if old_world * old_batch * old_accum != world * batch * accum:
        raise ValueError("Resume must preserve the effective batch size")
    if world == old_world:
        if old_accum != accum or old_total != total:
            raise ValueError("Native resume must preserve accumulation and prepared loader length")
        return old_cursor, None
    if not allow_transition:
        raise ValueError("Changing process count requires explicit topology-transition permission")
    if (old_world, world) != (1, 2):
        raise ValueError("This topology helper supports only an explicit 1 -> 2 process transition")
    if "batches_per_epoch" not in state:
        raise ValueError("Changing process count requires saved batches_per_epoch")
    if old_total // world != total:
        raise ValueError("Target prepared loader length does not match the source batch geometry")
    if old_cursor == old_total:
        cursor = total
    else:
        consumed_batches = old_cursor * old_world
        if consumed_batches % world:
            raise ValueError("Source batch cursor cannot be mapped to the target loader")
        cursor = consumed_batches // world
        if cursor > total or cursor % accum:
            raise ValueError("Mapped batch cursor must be a target optimizer-step boundary")
    return cursor, {
        "global_step": _integer(state.get("global_step"), "global_step", minimum=0),
        "source_num_processes": old_world, "num_processes": world,
        "source_gradient_accumulation_steps": old_accum,
        "gradient_accumulation_steps": accum,
        "batch_size": batch, "effective_batch_size": world * batch * accum,
        "source_step_in_epoch": old_cursor, "step_in_epoch": cursor,
        "source_batches_per_epoch": old_total, "batches_per_epoch": total,
        "additional_dropped_batches_per_epoch": old_total * old_world - total * world,
        "cuda_rng_policy": "source_rank0_preserved_new_rank_sha256_derived",
    }


def restore_sar_distill_rng(checkpoint, accelerator, *, source_num_processes):
    """Restore native ranks or derive a reproducible stream for a new rank.

    Accelerate silently tolerates a missing rank RNG file. Validate all source
    files here and explicitly restore each rank's current device instead. Source
    rank zero retains its RNG; newly introduced rank one receives independent,
    deterministic streams derived from the saved file bytes and its rank.
    """
    old_world = _integer(source_num_processes, "source_num_processes")
    world = _integer(int(accelerator.num_processes), "num_processes")
    rank = _integer(int(accelerator.process_index), "process_index", minimum=0)
    local_rank = _integer(int(getattr(accelerator, "local_process_index", rank)),
                          "local_process_index", minimum=0)
    if rank >= world:
        raise ValueError("Process index must be below the process count")
    if old_world != world and (old_world, world) != (1, 2):
        raise ValueError("RNG restoration supports native resume or a 1 -> 2 process transition")
    checkpoint = Path(checkpoint)
    paths = [checkpoint / f"random_states_{i}.pkl" for i in range(old_world)]
    device = torch.device(accelerator.device)
    required = {"random_state", "numpy_random_seed", "torch_manual_seed"}
    if device.type == "cuda":
        required.add("torch_cuda_manual_seed")
    loaded = []
    for path in paths:
        if not path.is_file():
            raise ValueError(f"Missing saved rank RNG state: {path}")
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or not required.issubset(saved):
            raise ValueError(f"Incomplete saved rank RNG state: {path}")
        loaded.append(saved)
    source_rank = rank if rank < old_world else 0
    saved = loaded[source_rank]
    new_rank = rank >= old_world
    cuda_state = None
    if device.type == "cuda":
        states = saved["torch_cuda_manual_seed"]
        if not isinstance(states, (list, tuple)) or not states:
            raise ValueError("Saved checkpoint has no CUDA RNG state")
        if len(states) == 1:
            cuda_state = states[0]
        elif len(states) == old_world and local_rank < len(states):
            cuda_state = states[local_rank]
        else:
            raise ValueError("Saved CUDA RNG device layout is incompatible with the source process count")
    seed = None
    if new_rank:
        digest = hashlib.sha256(b"reflow_rank_rng_v1\0" + paths[0].read_bytes()
                                + rank.to_bytes(8, "little")).digest()
        seed = int.from_bytes(digest[:8], "little") % (2**63)
        random.seed(seed)
        np.random.seed(seed % (2**32))
        cpu_generator = torch.Generator(device="cpu").manual_seed(seed)
        torch.set_rng_state(cpu_generator.get_state())
        if device.type == "cuda":
            cuda_state = torch.Generator(device=device).manual_seed(seed).get_state()
    else:
        random.setstate(saved["random_state"])
        np.random.set_state(saved["numpy_random_seed"])
        torch.set_rng_state(saved["torch_manual_seed"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(cuda_state, device=device)
    if "step" in saved:
        accelerator.step = _integer(saved["step"], "saved accelerator step", minimum=0)
    return {"source_rank": source_rank, "derived_seed": seed,
            "policy": "sha256_derived_new_rank" if new_rank else "preserved_saved_rank"}
