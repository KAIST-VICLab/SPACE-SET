"""Measure the first two production updates of the 512px SPA-GAN and LFA workloads."""
import json
import os
import time
from pathlib import Path

import torch


def smoke_stop(args, completed_step):
    if not getattr(args, "spacenet6_space_set", False):
        return None
    start = {"sar": 100000, "full": 120000}.get(args.final_phase)
    if start is not None and start <= completed_step < start + 2:
        return start + 2
    return None


def begin_boundary_memory(args, trainer, completed_step):
    if smoke_stop(args, completed_step) is None or getattr(trainer, "_spacenet6_smoke_start", None) is not None:
        return
    device = trainer.accelerator.device
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    trainer._spacenet6_smoke_start = (completed_step, time.monotonic())


def write_boundary_memory(args, trainer, step):
    first, started = trainer._spacenet6_smoke_start
    if smoke_stop(args, first) != step:
        raise ValueError(f"Unexpected {args.final_phase} smoke checkpoint at {step}")
    accelerator = trainer.accelerator
    device = accelerator.device
    rank = accelerator.process_index
    record = dict(phase=args.final_phase, start_step=first, global_step=step, rank=rank,
                  optimizer_updates=step - first, device=str(device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        record.update(gpu=torch.cuda.get_device_name(device),
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
                      device_capacity_bytes=torch.cuda.get_device_properties(device).total_memory)
    record["elapsed_seconds"] = time.monotonic() - started
    directory = Path(args.work_dir) / "boundary_smoke"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{step}-rank{rank}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)
    print(f"SpaceNet6 workload check {path}: {record}", flush=True)
