"""Full-state restart files and final EMA export for the two-rank SpaceNet6 run."""
import json
import os
from pathlib import Path
import random
import shutil
import tempfile

import numpy as np
import torch
import torch.distributed as dist


def atomic_json(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=f".{path.name}.", delete=False) as file:
        json.dump(data, file, indent=2)
        file.write("\n")
        file.flush()
        os.fsync(file.fileno())
    os.replace(file.name, path)


def local_rng(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None}


def restore_rng(rng, device):
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)


def checkpoints(root):
    return sorted((root / "checkpoints").glob("state-[0-9][0-9][0-9][0-9][0-9][0-9][0-9].pt"))


def save_state(root, contract, step, cursor, model, ema, optimizer, scheduler, device):
    rngs = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(local_rng(device), rngs, dst=0)
    if dist.get_rank() == 0:
        directory = root / "checkpoints"
        directory.mkdir(exist_ok=True)
        name = f"state-{step:07d}.pt"
        with tempfile.NamedTemporaryFile(dir=directory, prefix=".saving-", delete=False) as file:
            temp = Path(file.name)
            try:
                torch.save({"recipe": contract, "step": step, "rank_microbatch_cursor": cursor,
                            "student": model.state_dict(), "ema": ema.state_dict(),
                            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                            "rngs": rngs}, file)
                file.flush()
                os.fsync(file.fileno())
            except BaseException:
                temp.unlink(missing_ok=True)
                raise
        temp.replace(directory / name)
        atomic_json(root / "latest.json", {"step": step, "checkpoint": f"checkpoints/{name}",
                                           "rank_microbatch_cursor": cursor})
        milestone = contract["config"]["train"]["milestone_every"]
        for old in checkpoints(root)[:-2]:
            if int(old.stem.split("-")[1]) % milestone:
                old.unlink()
        print(f"Saved complete step {step} to {directory / name}", flush=True)
    dist.barrier()


def restore_state(path, contract, model, ema, optimizer, scheduler, device):
    state = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    if state["recipe"] != contract:
        raise ValueError(f"The current SpaceNet6 recipe differs from {path}")
    step, cursor = state["step"], state["rank_microbatch_cursor"]
    if (cursor != step * contract["accumulation"]
            or state["scheduler"]["last_epoch"] != step or len(state["rngs"]) != dist.get_world_size()):
        raise ValueError(f"Invalid scheduler, rank RNG or data cursor at {path}")
    model.load_state_dict(state["student"])
    if ema is not None:
        ema.load_state_dict(state["ema"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rngs"][dist.get_rank()], device)
    return step, cursor


def export_pipeline(root, step, ema, ae):
    from train import ReFlowSETPipeline, FlowBridgeScheduler, REPO
    name = f"step_{step:07d}"
    destination = root / name
    if destination.is_dir():
        return destination
    staging = Path(tempfile.mkdtemp(prefix=".export-", dir=root))
    try:
        pipeline = ReFlowSETPipeline(transformer=ema, vae=ae, scheduler=FlowBridgeScheduler(t_end=1.))
        pipeline.save_pretrained(staging)
        # Ship the same custom classes used by the original diffusers pipeline layout.
        modules = {"transformer": ("transformer_reflowset", "ReFlowSETTransformer2DModel"),
                   "vae": ("autoencoder_flux2", "AutoencoderFlux2"),
                   "scheduler": ("scheduler_flow_bridge", "FlowBridgeScheduler")}
        index = json.loads((staging / "model_index.json").read_text())
        for component, (module, cls) in modules.items():
            source = REPO / "src/reflowset" / f"{module}.py"
            shutil.copyfile(source, staging / component / source.name)
            shutil.copyfile(source, staging / source.name)
            index[component] = [module, cls]
        atomic_json(staging / "model_index.json", index)
        for filename in ("pipeline.py", "pipeline_reflowset.py"):
            shutil.copyfile(REPO / "src/reflowset/pipeline_reflowset.py", staging / filename)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
