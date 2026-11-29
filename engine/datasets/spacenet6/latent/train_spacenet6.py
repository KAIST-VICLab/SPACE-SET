"""Train the ReFlowSET Token baseline from scratch on the SpaceNet6 paired split."""
from __future__ import annotations

import argparse
import copy
from contextlib import nullcontext
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reflowset/scripts"))

from spacenet6_data import GeoSETChipPairs, data_stream
from spacenet6_state import atomic_json, checkpoints, export_pipeline, restore_state, save_state
from train import (BRIDGE_T_EPS, IMAGENET_MEAN, IMAGENET_STD, REPO, ReFlowSETTransformer2DModel,
                   RepaProjector, cosine_warmup, ema_update, initialize_weights, load_autoencoder)


GEOSET_SPLIT_SHA256 = {
    "train": "8720d40d11fd6dc2288c1cd0467a31252e3f3ed43e81dbded6a39bf92672b797",
    "test": "e154dacbf982cfa5946225cad26ddcf0cda0e7b447a6f14ad78919beaa48054f",
}


def recipe(options):
    cfg = json.loads(Path(__file__).with_name("recipe.json").read_text())
    data, train = cfg["data"], cfg["train"]
    data["root"] = str(options.data_root.resolve())
    for split in ("train", "test"):
        data[f"{split}_list"] = str((options.split_root / f"{split}.txt").resolve())
    train["output_dir"] = str(options.output_dir.resolve())
    hf_home = Path(os.environ.get("HF_HOME") or Path.home() / ".cache/huggingface").expanduser()
    cfg["model"]["ae"] = str((hf_home / cfg["model"]["ae"]).resolve())
    cfg["repa_teacher"]["hf_snapshot"] = str((hf_home / cfg["repa_teacher"]["hf_snapshot"]).resolve())
    accumulation = train["global_batch_size"] // (2 * train["micro_batch_size"])
    split_hashes, split_entries = {}, []
    split_counts = {"train": 2558, "test": 495}
    for split, expected in split_counts.items():
        listing = Path(data[f"{split}_list"])
        entries = listing.read_text().splitlines()
        if len(entries) != expected or len(set(entries)) != expected:
            raise ValueError(f"Expected {expected} distinct pairs in {listing}")
        split_hashes[split] = hashlib.sha256(listing.read_bytes()).hexdigest()
        if split_hashes[split] != GEOSET_SPLIT_SHA256[split]:
            raise ValueError(f"Unexpected official GeoSET {split} manifest digest")
        GeoSETChipPairs(data["root"], listing, split, train["seed"])
        split_entries.append(set(entries))
    if split_entries[0] & split_entries[1]:
        raise ValueError("SpaceNet6 train and test overlap")
    if not (Path(cfg["model"]["ae"]) / "diffusion_pytorch_model.safetensors").is_file():
        raise ValueError("Missing frozen FLUX.2 autoencoder")
    teacher = Path(cfg["repa_teacher"]["hf_snapshot"])
    if not (teacher / "model.safetensors").is_file():
        raise ValueError(f"Missing LVD-1689M teacher at {teacher}")
    specs = json.loads((teacher / "config.json").read_text())
    if (specs["hidden_size"], specs["num_hidden_layers"], specs["patch_size"]) != (1024, 24, 16):
        raise ValueError("Expected the DINOv3 ViT-L/16 teacher")
    data_recipe = "geoset_official_png256_PIL_L_repeated3_EO_RGB_paired_D4_v1"
    return {"format": 1, "config": cfg, "splits_sha256": split_hashes, "world_size": 2,
            "accumulation": accumulation, "data_recipe": data_recipe,
            "initialization": "random_DiT_and_projector", "teacher": "frozen_DINOv3_LVD1689M"}


class AlignedVelocity(nn.Module):
    def __init__(self, model_cfg, loss_cfg):
        super().__init__()
        args = {key: value for key, value in model_cfg.items() if key != "ae"}
        args["axes_dim"] = tuple(args["axes_dim"])
        self.dit = ReFlowSETTransformer2DModel(**args)
        initialize_weights(self.dit)
        # Disabled auxiliary log-variance output is retained in the exported architecture.
        self.dit.final_layer.logvar_proj.requires_grad_(False)
        self.project = RepaProjector(args["hidden_size"], loss_cfg["repa_dim"])
        self.block = loss_cfg["repa_block"] - 1

    def forward(self, noisy, times, sar_latent, target_velocity, teacher_tokens):
        features = []
        with self.dit.double_stream[self.block].register_forward_hook(
                lambda module, inputs, outputs: features.append(outputs[0])):
            velocity = self.dit(noisy, times, sar_latent, return_dict=False)[0]
        projected = self.project(features[0])
        if projected.shape != teacher_tokens.shape:
            raise ValueError(f"REPA grid mismatch {projected.shape} vs {teacher_tokens.shape}")
        per_sample = (1. - F.cosine_similarity(projected.float(), teacher_tokens, dim=-1, eps=1e-6)).mean(dim=1)
        return F.mse_loss(velocity.float(), target_velocity), (per_sample * times).mean()


def worker(contract, resume, device, rank, *, probe_updates=0, probe_report=None):
    from transformers import AutoModel
    cfg = contract["config"]
    train, model_cfg, loss = cfg["train"], cfg["model"], cfg["loss"]
    root = Path(train["output_dir"])
    if rank == 0:
        root.mkdir(parents=True, exist_ok=True)
        lock = (root / ".training.lock").open("a")
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        record = root / ("probe_recipe.json" if probe_updates else "run.json")
        if probe_updates and any(p.name != ".training.lock" for p in root.iterdir()):
            raise ValueError("Use a fresh isolated output directory for the memory probe")
        if record.exists() and json.loads(record.read_text()) != contract:
            raise ValueError("SpaceNet6 output belongs to a different training recipe")
        if not record.exists():
            atomic_json(record, contract)
    dist.barrier()
    def record_probe(stage):
        if probe_report is not None:
            torch.cuda.synchronize(device)
            free, total = torch.cuda.mem_get_info(device)
            probe_report["stages"][stage] = {
                "allocated": torch.cuda.memory_allocated(device), "reserved": torch.cuda.memory_reserved(device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "free_bytes": free,
                "capacity_bytes": total}
            atomic_json(root / f"reflowset_probe_rank{rank}.json", probe_report)
            torch.cuda.reset_peak_memory_stats(device)

    record_probe("before_construction")
    saved = checkpoints(root)
    if saved and not resume:
        raise ValueError(f"Full checkpoint exists in {root}. Pass --resume to continue it.")
    seed = train["seed"]
    torch.manual_seed(seed)
    model = AlignedVelocity(model_cfg, loss).to(device)
    if train.get("gradient_checkpointing"):
        model.dit.enable_gradient_checkpointing()
    ddp = DistributedDataParallel(model, device_ids=[device.index], gradient_as_bucket_view=True,
                                  broadcast_buffers=False)
    ema = copy.deepcopy(model.dit).requires_grad_(False).eval() if rank == 0 else None
    ae = load_autoencoder(model_cfg["ae"], torch.bfloat16).to(device)
    teacher = AutoModel.from_pretrained(cfg["repa_teacher"]["hf_snapshot"], dtype=torch.bfloat16,
                                       local_files_only=True).eval().requires_grad_(False).to(device)
    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["lr"], betas=tuple(train["betas"]),
                                  eps=train["eps"], weight_decay=train["weight_decay"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, cosine_warmup(train["warmup_steps"], train["steps"], train["min_lr"] / train["lr"]))
    random.seed(seed + rank)
    np.random.seed(seed + rank)
    torch.manual_seed(seed + rank)
    step, cursor = 0, 0
    if saved:
        step, cursor = restore_state(saved[-1], contract, model, ema, optimizer, scheduler, device)
    if rank == 0:
        print(f"SpaceNet6 ReFlowSET Token, start={step}, end={train['steps']}, "
              f"batch={train['global_batch_size']} ({train['micro_batch_size']} x 2 x {contract['accumulation']}), "
              f"DiT={sum(p.numel() for p in model.dit.parameters())} params, output={root}", flush=True)
    record_probe("models_and_ddp")
    stream = data_stream(cfg, rank, cursor) if step < train["steps"] else None
    started, log_start = time.monotonic(), step
    totals = torch.zeros(2, device=device)
    stop = step + probe_updates if probe_updates else train["steps"]
    while step < stop:
        optimizer.zero_grad(set_to_none=True)
        for micro in range(contract["accumulation"]):
            sar, eo = (x.to(device, non_blocking=True) for x in next(stream))
            if probe_updates and len(sar) != train["micro_batch_size"]:
                raise RuntimeError(f"Unexpected native training batch: {sar.shape}")
            with torch.no_grad():
                z_e = ae.encode(eo.to(torch.bfloat16)).float()
                z_s = ae.encode(sar.to(torch.bfloat16)).float()
                normalized = ((eo * .5 + .5).clamp(0, 1) - mean) / std
                tokens = teacher(pixel_values=normalized.to(torch.bfloat16)).last_hidden_state
                tokens = tokens[:, -(z_e.shape[-2] * z_e.shape[-1]):].float()
                times = torch.rand(len(eo), device=device).clamp_(0., 1. - BRIDGE_T_EPS)
                noise = torch.randn_like(z_e)
                t = times.view(-1, 1, 1, 1)
                noisy = (1. - t) * noise + t * z_e
                keep = torch.rand(len(eo), device=device) >= cfg["bridge"]["cond_drop_p"]
                z_s.mul_(keep.view(-1, 1, 1, 1))
            sync = micro + 1 == contract["accumulation"]
            with (nullcontext() if sync else ddp.no_sync()):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    flow, repa = ddp(noisy, times, z_s, z_e - noise, tokens)
                    objective = (flow + loss["lambda_repa"] * repa) / contract["accumulation"]
                objective.backward()
            totals += torch.stack((flow.detach(), repa.detach())) / contract["accumulation"]
            cursor += 1
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), train["max_grad_norm"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        if rank == 0:
            ema_update(ema, model.dit, min(train["ema_decay"], (1. + step) / (10. + step)))
        if probe_updates:
            adam_steps = [int(s["step"]) for s in optimizer.state.values() if "step" in s]
            if not adam_steps or min(adam_steps) != step or scheduler.last_epoch != step:
                raise RuntimeError("Native Adam and LR clock did not advance")
            probe_report["updates"].append({"step": step, "adam_steps": min(adam_steps),
                "flow": float(flow.detach()), "repa": float(repa.detach()), "grad_norm": float(norm),
                "rank_microbatch_cursor": cursor, "ema_updated_on_rank0": rank == 0})
            if step == stop:
                probe_report["status"] = "passed"
            record_probe(f"update_{step}")
        if step <= 3 or step % train["log_every"] == 0 or step == train["steps"]:
            dist.all_reduce(totals)
            if rank == 0:
                window = step - log_start
                fm, rp = (totals / (2 * window)).tolist()
                print(f"step={step} flow={fm:.6f} repa_gated={rp:.6f} loss={fm + loss['lambda_repa'] * rp:.6f} "
                      f"grad_norm={norm.item():.4f} lr={scheduler.get_last_lr()[0]:.7g} "
                      f"sec/update={(time.monotonic()-started)/window:.2f}", flush=True)
            totals.zero_()
            started, log_start = time.monotonic(), step
        if not probe_updates and (step % train["ckpt_every"] == 0 or step == train["steps"]):
            save_state(root, contract, step, cursor, model, ema, optimizer, scheduler, device)
    if rank == 0 and not probe_updates:
        print(f"Final EMA pipeline: {export_pipeline(root, step, ema, ae)}", flush=True)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--split-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Restore the latest complete native state")
    parser.add_argument("--probe-updates", type=int, choices=(2,),
                        help="Measure two native optimizer updates in a fresh output; no checkpoints")
    parser.add_argument("--memory-fraction", type=float,
                        help="Per-rank CUDA allocator limit for a bounded probe")
    parser.add_argument("--check", action="store_true", help="Validate assets and read all split file headers on CPU")
    options = parser.parse_args()
    if options.probe_updates and (not options.output_dir or options.resume):
        parser.error("--probe-updates requires an isolated --output-dir and a fresh training state")
    if options.memory_fraction is not None and (not options.probe_updates or not 0 < options.memory_fraction <= 1):
        parser.error("--memory-fraction requires --probe-updates and a value in (0,1]")
    contract = recipe(options)
    if options.check:
        data = contract["config"]["data"]
        for split in ("train", "test"):
            dataset = GeoSETChipPairs(data["root"], data[f"{split}_list"], split, contract["config"]["train"]["seed"])
            for index in range(len(dataset)):
                dataset.load_pair(index)
            print(f"{split}: {len(dataset)} paired 256x256 GeoSET chips", flush=True)
        train = contract["config"]["train"]
        print(f"Verified {train}", flush=True)
        print(f"Effective batch {train['global_batch_size']} = {contract['world_size']} ranks"
              f" x {train['micro_batch_size']} samples x {contract['accumulation']} microbatches", flush=True)
        return
    if int(os.environ.get("WORLD_SIZE", "0")) != 2:
        parser.error("Launch with two-rank torchrun")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if options.memory_fraction:
        torch.cuda.set_per_process_memory_fraction(options.memory_fraction, device)
    dist.init_process_group("nccl")
    report = None
    if options.probe_updates:
        train = contract["config"]["train"]
        report = dict(status="running", rank=rank, stages={}, updates=[],
            batch_size=train["micro_batch_size"], accumulation=contract["accumulation"],
            effective_batch=train["global_batch_size"], memory_fraction=options.memory_fraction,
            gradient_checkpointing=train.get("gradient_checkpointing", False))
    try:
        worker(contract, options.resume, device, rank, probe_updates=options.probe_updates or 0,
               probe_report=report)
    except BaseException as error:
        if report and report["stages"]:
            report.update(status="failed", error=f"{type(error).__name__}: {error}",
                          failure_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                          failure_peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
            atomic_json(options.output_dir / f"reflowset_probe_rank{rank}.json", report)
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
