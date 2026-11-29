"""Distributed SAR2EO ReFlowSET Token pretraining. Run through train_sar2eo_l2p.sh."""
import argparse
import copy
import hashlib
import importlib.util
import json
import os
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
import yaml


END_STEP = 40_000
SEED = 2024


def upstream(directory):
    script = directory / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("upstream_reflow_training", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LatentWithProjector(nn.Module):
    def __init__(self, transformer, projector, block):
        super().__init__()
        self.transformer = transformer
        self.projector = projector
        self.tokens = None
        transformer.double_stream[block - 1].register_forward_hook(self.capture_tokens)

    def capture_tokens(self, module, inputs, outputs):
        self.tokens = outputs[0]

    def forward(self, noisy, times, sar):
        velocity = self.transformer(noisy, times, sar, return_dict=False)[0]
        projected = self.projector(self.tokens)
        self.tokens = None
        return velocity, projected


def objective(model, z_e, z_s, target_tokens, generator):
    times = torch.rand(len(z_e), generator=generator, device=z_e.device).clamp_max(0.999)
    noise = torch.randn(z_e.shape, device=z_e.device, dtype=z_e.dtype, generator=generator)
    keep = torch.rand(len(z_e), device=z_e.device, generator=generator) >= 0.1
    noisy = torch.lerp(noise, z_e, times[:, None, None, None])
    velocity, projected = model(noisy, times, z_s * keep[:, None, None, None])
    flow = F.mse_loss(velocity.float(), z_e - noise)
    if projected.shape != target_tokens.shape:
        raise ValueError(f"REPA shape mismatch: {projected.shape} vs {target_tokens.shape}")
    distance = 1 - F.cosine_similarity(projected.float(), target_tokens.float(), dim=-1, eps=1e-6)
    repa = (times * distance.mean(dim=1)).mean()
    return flow + 0.5 * repa, flow.detach(), repa.detach()


def training_batches(dataset, rank, world, batch_size, workers, consumed, *, initial_batch_size=None):
    sampler = DistributedSampler(dataset, world, rank, shuffle=True, seed=SEED, drop_last=True)
    # Legacy runs dropped the incomplete per-rank microbatch at each epoch boundary.
    # Keep those exact epoch lengths even when a new microbatch spans two permutations.
    initial_batch_size = initial_batch_size or batch_size
    samples_per_epoch = len(sampler) // initial_batch_size * initial_batch_size
    if not samples_per_epoch:
        raise ValueError("Training split is smaller than one distributed microbatch")

    def indices():
        epoch, offset = divmod(consumed * batch_size, samples_per_epoch)
        while True:
            sampler.set_epoch(epoch)
            for index in islice(iter(sampler), offset, samples_per_epoch):
                yield epoch, index
            epoch += 1
            offset = 0

    yield from DataLoader(dataset, sampler=indices(), batch_size=batch_size, num_workers=workers,
                          pin_memory=True, generator=torch.Generator().manual_seed(SEED))


def resume_batch_history(state, contract):
    old = state["contract"]
    if (dict(old, batch=contract["batch"], accum=contract["accum"]) != contract
            or old["batch"] * old["accum"] != contract["batch"] * contract["accum"]):
        raise ValueError("Latent checkpoint dataset, world size, global batch or model assets differ")
    history = list(state.get("batch_history", [dict(step=0, batch=old["batch"], accum=old["accum"])]))
    if old["batch"] != contract["batch"]:
        history.append(dict(step=state["step"], batch=contract["batch"], accum=contract["accum"]))
    return history


def save_training(path, step, model, ema, optimizer, scheduler, generator, contract, batch_history, rank, world):
    state = generator.get_state().cpu()
    random_states = [None] * world
    dist.all_gather_object(random_states, state)
    if rank == 0:
        temporary = path.with_suffix(".tmp")
        torch.save(dict(step=step, contract=contract, model=model.state_dict(), ema=ema.state_dict(),
                        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        random_states=random_states, batch_history=batch_history), temporary)
        os.replace(temporary, path)
    dist.barrier()


def export_pipeline(output, lib, ema, ae, contract):
    if output.exists():
        manifest = json.loads((output / "sar2eo_export.json").read_text())
        if manifest != dict(step=END_STEP, contract=contract):
            raise ValueError(f"Conflicting latent export: {output}")
        return
    # Build the whole pipeline beside the final path so a partial export is never consumed by EPT.
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".export-") as temporary:
        staged = Path(temporary) / "pipeline"
        lib.ReFlowSETPipeline(transformer=ema, vae=ae,
                              scheduler=lib.FlowBridgeScheduler(t_end=1.)).save_pretrained(staged)
        (staged / "sar2eo_export.json").write_text(json.dumps(dict(step=END_STEP, contract=contract), indent=2))
        staged.rename(output)


def train(args, device, rank, world):
    from sar2eo_native import use_native_sources
    use_native_sources()
    from reflow_repa import ReFlowIntermediateRepresentationAlignmentLoss
    from sar2eo_data import Sar2eoDataset

    if args.batch_size * args.accum * world != 64:
        raise ValueError("ReFlowSET requires global batch 64")
    directory = args.run_dir.resolve() / "latent"
    directory.mkdir(parents=True, exist_ok=True)
    latest = directory / "latest.pt"
    if latest.exists() and not args.resume:
        raise FileExistsError(f"{latest} exists; pass --resume")
    lib = upstream(args.reflow_src)
    cfg = yaml.safe_load((args.reflow_src / "configs/qxs_saropt.yaml").read_text())
    model_config = dict(cfg["model"])
    model_config.pop("ae")
    contract = dict(version=1, dataset=str(args.root.resolve()), seed=SEED, end=END_STEP,
                    split_sha256=hashlib.sha256(args.train_list.read_bytes()).hexdigest(),
                    vae=str(args.vae.resolve()), dino_lvd=str(args.dino_lvd.resolve()),
                    batch=args.batch_size, accum=args.accum, world=world, model=model_config)
    torch.manual_seed(SEED)
    base = lib.ReFlowSETTransformer2DModel(**model_config)
    lib.initialize_weights(base)
    base.final_layer.logvar_proj.requires_grad_(False)
    ema = copy.deepcopy(base).eval().requires_grad_(False).to(device) if rank == 0 else None
    model = LatentWithProjector(base, lib.RepaProjector(model_config["hidden_size"], 1024),
                                cfg["loss"]["repa_block"]).to(device)
    ddp = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                  gradient_as_bucket_view=True)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=5e-4, betas=(0.9, 0.999), weight_decay=0.,
                                  foreach=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lib.cosine_warmup(1000, END_STEP, 1e-6 / 5e-4))
    ae = lib.load_autoencoder(str(args.vae), torch.bfloat16).to(device)
    generator = torch.Generator(device=device).manual_seed(SEED + rank + 1)
    step = 0
    batch_history = [dict(step=0, batch=args.batch_size, accum=args.accum)]
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True, mmap=True)
        batch_history = resume_batch_history(state, contract)
        step = state["step"]
        model.load_state_dict(state["model"])
        if ema is not None:
            ema.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        generator.set_state(state["random_states"][rank])
        if rank == 0:
            print(f"Resumed latent step={step} batch_history={batch_history}", flush=True)
        del state

    stop = min(END_STEP, step + args.max_updates) if args.max_updates is not None else END_STEP
    if step < stop:
        dataset = Sar2eoDataset(args.root, args.train_list, train=True, seed=SEED)
        batches = training_batches(dataset, rank, world, args.batch_size, args.workers, step * args.accum,
                                   initial_batch_size=batch_history[0]["batch"])
        alignment = ReFlowIntermediateRepresentationAlignmentLoss.from_pretrained(
            str(args.dino_lvd), input_size=256, microbatch_size=4, torch_dtype=torch.bfloat16,
            local_files_only=True).to(device).eval()
    while step < stop:
        optimizer.zero_grad(set_to_none=True)
        sums = torch.zeros(2, device=device)
        for microstep in range(args.accum):
            batch = next(batches)
            eo = batch["eo"].to(device, non_blocking=True)
            sar = batch["sar"].to(device, non_blocking=True)
            with torch.no_grad():
                z_e = ae.encode(eo.bfloat16()).float()
                z_s = ae.encode(sar.bfloat16()).float()
                target_tokens = alignment.encode_target(eo)
            sync = nullcontext() if microstep + 1 == args.accum else ddp.no_sync()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss, flow, repa = objective(ddp, z_e, z_s, target_tokens, generator)
                (loss / args.accum).backward()
            sums += torch.stack((flow, repa))
        torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        step += 1
        if rank == 0:
            lib.ema_update(ema, model.transformer, min(.9999, (1 + step) / (10 + step)))
        if step == 1 or step % 50 == 0 or step == stop:
            dist.all_reduce(sums)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device), device=device)
            dist.all_reduce(peak, op=dist.ReduceOp.MAX)
            if rank == 0:
                flow, repa = (sums / (world * args.accum)).tolist()
                print(f"latent step={step} flow={flow:.5f} repa={repa:.5f} "
                      f"peak_allocated={peak.item() / 2**30:.2f}GiB", flush=True)
        if step % args.save_every == 0 or step == stop:
            save_training(latest, step, model, ema, optimizer, scheduler, generator, contract, batch_history, rank, world)
    if step == END_STEP and rank == 0:
        export_pipeline(directory / "pipeline", lib, ema, ae, contract)
    dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "train-list", "run-dir", "vae", "dino-lvd", "reflow-src"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.batch_size, args.accum, args.save_every) < 1 or args.workers < 0 or (
            args.max_updates is not None and args.max_updates < 1):
        parser.error("batch size, accumulation and update counts must be positive")
    local = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", local)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train(args, device, dist.get_rank(), dist.get_world_size())
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
