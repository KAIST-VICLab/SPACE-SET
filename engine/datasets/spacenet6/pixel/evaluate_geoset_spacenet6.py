"""Generate native terminal EMA predictions and score the published GeoSET SpaceNet6 split."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from geoset_assets import DINO_SHA, OFFICIAL_EVALUATOR_SHA, digest, verify_scorer
from reflow_spacenet6_protocol import GEOSET_FEEDER, GEOSET_SPLIT_HASHES

DATA = Path(__file__).resolve().parents[1] / "dataset/GeoSET"
SOURCE = DATA / "source-59c965b0bbcdad00ec46cdf871fe998d6c4b30ec"
SEED, BATCH = 20260812, 32
STAGES = {"reflowset": (40000, 50, 1.5, 100), "ept": (60000, 4, 2.5, 6),
          "spa": (120000, 4, 2.5, 6), "lfa": (130000, 2, 1., 2)}
METRICS = {"fid", "dists", "kid", "dino", "lpips", "ssim", "psnr"}


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def test_order(repo, data):
    listing = repo / "splits/spacenet6/test.txt"
    if digest(listing) != GEOSET_SPLIT_HASHES["test"]:
        raise ValueError(f"Unexpected GeoSET test manifest {listing}")
    names = [Path(line).stem.replace("_PS-RGB", "") for line in listing.read_text().splitlines()]
    chips = data / "chips"
    items = sorted((chips / "testA" / (name + ".png"), chips / "testB" / (name + ".png"))
                   for name in names)
    if len(set(names)) != 495 or len(items) != 495 or any(not p.is_file() for pair in items for p in pair):
        raise ValueError("The full official 495 paired PNG test chips are required")
    random.Random(SEED).shuffle(items)
    return items


def condition(path):
    with Image.open(path) as im:
        if im.size != (256, 256):
            raise ValueError(f"Expected a 256-square GeoSET chip: {path}")
        arr = np.asarray(im.convert("L").convert("RGB"), dtype=np.float32)
    return torch.from_numpy(arr.transpose(2, 0, 1).copy()).div_(127.5).sub_(1.)


def save_png(image, path):
    if image.shape != (3, 256, 256) or not torch.isfinite(image).all():
        raise ValueError(f"Invalid prediction for {path}")
    pixels = (image.clamp(0., 1.) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    temp = path.with_suffix(".tmp")
    Image.fromarray(pixels).save(temp, format="PNG")
    temp.replace(path)


def complete_png(path):
    if not path.is_file():
        return False
    try:
        with Image.open(path) as im:
            im.load()
            return im.mode == "RGB" and im.size == (256, 256)
    except OSError:
        return False


def checkpoint_inputs(stage, path):
    if stage == "reflowset":
        recipe = json.loads((path.parent / "run.json").read_text())
        if (path.name != "step_0040000" or recipe["config"]["data"]["path_rule"] != "geoset_spacenet6"
                or recipe["splits_sha256"]["test"] != GEOSET_SPLIT_HASHES["test"]):
            raise ValueError("Expected the native 40k GeoSET256 ReFlowSET EMA export")
        return [path / part / "diffusion_pytorch_model.safetensors" for part in ("transformer", "vae")]
    meta = json.loads((path / "reflow_pixel_model_config.json").read_text())
    state = json.loads((path / "training_state.json").read_text())
    ema = json.loads((path / "ema_state.json").read_text())
    phase = {"ept": "eo", "spa": "sar", "lfa": "full"}[stage]
    recipe = meta["main150k_curriculum"]["recipe"]
    if (state["global_step"] != STAGES[stage][0] or meta["final_phase"] != phase
            or recipe["test_feeder"] != GEOSET_FEEDER or not meta["ema_enabled"]
            or ema["num_updates"] <= 0 or ema["num_updates"] != meta["ema_num_updates"]):
        raise ValueError(f"Expected a native terminal GeoSET256 {stage} EMA checkpoint")
    return [path / "ema.safetensors", path / "reflow_pixel_model_config.json"]


def load_pipeline(checkpoint, device):
    from reflowset import AutoencoderFlux2, FlowBridgeScheduler, ReFlowSETPipeline, ReFlowSETTransformer2DModel
    # Local classes also read exports whose model_index records the upstream module names.
    pipe = ReFlowSETPipeline(
        transformer=ReFlowSETTransformer2DModel.from_pretrained(checkpoint / "transformer", torch_dtype=torch.float32),
        vae=AutoencoderFlux2.from_pretrained(checkpoint / "vae", torch_dtype=torch.float32),
        scheduler=FlowBridgeScheduler.from_pretrained(checkpoint / "scheduler"),
    )
    pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def sampling_fn(stage, checkpoint, device):
    if stage == "reflowset":
        pipe = load_pipeline(checkpoint, device)

        def generate(sar, noise):
            latent = pipe.vae.encode(sar)
            if latent.shape != noise.shape:
                raise ValueError("ReFlowSET noise and encoder shape mismatch")
            pipe.scheduler.set_timesteps(50, device=device)
            for time in pipe.scheduler.timesteps:
                t = time.expand(len(sar))
                cond = pipe.transformer(noise, t, latent, return_dict=False)[0]
                uncond = pipe.transformer(noise, t, None, return_dict=False)[0]
                noise = pipe.scheduler.step(uncond + 1.5 * (cond - uncond), time, noise, return_dict=False)[0]
            return pipe.vae.decode(noise).mul(.5).add(.5)
        return generate

    from safetensors.torch import load_model
    from reflow_main150k_ab_train import build_eo_teacher
    from reflow_pit_frozen_dual_unroll_cfg_last_model import sample_euler2_cfg_last
    from reflow_pit_model import PiTSARModel
    from reflow_pixel_train import euler_sample_x0
    from reflow_qxs_ufm_2step_train import MARKER, build_model
    from reflow_sar_distill_model import pack_sar_condition
    from reflow_vae_encoder import FrozenReFlowVAEEncoder

    meta = json.loads((checkpoint / "reflow_pixel_model_config.json").read_text())
    recipe = meta["main150k_curriculum"]["recipe"]
    if stage == "ept":
        model = build_eo_teacher(meta)
        encoder = FrozenReFlowVAEEncoder(recipe["sar_vae_model_name_or_path"],
            subfolder=recipe["sar_vae_subfolder"], revision=recipe["sar_vae_revision"],
            dtype=recipe["sar_vae_dtype"], input_size=256, local_files_only=True).to(device)
    elif stage == "spa":
        model = build_model(meta, model_class=PiTSARModel)
    else:
        marker = meta[MARKER]
        src = Path(marker["source_checkpoint"]) / "reflow_pixel_model_config.json"
        if digest(src) != marker["source_model_config_sha256"]:
            raise ValueError("LFA source metadata differs from its training contract")
        model = build_model(json.loads(src.read_text()))
        model.configure_no_kd_trainability(train_repa=False, train_eo=True, freeze_eo=False,
                                           eo_learning_rate_scale=1.)
    load_model(model, str(checkpoint / "ema.safetensors"), strict=True, device="cpu")
    model.eval().requires_grad_(False).to(device)

    def infer(pixels, time, **kwargs):
        with torch.autocast(device.type, dtype=torch.bfloat16):
            return model(pixels, time, **kwargs).float()

    def generate(sar, noise):
        tokens = encoder(sar)[0] if stage == "ept" else pack_sar_condition(sar)
        if stage == "lfa":
            pred = sample_euler2_cfg_last(infer, tokens, noise, guidance_scale=1.).guided
        else:
            pred = euler_sample_x0(infer, tokens, height=256, width=256, num_inference_steps=4,
                gamma=1., timestep_eps=.05, guidance_scale=2.5, initial_noise=noise,
                guidance_interval_min=.1, guidance_interval_max=.7, flow_time_convention="unscaled")
        return pred.mul(.5).add(.5)
    return generate


@torch.inference_mode()
def generate_images(args, items, device, rank, world):
    draw_shape = (128, 16, 16) if args.stage == "reflowset" else (3, 256, 256)
    generate = None
    for batch_index, start in enumerate(range(0, len(items), BATCH)):
        if batch_index % world != rank:
            continue
        batch = items[start:start + BATCH]
        todo = [(i, sar, args.output_dir / "predictions" / gt.name) for i, (sar, gt) in enumerate(batch)
                if not complete_png(args.output_dir / "predictions" / gt.name)]
        if not todo:
            continue
        if generate is None:
            generate = sampling_fn(args.stage, args.checkpoint, device)
        generator = torch.Generator(device=device).manual_seed(SEED + batch_index)
        noise = torch.randn((len(batch), *draw_shape), generator=generator, dtype=torch.float32, device=device)
        for j in range(0, len(todo), args.micro_batch):
            chunk = todo[j:j + args.micro_batch]
            inputs = torch.stack([condition(sar) for _, sar, _ in chunk]).to(device)
            result = generate(inputs, noise[[index for index, _, _ in chunk]])
            for pred, (_, _, dest) in zip(result, chunk, strict=True):
                save_png(pred, dest)
        print(f"{args.stage} rank {rank}: completed GeoSET generation batch {batch_index+1}/16", flush=True)


def score(args, items, device):
    path = args.geoset_repo / "scripts/evaluate.py"
    verify_scorer(path, args.dino_weights)
    spec = importlib.util.spec_from_file_location("official_geoset_metrics", path)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    predicted = args.output_dir / "predictions"
    gts = {gt.stem: gt for _, gt in items}
    pairs = evaluator.match(predicted, gts)
    if (len(pairs) != 495 or len(list(predicted.glob("*.png"))) != 495
            or not all(complete_png(p) for p, _ in pairs)):
        raise ValueError("Scoring requires 495 complete RGB predictions with official filenames")
    prediction_hash = hashlib.sha256()
    for p, _ in pairs:
        prediction_hash.update(p.name.encode())
        prediction_hash.update(bytes.fromhex(digest(p)))
    score_path = args.output_dir / "metrics.json"
    if score_path.is_file():
        prior = json.loads(score_path.read_text())
        metrics = prior.get("metrics", {})
        if (prior.get("predictions_sha256") == prediction_hash.hexdigest()
                and prior.get("stage") == args.stage and set(metrics) == METRICS
                and all(isinstance(v, (float, int)) and math.isfinite(v) for v in metrics.values())):
            print(f"Verified all 495 PNGs and existing scores at {score_path}", flush=True)
            return
    dino = evaluator.DinoSat(args.dino_repo, args.dino_weights, device)
    scorer = evaluator.Scorer(device, dino)
    # Official test reference uses every split-listed EO, including the original sort order.
    refs = sorted(gts.values())
    results = evaluator.summarize(scorer.pairs(pairs, 256, args.score_batch),
                                  scorer.reference(refs, 256, args.score_batch))
    if set(results) != METRICS or not all(v is not None and math.isfinite(v) for v in results.values()):
        raise ValueError(f"Official seven-metric score is incomplete: {results}")
    report = {"dataset": "spacenet6", "split": "test", "resolution": 256, "pairs": len(pairs),
              "stage": args.stage, "step": STAGES[args.stage][0], "weights": "ema",
              "predictions_sha256": prediction_hash.hexdigest(), "metrics": results}
    write_json(score_path, report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--geoset-repo", type=Path, default=SOURCE)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--dino-repo", type=Path, default=DATA / "dinov3-6876159a")
    parser.add_argument("--dino-weights", type=Path, default=DATA / "dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--score-batch", type=int, default=32)
    args = parser.parse_args()
    if min(args.micro_batch, args.score_batch) < 1:
        parser.error("Batch sizes must be positive")
    args.checkpoint = args.checkpoint.resolve()
    items = test_order(args.geoset_repo, args.data_root)
    files = checkpoint_inputs(args.stage, args.checkpoint)
    step, steps, cfg, nfe = STAGES[args.stage]
    protocol = dict(stage=args.stage, step=step, checkpoint=str(args.checkpoint), weights="ema",
        artifacts=[{"name": str(p), "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in files],
        test_hash=GEOSET_SPLIT_HASHES["test"], scorer_sha=OFFICIAL_EVALUATOR_SHA, sat_sha=DINO_SHA,
        images=495, crop=256, sar="GeoSET chip PIL L repeated across 3 channels",
        seed=SEED, noise_batch=BATCH, noise="CUDA FP32; sorted paths shuffled by seed; batch seed + index",
        sampler="euler", steps=steps, cfg=cfg, nfe=nfe, micro_batch=args.micro_batch,
        quantization="round(clamp(x,0,1)*255)", score_batch=args.score_batch)
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("gloo")
    lock = None
    try:
        if rank == 0:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            lock = (args.output_dir / ".lock").open("a")
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            manifest = args.output_dir / "protocol.json"
            pred_dir = args.output_dir / "predictions"
            if manifest.exists():
                if json.loads(manifest.read_text()) != protocol:
                    raise ValueError("Output already belongs to a different checkpoint or sampling recipe")
            elif pred_dir.exists() and any(pred_dir.iterdir()):
                raise ValueError("Existing predictions have no matching protocol manifest")
            pred_dir.mkdir(exist_ok=True)
            write_json(manifest, protocol)
        if world > 1:
            dist.barrier()
        generate_images(args, items, device, rank, world)
        if world > 1:
            dist.barrier()
            dist.destroy_process_group()
        if rank == 0:
            torch.cuda.empty_cache()
            score(args, items, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        if lock is not None:
            lock.close()


if __name__ == "__main__":
    main()
