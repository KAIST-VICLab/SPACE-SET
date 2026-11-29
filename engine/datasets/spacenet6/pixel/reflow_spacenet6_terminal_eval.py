"""Finish a missing terminal validation after restoring the native stage checkpoint."""
import json
import math
from pathlib import Path

from reflow_spacenet6_protocol import UPDATE_LIMITS, data_protocol, test_tile_count


def validate_terminal_report(directory, step, protocol="legacy512"):
    if step not in {end for _, end in UPDATE_LIMITS.values()}:
        raise ValueError(f"Unknown SpaceNet6 terminal step {step}")
    path = Path(directory) / "validation" / f"step-{step}.json"
    report = json.loads(path.read_text())
    lfa = step == UPDATE_LIMITS["lfa"][1]
    count = test_tile_count(protocol)
    expected = {"global_step": step, "test_tiles": count, "steps": 2 if lfa else 4,
                "weights": "ema", "sampler": "euler"}
    if not isinstance(report, dict) or any(report.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Unexpected checkpoint, weights, sampler or tile count in {path}")
    if report.get("dataset_protocol", "legacy512") != protocol:
        raise ValueError(f"Unexpected validation dataset in {path}")
    modes = {"primary": (1., 2), "paired": (1.5, 3)} if lfa else {"primary": (2.5, 6), "paired": (1., 4)}
    for mode, (cfg, nfe) in modes.items():
        result = report.get(mode)
        if not isinstance(result, dict) or (result.get("cfg"), result.get("nfe"), result.get("num_examples")) != (cfg, nfe, count):
            raise ValueError(f"Unexpected {mode} inference settings or tile count in {path}")
        for metric in ("fid", "dists", "lpips", "ssim", "psnr"):
            value = result.get(metric)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"Missing or nonfinite {mode} {metric} in {path}")
    return report


def recover(args, trainer):
    from utils import Report
    step = trainer.resume_global_step
    if step not in (60000, 120000, 130000):
        raise ValueError(f"Expected a terminal SpaceNet6 checkpoint, found step {step}")
    phase = {60000: "eo", 120000: "sar", 130000: "full"}[step]
    if args.final_phase != phase:
        raise ValueError(f"Step {step} cannot finish phase {args.final_phase}")
    log = Report(args.work_dir, "spacenet6_terminal_val") if trainer.accelerator.is_main_process else None
    trainer.val(log, trainer.resume_epoch, global_step=step)
    trainer.accelerator.wait_for_everyone()
    validate_terminal_report(args.work_dir, step, data_protocol(args))
