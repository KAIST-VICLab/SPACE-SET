"""Native image geometry shared by all three main-experiment phases."""
from __future__ import annotations

import json
from pathlib import Path


def validate_geometry(args):
    from reflow_spacenet6_protocol import GEOSET_FEEDER
    feeders = (args.train_feeder, args.test_feeder)
    qxs = "feeders.feeder.QXSFeeder"
    size = 256 if qxs in feeders or GEOSET_FEEDER in feeders else 512
    if qxs in feeders and feeders != (qxs, qxs):
        raise ValueError("QXS training and evaluation must both use QXSFeeder")
    if GEOSET_FEEDER in feeders and feeders != (GEOSET_FEEDER, GEOSET_FEEDER):
        raise ValueError("GeoSET training and evaluation require the same official PNG chips")
    # A uses a frozen VAE; B also needs it for its training-only KD teacher.
    # C has no VAE and stores the raw-SAR carrier size in sarmae_input_size.
    sar_size = (args.sarmae_input_size if args.final_phase == "full"
                else args.sar_vae_input_size)
    if sar_size != size or args.repa_input_size != size:
        raise ValueError(f"Main curriculum requires native {size}-pixel SAR and REPA inputs")
    for split in ("train", "test"):
        data = getattr(args, split + "_feeder_args")
        if data.get("crop_size") != size:
            raise ValueError(f"{split} crop_size must be {size} for the selected dataset")
        if size == 256 and data.get("load_size") != 256:
            raise ValueError("Native 256 datasets require load_size=crop_size=256")
    return size


def is_sat_teacher(location):
    # Hub/cache names identify the fixed SAT493M model. A copied local snapshot
    # can be renamed, so also recognize its published SAT normalization.
    if "sat493m" in str(location):
        return True
    processor = Path(location) / "preprocessor_config.json"
    if not processor.is_file():
        return False
    data = json.loads(processor.read_text())
    return (data.get("image_mean") == [.430, .411, .296]
            and data.get("image_std") == [.213, .156, .143])
