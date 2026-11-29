"""Separate experiment launcher; --check/--dry-run never create models or launch training."""
from __future__ import annotations

import fcntl
import os
from pathlib import Path
import shlex
import subprocess
import sys

import reflow_final_pit_launch as pit
from reflow_final_pit_research_contract import RESEARCH_KEY, RESEARCH_OPTIONS

base = pit.base
ROOT = pit.ROOT
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum_pit_research.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_research")
ALL_OPTIONS = pit.PIT_OPTIONS + pit.ALIGNMENT_OPTIONS + RESEARCH_OPTIONS


def checkpoint_info(path):
    info = pit.checkpoint_info(path)
    if RESEARCH_KEY not in info[2]["final_curriculum"]:
        raise ValueError("Use --init-from-eo60k for an explicit baseline checkpoint fork; --resume requires a research checkpoint")
    return info


def build_plan(work_root, resume=None, init_from_eo60k=None, stop_after="full"):
    if stop_after not in base.PHASES:
        raise ValueError("--stop-after must be eo, sar or full")
    stop_index = base.PHASES.index(stop_after)
    if init_from_eo60k:
        if resume:
            raise ValueError("Choose --resume or --init-from-eo60k")
        if stop_after == "eo":
            raise ValueError("--init-from-eo60k starts at SAR; --stop-after must be sar or full")
        base._empty_output(work_root, allow_launch_lock=True)
        source = Path(init_from_eo60k).expanduser().resolve()
        if pit.checkpoint_info(source)[:2] != ("eo", 60000):
            raise ValueError("Research import requires a completed PiT EO60000 full-state checkpoint")
        root = Path(work_root).resolve()
        if root == source or root in source.parents or source in root.parents:
            raise ValueError("Research imports require a separate output directory")
        plan = [base.Phase("sar", 60000, 90000, source=source),
                base.Phase("full", 90000, 150000, source=root / "sar/milestones/checkpoint-90000")]
        return [phase for phase in plan if base.PHASES.index(phase.name) <= stop_index]
    if resume:
        for candidate in base._checkpoint_candidates(work_root):
            checkpoint_info(candidate[-1])
        saved_phase, step, _, _ = checkpoint_info(
            base.latest_checkpoint(work_root) if resume == "latest" else resume)
        if base.PHASES.index(saved_phase) > stop_index:
            raise ValueError(
                f"Resume checkpoint {saved_phase}@{step} is beyond --stop-after {stop_after}")
    return [phase for phase in pit.build_plan(work_root, resume)
            if base.PHASES.index(phase.name) <= stop_index]


def phase_arguments(phase, *, config, work_root, gpus, overrides=None, import_eo60k=False):
    result = base.phase_arguments(phase, config=config, work_root=work_root, gpus=gpus)
    for field, value in (overrides or {}).items():
        if field not in ALL_OPTIONS:
            raise ValueError(f"Unknown research override: {field}")
        if value is not None:
            result += ["--" + field.replace("_", "-"), str(value).lower() if type(value) is bool else str(value)]
    if import_eo60k and phase.name == "sar" and phase.source:
        result += ["--research-import-eo60k", "true"]
    return result


def command_for_phase(phase, *, config, work_root, gpus, python=None, overrides=None, import_eo60k=False):
    command = [python or sys.executable, "-u"]
    if len(gpus) == 2:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    return command + [str(ROOT / "reflow_final_pit_research_main.py"), *phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus, overrides=overrides, import_eo60k=import_eo60k)]


def expected_contract(args):
    from reflow_final_pit_research_contract import build_research_contract
    return build_research_contract(pit.expected_contract(args), args)


def validate_inputs(phase, *, config, work_root, gpus, future_source=False, overrides=None, import_eo60k=False):
    from reflow_final_pit_research_main import merge_yaml_config
    from reflow_final_pit_research_contract import compatible_research_contract
    args = merge_yaml_config(argv=phase_arguments(
        phase, config=config, work_root=work_root, gpus=gpus,
        overrides=overrides, import_eo60k=import_eo60k))
    expected = expected_contract(args)
    for split in ("train", "test"):
        feeder = getattr(args, f"{split}_feeder_args")
        listing = Path(feeder["listroot"])
        if not Path(feeder["dataroot"]).is_dir() or not listing.is_file() or not listing.read_text().strip():
            raise ValueError(f"Missing {split} data root or nonempty sample list")
    path = phase.resume or phase.source
    if path is None or future_source:
        return args
    reader = pit.checkpoint_info if args.research_import_eo60k else checkpoint_info
    saved_phase, step, metadata, state = reader(path)
    if phase.resume and saved_phase != phase.name:
        raise ValueError("Resume phase must match its research checkpoint")
    if phase.source and (saved_phase, step) != {"sar": ("eo", 60000), "full": ("sar", 90000)}.get(phase.name):
        raise ValueError("Transitions require completed EO60000/SAR90000 checkpoints")
    if (state.get("num_processes"), state.get("batch_size"), state.get("gradient_accumulation_steps")) != (
            len(gpus), args.batch_size, args.gradient_accumulation_steps):
        raise ValueError("Preserve the saved GPU count, batch size and accumulation")
    if not compatible_research_contract(metadata["final_curriculum"], expected, phase=saved_phase,
                                       global_step=step, import_eo60k=args.research_import_eo60k):
        raise ValueError("Saved research architecture, teacher fingerprint, optimizer or curriculum differs")
    import torch
    from reflow_final_gan_cosine_schedule import CurriculumGANCosineLR
    clock = torch.load(Path(path) / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=True)
    bases = clock.get("base_lrs")
    if not isinstance(bases, list) or not bases:
        raise ValueError("Saved scheduler must contain nonempty optimizer LR groups")
    go = torch.optim.AdamW([{"params": [torch.nn.Parameter(torch.zeros(1))], "lr": rate} for rate in bases])
    do = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=args.patchgan_learning_rate)
    scheduler = CurriculumGANCosineLR(
        go, phase=phase.name, min_ratio=args.cosine_min_ratio,
        discriminator_base_lrs=[args.patchgan_learning_rate],
        **(dict(source_phase=saved_phase, source_step=step) if phase.source else {}),
    )
    scheduler.load_state_dict(clock)
    if scheduler.last_epoch != step:
        raise ValueError("Saved scheduler and global step differ")
    scheduler.bind_optimizers(do, bases)
    return args


def get_parser():
    from reflow_final_pit_research_main import add_research_options
    parser = add_research_options(pit.get_parser(), launcher=True)
    parser.description = __doc__
    parser.set_defaults(config=DEFAULT_CONFIG, work_dir=DEFAULT_WORK_ROOT)
    parser.add_argument("--init-from-eo60k", type=Path,
                        help="explicit EO60000 fork; retain compatible weights and named optimizer states")
    parser.add_argument("--stop-after", choices=base.PHASES, default="full",
                        help="stop at the completed phase boundary: eo=60000, sar=90000, full=150000")
    return parser


def main(argv=None):
    options = get_parser().parse_args(argv)
    gpus = base.parse_gpus(options.gpus or options.gpu or "0")
    if options.gpu and len(gpus) != 1 or options.gpus and len(gpus) != 2:
        raise ValueError("--gpu selects one index; --gpus selects exactly two")
    config, root = options.config.expanduser().absolute(), options.work_dir.expanduser().absolute()
    if not config.is_file():
        raise ValueError(f"Missing research config: {config}")
    overrides = {field: getattr(options, field) for field in ALL_OPTIONS if getattr(options, field) is not None}
    environment = dict(os.environ)
    for key in ("LOCAL_RANK", "LOCAL_WORLD_SIZE", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_CPU", "ACCELERATE_USE_DEEPSPEED", "ACCELERATE_USE_FSDP"):
        environment.pop(key, None)
        os.environ.pop(key, None)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    environment.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(gpus))
    plan = build_plan(root, options.resume, options.init_from_eo60k, stop_after=options.stop_after)
    common = dict(config=config, work_root=root, gpus=gpus, overrides=overrides,
                  import_eo60k=bool(options.init_from_eo60k))
    if not plan:
        source = base.latest_checkpoint(root) if options.resume == "latest" else Path(options.resume)
        phase, step, _, _ = checkpoint_info(source)
        endpoint = base.PHASE_LIMITS[options.stop_after][1]
        if (phase, step) != (options.stop_after, endpoint):
            raise ValueError("Completed run must match the selected --stop-after phase boundary")
        validate_inputs(base.Phase(phase, step, step, resume=source), **common)
        print(f"Research curriculum already complete through {phase} at {endpoint}: {root}")
        return 0
    for index, phase in enumerate(plan):
        args = validate_inputs(phase, future_source=index > 0 and phase.source is not None, **common)
    # Enumerate resolved opt-in settings in dry-run child commands, including
    # settings obtained from YAML rather than explicit launcher overrides.
    for field in ("eo_train_sar", "sar_repa_start_step", "sar_train_eo", "sar_freeze_eo", "saratr_feature_mode", "sar_eo_lr_scale", "repa_decoupling",
                  "repa_decoupling_weight", "repa_decoupling_warmup_steps",
                  "repa_decoupling_max_tokens", "sar_eo_relation", "sar_eo_relation_weight"):
        overrides[field] = getattr(args, field)
    print(f"Separate PiT experiment: optimizer={args.generator_optimizer}, long_skip={args.long_skip}, "
          f"SAR_REPA={args.sar_repa}; output={root}")
    print(f"EO phase SAR path: train_sar={args.eo_train_sar}; input projection and dual SAR towers.")
    print(f"Joint EO/SAR: sar_train_eo={args.sar_train_eo}; EO input/tower LR scale="
          f"{args.sar_eo_lr_scale:g} from the first SAR update through full when enabled.")
    if args.sar_freeze_eo:
        heads = "EO and SAR REPA projectors" if args.sar_repa else "EO REPA projector"
        print(f"EO input and all dual EO towers stay frozen in SAR and full; shared fusion/PiT and {heads} train.")
    print(f"REPA decoupling: enabled={args.repa_decoupling}, weight={args.repa_decoupling_weight:g}, "
          f"warmup={args.repa_decoupling_warmup_steps}, max_tokens={args.repa_decoupling_max_tokens}; "
          "per-image token-L2/spatial-centered linear CKA on separate projector outputs; "
          "CFG-drop samples excluded with fixed batch denominator. Token concatenation is unchanged.")
    if args.sar_eo_relation:
        print(f"SAR -> EO relation: weight={args.sar_eo_relation_weight:g}; "
              "pre-joint SAR adapter tokens vs frozen EO adapter(clean GT EO), stop-gradient; "
              "token-L2 cosine Gram, all off-diagonal pairs, fixed batch denominator with CFG mask; "
              "no projector, timestep weighting or warmup.")
    if args.generator_optimizer == "muon":
        print(f"Muon: selected hidden matrices, RMS-matched LR scale={args.muon_lr_scale:g}; "
              "other G parameters and D use AdamW.")
    if args.long_skip:
        targets = "16,14,12,10,8,6,4,2" if args.long_skip_layout == "paired_midpoint" else "16..9"
        print(f"Long skips ({args.long_skip_layout}): dual outputs 1..8 -> single inputs {targets}; "
              "separate EO/SAR concat-linear, identity initialization.")
    if args.sar_repa:
        teacher_name = ("SARMAE ViT-L/16" if args.sar_repa_teacher == "sarmae"
                        else f"SARATR-X-v2 iTPN-{args.saratr_variant.title()}")
        print(f"SAR REPA: frozen {teacher_name}, block={args.sar_repa_block}, weight={args.sar_repa_weight:g}, "
              f"warmup={args.sar_repa_warmup_steps} steps from{args.sar_repa_start_step}; CFG-drop samples masked.")
        if args.sar_repa_teacher == "saratr":
            print(f"SARATR feature mode: {args.saratr_feature_mode} (decoder_content_sum excludes decoder positional embedding).")
    print(f"Stop after {options.stop_after} at {base.PHASE_LIMITS[options.stop_after][1]}; "
          "existing EO REPA, losses and G/D cosine retained.")
    if options.init_from_eo60k:
        print(f"Explicit EO60000 experiment fork from {options.init_from_eo60k}; compatible states retained by name.")
    for phase in plan:
        print(f"Planned {phase.name}: {phase.start}->{phase.end}")
        if options.dry_run:
            print("CUDA_VISIBLE_DEVICES=" + shlex.quote(",".join(gpus)) + " " +
                  shlex.join(command_for_phase(phase, **common)))
    if options.check or options.dry_run:
        return 0
    pit.require_free_gpus(gpus)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".launch.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another research launcher is using {root}") from exc
        for phase in build_plan(root, options.resume, options.init_from_eo60k,
                                stop_after=options.stop_after):
            if not phase.resume:
                base._empty_output(root / phase.name)
            validate_inputs(phase, **common)
            subprocess.run(command_for_phase(phase, **common), cwd=ROOT, env=environment, check=True)
            completed = root / phase.name / "milestones" / f"checkpoint-{phase.end}"
            if checkpoint_info(completed)[:2] != (phase.name, phase.end):
                raise ValueError(f"Child exited without a completed {phase.name} checkpoint")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"PiT research: {error}", file=sys.stderr)
        raise SystemExit(2)
