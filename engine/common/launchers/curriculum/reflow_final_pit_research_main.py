"""Train/evaluate optional PiT optimizers, SAR REPA, joint towers and CKA decoupling."""
from __future__ import annotations

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

from pathlib import Path
from reflow_final_launch import parse_boolean
import reflow_final_pit_main as pit
from reflow_final_pit_research_contract import research_config_from_args

ROOT = pit.ROOT
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum_pit_research.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum_pit_research")


def add_research_options(parser, *, launcher=False):
    from reflow_final_launch import parse_boolean
    defaults = None if launcher else "adamw"
    parser.add_argument("--generator-optimizer", choices=("adamw", "muon"), default=defaults)
    for name, default in (("muon-lr-scale", 1.), ("muon-momentum", .95), ("sar-repa-weight", .1),
                          ("sar-eo-lr-scale", .1), ("repa-decoupling-weight", .01),
                          ("sar-eo-relation-weight", .5)):
        parser.add_argument("--" + name, type=float, default=None if launcher else default)
    for name, default in (("muon-ns-steps", 5), ("sar-repa-block", 4),
                          ("sar-repa-warmup-steps", 1000), ("saratr-microbatch-size", 1),
                          ("repa-decoupling-warmup-steps", 1000), ("repa-decoupling-max-tokens", 256)):
        parser.add_argument("--" + name, type=int, default=None if launcher else default)
    for name in ("long-skip", "sar-repa", "eo-train-sar", "sar-train-eo", "sar-freeze-eo", "repa-decoupling", "sar-eo-relation"):
        parser.add_argument("--" + name, type=parse_boolean, default=None if launcher else False)
    parser.add_argument("--sar-repa-start-step", type=int, choices=(0, 60000),
                        default=None if launcher else 60000,
                        help="start SAR alignment at fresh EO step0 or native SAR conversion60000")
    parser.add_argument("--long-skip-layout", choices=("paired_midpoint", "tail_mirror"),
                        default=None if launcher else "paired_midpoint",
                        help="paired_midpoint: D1..8 -> S16,14,..2; tail_mirror: legacy S16..9")
    parser.add_argument("--sar-repa-teacher", choices=("saratr", "sarmae"),
                        default=None if launcher else "saratr")
    parser.add_argument("--saratr-variant", choices=("base", "large"),
                        default=None if launcher else "base",
                        help="SARATR iTPN encoder: base=512d, large=768d")
    parser.add_argument("--saratr-feature-mode", choices=("encoder", "decoder_content_sum"),
                        default=None if launcher else "encoder",
                        help="SARATR target: raw encoder or sum of three trained FPN decoder projections (no position)")
    parser.add_argument("--sarmae-repa-microbatch-size", type=int, default=None if launcher else 1)
    for name in ("saratr-repo-path", "saratr-checkpoint", "saratr-checkpoint-sha256",
                 "sarmae-repa-checkpoint", "sarmae-repa-checkpoint-sha256"):
        parser.add_argument("--" + name, type=pit.base.optional_string, default=None)
    return parser


def get_parser():
    parser = add_research_options(pit.get_parser())
    parser.description = __doc__
    parser.set_defaults(config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_WORK_ROOT / "eo"))
    parser.add_argument("--research-import-eo60k", type=parse_boolean, default=False,
                        help="explicit experiment fork from an EO60000 PiT checkpoint; launcher sets this")
    return parser


def merge_yaml_config(parser=None, argv=None):
    parser = parser or get_parser()
    args = pit.merge_yaml_config(parser=parser, argv=argv)
    try:
        research_config_from_args(args)
        if type(args.research_import_eo60k) is not bool:
            raise ValueError("research_import_eo60k must be true or false")
        if args.research_import_eo60k and (args.final_phase != "sar" or
                                         not args.final_source_checkpoint or args.resume_from_checkpoint):
            raise ValueError("research_import_eo60k requires a SAR phase with an explicit EO60000 source")
        for key in ("saratr_checkpoint_sha256", "sarmae_repa_checkpoint_sha256"):
            value = getattr(args, key)
            if value is not None and (len(value) != 64 or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError(f"{key} must be 64 lowercase hexadecimal characters")
    except (ValueError, TypeError) as error:
        parser.error(str(error))
    # The base curriculum freezes the SAR transformer path in EO by default.
    # Reapply this opt-in policy after its fixed phase rules have been merged.
    if args.final_phase == "eo" and args.eo_train_sar:
        args.freeze_sar_branch = False
    return args


def main(argv=None):
    args = merge_yaml_config(argv=argv)
    from reflow_final_pit_research_contract import resolve_teacher_artifacts
    if args.phase == "train":
        resolve_teacher_artifacts(args)
    from reflow_final_pit_research_train import ResearchEOTrainer, ResearchSARTrainer, ResearchFullTrainer
    trainer = {"eo": ResearchEOTrainer, "sar": ResearchSARTrainer, "full": ResearchFullTrainer}[args.final_phase]
    pit.base.vae_main.init_seed(args.seed)
    if args.phase == "train":
        pit.base.train(args, trainer)
    else:
        pit.base.vae_main.dual_main.test(args, trainer_class=trainer)


if __name__ == "__main__":
    main()
