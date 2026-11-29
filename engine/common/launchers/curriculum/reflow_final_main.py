"""Fresh EO/SAR/full-finetuning curriculum entry point; no legacy experiment transition guards."""
from __future__ import annotations

import math
import sys
from pathlib import Path

if __name__ == "__main__":
    from reflow_cuda_bootstrap import configure_cuda_before_imports
    configure_cuda_before_imports()

import reflow_vae_pixel_main as vae_main
from reflow_pixel_main import merge_yaml_config as merge_pixel_config, optional_string, YamlAction
from reflow_final_schedule import validation_epoch_interval

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "configs/sar2opt_final_curriculum.yaml"
DEFAULT_WORK_ROOT = Path("__SPACESET_OUTPUT__/sar2opt_final_curriculum")


def get_parser():
    parser = vae_main.get_parser()
    parser.description = __doc__
    parser.set_defaults(config=str(DEFAULT_CONFIG), work_dir=str(DEFAULT_WORK_ROOT / "eo"))
    parser.add_argument("--final-phase", choices=("eo", "sar", "full"), default="eo")
    parser.add_argument("--final-source-checkpoint", type=optional_string, default=None)
    parser.add_argument("--final-num-processes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--dino-layers", type=int, nargs="+", default=[2, 5, 9, 13, 17, 21])
    parser.add_argument("--dino-hidden-dim", type=int, default=512)
    parser.add_argument("--dino-feature-dim", type=int, default=1024)
    parser.add_argument("--cosine-min-ratio", type=float, default=0.01)
    parser.add_argument("--pixel-detailer", action=YamlAction, default=False,
                        help="true/false: jointly train the raw-SAR/noisy-OPT residual pixel head from step zero")
    return parser


def merge_yaml_config(parser=None, argv=None):
    """Reuse ordinary numeric validation, then enforce this exact curriculum.

    The old VAE/SAR entry points also validate hardcoded historical checkpoint
    names and migration recipes. Those guards do not describe this fresh run.
    """
    parser = parser or get_parser()
    previous_argv = sys.argv
    if argv is not None:
        sys.argv = [previous_argv[0], *argv]
    try:
        args = merge_pixel_config(parser)
    finally:
        sys.argv = previous_argv
    if args.final_phase not in ("eo", "sar", "full"):
        parser.error("final_phase must be eo, sar or full")
    if type(args.pixel_detailer) is not bool:
        parser.error("pixel_detailer must be a YAML boolean or --pixel-detailer true/false")
    if type(args.final_num_processes) is not int or args.final_num_processes not in (1, 2):
        parser.error("final_num_processes must be 1 or 2")
    if (not isinstance(args.dino_layers, (list, tuple)) or not args.dino_layers
            or any(type(layer) is not int or not 1 <= layer <= 24 for layer in args.dino_layers)
            or len(set(args.dino_layers)) != len(args.dino_layers)):
        parser.error("dino_layers must be distinct one-based DINOv3-L block indices in [1,24]")
    args.dino_layers = list(args.dino_layers)
    if type(args.dino_hidden_dim) is not int or args.dino_hidden_dim < 1 or args.dino_feature_dim != 1024:
        parser.error("dino_hidden_dim must be positive and DINOv3-L feature_dim must be 1024")
    if isinstance(args.cosine_min_ratio, bool):
        parser.error("cosine_min_ratio must be a number in [0,1]")
    args.cosine_min_ratio = float(args.cosine_min_ratio)
    if not math.isfinite(args.cosine_min_ratio) or not 0 <= args.cosine_min_ratio <= 1:
        parser.error("cosine_min_ratio must be finite and in [0,1]")
    args.final_source_checkpoint = optional_string(args.final_source_checkpoint)
    if args.final_phase == "eo" and args.final_source_checkpoint:
        parser.error("EO starts from the released ReFlowSET model; final_source_checkpoint is for SAR/full transitions")
    if args.final_phase in ("sar", "full") and args.phase == "train" and not (
            args.resume_from_checkpoint or args.final_source_checkpoint):
        parser.error("Fresh SAR/full phases require the previous final curriculum checkpoint at 60000/90000")
    if args.final_source_checkpoint and args.resume_from_checkpoint:
        parser.error("Select final_source_checkpoint for a phase transition or resume_from_checkpoint")
    forbidden = [name for name, value in vars(args).items()
                 if name.startswith("resume_") and name != "resume_from_checkpoint" and value]
    if forbidden:
        parser.error("This curriculum manages transitions internally; disable " + ", ".join(forbidden))
    if args.init_from_pixel_checkpoint:
        parser.error("Start fresh or use a native final-curriculum full-state resume")
    if (args.patch_size != 16 or args.opt_patch_embed_type != "conv_patch_bottleneck"
            or args.opt_patch_embed_bottleneck_dim != 256 or args.prediction_type != "x0"
            or args.freeze_backbone or args.use_ema or args.eo_patch_adaptation):
        parser.error("Final curriculum requires the existing P16/K256 x0 backbone without EMA or EO patch adaptation")
    if (args.cdiff_loss or args.fixmod_joint or args.fixmod_checkpoint
            or any(getattr(args, field) != 0 for field in (
                "dists_loss_weight", "seam_loss_weight", "mfs_loss_weight", "peak_loss_weight",
                "patchgan_randpad_size"))):
        parser.error("Final curriculum uses FM/REPA, LPIPS/multilayer DINO and frozen-DINO GAN only")
    if args.pixelgen_dino_weight <= 0 or args.patchgan_loss_weight <= 0 or args.repa_loss_weight <= 0:
        parser.error("REPA, multilayer output-DINO, and DINO GAN weights must be positive")
    if args.lr_scheduler != "constant" or args.num_warmup != 0:
        parser.error("Use constant LR initially; the final trainer applies cosine from 100000 to 150000")
    if args.batch_size * args.gradient_accumulation_steps * args.final_num_processes != 16:
        parser.error("Preserve effective batch 16: batch 8 and accumulation 2 (1 GPU) or 1 (2 GPUs)")
    if args.sar_vae_input_size != 512 or args.repa_input_size != 512:
        parser.error("This curriculum preserves 512-pixel SAR/EO and REPA inputs")
    if args.sar_vae_microbatch_size < 1:
        parser.error("sar_vae_microbatch_size must be positive")
    args.sar_vae_model_name_or_path = optional_string(args.sar_vae_model_name_or_path) or args.reflow_model_name_or_path
    args.sar_vae_revision = optional_string(args.sar_vae_revision) or args.reflow_revision
    args.sar_vae_subfolder = optional_string(args.sar_vae_subfolder)
    if args.sar_vae_dtype not in {"fp32", "bf16", "fp16"}:
        parser.error("sar_vae_dtype must be fp32, bf16 or fp16")
    if any(getattr(args, f"{split}_feeder") != "feeders.feeder.SAROptFeeder" for split in ("train", "test")):
        parser.error("The SAR VAE contract requires SAROptFeeder normalization")
    args.sarmae_dtype = args.sar_vae_dtype
    args.sarmae_input_size = args.sar_vae_input_size
    args.sarmae_microbatch_size = args.sar_vae_microbatch_size
    args.sar_branch_lr_scale = 1.0
    args.freeze_sar_branch = args.final_phase == "eo"
    args.num_iter = {"eo": 60000, "sar": 90000, "full": 150000}[args.final_phase]
    args.lr_scheduler_num_steps = 150000
    args.pixelgen_start_step = 20000 if args.final_phase == "eo" else 70000
    args.patchgan_start_step = 40000 if args.final_phase == "eo" else 80000
    args.patchgan_discriminator_type = "dino_multilayer"
    args.flow_timestep_sampling = "logit_normal"
    args.force_zero_t_ratio = 0.0
    milestone_start = {"eo": 10000, "sar": 70000, "full": 100000}[args.final_phase]
    args.checkpoint_milestone_steps = list(range(milestone_start, args.num_iter + 1, 10000))
    args.save_iter = 1000
    args.save_epoch = 0
    args.checkpoints_total_limit = 1
    args.checkpoints_limit_include_latest = True
    args.eval_epoch = 10  # Driver switches to 2 only during fixed-t0 at 100K-150K.
    # The inherited driver skips validation at zero, while the trainer itself
    # supplies the full-loader limit. Keep the driver's gate unconditionally on.
    args.val_len = 1000000000
    args.test_batch_size = 1
    args.full_val_metrics = True
    args.val_dists = True
    args.val_distribution_metrics = True
    args.save_best_model = False  # Final trainer saves each stage's best DISTS.
    return args


def train(args, trainer_class):
    """Validate every ten epochs before fixed-t0, every two afterwards, and at stage ends."""
    from reflow_pixel_main import load_data
    from reflow_dual_stream_pixel_main import _finish_trainer
    from utils import Report
    boundaries = {20000, 40000, 60000, 70000, 80000, 90000, 100000, 150000}
    trainer = trainer_class(args, load_data(args))
    try:
        train_log = Report(args.work_dir, "final_curriculum_train") if trainer.accelerator.is_main_process else None
        val_log = Report(args.work_dir, "final_curriculum_val") if trainer.accelerator.is_main_process else None
        if not len(trainer.train_data_loader):
            raise ValueError("Training loader is empty")
        global_step = trainer.resume_global_step
        epoch = trainer.resume_epoch + 1
        while global_step < args.num_iter:
            if train_log is not None:
                train_log.write(f"Final curriculum {args.final_phase}: epoch {epoch}, step {global_step}/{args.num_iter}")
            previous_step = global_step
            global_step = trainer.train(train_log, global_step, epoch)
            if global_step <= previous_step:
                raise RuntimeError("Training returned without completing an optimizer update")
            complete_epoch = trainer.current_step_in_epoch == len(trainer.train_data_loader)
            args.eval_epoch = validation_epoch_interval(global_step)
            if (global_step in boundaries
                    or complete_epoch and epoch % args.eval_epoch == 0
                    or global_step >= args.num_iter):
                trainer.val(val_log, epoch, args.val_len, global_step=global_step)
            if global_step >= args.num_iter:
                break
            if complete_epoch:
                epoch += 1
            else:
                # Stage boundaries can split an epoch. The next call resumes
                # the same loader sample cursor.
                trainer.resume_step_in_epoch = trainer.current_step_in_epoch
    finally:
        _finish_trainer(trainer)


def main(argv=None):
    args = merge_yaml_config(argv=argv)
    from reflow_final_train import FinalEOTrainer, FinalSARTrainer, FinalFullTrainer
    vae_main.init_seed(args.seed)
    trainer = {"eo": FinalEOTrainer, "sar": FinalSARTrainer, "full": FinalFullTrainer}[args.final_phase]
    if args.phase == "train":
        train(args, trainer)
    else:
        vae_main.dual_main.test(args, trainer_class=trainer)


if __name__ == "__main__":
    main()
