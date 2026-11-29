"""Prepare and launch each stage with the recorded engine and process topology."""

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from .checkpoints import checkpoint_views
from .config import ROOT, render


def launch_command(step, bindings, gpus):
    script = bindings["ENGINE"] / step["entrypoint"]
    if not script.is_file():
        raise ValueError(f"missing {step['lineage']} entry point {script.name}")
    processes = int(step.get("nproc", 1))
    if gpus and len(gpus.split(",")) != processes:
        raise ValueError(f"this stage needs {processes} GPUs, got {gpus}")
    command = [str(bindings["PYTHON"]), "-u"]
    if processes > 1:
        command.extend(["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={processes}"])
    if script.suffix == ".sh":
        command = ["bash"]
    argv = []
    for arg in step["argv"]:
        if arg.startswith(("{", "[")) and not arg.startswith("${"):
            argv.append(json.dumps(render(json.loads(arg), bindings)))
        else:
            argv.append(render(arg, bindings))
    return [*command, str(script), *argv]


def prepare_stage(step, stage_dir, settings, gpus, dry, future, *, worker_prefix=(), log=None,
                  run_worker=None, archive_inputs=True):
    from engine.runtime import materialize
    engine = stage_dir / "source"
    bindings = dict(settings, ENGINE=engine, REFLOWSET=engine / "ReFlowSET")
    materialize(step["lineage"], engine, bindings)
    if template := step.get("config_template"):
        template = ROOT / template
        bindings["RECIPE_CONFIG"] = stage_dir / template.name
        contents = render(json.loads(template.read_text()), bindings)
        if step["entrypoint"] == "reflow_latent_spa_train.py":
            import yaml
            bindings["RECIPE_CONFIG"] = stage_dir / (template.stem + ".yaml")
            bindings["RECIPE_CONFIG"].write_text(yaml.safe_dump(contents, sort_keys=False))
        else:
            bindings["RECIPE_CONFIG"].write_text(json.dumps(contents, indent=2) + "\n")
    command = launch_command(step, bindings, gpus)
    absent = []
    for resource in render(step.get("prerequisites", []), bindings):
        path = Path(resource)
        if future and path.is_relative_to(settings["OUTPUT"]):
            continue
        if not path.exists():
            absent.append(str(path))
    if absent:
        raise ValueError("missing inputs\n  " + "\n  ".join(absent))
    if archive_inputs:
        command = checkpoint_views(bindings, stage_dir, command)
    env = os.environ.copy()
    for name in ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT",
                 "ACCELERATE_USE_CPU", "ACCELERATE_TORCH_DEVICE", "ACCELERATE_USE_DEEPSPEED",
                 "ACCELERATE_USE_FSDP"):
        env.pop(name, None)
    env.update({k: str(v) for k, v in bindings.items()})
    env.update(render(step.get("environment", {}), bindings))
    env["PYTHONPATH"] = os.pathsep.join([str(engine), str(bindings["REFLOWSET"] / "src")])
    env["HF_HUB_CACHE"] = str(bindings["HF_HOME"] / "hub")
    env["NO_ALBUMENTATIONS_UPDATE"] = "1"
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    devices = gpus or os.environ.get("CUDA_VISIBLE_DEVICES")
    if devices is None:
        devices = ",".join(map(str, range(int(step.get("nproc", 1)))))
    if not dry and len(devices.split(",")) != int(step.get("nproc", 1)):
        raise ValueError("visible GPU count differs from the recipe; set --gpus explicitly")
    env["CUDA_VISIBLE_DEVICES"] = devices
    worker = str(engine / step["entrypoint"])
    argv = command[command.index(worker) + 1:]
    checker = [sys.executable, str(ROOT / "scripts/check_stage.py"), step["dataset"],
               "future" if future else "ready", worker, *argv]
    checked = subprocess.run(checker, cwd=engine, env=dict(env, CUDA_VISIBLE_DEVICES=""),
                             text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if checked.returncode:
        raise ValueError(checked.stdout.strip())
    if not dry:
        if step["entrypoint"] == "reflow_qxs_dmd2_train.py":
            shutil.copyfile(bindings["RECIPE_CONFIG"], settings["OUTPUT"] / "config.json")
        worker_index = command.index(worker)
        command[worker_index:worker_index] = worker_prefix
        launch = {"command": command, "cwd": str(engine), "gpus": devices,
                  "recipe_environment": render(step.get("environment", {}), bindings)}
        (stage_dir / "launch.json").write_text(json.dumps(launch, indent=2) + "\n")
        print(shlex.join(command), file=log, flush=True)
        runner = subprocess.run if run_worker is None else run_worker
        runner(command, cwd=engine, env=env, check=True, stdout=log,
               stderr=subprocess.STDOUT if log is not None else None)
    return command
