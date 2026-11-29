"""Choose the newest complete relation checkpoint, including full-state best saves."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import zipfile
from safetensors import SafetensorError
from reflow_final_pit_research_launch import checkpoint_info
from reflow_final_launch import PHASES


def _check_containers(path: Path) -> None:
    # Validate safetensors headers/data lengths and PyTorch ZIP directories
    # without materializing multi-GB model/optimizer tensors.
    from safetensors import safe_open
    for name in ('model.safetensors', 'model_1.safetensors'):
        file = path / name
        if file.exists():
            with safe_open(str(file), framework='pt', device='cpu') as handle:
                if not handle.keys():
                    raise ValueError(f'Empty tensor file: {file}')
    for name in ('optimizer.bin', 'optimizer_1.bin', 'custom_checkpoint_0.pkl'):
        file = path / name
        if file.exists():
            with zipfile.ZipFile(file) as archive:
                if not any(item.filename.endswith('/data.pkl') for item in archive.infolist()):
                    raise ValueError(f'Invalid PyTorch state archive: {file}')


def latest_relation_checkpoint(work_root: Path) -> tuple[Path, str, int]:
    root = Path(work_root).expanduser().absolute()
    candidates = []
    for phase_index, phase in enumerate(PHASES):
        run = root / phase
        paths = {run / 'latest', *run.glob('checkpoint-*'),
                 *run.glob('milestones/checkpoint-*'), *run.glob('best_dists/*')}
        for path in sorted(paths):
            if not path.is_dir() or path.name.startswith('.'):
                continue
            try:
                saved_phase, step, metadata, _ = checkpoint_info(path)
                if saved_phase != phase or run.resolve() not in path.resolve().parents:
                    raise ValueError('Checkpoint is stored outside its declared phase')
                if not metadata.get('sar_eo_relation', {}).get('enabled', False):
                    raise ValueError('Checkpoint does not enable SAR/EO relation loss')
            except (OSError, ValueError, TypeError, KeyError) as error:
                print(f'Skipping unusable checkpoint {path}: {error}', file=sys.stderr)
                continue
            candidates.append((step, phase_index, int(path.name == 'latest'), path))
    for step, phase_index, _, path in sorted(candidates, reverse=True):
        try:
            _check_containers(path)
        except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, SafetensorError) as error:
            print(f'Skipping unreadable checkpoint {path}: {error}', file=sys.stderr)
            continue
        return path, PHASES[phase_index], step
    raise ValueError(f'No complete, readable relation checkpoint found under {root}; refusing a fresh start')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work_root', type=Path)
    args = parser.parse_args(argv)
    path, phase, step = latest_relation_checkpoint(args.work_root)
    print(f'Resume full training state: {phase}@{step} from {path}', file=sys.stderr)
    print(path)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError) as error:
        print(f'Relation resume: {error}', file=sys.stderr)
        raise SystemExit(2)
