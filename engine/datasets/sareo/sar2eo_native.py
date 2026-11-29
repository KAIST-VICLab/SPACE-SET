"""Select the same native trainer and module names used by SAR-EO checkpoints."""
from functools import lru_cache
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[3]


@lru_cache(maxsize=1)
def _runtime():
    # Each worker owns its directory for its entire lifetime, including loader
    # subprocesses. No temporary import paths are persisted as training inputs.
    sys.path.insert(0, str(ROOT))
    from engine.runtime import materialize

    directory = TemporaryDirectory(prefix="spaceset-sar2eo-")
    materialize("sar2opt_ept", directory.name)
    return directory


def use_native_sources():
    native = Path(_runtime().name)
    src = native / "ReFlowSET" / "src"
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("reflow_", "reflowset.")) and getattr(module, "__file__", None):
            if not Path(module.__file__).resolve().is_relative_to(native):
                raise RuntimeError(f"Conflicting {name} import from {module.__file__}")
    paths = [str(native), str(src), str(Path(__file__).resolve().parent)]
    sys.path[:] = paths + [entry for entry in sys.path if entry not in paths]
    return native
