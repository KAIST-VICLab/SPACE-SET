"""Generator-only EMA with separate, inference-compatible checkpoint files.

Parameters have independent FP32 shadows. Persistent buffers are copied using
their original dtype; nonpersistent buffers stay outside the checkpoint, just
as they do in ``model.state_dict()``. Call ``update`` once after a successful
optimizer update, never once per gradient-accumulation microbatch.
"""

from __future__ import annotations

import json
import math
import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

EMA_WEIGHTS_NAME = "ema.safetensors"
EMA_STATE_NAME = "ema_state.json"
EMA_STATE_VERSION = 1


def _validate_decay(value) -> float:
    if isinstance(value, bool):
        raise TypeError("EMA decay must be finite and lie in [0,1)")
    try:
        value = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("EMA decay must be finite and lie in [0,1)") from error
    if not math.isfinite(value) or not 0.0 <= value < 1.0:
        raise ValueError("EMA decay must be finite and lie in [0,1)")
    return value


def _nonnegative_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"EMA {name} must be a nonnegative integer")
    return value


def _model_state(model: nn.Module):
    """Return live tensors and their persistent parameter/buffer classification."""
    state = dict(model.state_dict(keep_vars=True))
    parameter_names = set(dict(model.named_parameters(remove_duplicate=False)))
    buffer_names = set(dict(model.named_buffers(remove_duplicate=False)))
    parameters = {}
    buffers = {}
    for name, value in state.items():
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"EMA requires tensor-only model state, got {name!r}")
        if name in parameter_names:
            if not torch.is_floating_point(value):
                raise TypeError(f"EMA parameter {name!r} must be real floating point")
            parameters[name] = value
        elif name in buffer_names:
            buffers[name] = value
        else:
            raise ValueError(f"EMA state {name!r} is neither a parameter nor a buffer")
    return parameters, buffers


class GeneratorEMA:
    """EMA state that does not enter the optimizer or the online state dict.

    ``average_parameters`` temporarily replaces tensor storage, preserving
    Parameter objects and optimizer references. FP32 models use shadow storage
    directly, so validation does not need an additional full-model backup.
    Low-precision models receive dtype-converted EMA tensors for evaluation.
    Use this context only for inference/export: optimizing the swapped model
    would modify its EMA weights. Nested contexts and EMA updates inside a
    context are rejected.
    """

    @torch.no_grad()
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = _validate_decay(decay)
        self.num_updates = 0
        self.start_step = 0
        self._averaging = False
        parameters, buffers = _model_state(model)
        self.shadow_parameters = {
            name: value.detach().to(dtype=torch.float32, copy=True)
            for name, value in parameters.items()
        }
        self.shadow_buffers = {
            name: value.detach().clone() for name, value in buffers.items()
        }

    def _require_idle(self):
        if self._averaging:
            raise RuntimeError("EMA cannot update/load/nest while weights are swapped")

    def _validate_model(self, model):
        parameters, buffers = _model_state(model)
        for kind, current, shadows in (
            ("parameter", parameters, self.shadow_parameters),
            ("buffer", buffers, self.shadow_buffers),
        ):
            if current.keys() != shadows.keys():
                raise ValueError(f"EMA {kind} names do not match the model")
            for name, value in current.items():
                if value.shape != shadows[name].shape:
                    raise ValueError(f"EMA shape mismatch for {name!r}")
                if kind == "buffer" and value.dtype != shadows[name].dtype:
                    raise ValueError(f"EMA buffer dtype mismatch for {name!r}")
        return parameters, buffers

    @torch.no_grad()
    def update(self, model: nn.Module):
        self._require_idle()
        parameters, buffers = self._validate_model(model)
        for name, value in parameters.items():
            shadow = self.shadow_parameters[name]
            current = value.detach().to(device=shadow.device, dtype=torch.float32)
            shadow.lerp_(current, 1.0 - self.decay)
        for name, value in buffers.items():
            self.shadow_buffers[name].copy_(value.detach())
        self.num_updates += 1

    @contextmanager
    def average_parameters(self, model: nn.Module):
        self._require_idle()
        parameters, buffers = self._validate_model(model)
        originals = []
        seen = set()
        self._averaging = True
        try:
            with torch.no_grad():
                for values, shadows in (
                    (parameters, self.shadow_parameters),
                    (buffers, self.shadow_buffers),
                ):
                    for name, value in values.items():
                        # Tied state-dict aliases refer to one Parameter object.
                        if id(value) in seen:
                            continue
                        seen.add(id(value))
                        originals.append((value, value.data))
                        value.data = shadows[name].to(
                            device=value.device, dtype=value.dtype
                        )
            yield model
        finally:
            with torch.no_grad():
                for value, original in originals:
                    value.data = original
            self._averaging = False

    def save(self, directory, start_step: int | None = None):
        """Write EMA files alongside, without changing, online training files.

        The safetensors keys match the model's complete persistent state dict,
        permitting direct strict ``safetensors.torch.load_model`` inference.
        """
        self._require_idle()
        if start_step is not None:
            self.start_step = _nonnegative_integer(start_step, "start_step")
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        metadata = {
            "version": EMA_STATE_VERSION,
            "decay": self.decay,
            "num_updates": self.num_updates,
            "start_step": self.start_step,
            "parameter_names": sorted(self.shadow_parameters),
            "buffer_names": sorted(self.shadow_buffers),
        }
        # State-dict aliases have independent shadows, so no safetensors shared
        # storage special case or namespaced keys are necessary.
        tensors = {
            name: value.detach().contiguous()
            for name, value in (self.shadow_parameters | self.shadow_buffers).items()
        }
        temporary_paths = []
        try:
            with tempfile.NamedTemporaryFile(
                dir=directory, prefix=".ema-", suffix=".safetensors", delete=False
            ) as file:
                weights_path = Path(file.name)
                temporary_paths.append(weights_path)
            save_file(tensors, str(weights_path))
            with tempfile.NamedTemporaryFile(
                mode="w", dir=directory, prefix=".ema-", suffix=".json", delete=False
            ) as file:
                state_path = Path(file.name)
                temporary_paths.append(state_path)
                json.dump(metadata, file, indent=2)
                file.write("\n")
            weights_path.replace(directory / EMA_WEIGHTS_NAME)
            state_path.replace(directory / EMA_STATE_NAME)
        finally:
            for path in temporary_paths:
                path.unlink(missing_ok=True)

    @torch.no_grad()
    def load(self, directory, model: nn.Module) -> int:
        """Restore EMA only, preserving the online model and configured decay.

        Returns the saved start step and also exposes it as ``self.start_step``.
        Missing EMA files are errors here; the trainer explicitly decides
        whether an older non-EMA checkpoint may initialize a fresh shadow.
        """
        self._require_idle()
        parameters, buffers = self._validate_model(model)
        directory = Path(directory)
        with (directory / EMA_STATE_NAME).open() as file:
            metadata = json.load(file)
        if not isinstance(metadata, dict):
            raise TypeError("EMA metadata must be an object")
        if (
            type(metadata.get("version")) is not int
            or metadata["version"] != EMA_STATE_VERSION
        ):
            raise ValueError("Unsupported EMA state version")
        saved_decay = _validate_decay(metadata.get("decay"))
        if saved_decay != self.decay:
            raise ValueError(
                f"EMA decay mismatch: checkpoint {saved_decay} != configured {self.decay}"
            )
        num_updates = _nonnegative_integer(metadata.get("num_updates"), "num_updates")
        start_step = _nonnegative_integer(metadata.get("start_step"), "start_step")
        if metadata.get("parameter_names") != sorted(parameters):
            raise ValueError("EMA checkpoint parameter names do not match the model")
        if metadata.get("buffer_names") != sorted(buffers):
            raise ValueError("EMA checkpoint buffer names do not match the model")
        tensors = load_file(str(directory / EMA_WEIGHTS_NAME), device="cpu")
        expected = parameters | buffers
        if tensors.keys() != expected.keys():
            raise ValueError("EMA checkpoint tensor names do not match the model")
        aliases = {}
        for name, value in expected.items():
            saved = tensors[name]
            if saved.shape != value.shape:
                raise ValueError(f"EMA checkpoint shape mismatch for {name!r}")
            expected_dtype = torch.float32 if name in parameters else value.dtype
            if saved.dtype != expected_dtype:
                raise ValueError(f"EMA checkpoint dtype mismatch for {name!r}")
            if (
                torch.is_floating_point(saved) or torch.is_complex(saved)
            ) and not torch.isfinite(saved).all():
                raise ValueError(
                    f"EMA checkpoint contains nonfinite values in {name!r}"
                )
            if id(value) in aliases:
                if not torch.equal(saved, tensors[aliases[id(value)]]):
                    raise ValueError(
                        f"EMA checkpoint tied aliases disagree for {name!r}"
                    )
            else:
                aliases[id(value)] = name
        # Validate the entire file before changing even the EMA shadow. Online
        # tensors and optimizer references are never changed by loading EMA.
        for name, shadow in (self.shadow_parameters | self.shadow_buffers).items():
            shadow.copy_(tensors[name])
        self.num_updates = num_updates
        self.start_step = start_step
        return self.start_step
