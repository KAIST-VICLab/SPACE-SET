"""Named, single-optimizer Muon + AdamW for the ReFlow/PiT curriculum.

Muon is restricted to hidden linear matrices. Embeddings, modulation, output
heads, projectors and scalar/vector parameters retain AdamW. Role groups are
not split, so phase schedulers retain their existing group order.

The Newton--Schulz polynomial and momentum convention follow PyTorch's Muon
and Keller Jordan's reference. RMS matching follows Moonshot/PyTorch:
    update_lr = lr * muon_lr_scale * 0.2 * sqrt(max(rows, columns))
Weight decay uses the unadjusted algorithm LR (lr * muon_lr_scale). The default
scale 1.0 permits a controlled AdamW-LR starting point, not a performance claim.

References:
https://docs.pytorch.org/docs/stable/generated/torch.optim.Muon.html
https://github.com/KellerJordan/Muon
https://arxiv.org/abs/2502.16982

No extra distributed collectives are needed: Accelerate/DDP reduces gradients
before this optimizer steps. CPU and CUDA are supported; tensor-parallel/FSDP
sharded matrix optimization is intentionally not implemented.
"""
from __future__ import annotations

import copy
import math
import re

import torch

FORMAT = "reflow_hybrid_muon_adamw_v1"
_HIDDEN_LINEAR = re.compile(
    r"(?:transformer\.double_stream\.\d+\.(?:eo|sar)\.linear[12]"
    r"|transformer\.blocks\.\d+\.linear[12]"
    r"|pixel_pit\.pixel_blocks\.\d+\.(?:compress_to_attn|expand_from_attn"
    r"|attn\.(?:qkv|proj)|mlp\.fc[12]))\.weight\Z"
)


def is_muon_parameter(name, parameter):
    """Conservative, versioned allowlist; 2-D alone does not imply hidden."""
    return parameter.ndim == 2 and _HIDDEN_LINEAR.fullmatch(name) is not None


def build_hybrid_param_groups(model, role_groups, *, muon_lr_scale=1.0,
                              enable_muon=True):
    """Copy role groups and attach ordered names and per-parameter algorithms.

    Frozen reserved parameters are allowed, but every trainable model parameter
    must occur exactly once. The caller must pass the unwrapped generator.
    """
    if not math.isfinite(muon_lr_scale) or muon_lr_scale <= 0:
        raise ValueError("muon_lr_scale must be finite and positive")
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    result, seen = [], set()
    for original in role_groups:
        group = dict(original)
        group["params"] = list(original["params"])
        group_names, algorithms = [], []
        for parameter in group["params"]:
            identifier = id(parameter)
            if identifier not in names or identifier in seen:
                raise ValueError("Optimizer contains an unknown or duplicate parameter")
            seen.add(identifier)
            name = names[identifier]
            group_names.append(name)
            algorithms.append("muon" if enable_muon and is_muon_parameter(name, parameter)
                              else "adamw")
        group.update(param_names=group_names, algorithms=algorithms,
                     muon_lr_scale=float(muon_lr_scale), optimizer_format=FORMAT)
        result.append(group)
    missing = {id(p) for p in model.parameters() if p.requires_grad} - seen
    if missing:
        raise ValueError("Optimizer does not cover all trainable model parameters")
    return result


def _orthogonalize(update, steps, eps):
    """Quintic NS; bf16 matmuls on CUDA, float32 on CPU for portability."""
    x = update.to(dtype=torch.bfloat16 if update.is_cuda else torch.float32, copy=True)
    transpose = x.shape[0] > x.shape[1]
    if transpose:
        x = x.T
    # float32 norm prevents bf16 norm overflow and preserves zero-gradient safety.
    x = x / x.float().norm().clamp_min(eps).to(x.dtype)
    for _ in range(steps):
        gram = x @ x.T
        polynomial = -4.7750 * gram + 2.0315 * (gram @ gram)
        x = 3.4445 * x + polynomial @ x
    return x.T if transpose else x


def _validate_group(group):
    if group.get("optimizer_format", FORMAT) != FORMAT:
        raise ValueError("Unsupported hybrid optimizer checkpoint format")
    names, algorithms, params = group.get("param_names"), group.get("algorithms"), group["params"]
    if names is None or algorithms is None or len(names) != len(params) or len(algorithms) != len(params):
        raise ValueError("Each optimizer group requires matching param_names and algorithms")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("Optimizer parameter names must be nonempty strings")
    for parameter, algorithm in zip(params, algorithms):
        if algorithm not in ("muon", "adamw"):
            raise ValueError(f"Unknown parameter optimizer: {algorithm}")
        if parameter.is_complex() or not parameter.is_floating_point():
            raise ValueError("Hybrid optimizer supports real floating-point parameters only")
        if algorithm == "muon" and parameter.ndim != 2:
            raise ValueError("Muon parameters must be 2-D matrices")
    for key in ("lr", "weight_decay"):
        if not math.isfinite(group[key]) or group[key] < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    for key in ("eps", "muon_eps", "muon_lr_scale"):
        if not math.isfinite(group[key]) or group[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if len(group["betas"]) != 2 or any(not 0 <= beta < 1 for beta in group["betas"]):
        raise ValueError("AdamW betas must lie in [0, 1)")
    if not 0 <= group["momentum"] < 1:
        raise ValueError("Muon momentum must lie in [0, 1)")
    if type(group["ns_steps"]) is not int or not 1 <= group["ns_steps"] < 100:
        raise ValueError("ns_steps must be an integer in [1, 99]")
    if group.get("amsgrad") or group.get("maximize") or group.get("capturable"):
        raise ValueError("AMSGrad, maximize and capturable options are unsupported")


def _validate_state(state, algorithm, shape, name):
    if not state:
        return
    keys = {"momentum_buffer"} if algorithm == "muon" else {"step", "exp_avg", "exp_avg_sq"}
    if set(state) != keys:
        raise ValueError(f"Invalid {algorithm} state fields for {name}: {set(state)}")
    for key in keys - {"step"}:
        value = state[key]
        if not torch.is_tensor(value) or tuple(value.shape) != tuple(shape):
            raise ValueError(f"Invalid {algorithm} state shape for {name}: {key}")
        if not value.is_floating_point():
            raise ValueError(f"Optimizer state must be floating point: {name}.{key}")
    if "step" in state:
        step = torch.as_tensor(state["step"])
        if step.numel() != 1 or not torch.isfinite(step).all() or step.item() < 0 or step.item() != int(step.item()):
            raise ValueError(f"Invalid AdamW step for {name}")


class HybridMuonAdamW(torch.optim.Optimizer):
    """One Accelerate-compatible optimizer with serializable role/name metadata.

    Keep model parameters float32 when using mixed precision (Accelerate's
    usual policy). Momentum/moment slots use float32 for bf16/fp16 parameters.
    Direct load_state_dict requires identical names and algorithms; intentional
    stage/algorithm changes go through migrate_named_optimizer_state instead.
    """
    def __init__(self, params, lr=5e-5, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5,
                 muon_eps=1e-7, muon_lr_scale=1.0):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
                        momentum=momentum, nesterov=nesterov, ns_steps=ns_steps,
                        muon_eps=muon_eps, muon_lr_scale=muon_lr_scale,
                        optimizer_format=FORMAT)
        super().__init__(params, defaults)
        self._validate_layout()

    def add_param_group(self, param_group):
        candidate = dict(self.defaults)
        candidate.update(param_group)
        candidate["params"] = list(candidate["params"])
        _validate_group(candidate)
        existing = {name for group in self.param_groups for name in group["param_names"]}
        names = candidate["param_names"]
        if len(set(names)) != len(names) or existing.intersection(names):
            raise ValueError("Duplicate optimizer parameter names")
        super().add_param_group(candidate)

    def _validate_layout(self):
        for group in self.param_groups:
            _validate_group(group)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter, algorithm in zip(group["params"], group["algorithms"]):
                if parameter.grad is None:
                    continue  # Frozen/masked branches must not receive decay or momentum.
                if parameter.grad.is_sparse:
                    raise RuntimeError("HybridMuonAdamW does not support sparse gradients")
                state = self.state[parameter]
                state_dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
                grad = parameter.grad.detach().to(dtype=state_dtype)
                if algorithm == "muon":
                    if not state:
                        state["momentum_buffer"] = torch.zeros_like(parameter, dtype=state_dtype)
                    buffer = state["momentum_buffer"]
                    buffer.lerp_(grad, 1 - group["momentum"])
                    update = grad.lerp(buffer, group["momentum"]) if group["nesterov"] else buffer
                    # Avoid an enclosing autocast context changing CPU NS precision.
                    with torch.autocast(device_type=parameter.device.type, enabled=False):
                        update = _orthogonalize(update, group["ns_steps"], group["muon_eps"])
                    lr = group["lr"] * group["muon_lr_scale"]
                    parameter.mul_(1 - lr * group["weight_decay"])
                    parameter.add_(update.to(parameter.dtype),
                                   alpha=-lr * 0.2 * math.sqrt(max(parameter.shape)))
                else:
                    if not state:
                        state.update(step=torch.tensor(0.0),
                                     exp_avg=torch.zeros_like(parameter, dtype=state_dtype),
                                     exp_avg_sq=torch.zeros_like(parameter, dtype=state_dtype))
                    # CPU scalar avoids a synchronization per Adam parameter.
                    step = float(state["step"].item()) + 1
                    state["step"].fill_(step)
                    beta1, beta2 = group["betas"]
                    state["exp_avg"].lerp_(grad, 1 - beta1)
                    state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                    denominator = state["exp_avg_sq"].sqrt().div_(math.sqrt(1 - beta2 ** step)).add_(group["eps"])
                    update = state["exp_avg"] / denominator
                    parameter.mul_(1 - group["lr"] * group["weight_decay"])
                    parameter.add_(update.to(parameter.dtype), alpha=-group["lr"] / (1 - beta1 ** step))
        return loss

    def load_state_dict(self, state_dict):
        saved_groups = state_dict.get("param_groups", [])
        if len(saved_groups) != len(self.param_groups):
            raise ValueError("Optimizer group layout changed; use named migration")
        for saved, live in zip(saved_groups, self.param_groups):
            for key in ("name", "param_names", "algorithms"):
                if saved.get(key) != live.get(key):
                    raise ValueError(f"Optimizer {key} changed; use named migration")
            for index, name, algorithm, parameter in zip(saved["params"], live["param_names"],
                                                        live["algorithms"], live["params"]):
                _validate_state(state_dict["state"].get(index), algorithm, parameter.shape, name)
        result = super().load_state_dict(state_dict)
        # Optimizer.load_state_dict normally casts moments to parameter dtype.
        # Restore FP32 slots directly from the saved values before precision is lost.
        for saved, live in zip(saved_groups, self.param_groups):
            for index, parameter in zip(saved["params"], live["params"]):
                source = state_dict["state"].get(index)
                if not source:
                    continue
                state_dtype = torch.float64 if parameter.dtype == torch.float64 else torch.float32
                self.state[parameter] = {
                    key: (torch.as_tensor(value, dtype=torch.float32, device="cpu").clone()
                          if key == "step" else value.to(device=parameter.device, dtype=state_dtype, copy=True))
                    for key, value in source.items()
                }
        self._validate_layout()
        return result


def _source_states(saved, source_layout):
    result, seen_ids = {}, set()
    for group in saved.get("param_groups", []):
        indices = group["params"]
        names = group.get("param_names")
        shapes = None
        if names is None:
            specs = None if source_layout is None else source_layout.get(group.get("name"))
            if specs is None or len(specs) != len(indices):
                raise ValueError(f"Legacy optimizer requires exact source_layout for {group.get('name')}")
            names, shapes = zip(*specs) if specs else ([], [])
        if len(names) != len(indices):
            raise ValueError("Saved optimizer param_names count mismatch")
        algorithms = group.get("algorithms", ["adamw"] * len(indices))
        if len(algorithms) != len(indices):
            raise ValueError("Saved optimizer algorithms count mismatch")
        for offset, (name, index, algorithm) in enumerate(zip(names, indices, algorithms)):
            if name in result or index in seen_ids:
                raise ValueError("Duplicate saved optimizer name or parameter ID")
            if algorithm not in ("adamw", "muon"):
                raise ValueError(f"Unknown source algorithm: {algorithm}")
            seen_ids.add(index)
            state = saved.get("state", {}).get(index, {})
            shape = tuple(shapes[offset]) if shapes is not None else None
            if state and shape is None:
                key = "momentum_buffer" if algorithm == "muon" else "exp_avg"
                if key not in state or not torch.is_tensor(state[key]):
                    raise ValueError(f"Invalid source optimizer state for {name}")
                shape = tuple(state[key].shape)
            if state:
                _validate_state(state, algorithm, shape, name)
            result[name] = (algorithm, state, shape, group)
    if not set(saved.get("state", {})).issubset(seen_ids):
        raise ValueError("Saved optimizer contains unknown parameter IDs")
    return result


def migrate_named_optimizer_state(saved, optimizer, *, source_layout=None):
    """Load retained states by parameter name while preserving target LR/groups.

    ``source_layout`` is needed only for legacy AdamW checkpoints without
    param_names: {role: [(parameter_name, shape), ...]} in exact source order.
    New names and algorithm changes start fresh; no Adam moments are reinterpreted
    as Muon momentum. Source and target hyperparameters must match for retained
    histories. This works with either HybridMuonAdamW or named AdamW groups.
    """
    source = _source_states(saved, source_layout)
    target = copy.deepcopy(optimizer.state_dict())
    if target["state"]:
        raise ValueError("Named migration requires an unstepped target optimizer")
    report = dict(policy="parameter_name_and_algorithm_v1", retained_parameter_names=[],
                  reset_algorithm_parameter_names=[], fresh_parameter_names=[],
                  omitted_source_parameter_names=[])
    target_names = set()
    for serialized, live in zip(target["param_groups"], optimizer.param_groups):
        names = live.get("param_names")
        if names is None or len(names) != len(live["params"]):
            raise ValueError("Named migration requires target param_names")
        algorithms = live.get("algorithms", ["adamw"] * len(names))
        for index, parameter, name, algorithm in zip(serialized["params"], live["params"], names, algorithms):
            if name in target_names:
                raise ValueError("Duplicate target optimizer parameter name")
            target_names.add(name)
            old = source.get(name)
            if old is None:
                report["fresh_parameter_names"].append(name)
                continue
            old_algorithm, state, shape, old_group = old
            if shape is not None and tuple(parameter.shape) != shape:
                raise ValueError(f"Optimizer migration shape changed for {name}")
            if old_algorithm != algorithm:
                report["reset_algorithm_parameter_names"].append(name)
                continue
            if not state:
                report["fresh_parameter_names"].append(name)
                continue
            keys = ("betas", "eps") if algorithm == "adamw" else (
                "momentum", "nesterov", "ns_steps", "muon_eps", "muon_lr_scale")
            for key in keys:
                old_value, new_value = old_group.get(key), live.get(key)
                if key == "betas":
                    old_value, new_value = tuple(old_value or ()), tuple(new_value or ())
                if old_value != new_value:
                    raise ValueError(f"Cannot preserve {algorithm} history with changed {key}: {name}")
            target["state"][index] = copy.deepcopy(state)
            report["retained_parameter_names"].append(name)
    report["omitted_source_parameter_names"] = sorted(set(source) - target_names)
    optimizer.load_state_dict(target)
    return report


def optimizer_algorithm_summary(optimizer):
    """Small metadata-only summary suitable for run provenance and dry runs."""
    result = {"format": FORMAT, "muon": {"tensors": 0, "elements": 0},
              "adamw": {"tensors": 0, "elements": 0}}
    for group in optimizer.param_groups:
        for parameter, algorithm in zip(group["params"], group["algorithms"]):
            result[algorithm]["tensors"] += 1
            result[algorithm]["elements"] += parameter.numel()
    return result
