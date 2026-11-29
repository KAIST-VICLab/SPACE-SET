"""ReFlow representation-alignment projection and checkpoint loading."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch
from torch import Tensor, nn


class ReFlowREPAProjector(nn.Module):
    """Training-only token projector for original REPA or spatial iREPA.

    The released training recipe uses three Xavier-initialized linear layers
    with SiLU between them.  This module is kept separate from the RGB x0 head:
    it consumes the EO stream leaving a selected double-stream DiT block.
    Opt-in iREPA instead uses one default-initialized 3x3 convolution over the
    EO patch grid, without an activation or additional normalization.
    """

    def __init__(self, in_dim: int, out_dim: int, *, repa_mode: str = "repa") -> None:
        super().__init__()
        if in_dim < 1 or out_dim < 1:
            raise ValueError("REPA projector dimensions must be positive")
        if repa_mode not in {"repa", "irepa"}:
            raise ValueError("repa_mode must be 'repa' or 'irepa'")
        self.repa_mode = repa_mode
        if repa_mode == "irepa":
            self.net = nn.Conv2d(in_dim, out_dim, kernel_size=3, padding=1)
            return
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        for module in self.net:
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self, hidden_tokens: Tensor, *, grid_size: Sequence[int] | None = None,
    ) -> Tensor:
        if hidden_tokens.ndim != 3:
            raise ValueError(
                "REPA projector expects [B, P, D] hidden tokens, got "
                f"{tuple(hidden_tokens.shape)}"
            )
        if self.repa_mode == "repa":
            return self.net(hidden_tokens)
        batch, token_count, channels = hidden_tokens.shape
        if grid_size is None:
            side = math.isqrt(token_count)
            grid_size = (side, side)
        if len(grid_size) != 2:
            raise ValueError("iREPA grid_size must contain exactly (height, width)")
        height, width = grid_size
        if (
            isinstance(height, bool) or isinstance(width, bool)
            or not isinstance(height, int) or not isinstance(width, int)
            or height < 1 or width < 1 or height * width != token_count
        ):
            raise ValueError(
                "iREPA grid_size must contain positive integers matching the "
                f"{token_count} hidden tokens; pass the actual grid for rectangular inputs"
            )
        features = hidden_tokens.reshape(batch, height, width, channels)
        features = features.permute(0, 3, 1, 2).contiguous()
        return self.net(features).flatten(2).transpose(1, 2).contiguous()


def _load_repa_projector_state(
    projector: ReFlowREPAProjector,
    checkpoint_path: str,
) -> str:
    """Strictly load an optional separately-saved native REPA projector.

    ReFlowSET's public EMA artifacts intentionally omit this training-only
    module.  The loader accepts a direct ``net.*`` state dict or common
    ``projector.*``/``repa_projector.*`` prefixes for private training states.
    """

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"REPA projector checkpoint not found: {path}")
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        loaded = load_file(str(path), device="cpu")
    else:
        loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise TypeError("REPA projector checkpoint must contain a state mapping")

    mappings = [loaded]
    for key in ("repa_projector", "projector", "state_dict", "model"):
        candidate = loaded.get(key)
        if isinstance(candidate, Mapping):
            mappings.append(candidate)

    expected = set(projector.state_dict())
    prefixes = (
        "",
        "repa_projector.",
        "module.repa_projector.",
        "projector.",
        "module.projector.",
        "repa_proj.",
    )
    for mapping in mappings:
        tensors = {
            str(name): value
            for name, value in mapping.items()
            if isinstance(value, Tensor)
        }
        for prefix in prefixes:
            state = {
                name[len(prefix) :]: value
                for name, value in tensors.items()
                if name.startswith(prefix)
            }
            if set(state) == expected:
                projector.load_state_dict(state, strict=True)
                return str(path.resolve())
    raise ValueError(
        "REPA projector checkpoint does not contain the exact native keys "
        f"{sorted(expected)}"
    )
