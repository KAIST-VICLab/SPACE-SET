"""Optional raw-pixel, timestep-conditioned residual output head.

The detailer consumes the final EO hidden tokens before the existing RGB
normalization/head. It never consumes the base RGB prediction, a target image,
or uncertainty. Its output is added to the existing clean-image prediction.
All input paths remain differentiable for joint training from initialization.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


DETAILER_ARCHITECTURE = "raw_sar_noisy_eo_adaln_residual_v1"
DETAILER_WIDTHS = (128, 96, 64)
DETAILER_PATCH_SIZE = 16


class _RawPixelPyramid(nn.Module):
    """Independent raw-image features at 1/16, 1/8, and 1/4 resolution."""

    def __init__(self) -> None:
        super().__init__()
        self.unshuffle = nn.PixelUnshuffle(4)
        self.fine = nn.Sequential(nn.Conv2d(48, 64, 3, padding=1), nn.SiLU())
        self.middle = nn.Sequential(
            nn.Conv2d(64, 96, 3, stride=2, padding=1), nn.SiLU(),
        )
        self.coarse = nn.Sequential(
            nn.Conv2d(96, 128, 3, stride=2, padding=1), nn.SiLU(),
        )

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        fine = self.fine(self.unshuffle(image))
        middle = self.middle(fine)
        coarse = self.coarse(middle)
        return coarse, middle, fine


class _TimeFusionBlock(nn.Module):
    """Spatial fusion followed by per-position channel LN and time AdaLN."""

    def __init__(self, channels: int, time_dim: int) -> None:
        super().__init__()
        self.fusion = nn.Conv2d(3 * channels, channels, 1)
        self.norm = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.time_modulation = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 2 * channels))
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.Conv2d(channels, 2 * channels, 1),
            nn.SiLU(),
            nn.Conv2d(2 * channels, channels, 1),
        )
        nn.init.zeros_(self.time_modulation[-1].weight)
        nn.init.zeros_(self.time_modulation[-1].bias)

    def forward(self, hidden: Tensor, sar: Tensor, noisy_eo: Tensor, time: Tensor) -> Tensor:
        fused = self.fusion(torch.cat((hidden, sar, noisy_eo), dim=1))
        # Only the channel dimension is normalized, independently at each pixel.
        normalized = self.norm(fused.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        scale, shift = self.time_modulation(time).chunk(2, dim=-1)
        modulated = normalized * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        # Channel LN uses an NHWC view; restore NCHW layout before depthwise
        # convolution so DDP gradient buckets use the parameter stride layout.
        return hidden + self.spatial(modulated.contiguous())


class RawPixelDetailer(nn.Module):
    """Predict an RGB residual from hidden tokens, raw SAR, noisy EO, and time.

    Images must share a shape ``[B, 3, H, W]`` with H/W divisible by 16.
    Tokens use raster order with shape ``[B, (H/16)*(W/16), hidden_size]``.
    ``sar_keep_mask`` is a per-sample conditioning keep mask (zero or one).
    It is applied before SAR encoding and to every encoded SAR feature to
    prevent conditioning dropout from leaking through the additional pathway.

    The zero-initialized RGB projection makes the complete generator's initial
    output identical to its base prediction. The projection receives gradients
    immediately; interior parameters start receiving gradients after it updates.
    There is deliberately no additional zero-initialized residual multiplier.
    """

    def __init__(self, hidden_size: int, time_dim: int | None = None) -> None:
        super().__init__()
        for name, value in (("hidden_size", hidden_size), ("time_dim", time_dim)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        self.hidden_size = hidden_size
        self.time_dim = hidden_size if time_dim is None else time_dim
        self.sar_encoder = _RawPixelPyramid()
        self.noisy_eo_encoder = _RawPixelPyramid()
        self.input_projection = nn.Conv2d(hidden_size, DETAILER_WIDTHS[0], 1)
        self.blocks = nn.ModuleList(
            _TimeFusionBlock(channels, self.time_dim) for channels in DETAILER_WIDTHS
        )
        self.upsample = nn.ModuleList(
            nn.Sequential(nn.Conv2d(source, 4 * target, 1), nn.PixelShuffle(2))
            for source, target in zip(DETAILER_WIDTHS[:-1], DETAILER_WIDTHS[1:])
        )
        self.rgb_projection = nn.Conv2d(DETAILER_WIDTHS[-1], 3 * 4 * 4, 3, padding=1)
        self.rgb_shuffle = nn.PixelShuffle(4)
        nn.init.zeros_(self.rgb_projection.weight)
        nn.init.zeros_(self.rgb_projection.bias)

    def architecture_config(self) -> dict[str, object]:
        """Serializable, versioned description for checkpoint metadata."""

        return {
            "architecture": DETAILER_ARCHITECTURE,
            "hidden_size": self.hidden_size,
            "time_dim": self.time_dim,
            "patch_size": DETAILER_PATCH_SIZE,
            "widths": list(DETAILER_WIDTHS),
            "raw_inputs": ["sar_rgb", "noisy_eo"],
            "base_rgb_input": False,
            "uncertainty": False,
        }

    def forward(
        self,
        hidden_tokens: Tensor,
        sar_rgb: Tensor,
        noisy_eo: Tensor,
        time_embedding: Tensor,
        *,
        sar_keep_mask: Tensor | None = None,
    ) -> Tensor:
        for name, value in (
            ("hidden_tokens", hidden_tokens), ("sar_rgb", sar_rgb),
            ("noisy_eo", noisy_eo), ("time_embedding", time_embedding),
        ):
            if not isinstance(value, Tensor) or not value.is_floating_point():
                raise TypeError(f"{name} must be a floating-point tensor")
        if noisy_eo.ndim != 4 or noisy_eo.shape[1] != 3:
            raise ValueError("noisy_eo must have shape [B, 3, H, W]")
        if sar_rgb.shape != noisy_eo.shape:
            raise ValueError("sar_rgb and noisy_eo must have identical [B, 3, H, W] shapes")
        batch, _, height, width = noisy_eo.shape
        if batch < 1 or min(height, width) < 16 or height % 16 or width % 16:
            raise ValueError("detailer images require positive batch and H/W divisible by 16")
        grid_h, grid_w = height // 16, width // 16
        if hidden_tokens.shape != (batch, grid_h * grid_w, self.hidden_size):
            raise ValueError(
                "hidden_tokens must have shape "
                f"[{batch}, {grid_h * grid_w}, {self.hidden_size}] for this image grid"
            )
        if time_embedding.shape != (batch, self.time_dim):
            raise ValueError(f"time_embedding must have shape [{batch}, {self.time_dim}]")
        device = self.input_projection.weight.device
        if any(tensor.device != device for tensor in (
            hidden_tokens, sar_rgb, noisy_eo, time_embedding,
        )):
            raise ValueError("detailer inputs and parameters must be on the same device")
        dtype = self.input_projection.weight.dtype
        hidden_tokens = hidden_tokens.to(dtype=dtype)
        sar_rgb, noisy_eo = sar_rgb.to(dtype=dtype), noisy_eo.to(dtype=dtype)
        time_embedding = time_embedding.to(dtype=dtype)
        if sar_keep_mask is None:
            keep = None
        else:
            if not isinstance(sar_keep_mask, Tensor):
                raise TypeError("sar_keep_mask must be a tensor")
            if sar_keep_mask.shape not in ((batch,), (batch, 1), (batch, 1, 1, 1)):
                raise ValueError("sar_keep_mask must have shape [B], [B, 1], or [B, 1, 1, 1]")
            keep = sar_keep_mask.to(device=device, dtype=dtype).reshape(batch, 1, 1, 1)
            sar_rgb = sar_rgb * keep
        sar_features = self.sar_encoder(sar_rgb)
        if keep is not None:
            sar_features = tuple(feature * keep for feature in sar_features)
        noisy_features = self.noisy_eo_encoder(noisy_eo)
        hidden = hidden_tokens.transpose(1, 2).reshape(batch, self.hidden_size, grid_h, grid_w)
        hidden = self.input_projection(hidden)
        for index, block in enumerate(self.blocks):
            if index:
                hidden = self.upsample[index - 1](hidden)
            hidden = block(hidden, sar_features[index], noisy_features[index], time_embedding)
        return self.rgb_shuffle(self.rgb_projection(hidden))
