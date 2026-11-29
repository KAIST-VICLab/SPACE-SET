"""PixelDiT's pixel-level transformer head for the SAR2EO ReFlow backbone.

Adapted from PixelDiT ``pixdit_core/pixeldit_c2i.py`` and ``modules.py``.
The adapted code is covered by the NVIDIA Source Code License (NSCLv1);
see ``third_party/PixelDiT_LICENSE`` and ``third_party/PixelDiT_NOTICE.md``.

The ReFlow EO tokens replace PixelDiT's patch-level backbone. Raw noisy RGB
is embedded into pixel tokens, while SiLU(EO tokens + time embedding) controls
PiT's per-pixel modulation. Attention runs over compressed patch tokens. There
is no additive image-level noisy-RGB shortcut. The final RGB projection starts
at zero, as in PixelDiT. This module has no PixelDiT runtime dependency.
"""

from __future__ import annotations

from collections import OrderedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def _positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _cache_put(cache: OrderedDict, key: tuple, value: Tensor) -> Tensor:
    # Resolution changes during validation must not retain unlimited buffers.
    cache[key] = value
    cache.move_to_end(key)
    while len(cache) > 4:
        cache.popitem(last=False)
    return value


class PiTRMSNorm(nn.Module):
    """PixelDiT's learned RMSNorm with float32 variance calculation."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: Tensor) -> Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.square().mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


def _pixel_position(height: int, width: int, dim: int) -> Tensor:
    # Match reference NumPy's float64 frequencies and [x sin, x cos, y sin,
    # y cos] ordering. A CPU cache avoids stale device/dtype-specific buffers.
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    omega = 1.0 / (10000.0 ** (torch.arange(dim // 4, dtype=torch.float64) / (dim / 4)))
    xpos = x.reshape(-1).double()[:, None] * omega[None, :]
    ypos = y.reshape(-1).double()[:, None] * omega[None, :]
    return torch.cat((xpos.sin(), xpos.cos(), ypos.sin(), ypos.cos()), dim=-1)


def _patch_rope(height: int, width: int, head_dim: int) -> Tensor:
    # PixelDiT uses a resolution-normalized [0,16] range, not integer patch
    # coordinates. Keep x/y phases interleaved in each complex pair.
    y, x = torch.meshgrid(torch.linspace(0, 16.0, height), torch.linspace(0, 16.0, width), indexing="ij")
    freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 4).float() / head_dim))
    xf = torch.outer(x.reshape(-1), freqs)
    yf = torch.outer(y.reshape(-1), freqs)
    xc = torch.polar(torch.ones_like(xf), xf)
    yc = torch.polar(torch.ones_like(yf), yf)
    return torch.stack((xc, yc), dim=-1).reshape(height * width, head_dim // 2)


def _apply_rope(q: Tensor, k: Tensor, pos: Tensor) -> tuple[Tensor, Tensor]:
    phases = pos[None, :, None, :]
    q_complex = torch.view_as_complex(q.float().reshape(*q.shape[:-1], -1, 2))
    k_complex = torch.view_as_complex(k.float().reshape(*k.shape[:-1], -1, 2))
    q_out = torch.view_as_real(q_complex * phases).flatten(3)
    k_out = torch.view_as_real(k_complex * phases).flatten(3)
    return q_out.to(q.dtype), k_out.to(k.dtype)


class PiTRotaryAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_norm = PiTRMSNorm(self.head_dim)
        self.k_norm = PiTRMSNorm(self.head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, pos: Tensor, mask: Tensor | None = None) -> Tensor:
        batch, length, channels = x.shape
        qkv = self.qkv(x).reshape(batch, length, 3, self.num_heads, self.head_dim).permute(2, 0, 1, 3, 4)
        q, k, v = qkv.unbind(0)
        q, k = _apply_rope(self.q_norm(q), self.k_norm(k), pos)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=0.0)
        return self.proj(x.transpose(1, 2).reshape(batch, length, channels))


class PiTMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, int(dim * mlp_ratio))
        self.act = nn.GELU()
        self.fc2 = nn.Linear(int(dim * mlp_ratio), dim)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class PixelTokenEmbedder(nn.Module):
    def __init__(self, pixel_hidden_size: int, use_pixel_abs_pos: bool):
        super().__init__()
        self.hidden_size_output = pixel_hidden_size
        self.use_pixel_abs_pos = use_pixel_abs_pos
        self.proj = nn.Linear(3, pixel_hidden_size)
        self._pos_cache: OrderedDict = OrderedDict()

    def forward(self, inputs: Tensor, patch_size: int) -> Tensor:
        batch, _, height, width = inputs.shape
        x = self.proj(inputs.permute(0, 2, 3, 1).contiguous())
        if self.use_pixel_abs_pos:
            key = (height, width)
            pos = self._pos_cache.get(key)
            if pos is None:
                pos = _cache_put(self._pos_cache, key, _pixel_position(height, width, self.hidden_size_output))
            # Use projected token dtype under autocast, avoiding promotion of
            # every full-resolution activation back to float32.
            x = x + pos.to(device=x.device, dtype=x.dtype).view(1, height, width, self.hidden_size_output)
        x = x.reshape(batch, height // patch_size, patch_size, width // patch_size, patch_size, self.hidden_size_output)
        return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, patch_size ** 2, self.hidden_size_output)


class PiTBlock(nn.Module):
    """Per-pixel modulation and MLP with global patch-compressed attention."""

    def __init__(self, pixel_hidden_size: int, patch_hidden_size: int, patch_size: int,
                 num_heads: int, attn_hidden_size: int, post_modulation: bool):
        super().__init__()
        self.pixel_dim = pixel_hidden_size
        self.context_dim = patch_hidden_size
        self.patch_size = patch_size
        self.attn_dim = attn_hidden_size
        self.num_heads = num_heads
        self.adaln_post_modulation = post_modulation
        p2 = patch_size ** 2
        self.compress_to_attn = nn.Linear(p2 * pixel_hidden_size, attn_hidden_size)
        self.expand_from_attn = nn.Linear(attn_hidden_size, p2 * pixel_hidden_size)
        self.norm1 = PiTRMSNorm(pixel_hidden_size)
        self.attn = PiTRotaryAttention(attn_hidden_size, num_heads)
        self.norm2 = PiTRMSNorm(pixel_hidden_size)
        self.mlp = PiTMLP(pixel_hidden_size)
        n_mod = 4 if post_modulation else 6
        self.adaLN_modulation = nn.Sequential(nn.Linear(patch_hidden_size, n_mod * pixel_hidden_size * p2))
        self._pos_cache: OrderedDict = OrderedDict()

    def forward(self, x: Tensor, s_cond: Tensor, image_height: int, image_width: int) -> Tensor:
        batch_patches, pixels, channels = x.shape
        grid_h, grid_w = image_height // self.patch_size, image_width // self.patch_size
        length = grid_h * grid_w
        batch = batch_patches // length
        n_mod = 4 if self.adaln_post_modulation else 6
        # This reshape must precede chunk(): each pixel has its own modulation.
        params = self.adaLN_modulation(s_cond).view(batch_patches, pixels, n_mod * channels)
        if self.adaln_post_modulation:
            scale1, shift1, scale2, shift2 = params.chunk(4, dim=-1)
            x_norm = self.norm1(x)
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = params.chunk(6, dim=-1)
            x_norm = self.norm1(x) * (1 + scale_msa) + shift_msa
        compressed = self.compress_to_attn(x_norm.reshape(batch_patches, pixels * channels)).view(batch, length, self.attn_dim)
        key = (grid_h, grid_w)
        pos = self._pos_cache.get(key)
        if pos is None:
            pos = _cache_put(self._pos_cache, key, _patch_rope(grid_h, grid_w, self.attn_dim // self.num_heads))
        attended = self.attn(compressed, pos.to(device=x.device))
        expanded = self.expand_from_attn(attended.reshape(batch_patches, self.attn_dim)).view(batch_patches, pixels, channels)
        if self.adaln_post_modulation:
            x = x + expanded * (1 + scale1) + shift1
            x = x + self.mlp(self.norm2(x)) * (1 + scale2) + shift2
        else:
            x = x + gate_msa * expanded
            x = x + gate_mlp * self.mlp(self.norm2(x) * (1 + scale_mlp) + shift_mlp)
        return x


class PiTFinalLayer(nn.Module):
    def __init__(self, pixel_hidden_size: int):
        super().__init__()
        self.norm = PiTRMSNorm(pixel_hidden_size)
        self.linear = nn.Linear(pixel_hidden_size, 3)

    def forward(self, x: Tensor, *, return_features: bool = False):
        normalized = self.norm(x)
        prediction = self.linear(normalized)
        return (prediction, normalized) if return_features else prediction


def fold_pit_pixels(pixels: Tensor, *, batch_size: int, height: int,
                    width: int, patch_size: int) -> Tensor:
    """Fold packed patch-major pixels into BCHW for RGB or auxiliary outputs."""
    for name, value in (("batch_size", batch_size), ("height", height),
                        ("width", width), ("patch_size", patch_size)):
        _positive_int(value, name)
    if height % patch_size or width % patch_size:
        raise ValueError("Pixel fold dimensions must be divisible by patch_size")
    expected = (batch_size * (height // patch_size) * (width // patch_size), patch_size ** 2)
    if (not isinstance(pixels, Tensor) or pixels.ndim != 3
            or pixels.shape[:2] != expected or pixels.shape[-1] < 1):
        raise ValueError("Packed pixels do not match the requested image grid")
    channels = pixels.shape[-1]
    packed = pixels.reshape(batch_size, height // patch_size, width // patch_size,
                            patch_size, patch_size, channels)
    return packed.permute(0, 5, 1, 3, 2, 4).contiguous().reshape(
        batch_size, channels, height, width)


class PiTHead(nn.Module):
    """Replace ReFlow's final linear patch projection with PixelDiT PiT.

    ``context_tokens`` are EO tokens *before* ReFlow's final normalization.
    ``time_embedding`` is the backbone's existing hidden-width time condition.
    The output is RGB in the caller's existing flow prediction convention.
    ``post_modulation=True`` selects the reference stability configuration;
    False reproduces its original six-way pre-modulation/gated blocks.
    """

    def __init__(self, hidden_size: int, patch_size: int = 16,
                 pixel_hidden_size: int = 16, depth: int = 4, num_heads: int = 16,
                 attn_hidden_size: int | None = None, post_modulation: bool = True,
                 use_pixel_abs_pos: bool = True, gradient_checkpointing: bool = True):
        super().__init__()
        self.hidden_size = _positive_int(hidden_size, "hidden_size")
        self.patch_size = _positive_int(patch_size, "patch_size")
        self.pixel_hidden_size = _positive_int(pixel_hidden_size, "pixel_hidden_size")
        self.depth = _positive_int(depth, "depth")
        self.num_heads = _positive_int(num_heads, "num_heads")
        self.attn_hidden_size = _positive_int(hidden_size if attn_hidden_size is None else attn_hidden_size, "attn_hidden_size")
        if self.attn_hidden_size % self.num_heads:
            raise ValueError("attn_hidden_size must be divisible by num_heads")
        if (self.attn_hidden_size // self.num_heads) % 4:
            raise ValueError("PiT attention head dimension must be divisible by 4 for 2D RoPE")
        if use_pixel_abs_pos and self.pixel_hidden_size % 4:
            raise ValueError("pixel_hidden_size must be divisible by 4 for 2D absolute position embeddings")
        self.post_modulation = bool(post_modulation)
        self.use_pixel_abs_pos = bool(use_pixel_abs_pos)
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.pixel_embedder = PixelTokenEmbedder(self.pixel_hidden_size, self.use_pixel_abs_pos)
        self.pixel_blocks = nn.ModuleList([
            PiTBlock(self.pixel_hidden_size, self.hidden_size, self.patch_size,
                     self.num_heads, self.attn_hidden_size, self.post_modulation)
            for _ in range(self.depth)
        ])
        self.final_layer = PiTFinalLayer(self.pixel_hidden_size)
        for block in self.pixel_blocks:
            nn.init.zeros_(block.adaLN_modulation[0].weight)
            nn.init.zeros_(block.adaLN_modulation[0].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def arch_config(self) -> dict:
        """Architecture identity for checkpoint validation; excludes runtime GC."""
        return {
            "type": "pit", "version": 1, "hidden_size": self.hidden_size,
            "patch_size": self.patch_size, "pixel_hidden_size": self.pixel_hidden_size,
            "depth": self.depth, "num_heads": self.num_heads,
            "attn_hidden_size": self.attn_hidden_size,
            "post_modulation": self.post_modulation,
            "use_pixel_abs_pos": self.use_pixel_abs_pos,
        }

    def forward(self, noisy_eo: Tensor, context_tokens: Tensor, time_embedding: Tensor,
                *, sar_pixel_residual: Tensor | None = None,
                return_pixel_features: bool = False):
        if not isinstance(noisy_eo, Tensor) or noisy_eo.ndim != 4 or noisy_eo.shape[1] != 3:
            raise ValueError("noisy_eo must have shape [B, 3, H, W]")
        if not noisy_eo.is_floating_point():
            raise TypeError("noisy_eo must be floating point")
        batch, _, height, width = noisy_eo.shape
        if min(batch, height, width) < 1 or height % self.patch_size or width % self.patch_size:
            raise ValueError("noisy_eo height and width must be positive and divisible by patch_size")
        length = (height // self.patch_size) * (width // self.patch_size)
        if not isinstance(context_tokens, Tensor) or context_tokens.shape != (batch, length, self.hidden_size):
            raise ValueError(f"context_tokens must have shape [{batch}, {length}, {self.hidden_size}]")
        if not isinstance(time_embedding, Tensor) or time_embedding.shape not in ((batch, self.hidden_size), (batch, 1, self.hidden_size)):
            raise ValueError(f"time_embedding must have shape [{batch}, {self.hidden_size}] or [{batch}, 1, {self.hidden_size}]")
        if not context_tokens.is_floating_point() or not time_embedding.is_floating_point():
            raise TypeError("context_tokens and time_embedding must be floating point")
        if noisy_eo.device != context_tokens.device or noisy_eo.device != time_embedding.device:
            raise ValueError("PiT inputs must be on the same device")
        condition = F.silu(context_tokens + time_embedding.reshape(batch, 1, self.hidden_size)).reshape(batch * length, self.hidden_size)
        pixels = self.pixel_embedder(noisy_eo, self.patch_size)
        if sar_pixel_residual is not None:
            expected = (batch, self.pixel_hidden_size, height, width)
            if not isinstance(sar_pixel_residual, Tensor) or tuple(sar_pixel_residual.shape) != expected:
                raise ValueError(f"SAR pixel residual must have shape {expected}")
            if not sar_pixel_residual.is_floating_point() or sar_pixel_residual.device != noisy_eo.device:
                raise ValueError("SAR pixel residual must be floating point on the PiT input device")
            # Match PixelTokenEmbedder's patch-major, then pixel-major layout.
            residual = sar_pixel_residual.permute(0, 2, 3, 1).reshape(
                batch, height // self.patch_size, self.patch_size,
                width // self.patch_size, self.patch_size, self.pixel_hidden_size)
            residual = residual.permute(0, 1, 3, 2, 4, 5).contiguous().view(
                batch * length, self.patch_size ** 2, self.pixel_hidden_size)
            pixels = pixels + residual.to(pixels)
        for block in self.pixel_blocks:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                pixels = checkpoint(block, pixels, condition, height, width, use_reentrant=False)
            else:
                pixels = block(pixels, condition, height, width)
        if return_pixel_features:
            rgb, normalized = self.final_layer(pixels, return_features=True)
        else:
            rgb = self.final_layer(pixels)
        # Each patch stores spatial pixels first and RGB last. Preserve the
        # reference fold/unfold channel ordering without overlapping patches.
        prediction = fold_pit_pixels(rgb, batch_size=batch, height=height, width=width,
                                     patch_size=self.patch_size)
        return (prediction, normalized) if return_pixel_features else prediction
