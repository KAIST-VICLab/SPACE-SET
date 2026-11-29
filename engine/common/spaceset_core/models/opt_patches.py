"""RGB patch transforms and optical patch embedding layers."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
RGB_CHANNELS = 3
DEFAULT_PATCH_SIZE = 16


def _validate_rgb(images: Tensor, name: str) -> tuple[int, int, int]:
    if not isinstance(images, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if images.ndim != 4 or images.shape[1] != RGB_CHANNELS:
        raise ValueError(
            f"{name} must have shape [B, 3, H, W], got {tuple(images.shape)}"
        )
    if not torch.is_floating_point(images):
        raise TypeError(f"{name} must be floating point, got {images.dtype}")
    return int(images.shape[0]), int(images.shape[2]), int(images.shape[3])


def patchify_rgb(images: Tensor, patch_size: int = DEFAULT_PATCH_SIZE) -> Tensor:
    """Return row-major ``[B, P, patch_y*patch_x*RGB]`` patches.

    Values inside a patch use ``(patch_y, patch_x, channel)`` order, matching the
    direct linear output head and :func:`unpatchify_rgb`.
    """

    batch, height, width = _validate_rgb(images, "images")
    if patch_size < 1:
        raise ValueError("patch_size must be positive")
    if height % patch_size or width % patch_size:
        raise ValueError(
            f"Image size {(height, width)} must be divisible by patch_size="
            f"{patch_size}"
        )
    grid_height, grid_width = height // patch_size, width // patch_size
    patches = images.reshape(
        batch,
        RGB_CHANNELS,
        grid_height,
        patch_size,
        grid_width,
        patch_size,
    )
    return patches.permute(0, 2, 4, 3, 5, 1).reshape(
        batch,
        grid_height * grid_width,
        patch_size * patch_size * RGB_CHANNELS,
    )


def unpatchify_rgb(
    patches: Tensor,
    grid_size: Sequence[int],
    patch_size: int = DEFAULT_PATCH_SIZE,
) -> Tensor:
    """Invert :func:`patchify_rgb` with strict token and channel checks."""

    if not isinstance(patches, Tensor):
        raise TypeError("patches must be a torch.Tensor")
    if patches.ndim != 3:
        raise ValueError(
            "patches must have shape [B, P, 3*patch_size**2], got "
            f"{tuple(patches.shape)}"
        )
    if len(grid_size) != 2:
        raise ValueError("grid_size must contain exactly (height, width)")
    grid_height, grid_width = (int(grid_size[0]), int(grid_size[1]))
    if grid_height < 1 or grid_width < 1:
        raise ValueError("grid_size entries must be positive")
    if patch_size < 1:
        raise ValueError("patch_size must be positive")

    batch, token_count, patch_dim = patches.shape
    expected_tokens = grid_height * grid_width
    expected_dim = RGB_CHANNELS * patch_size * patch_size
    if token_count != expected_tokens or patch_dim != expected_dim:
        raise ValueError(
            "Patch tensor does not match the requested grid/patch geometry: "
            f"got {tuple(patches.shape)}, expected [B, {expected_tokens}, "
            f"{expected_dim}]"
        )
    patches = patches.reshape(
        batch,
        grid_height,
        grid_width,
        patch_size,
        patch_size,
        RGB_CHANNELS,
    )
    return patches.permute(0, 5, 1, 3, 2, 4).reshape(
        batch,
        RGB_CHANNELS,
        grid_height * patch_size,
        grid_width * patch_size,
    )


def validate_opt_patch_embed_type(value: str) -> str:
    if value not in ("conv_patch_bottleneck", "conv_patch"):
        raise ValueError(
            "opt_patch_embed_type must be conv_patch_bottleneck or conv_patch"
        )
    return value


def resolve_opt_patch_embed_bottleneck_dim(
    embed_type: str, bottleneck_dim: int | None,
) -> int | None:
    """Keep K only when the selected embedding actually has a bottleneck."""

    if validate_opt_patch_embed_type(embed_type) == "conv_patch":
        return None
    try:
        resolved = int(bottleneck_dim)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            "opt_patch_embed_bottleneck_dim must be a positive integer"
        ) from error
    if isinstance(bottleneck_dim, bool) or resolved < 1:
        raise ValueError(
            "opt_patch_embed_bottleneck_dim must be a positive integer"
        )
    return resolved


class OPTPatchEmbed(nn.Module):
    """One unrestricted RGB-patch projection, as in PixelGen-XL."""

    def __init__(
        self,
        patch_size: int = DEFAULT_PATCH_SIZE,
        token_channels: int = 1024,
    ) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        if token_channels < 1:
            raise ValueError("token_channels must be positive")
        self.patch_size = int(patch_size)
        self.token_channels = int(token_channels)
        self.patch_dim = RGB_CHANNELS * self.patch_size * self.patch_size
        self.proj = nn.Conv2d(
            RGB_CHANNELS,
            self.token_channels,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=True,
        )
        nn.init.xavier_uniform_(self.proj.weight.flatten(1))
        nn.init.zeros_(self.proj.bias)

    @property
    def weight_dtype(self) -> torch.dtype:
        return self.proj.weight.dtype

    def forward(self, noisy_eo: Tensor) -> Tensor:
        _batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"noisy_eo size {(height, width)} must be divisible by "
                f"patch_size={self.patch_size}"
            )
        features = self.proj(noisy_eo.to(dtype=self.weight_dtype))
        return features.flatten(2).transpose(1, 2)


class OPTBottleneckPatchEmbed(nn.Module):
    """Two-stage noisy-OPT P16 embedding with no intervening activation.

    ``Conv2d(3, K, patch_size, patch_size)`` first compresses each independent
    RGB patch to a ``K``-wide bottleneck. ``Conv2d(K, D, 1)`` then expands it to
    the DiT token width before raster-order flattening to ``[B, L, D]``.
    """

    def __init__(
        self,
        patch_size: int = DEFAULT_PATCH_SIZE,
        bottleneck_dim: int = 128,
        token_channels: int = 1024,
    ) -> None:
        super().__init__()
        if patch_size < 1:
            raise ValueError("patch_size must be positive")
        if bottleneck_dim < 1:
            raise ValueError("bottleneck_dim must be positive")
        if token_channels < 1:
            raise ValueError("token_channels must be positive")
        self.patch_size = int(patch_size)
        self.bottleneck_dim = int(bottleneck_dim)
        self.token_channels = int(token_channels)
        self.patch_dim = RGB_CHANNELS * self.patch_size * self.patch_size
        self.proj1 = nn.Conv2d(
            RGB_CHANNELS,
            self.bottleneck_dim,
            kernel_size=self.patch_size,
            stride=self.patch_size,
            padding=0,
            bias=False,
        )
        self.proj2 = nn.Conv2d(
            self.bottleneck_dim,
            self.token_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=True,
        )
        nn.init.xavier_uniform_(self.proj1.weight.flatten(1))
        nn.init.xavier_uniform_(self.proj2.weight.flatten(1))
        nn.init.zeros_(self.proj2.bias)

    @property
    def weight_dtype(self) -> torch.dtype:
        return self.proj2.weight.dtype

    def forward(self, noisy_eo: Tensor) -> Tensor:
        _batch, height, width = _validate_rgb(noisy_eo, "noisy_eo")
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"noisy_eo size {(height, width)} must be divisible by "
                f"patch_size={self.patch_size}"
            )
        features = self.proj2(
            self.proj1(noisy_eo.to(dtype=self.proj1.weight.dtype))
        )
        return features.flatten(2).transpose(1, 2)


def make_opt_patch_embed(
    *,
    embed_type: str,
    patch_size: int,
    bottleneck_dim: int | None,
    token_channels: int,
) -> OPTPatchEmbed | OPTBottleneckPatchEmbed:
    bottleneck_dim = resolve_opt_patch_embed_bottleneck_dim(
        embed_type, bottleneck_dim,
    )
    if embed_type == "conv_patch":
        return OPTPatchEmbed(patch_size=patch_size, token_channels=token_channels)
    return OPTBottleneckPatchEmbed(
        patch_size=patch_size,
        bottleneck_dim=bottleneck_dim,
        token_channels=token_channels,
    )
