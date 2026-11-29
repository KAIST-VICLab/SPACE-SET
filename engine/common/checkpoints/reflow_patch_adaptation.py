"""Strict P16 -> EO P32 checkpoint conversion with native P16 SAR retained.

The input replication and factor 1/2 follow PixelGen Appendix A.2. Expanding
our direct RGB linear head is model-specific: rows/biases are tiled by pixel
position without rescaling. Unchanged tensors are returned by reference to
avoid another complete backbone copy; neither input mapping is mutated.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping

from torch import Tensor


_INPUT_KERNEL_KEYS = (
    "opt_patch_embed.proj1.weight",  # spatial conv -> bottleneck -> 1x1
    "opt_patch_embed.proj.weight",   # direct spatial conv
)
_HEAD_WEIGHT = "transformer.final_layer.proj.weight"
_HEAD_BIAS = "transformer.final_layer.proj.bias"


def convert_eo_patch_adaptation_state_dict(
    source_state: Mapping[str, Tensor],
    target_state: Mapping[str, Tensor],
) -> OrderedDict[str, Tensor]:
    """Convert a complete trained P16 model state to an EO32/SAR16 model state.

    Both mappings must contain exactly the same names. Only the EO spatial
    input kernel and RGB head may change shape. The target is used for shape
    validation only, so this also supports a model constructed on ``meta``.
    Call ``target_model.load_state_dict(result, strict=True)`` afterwards.
    """
    source_keys, target_keys = set(source_state), set(target_state)
    if source_keys != target_keys:
        raise ValueError(
            "EO patch adaptation requires an exact model state: "
            f"missing={sorted(target_keys - source_keys)}, "
            f"unexpected={sorted(source_keys - target_keys)}"
        )
    input_keys = [key for key in _INPUT_KERNEL_KEYS if key in source_keys]
    if len(input_keys) != 1 or _HEAD_WEIGHT not in source_keys:
        raise ValueError("EO patch adaptation requires one RGB input conv and a linear RGB head")
    input_key = input_keys[0]
    changed_keys = {input_key, _HEAD_WEIGHT}
    if _HEAD_BIAS in source_keys:
        changed_keys.add(_HEAD_BIAS)

    for key in target_state:
        source, target = source_state[key], target_state[key]
        if not isinstance(source, Tensor) or not isinstance(target, Tensor):
            raise TypeError(f"Model state entry {key!r} must be a tensor")
        source_shape, target_shape = tuple(source.shape), tuple(target.shape)
        if key == input_key:
            valid = (
                source.ndim == 4 and source_shape[1:] == (3, 16, 16)
                and target_shape == (source_shape[0], 3, 32, 32)
            )
        elif key == _HEAD_WEIGHT:
            valid = (
                source.ndim == 2 and source_shape[0] == 3 * 16 * 16
                and target_shape == (3 * 32 * 32, source_shape[1])
            )
        elif key == _HEAD_BIAS:
            valid = source_shape == (3 * 16 * 16,) and target_shape == (3 * 32 * 32,)
        else:
            valid = source_shape == target_shape
        if not valid:
            scope = "P16 -> P32 endpoint" if key in changed_keys else "unchanged backbone/SAR"
            raise ValueError(
                f"Invalid {scope} shape for {key}: source={source_shape}, target={target_shape}"
            )

    converted: OrderedDict[str, Tensor] = OrderedDict()
    for key in target_state:
        source = source_state[key]
        if key == input_key:
            converted[key] = source.repeat(1, 1, 2, 2) * 0.5
        elif key == _HEAD_WEIGHT:
            # patchify/unpatchify use (patch_y, patch_x, RGB), so repeating
            # the flattened 768 rows four times would have the wrong layout.
            hidden_dim = source.shape[1]
            converted[key] = source.reshape(16, 16, 3, hidden_dim).repeat(
                2, 2, 1, 1,
            ).reshape(3 * 32 * 32, hidden_dim)
        elif key == _HEAD_BIAS:
            converted[key] = source.reshape(16, 16, 3).repeat(
                2, 2, 1,
            ).reshape(3 * 32 * 32)
        else:
            converted[key] = source
    if hasattr(source_state, "_metadata"):
        converted._metadata = source_state._metadata  # type: ignore[attr-defined]
    return converted


__all__ = ["convert_eo_patch_adaptation_state_dict"]
