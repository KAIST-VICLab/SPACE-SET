"""FIT Eq. (8) loss on adjacent pixels crossing the model's patch grid.

Inputs are RGB BCHW tensors in the same value domain. Training callers should
convert model outputs and EO targets from [-1, 1] to RGB [0, 1] before calling;
this module neither rescales nor clamps values, preserving prediction gradients.
The RGB L1 norm sums channels, then each orientation averages its spatial
boundary pairs. The two orientations have equal weight even on rectangles.
"""
from __future__ import annotations

import math
from numbers import Integral, Real

import torch
from torch import Tensor


def _validate_image(image: Tensor, name: str) -> None:
    if not isinstance(image, Tensor) or not image.is_floating_point():
        raise ValueError(f"{name} must be a floating-point tensor")
    if image.ndim != 4 or image.shape[1] != 3 or any(size == 0 for size in image.shape):
        raise ValueError(f"{name} must have nonempty RGB BCHW shape")


def seam_loss_per_sample(
    prediction: Tensor,
    target: Tensor,
    *,
    patch_size: int = 16,
    eta: float = 0.5,
) -> dict[str, Tensor]:
    """Return FP32 ``gradient_match``, ``jump``, and ``total`` vectors of size B.

    For each internal patch boundary kP, the signed differences use the adjacent
    pair (kP - 1, kP): right minus left for columns, bottom minus top for rows.
    ``gradient_match`` penalizes prediction/target difference disagreement;
    ``jump`` penalizes the prediction difference magnitude. Each term sums RGB,
    averages boundary pairs separately for rows and columns, then averages the
    two orientations. ``total = gradient_match + eta * jump``.

    Height and width must both exceed ``patch_size`` so both orientations have
    an internal boundary. Rectangles and partial final patches are supported;
    pairs across outer image bounds are never included. FP32 arithmetic runs
    outside autocast and remains differentiable. No batch reduction is applied,
    allowing the trainer to apply timestep weights to each sample afterward.
    """
    if isinstance(patch_size, bool) or not isinstance(patch_size, Integral) or patch_size <= 0:
        raise ValueError("patch_size must be a positive integer")
    if (isinstance(eta, bool) or not isinstance(eta, Real)
            or not math.isfinite(eta) or eta < 0):
        raise ValueError("eta must be finite and nonnegative")
    _validate_image(prediction, "prediction")
    _validate_image(target, "target")
    if prediction.shape != target.shape or prediction.device != target.device:
        raise ValueError("prediction and target must have the same shape and device")
    if min(prediction.shape[-2:]) <= patch_size:
        raise ValueError("height and width must both exceed patch_size")

    patch_size = int(patch_size)
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction_fp32, target_fp32 = prediction.float(), target.float()
        prediction_columns = (
            prediction_fp32[..., patch_size::patch_size]
            - prediction_fp32[..., patch_size - 1:-1:patch_size]
        )
        target_columns = (
            target_fp32[..., patch_size::patch_size]
            - target_fp32[..., patch_size - 1:-1:patch_size]
        )
        prediction_rows = (
            prediction_fp32[..., patch_size::patch_size, :]
            - prediction_fp32[..., patch_size - 1:-1:patch_size, :]
        )
        target_rows = (
            target_fp32[..., patch_size::patch_size, :]
            - target_fp32[..., patch_size - 1:-1:patch_size, :]
        )
        gradient_match = 0.5 * (
            (prediction_columns - target_columns).abs().sum(1).mean((1, 2))
            + (prediction_rows - target_rows).abs().sum(1).mean((1, 2))
        )
        jump = 0.5 * (
            prediction_columns.abs().sum(1).mean((1, 2))
            + prediction_rows.abs().sum(1).mean((1, 2))
        )
        return {
            "gradient_match": gradient_match,
            "jump": jump,
            "total": gradient_match + float(eta) * jump,
        }
