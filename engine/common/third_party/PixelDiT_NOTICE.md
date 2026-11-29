# PixelDiT PiT adaptation

`../reflow_pit.py` adapts the pixel-level transformer, normalization, rotary
attention and positional encoding from the local PixelDiT reference:

- `PixelDiT/pixdit_core/pixeldit_c2i.py`
- `PixelDiT/pixdit_core/modules.py`
- Upstream: <https://github.com/NVlabs/PixelDiT>

The adapted code is covered by the NVIDIA Source Code License (NSCLv1).
The complete license is retained in `PixelDiT_LICENSE`. Its research/evaluation
use limitation and other terms continue to apply to the adapted code.

Integration changes: ReFlow supplies patch tokens and timestep embeddings;
NumPy positional encoding is implemented in PyTorch; patch output is reshaped
directly; positional caches are bounded; optional block activation checkpointing
and explicit input/architecture validation are added. The default selects the
reference's post-modulation stability variant. No PixelDiT model weights or
class/text-conditioning components are imported.
