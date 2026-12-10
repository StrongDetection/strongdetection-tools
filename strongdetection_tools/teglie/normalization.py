"""Model-input normalisation for KiDS cutouts.

`normalize` is the normalisation of the TEGLIE lens finders
(https://github.com/margres/TEGLIE, preprocessing.py::scaling_clipping). Training
and inference must use the same one, so this is the copy to import.

For pictures use `kids_cutout_to_rgb`, which takes raw flux instead.
"""
from __future__ import annotations

import numpy as np

from .channels import TEGLIE_CHANNELS, to_teglie_order

#: Flux range kept by the clip, in KiDS coadd units (zeropoint 0).
VMIN = -1e-9
VMAX = 1e-9
#: Value that VMAX maps to.
SCALE = 100.0
#: Raw pixels with exactly this value are treated as missing.
SENTINEL = 100.0


def normalize(
    x,
    *,
    channels=TEGLIE_CHANNELS,
    vmin: float = VMIN,
    vmax: float = VMAX,
    scale: float = SCALE,
    sentinel: float = SENTINEL,
    nan: float | None = None,
) -> np.ndarray:
    """Raw KiDS flux -> TEGLIE model input, as float32 in band order r, i, g, u.

    Clip to [vmin, vmax], then multiply by scale / vmax: with the defaults the
    result lies in [-100, 100]. Sentinel pixels become 0. The input is not modified.

    `x` is channels-last: one cutout (H, W, 4) or a batch (N, H, W, 4). Apply the
    function once: the result is no longer flux, and its bands are already reordered.

    channels
        Band of each position of the last axis of `x`. The default is what
        `load_tensor` returns. For anything else pass the real order, e.g.
        ("i", "r", "g", "u"): the array carries no band names, so a wrong order
        cannot be detected here.
    nan
        Value for NaN pixels, after scaling. The default None leaves them NaN, as
        TEGLIE does; one NaN makes the model's score NaN. Pass 0 to blank them.
    """
    raw = to_teglie_order(np.asarray(x, dtype=np.float64), channels)
    out = np.clip(raw, vmin, vmax) / vmax * scale
    out[raw == sentinel] = 0.0
    if nan is not None:
        out[np.isnan(raw)] = nan
    return out.astype(np.float32)
