"""Band ordering for TEGLIE model input.

The band order here is NOT the survey's canonical one. KiDS is conventionally
listed by wavelength, u, g, r, i — but the TEGLIE models were trained on
tensors stacked r, i, g, u, per the upstream pipeline config:

    https://github.com/margres/TEGLIE/blob/main/teglie_scripts/config.ini
    channels = r, i, g, u

This distinction is the whole reason this module exists. A tensor stacked in
wavelength order and fed to these models produces confident, plausible, wrong
scores, and nothing downstream can detect it — the shape is identical and the
values are in range. So the order is named for what it is (the model's input
contract, not an astronomical convention) and every tensor builder validates
against it.
"""
from __future__ import annotations

import numpy as np

VALID_BANDS = frozenset({"u", "g", "r", "i"})

#: Wavelength order, as KiDS documentation lists the filters. Kept only to make
#: the contrast explicit — never feed this to a model.
WAVELENGTH_ORDER: tuple[str, ...] = ("u", "g", "r", "i")

#: The order TEGLIE models expect. The only order accepted when building input.
TEGLIE_CHANNELS: tuple[str, ...] = ("r", "i", "g", "u")


def validate_channels(channels) -> tuple[str, ...]:
    """Return `channels` as a tuple, or raise if it is not TEGLIE_CHANNELS.

    Raises ValueError on unknown bands, duplicates, or any other ordering —
    including the wavelength order, which is the mistake worth catching.
    """
    chans = tuple(channels)
    unknown = [c for c in chans if c not in VALID_BANDS]
    if unknown:
        raise ValueError(
            f"unknown KiDS band(s) {unknown}; valid bands are {sorted(VALID_BANDS)}"
        )
    if len(set(chans)) != len(chans):
        raise ValueError(f"duplicate band(s) in channels: {chans}")
    if chans == WAVELENGTH_ORDER:
        raise ValueError(
            f"channels {chans} is the KiDS wavelength order, but TEGLIE models "
            f"expect {TEGLIE_CHANNELS}; see channels.py for why these differ"
        )
    if chans != TEGLIE_CHANNELS:
        raise ValueError(
            f"channels {chans} not accepted; the only accepted order is {TEGLIE_CHANNELS}"
        )
    return chans


def to_teglie_order(x, channels) -> np.ndarray:
    """Reorder the last axis of `x` from `channels` to TEGLIE_CHANNELS.

    `channels` says which band each position of the last axis holds now, e.g.
    ("i", "r", "g", "u"). All four bands must be there, once each. Returns a new
    array. Raises ValueError if the axis does not match.
    """
    chans = tuple(channels)
    if sorted(chans) != sorted(TEGLIE_CHANNELS):
        raise ValueError(f"channels must be the bands {TEGLIE_CHANNELS} in any order, got {chans}")
    arr = np.asarray(x)
    if arr.ndim == 0 or arr.shape[-1] != len(chans):
        raise ValueError(
            f"expected the bands {chans} on the last axis, got shape {arr.shape}"
        )
    return arr[..., [chans.index(band) for band in TEGLIE_CHANNELS]]
