"""Multi-band cutouts: FITS paths in, one raw (H, W, C) tensor out.

Raw means raw — no clipping, no scaling, no NaN filling. Normalisation is a
property of a model, not of the sky, so it stays with whoever trains the model.
"""
from __future__ import annotations

import numpy as np
from astropy.nddata import NoOverlapError, PartialOverlapError

from .channels import TEGLIE_CHANNELS, validate_channels
from .cutout import get_fits_and_wcs, make_cutout


def load_cutout(fits_path: str, ra: float, dec: float, size: int = 101,
                mode: str = "trim") -> np.ndarray:
    """One (size, size) window around (ra, dec). NaN-filled when off the image.

    Reads through a memmap, so only the file range covering the window is
    fetched — not the whole ~1.5 GB tile.
    """
    try:
        data, wcs = get_fits_and_wcs(fits_path)
        return make_cutout(data, wcs, ra, dec, size, mode=mode).data.astype(np.float32)
    except (NoOverlapError, PartialOverlapError):
        return np.full((size, size), np.nan, dtype=np.float32)


def load_tensor(paths: dict, ra: float, dec: float, size: int = 101,
                channels: tuple = TEGLIE_CHANNELS,
                mode: str = "trim") -> np.ndarray:
    """Band -> FITS path mapping into a (size, size, len(channels)) tensor.

    `paths` may be missing a band; that channel comes back as NaN rather than
    shifting the remaining bands into the wrong positions.
    """
    channels = validate_channels(channels)
    planes = [
        load_cutout(paths[band], ra, dec, size=size, mode=mode)
        if paths.get(band) else np.full((size, size), np.nan, dtype=np.float32)
        for band in channels
    ]
    return np.stack(planes, axis=-1)
