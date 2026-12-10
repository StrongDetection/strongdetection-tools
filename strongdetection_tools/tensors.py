"""Multi-band cutouts: FITS paths in, one raw (H, W, C) tensor out.

Raw means raw — no clipping, no scaling, no NaN filling. Normalisation is a
property of a model, not of the sky, so it is a separate, explicit step: for the
TEGLIE models, `teglie.normalize`.
"""
from __future__ import annotations

import os

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.nddata import NoOverlapError, PartialOverlapError

from .teglie.channels import TEGLIE_CHANNELS, validate_channels
from .cutout import get_fits_and_wcs, make_cutout


class CutoutError(ValueError):
    """This object has no complete cutout; the message says why."""


def _why_it_does_not_fit(fits_path, data, wcs, ra, dec, size) -> str:
    """One line for a person: where the object is and how much room it needs."""
    who = f"object at RA={ra:.5f}, Dec={dec:.5f}"
    name = os.path.basename(str(fits_path))
    x, y = (float(v) for v in wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg")))
    ny, nx = data.shape
    if not (-0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5):  # also when NaN
        return f"{who} lies outside {name}"
    room = {"left": x, "right": nx - 1 - x, "bottom": y, "top": ny - 1 - y}
    side = min(room, key=room.get)
    return (f"{who} is {max(room[side], 0):.0f} px from the {side} edge of {name}; "
            f"a {size}x{size} cutout needs {size // 2} px. "
            f"Skip it, or use mode='partial' to fill the missing part with NaN")


def load_cutout(fits_path: str, ra: float, dec: float, size: int = 101,
                mode: str = "strict") -> np.ndarray:
    """One (size, size) window around (ra, dec), as raw float32 flux.

    mode
        ``"strict"`` (default, as TEGLIE): raise CutoutError if any part of the
        window is off the image. ``"partial"``: fill that part with NaN, the object
        stays centred. ``"trim"``: cut it off, so the result is smaller. With the
        last two, an object entirely off the image gives all NaN.

    Reads through a memmap, so only the file range covering the window is
    fetched — not the whole ~1.5 GB tile.
    """
    data, wcs = get_fits_and_wcs(fits_path)
    try:
        return make_cutout(data, wcs, ra, dec, size, mode=mode).data.astype(np.float32)
    except (NoOverlapError, PartialOverlapError) as exc:
        if mode == "strict":
            raise CutoutError(
                _why_it_does_not_fit(fits_path, data, wcs, ra, dec, size)) from exc
        return np.full((size, size), np.nan, dtype=np.float32)


def load_tensor(paths: dict, ra: float, dec: float, size: int = 101,
                channels: tuple = TEGLIE_CHANNELS,
                mode: str = "strict") -> np.ndarray:
    """Band -> FITS path mapping into a (size, size, len(channels)) tensor.

    Raises CutoutError if a band has no path, or if the window does not fit in one
    of the images (for other values of `mode` see `load_cutout`).
    """
    channels = validate_channels(channels)
    missing = [band for band in channels if not paths.get(band)]
    if missing:
        have = [band for band in channels if band not in missing]
        raise CutoutError(
            f"object at RA={ra:.5f}, Dec={dec:.5f}: no image in band {', '.join(missing)}; "
            f"needed: {', '.join(channels)}, found: {', '.join(have) or 'none'}. Skip it"
        )
    planes = [load_cutout(paths[band], ra, dec, size=size, mode=mode) for band in channels]
    return np.stack(planes, axis=-1)
