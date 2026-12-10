"""KiDS cutouts -> RGB images for visual inspection (TEGLIE colour recipe).

The band weights and the choice of i, r, g -> R, G, B follow TEGLIE
(Grespan et al. 2024, https://github.com/margres/TEGLIE, make_rgb.py); the
stretches are the asinh recipes of Lupton et al. 2004 and Marshall et al. 2016.
This is an independent implementation of those formulas.

Input is raw KiDS coadd flux (zeropoint 0 units), NOT the scaled and clipped
tensors that are fed to the models.
"""
from __future__ import annotations

import numpy as np

from .teglie.channels import TEGLIE_CHANNELS, VALID_BANDS

#: Bands shown as red, green, blue.
RGB_BANDS: tuple[str, str, str] = ("i", "r", "g")

#: Per-channel weights for (i, r, g), including the factor 10**(0.4 * 27).
TEGLIE_RGB_SCALES: tuple[float, float, float] = tuple(
    w * 10.0 ** (0.4 * 27.0) for w in (0.5, 0.6, 1.8)
)

#: Pixels above this absolute value are treated as corrupted (about mag 10 in one pixel).
_BAD_PIXEL = 1e-4


def _plane(value) -> np.ndarray:
    """A 2-D float array from an array or an astropy Cutout2D."""
    if hasattr(value, "wcs") and hasattr(value, "data"):  # Cutout2D
        value = value.data
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"each band must be a 2-D image, got shape {arr.shape}")
    return arr


def _split_bands(cutout, channels) -> dict:
    """{band: 2-D array} from any of the accepted input forms."""
    if isinstance(cutout, dict):
        return {band: _plane(value) for band, value in cutout.items()}

    chans = tuple(channels)
    if len(set(chans)) != len(chans) or not set(chans) <= VALID_BANDS:
        raise ValueError(f"channels must be distinct KiDS bands, got {chans}")
    n = len(chans)
    if isinstance(cutout, np.ndarray):
        if cutout.ndim != 3:
            raise ValueError(f"expected a 3-D array, got shape {cutout.shape}")
        if cutout.shape[0] == n:  # (bands, H, W); wins if both axes match
            planes = list(cutout)
        elif cutout.shape[2] == n:  # (H, W, bands)
            planes = [cutout[:, :, k] for k in range(n)]
        else:
            raise ValueError(f"shape {cutout.shape} has no axis of length {n} for bands {chans}")
    else:
        planes = list(cutout)
        if len(planes) != n:
            raise ValueError(f"got {len(planes)} images for {n} bands {chans}")
    return {band: _plane(p) for band, p in zip(chans, planes)}


def kids_cutout_to_rgb(
    cutout,
    channels=TEGLIE_CHANNELS,
    *,
    method: str = "lupton",
    scales=TEGLIE_RGB_SCALES,
    alpha: float = 1.0,
    q: float = 1.0,
    north_up: bool = True,
) -> np.ndarray:
    """Turn a KiDS cutout into an (H, W, 3) uint8 RGB image (R=i, G=r, B=g).

    Parameters
    ----------
    cutout
        One of: a dict ``{band: image}``; a 3-D array ``(bands, H, W)`` or
        ``(H, W, bands)``; or a list/tuple of images. An image is a 2-D array or
        an astropy ``Cutout2D``.
    channels
        Band of each entry for arrays and lists; ignored for dicts. Default: the
        four bands in the order used here, ``("r", "i", "g", "u")``. Only i, r
        and g are drawn, so u may be absent or present.
    method
        ``"lupton"``: each image is normalised to its own brightest pixel (the
        TEGLIE default; brightness is not comparable between images).
        ``"marshall"``: fixed brightness, bright pixels clip at 255.
    scales
        Weights for (i, r, g).
    alpha, q
        Parameters of the ``"marshall"`` stretch.
    north_up
        FITS rows start at the bottom; flip them so row 0 of the result is north.

    Pixels that are NaN, infinite or absurdly large are set to zero in that band.
    """
    bands = _split_bands(cutout, channels)
    missing = [b for b in RGB_BANDS if b not in bands]
    if missing:
        raise ValueError(f"RGB needs bands {RGB_BANDS}; missing {missing}")
    if len({bands[b].shape for b in RGB_BANDS}) != 1:
        raise ValueError("the i, r and g images have different shapes")
    if method not in ("lupton", "marshall"):
        raise ValueError(f"unknown method {method!r}; use 'lupton' or 'marshall'")

    colour = []
    for band, scale in zip(RGB_BANDS, scales):
        data = bands[band]
        good = np.isfinite(data) & (np.abs(data) <= _BAD_PIXEL)
        colour.append(np.where(good, data, 0.0) * scale)
    colour = np.stack(colour, axis=-1)

    if method == "lupton":
        intensity = colour.sum(axis=-1) / 3.0
        stretch = np.arcsinh(intensity)
    else:
        intensity = colour.sum(axis=-1) * q
        stretch = np.arcsinh(alpha * colour.sum(axis=-1) * q)

    # intensity == 0 would give 0/0, and one NaN blackens a normalised image.
    nonzero = intensity != 0
    ratio = np.divide(stretch, intensity, out=np.zeros_like(intensity), where=nonzero)
    rgb = colour * ratio[..., None]

    if method == "lupton":
        peak = rgb.max()
        rgb = rgb / peak * 255.0 if peak > 0 else np.zeros_like(rgb)
    else:
        rgb = rgb * 255.0

    out = np.clip(rgb, 0.0, 255.0).round().astype(np.uint8)
    return np.flipud(out).copy() if north_up else out
