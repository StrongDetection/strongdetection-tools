"""Training augmentation for KiDS cutouts, after TEGLIE (Grespan et al. 2024).

TEGLIE augments in two places:

1. Offline, lenses only: rotated, flipped and transposed copies (`expand_variants`)
   and, in some variants, noise (`add_gaussian_noise`). The upstream repository
   does not contain the code that made the rotated copies; they are rebuilt here
   from the description in the paper.
2. Online, every image in every epoch: a small shift and random flips
   (`random_shift_flip`), upstream a Keras ImageDataGenerator in retrain.py.

Order: noise is in flux units, so add it BEFORE `normalize`. Shift and flip
come after it. The offline copies can be made on either side.

Split by lens BEFORE making copies. Otherwise copies of one lens end up in both the
training and the test set. `expand_variants` returns the source index for this.

Arrays are channels-last and square: (H, W, C) or (N, H, W, C). Nothing is modified
in place. Random functions take `rng`, a numpy Generator; create one per run and
keep passing it. An integer seed would repeat the same draws on every call.
"""
from __future__ import annotations

import numpy as np

_TRANSFORMS = {  # on (N, H, W, C)
    "identity": lambda x: x,
    "rot90": lambda x: np.rot90(x, 1, axes=(1, 2)),
    "rot180": lambda x: np.rot90(x, 2, axes=(1, 2)),
    "rot270": lambda x: np.rot90(x, 3, axes=(1, 2)),
    "flip_lr": lambda x: x[:, :, ::-1],
    "flip_ud": lambda x: x[:, ::-1],
    "transpose": lambda x: np.swapaxes(x, 1, 2),
    "antitranspose": lambda x: np.swapaxes(x, 1, 2)[:, ::-1, ::-1],
}

#: The 8 symmetries of a square: no interpolation, no pixel lost.
TRANSFORMS: tuple[str, ...] = tuple(_TRANSFORMS)

#: TEGLIE variant -> transforms. RFT, the published best, is all 8 symmetries.
VARIANTS: dict[str, tuple[str, ...]] = {
    "none": ("identity",),
    "R": ("identity", "rot90", "rot180", "rot270"),
    "RF": ("identity", "rot90", "rot180", "rot270", "flip_lr", "flip_ud"),
    "RFT": TRANSFORMS,
}


def _as_batch(x) -> tuple[np.ndarray, bool]:
    """(N, H, W, C) view of the input, and whether it was a single image."""
    arr = np.asarray(x)
    single = arr.ndim == 3
    batch = arr[None] if single else arr
    if batch.ndim != 4 or batch.shape[1] != batch.shape[2]:
        raise ValueError(
            f"expected square channels-last (H, W, C) or (N, H, W, C), got shape {arr.shape}"
        )
    return batch, single


def apply_transform(x, name: str) -> np.ndarray:
    """One of TRANSFORMS applied to an image or to every image of a batch."""
    if name not in _TRANSFORMS:
        raise ValueError(f"unknown transform {name!r}; use one of {TRANSFORMS}")
    batch, single = _as_batch(x)
    out = _TRANSFORMS[name](batch).copy()
    return out[0] if single else out


def expand_variants(x, variant: str = "RFT") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every image in all transforms of a TEGLIE variant ("none", "R", "RF", "RFT").

    Returns (images, source, transform), each of length N * k, with the copies of one
    image next to each other: `source` is the row in `x` a copy came from,
    `transform` is the name of what was done. Labels follow with `y[source]`.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; use one of {tuple(VARIANTS)}")
    names = VARIANTS[variant]
    batch, _ = _as_batch(x)
    images = np.stack([_TRANSFORMS[n](batch) for n in names], axis=1)
    images = images.reshape(-1, *batch.shape[1:])
    source = np.repeat(np.arange(len(batch)), len(names))
    return images, source, np.tile(np.array(names), len(batch))


def add_gaussian_noise(x, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Independent Gaussian noise per pixel and band, on RAW flux.

    TEGLIE tried sigma 1e-11 and 1e-15. After normalisation these are 1 and 0.0001
    on the [-100, 100] scale, so the second has no visible effect.

    Differs from upstream on purpose: there one noise image is reused for all bands
    and all objects, which a network could learn as a pattern.
    """
    arr = np.asarray(x)
    noise = np.random.default_rng(rng).normal(0.0, sigma, arr.shape)
    return (arr + noise).astype(np.float32)


def _shift_axis(img: np.ndarray, offset: float, axis: int) -> np.ndarray:
    """out[i] = img[i + offset], linear interpolation, edge pixels repeated."""
    n = img.shape[axis]
    pos = np.clip(np.arange(n) + offset, 0, n - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    shape = [1] * img.ndim
    shape[axis] = n
    w = (pos - lo).reshape(shape)
    return np.take(img, lo, axis=axis) * (1 - w) + np.take(img, hi, axis=axis) * w


def random_shift_flip(
    x,
    rng: np.random.Generator,
    *,
    shift: float = 0.05,
    shift_mode: str = "teglie",
    flip: bool = True,
) -> np.ndarray:
    """Random shift and flips, drawn separately for each image. Returns float32.

    Use on normalised, NaN-free training images only, not on validation or test data
    (upstream augments those too).

    shift
        Fraction of the image size; 0.05 is 5.05 px (about 1 arcsec) at 101 px.
    shift_mode
        ``"teglie"``: exactly +shift or -shift on each axis, never anything between.
        This is what upstream does: Keras reads a tuple ``(-0.05, 0.05)`` as a list
        of values to choose from, so no image is ever left centred.
        ``"uniform"``: uniform in [-shift, shift], probably what was intended.
    flip
        Flip left-right and up-down, each with probability 1/2.
    """
    if shift_mode not in ("teglie", "uniform"):
        raise ValueError(f"unknown shift_mode {shift_mode!r}; use 'teglie' or 'uniform'")
    if not 0 <= shift < 1:
        raise ValueError(f"shift is a fraction of the image size in [0, 1), got {shift}")
    rng = np.random.default_rng(rng)
    batch, single = _as_batch(x)
    limit = shift * batch.shape[1]
    out = np.empty(batch.shape, dtype=np.float32)
    for k, img in enumerate(batch):
        for axis in (0, 1):
            if limit:
                offset = (rng.choice((-limit, limit)) if shift_mode == "teglie"
                          else rng.uniform(-limit, limit))
                img = _shift_axis(img, offset, axis)
            if flip and rng.random() < 0.5:
                img = np.flip(img, axis=axis)
        out[k] = img
    return out[0] if single else out
