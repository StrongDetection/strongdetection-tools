"""Does strongdetection-tools do the same as the original TEGLIE code?

Runs both on the same KiDS DR4 cutouts. Needs TensorFlow, the DR4 tiles and the
upstream sources, so it is not part of the CI tests: start it with run.py.
"""
import ast
import os
import subprocess
import sys
import tempfile
import traceback
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

import strongdetection_tools as sd
from strongdetection_tools import teglie

UPSTREAM = Path("/src/upstream/teglie_scripts")
TILES = Path("/opt/cosmo_data/KiDS_DR4_images")
sys.path.insert(0, str(UPSTREAM.parent))
warnings.simplefilter("ignore")
RESULTS = []


def check(name, fn):
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 - one broken check must not hide the others
        traceback.print_exc()
        ok, detail = False, f"ERROR {type(exc).__name__}: {exc}"
    RESULTS.append((bool(ok), name, detail))


def max_diff(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape:
        return f"shapes differ: {a.shape} vs {b.shape}", np.inf
    d = float(np.nanmax(np.abs(a - b)))
    same_nan = np.array_equal(np.isnan(a), np.isnan(b))
    return f"max |difference| = {d:.3g}" + ("" if same_nan else ", NaN differ"), d if same_nan else np.inf


# ── real cutouts ──────────────────────────────────────────────────────────────

def real_cutouts(n_tiles=3, per_tile=6):
    """The same objects through both chains.

    Upstream: gen_cutouts.cut_from_coord -> FITS -> findlenses.createdataset_from_path
    (cutout, stacking, scaling_clipping). Ours: load_tensor -> teglie.normalize.
    """
    from astropy.io import fits
    from astropy.wcs import WCS
    from teglie_scripts import findlenses, gen_cutouts, settings, utils

    work = Path(tempfile.mkdtemp())
    (work / "kids").mkdir()
    (work / "kids" / "ugri_coadds").symlink_to(TILES)
    settings.path_kids_data = str(work / "kids")
    rng = np.random.default_rng(0)
    tiles = sorted(p.name[len("KiDS_DR4.0_"):-len("_r_sci.fits")]
                   for p in TILES.glob("KiDS_DR4.0_*_r_sci.fits"))
    raws, originals, upstream_x, where = [], [], [], []
    out = str(work / "cutouts")
    os.mkdir(out)
    for tile in rng.choice(tiles, n_tiles, replace=False):
        paths = {b: str(TILES / f"KiDS_DR4.0_{tile}_{b}_sci.fits") for b in "rigu"}
        hdu = fits.open(paths["r"], memmap=True)[0]
        wcs = WCS(hdu.header)
        wcs.sip = None
        ny, nx = hdu.data.shape
        ids, coords = [], []
        while len(ids) < per_tile:
            x, y = rng.uniform(0.1, 0.9) * nx, rng.uniform(0.1, 0.9) * ny
            window = hdu.data[int(y) - 50:int(y) + 51, int(x) - 50:int(x) + 51]
            if np.mean(window == 0) > 0.05:
                continue
            ra, dec = (round(float(v), 6) for v in wcs.all_pix2world(x, y, 0))
            gen_cutouts.cut_from_coord(f"KIDS_{tile}", ra, dec, out, ["r", "i", "g", "u"])
            ids.append(f"ra_{ra}_dec_{dec}")
            coords.append((ra, dec))
        names = [f"KIDS_{tile}"] * len(ids)
        for (ra, dec), ident in zip(coords, ids):
            raws.append(sd.load_tensor(paths, ra, dec))
            originals.append(utils.from_fits_to_array(out, ident, names[0], settings.channels))
            where.append((tile, ra, dec))
        upstream_x.append(findlenses.createdataset_from_path(out, ids, names, verbose=False))
    global EDGE
    EDGE = (tile, paths, wcs, nx, ny, out)
    print(f"{len(raws)} cutouts from tiles {sorted({w[0] for w in where})}")
    return np.stack(raws), np.stack(originals), np.concatenate(upstream_x)


def edges():
    """Near an edge upstream saves no cutout; we must raise, and say why."""
    from teglie_scripts import gen_cutouts

    tile, paths, wcs, nx, ny, out = EDGE
    good = 0
    places = {"left": (20, ny / 2), "right": (nx - 21, ny / 2), "bottom": (nx / 2, 20),
              "top": (nx / 2, ny - 21), "outside": (-300, ny / 2), "enough room": (52, ny / 2)}
    for side, (x, y) in places.items():
        ra, dec = (round(float(v), 6) for v in wcs.all_pix2world(x, y, 0))
        gen_cutouts.cut_from_coord(f"KIDS_{tile}", ra, dec, out, ["r"])
        theirs = any(Path(out).rglob(f"ra_{ra}_dec_{dec}.fits"))
        try:
            ours = sd.load_cutout(paths["r"], ra, dec).shape == (101, 101)
            print(f"{side}: {ours=}")
        except sd.CutoutError as err:
            ours = False
            print(f"{side}: {err}")
        good += ours == theirs == (side == "enough room")
    return good == len(places), f"{good} of {len(places)} places: cutout made or refused alike"


# ── checks ────────────────────────────────────────────────────────────────────

def channels():
    from teglie_scripts import settings
    return tuple(settings.channels) == sd.TEGLIE_CHANNELS, f"upstream {settings.channels}"


def scaling_on_hard_values():
    from teglie_scripts.preprocessing import scaling_clipping
    raw = np.random.default_rng(1).normal(0, 1e-9, (4, 101, 101, 4))
    raw[0, :5], raw[1, :5], raw[2, :5], raw[3, :5] = 100, np.nan, np.inf, -1
    text, d = max_diff(scaling_clipping(raw.copy()).astype(np.float32), teglie.normalize(raw))
    return d == 0, text + " (incl. sentinel, NaN, inf)"


def augmentation(x):
    """Every image we produce must be one Keras can produce, equally often."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    # the very arguments in retrain.py, not a copy of them
    tree = ast.parse((UPSTREAM / "retrain.py").read_text())
    call = next(n for n in ast.walk(tree) if isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") == "ImageDataGenerator")
    kwargs = {k.arg: ast.literal_eval(k.value) for k in call.keywords}
    gen = ImageDataGenerator(**kwargs)
    print("retrain.py ImageDataGenerator:", kwargs)

    drawn = [gen.get_random_transform(x[0].shape, seed=k) for k in range(2000)]
    keys = sorted({(round(p["tx"], 6), round(p["ty"], 6), bool(p["flip_horizontal"]),
                    bool(p["flip_vertical"])) for p in drawn})
    print("Keras shifts drawn (px):", sorted({k[0] for k in keys}), sorted({k[1] for k in keys}))
    worst, counts, rng = 0.0, np.zeros(len(keys), int), np.random.default_rng(2)
    for img in x:
        options = np.stack([gen.apply_transform(img, dict(
            tx=k[0], ty=k[1], flip_horizontal=k[2], flip_vertical=k[3])) for k in keys])
        for ours in teglie.random_shift_flip(np.repeat(img[None], 100, axis=0), rng):
            d = np.abs(options - ours).max(axis=(1, 2, 3))
            worst = max(worst, float(d.min()))
            counts[d.argmin()] += 1
    expected = counts.sum() / len(keys)
    even = np.abs(counts - expected).max() < 5 * np.sqrt(expected)
    return len(keys) == 16 and worst < 1e-3 and even, (
        f"{len(keys)} Keras outcomes, worst |difference| = {worst:.3g} on the [-100, 100] scale, "
        f"each drawn {counts.min()}-{counts.max()} times (expected {expected:.0f})")


def rgb(originals, raws, kind):
    from teglie_scripts.make_rgb import make_rgb_one_image
    worst, differing, total = 0, 0, 0
    for orig, raw in zip(originals, raws):
        theirs = make_rgb_one_image(img_array=orig.astype(np.float64), type_plot=kind, return_img=True)
        d = np.abs(theirs.astype(int) - sd.kids_cutout_to_rgb(raw, method=kind).astype(int))
        worst, differing, total = max(worst, d.max()), differing + (d > 0).sum(), total + d.size
    return worst <= 1, f"max difference {worst} of 255, {differing} of {total} values differ"


check("band order (config.ini)", channels)
check("normalisation, synthetic hard values", scaling_on_hard_values)
try:
    raws, originals, upstream_x = real_cutouts()
except Exception as exc:  # noqa: BLE001
    traceback.print_exc()
    RESULTS.append((False, "real KiDS cutouts", f"ERROR {type(exc).__name__}: {exc}"))
else:
    ours_x = teglie.normalize(raws)

    def cutouts():
        text, d = max_diff(np.moveaxis(originals, 1, -1), raws)
        return d == 0, text + f", {len(raws)} objects x 4 bands, raw flux"

    def chain():
        text, d = max_diff(upstream_x.astype(np.float32), ours_x)
        return d == 0, text + f"; result spans [{ours_x.min():.1f}, {ours_x.max():.1f}]"

    check("cutout from tile", cutouts)
    check("tile edges", edges)
    check("cutout + stacking + normalisation", chain)
    check("augmentation each epoch (Keras)", lambda: augmentation(ours_x[:16]))
    check("RGB, lupton", lambda: rgb(originals, raws, "lupton"))
    check("RGB, marshall", lambda: rgb(originals, raws, "marshall"))

print("\n===== PARITY WITH TEGLIE =====")
for ok, name, detail in RESULTS:
    print(f"{'SAME' if ok else 'DIFFERENT':9s} | {name} | {detail}")

# the unit tests, in a fresh environment with the package really installed
print("\n===== UNIT TESTS =====", flush=True)
env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"UV_CACHE_DIR": "/tmp/uv"}
steps = [["uv", "venv", "-q", "--python", sys.executable, "/tmp/unit"],
         ["uv", "pip", "install", "-q", "--python", "/tmp/unit/bin/python", "/src[all]", "pytest"],
         ["/tmp/unit/bin/python", "-m", "pytest", "-q", "-rs", "-m", "not network", "-p", "no:cacheprovider", "/src/tests"]]
unit = 0
for step in steps:
    try:
        unit = subprocess.run(step, env=env, cwd="/tmp").returncode
    except FileNotFoundError:
        print(f"{step[0]} is not in this image: unit tests not run")
        unit = 1
    if unit:
        break
sys.exit(0 if all(r[0] for r in RESULTS) and unit == 0 else 1)
