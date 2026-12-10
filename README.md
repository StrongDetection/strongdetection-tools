# strongdetection-tools

Library of shared tools for the strong-lens detection pipelines and notebooks.
Distribution `strongdetection-tools`, import `strongdetection_tools`.

It holds building blocks you import. Pipeline definitions (KFP, Argo) and model
weights live elsewhere.

## Install

With [uv](https://docs.astral.sh/uv/), from the wheel attached to a
[release](https://github.com/StrongDetection/strongdetection-tools/releases). No
GitHub account or token is needed.

In a project (adds it to `pyproject.toml` and `uv.lock`):

```bash
uv add "strongdetection-tools[db,viz] @ https://github.com/StrongDetection/strongdetection-tools/releases/download/v0.7.0/strongdetection_tools-0.7.0-py3-none-any.whl"
```

In an environment you already have, such as a notebook kernel:

```bash
uv pip install "strongdetection-tools[db,viz] @ https://github.com/StrongDetection/strongdetection-tools/releases/download/v0.7.0/strongdetection_tools-0.7.0-py3-none-any.whl"
```

Unreleased code from `main`:

```bash
uv add "strongdetection-tools[db,viz] @ git+https://github.com/StrongDetection/strongdetection-tools@main"
```

Pick the extras in `[...]` from the table below, or leave them out for the core. To
upgrade, run the same command with the new version (it occurs twice in the address).
Python 3.11 or newer.

## What is inside

The core install is `astropy` + `numpy`. Everything heavier is an extra; a missing
one raises an `ImportError` that names it.

| area | functions | extra |
|---|---|---|
| cutouts | `get_fits_and_wcs` (LRU-cached), `make_cutout`, `check_coord_inside_fits` | core |
| model tensors | `load_cutout`, `load_tensor`, `CutoutError`, `TEGLIE_CHANNELS`, `validate_channels` | core |
| TEGLIE model normalisation | `teglie.normalize`, `teglie.to_teglie_order` | core |
| TEGLIE training augmentation | `teglie.expand_variants`, `teglie.random_shift_flip`, `teglie.add_gaussian_noise`, `teglie.apply_transform` | core |
| RGB previews | `kids_cutout_to_rgb` | core |
| heatmap overlay | `overlay_heatmap` | core |
| logging | `get_logger` ([formats](docs/logging.md)) | core, `loki` |
| database | `query`, `query_df`, `query_scalar`, `get_connection` | `db` |
| KiDS lookups | `tile_for_object`, `fits_paths` | `db` |
| storage | `FileBackend`, `S3Backend`, `upload_file`, `upload_dir`, `download_file` | core / `s3` |
| Parquet SQL | `query_parquet`, `query_parquet_df`, `describe_parquet` | `parquet` |
| VizieR | `query_vizier_df`, `vizier_table_df`, `vizier_tables` | `vizier` |
| plotting | `plot_cutout` | `viz` |

`all` installs every extra. Typical picks: notebook `[db,viz]`, worker `[s3,db,loki]`.

## Examples

```python
import strongdetection_tools as sd

# one band, one object
data, wcs = sd.get_fits_and_wcs("/data/tile_r.fits")
cutout = sd.make_cutout(data, wcs, ra=150.0, dec=2.0, size=101)

# model input: (101, 101, 4), bands r, i, g, u, raw flux
tensor = sd.load_tensor({"r": r_fits, "i": i_fits, "g": g_fits, "u": u_fits}, 150.0, 2.0)

# too close to a tile edge, or a band is missing? CutoutError says why; skip the object
try:
    tensor = sd.load_tensor(paths, ra, dec)
except sd.CutoutError as err:
    log.warning("skipped: %s", err)

# model normalisation (TEGLIE): clip to +-1e-9, scale to [-100, 100], NaN -> 0
x = sd.teglie.normalize(tensor, nan=0)
# bands in another order: say which, they come out as r, i, g, u
x = sd.teglie.normalize(other, channels=("i", "r", "g", "u"), nan=0)

# training set: split by lens first, then rotated / flipped / transposed copies (x8)
x_aug, source, _ = sd.teglie.expand_variants(x_lenses, "RFT")
y_aug = y_lenses[source]

# each epoch: random shift and flips
rng = np.random.default_rng(42)
x_epoch = sd.teglie.random_shift_flip(x_aug, rng)

# picture for visual inspection: (101, 101, 3) uint8, north up
rgb = sd.kids_cutout_to_rgb(tensor)

# database (DB_HOST, DB_PORT, DB_NAME, DB_USER, DB_PASSWORD)
df = sd.query_df("SELECT * FROM kids_dr5_observations WHERE kids_tile = :t", {"t": tile})

log = sd.get_logger(__name__, fmt="json", fields={"run_id": run_id})
```

`kids_cutout_to_rgb` takes raw coadd flux, not scaled model tensors. It draws
i, r, g as red, green, blue; `method="lupton"` (default) normalises each image to
its own brightest pixel, `method="marshall"` keeps brightness fixed. The colour
recipe follows TEGLIE (Grespan et al. 2024).

Environment variables: see `.env.example`. The database engine is built on the
first query, so `DB_*` is needed only when you query.

## Known limitations and plans

See [docs/roadmap.md](docs/roadmap.md).

## Releasing

Bump `version` in `pyproject.toml`, add a `CHANGELOG.md` entry, then:

```bash
git tag vX.Y.Z && git push origin vX.Y.Z
```

CI checks that the tag matches the project version, builds, and publishes to the index.
`__version__` is read from installed metadata.

Renamed from `astro-tools` / `astro_tools` in 0.2.0; there is no compatibility shim.
