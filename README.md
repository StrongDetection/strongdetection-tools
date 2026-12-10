# strongdetection-tools

Library of shared tools for the strong-lens detection pipelines and notebooks.
Distribution `strongdetection-tools`, import `strongdetection_tools`.

It holds building blocks you import. Pipeline definitions (KFP, Argo) and model
weights live elsewhere.

## Install

```bash
pip install --index-url https://strongdetection.github.io/strongdetection-tools/simple \
            --extra-index-url https://pypi.org/simple \
            "strongdetection-tools[db,viz]==0.7.0"
```

With `uv`, in the consuming project's `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "strongdetection"
url = "https://strongdetection.github.io/strongdetection-tools/simple"
```

## What is inside

The core install is `astropy` + `numpy`. Everything heavier is an extra; a missing
one raises an `ImportError` that names it.

| area | functions | extra |
|---|---|---|
| cutouts | `get_fits_and_wcs` (LRU-cached), `make_cutout`, `check_coord_inside_fits` | core |
| model tensors | `load_cutout`, `load_tensor`, `TEGLIE_CHANNELS`, `validate_channels` | core |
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
