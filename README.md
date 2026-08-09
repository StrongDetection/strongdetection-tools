# strongdetection-tools

Astronomy utilities for the strong lensing detection pipeline.
Distribution `strongdetection-tools`, import `strongdetection_tools`.

Previously `astro-tools` / `astro_tools` — renamed in 0.2.0 to avoid collision with
the unrelated `astrotools` package on PyPI. There is no compatibility shim.

## Install

Pinned versions are served from a PEP 503 index on GitHub Pages, so any Jupyter
kernel or Kubernetes pod can install an exact version with no credentials:

```bash
pip install --index-url https://js-phd-cft.github.io/strongdetection-tools/simple \
            --extra-index-url https://pypi.org/simple \
            "strongdetection-tools==0.2.0"
```

With `uv`, in the consuming project's `pyproject.toml`:

```toml
[[tool.uv.index]]
name = "strongdetection"
url = "https://js-phd-cft.github.io/strongdetection-tools/simple"
```

## Extras

The core install is deliberately light — `astropy` and `numpy`, nothing else.
Everything that pulls a heavy or environment-specific dependency is an extra.

| extra | brings in | needed for |
|---|---|---|
| *(core)* | astropy, numpy | `get_fits_and_wcs`, `make_cutout`, `check_coord_inside_fits`, `FileBackend`, `get_logger` |
| `s3` | boto3 | `S3Backend` |
| `db` | sqlalchemy, pandas | `query`, `query_df`, `query_scalar`, `get_connection` |
| `viz` | matplotlib | `plot_cutout` |
| `loki` | python-logging-loki | `get_logger(..., loki_url=...)` |
| `all` | all of the above | |

Typical picks: notebook `[db,viz]`, worker `[s3,db,loki]`.

Imports are lazy, so accessing a name whose extra is missing raises an `ImportError`
naming the extra rather than a bare `ModuleNotFoundError`.

## Usage

```python
import strongdetection_tools as sd

data, wcs = sd.get_fits_and_wcs("/data/tile.fits")
cutout = sd.make_cutout(data, wcs, ra=150.0, dec=2.0, size=101)
```

Environment variables: see `.env.example`. `db_utils` builds its engine on first
query, not at import, so `DB_*` is only required when you actually query.

## Releasing

Bump `version` in `pyproject.toml`, add a `CHANGELOG.md` entry, then:

```bash
git tag v0.2.1 && git push origin v0.2.1
```

CI verifies the tag matches the project version, builds, and publishes to the index.
`__version__` is read from installed metadata, so it can never drift from the tag.
