# Changelog

## Unreleased

Added:
- Subpackage `teglie` for everything specific to the TEGLIE models.
- `teglie.normalize`: the TEGLIE model normalisation (clip and scale).
- `teglie.to_teglie_order`, also applied by `teglie.normalize(channels=...)`: model
  input always comes out in band order r, i, g, u.
- `teglie` training augmentation: `expand_variants` (R, RF, RFT copies),
  `random_shift_flip`, `add_gaussian_noise`, `apply_transform`.

Changed:
- `load_cutout` and `load_tensor` default to `mode="strict"` (was `"trim"`). An object
  too close to the image edge, or off it, raises `CutoutError` saying why; before, it
  came back as a smaller array or all NaN.
- `load_tensor` raises `CutoutError` when a band has no image; before, that channel was
  all NaN.
- Module `strongdetection_tools.channels` moved to `strongdetection_tools.teglie.channels`.
  `sd.TEGLIE_CHANNELS` and `sd.validate_channels` work as before.

Removed:
- The `vizier` module and extra (`query_vizier_df`, `vizier_table_df`, `vizier_tables`).

## 0.7.0 - 2026-12-06

Added:
- `kids_cutout_to_rgb`: RGB images (R=i, G=r, B=g) from KiDS cutouts in the TEGLIE
  colour recipe (`lupton`, or `marshall` for fixed brightness). Core install only.
- `get_logger(fmt=..., fields=...)` and `LOG_FORMAT`: `text` (default, unchanged),
  `json`, `logfmt` or a custom format string.
- `overlay_heatmap`: draw a model heatmap over an RGB cutout.
- Short documentation: README, `docs/logging.md`, `docs/roadmap.md`.

## 0.2.0

Breaking:
- Renamed: distribution `astro-tools` → `strongdetection-tools`, import
  `astro_tools` → `strongdetection_tools`. No compatibility shim; consumers
  must update their imports.
- `astro_tools.logging` → `strongdetection_tools.logging_config` (the old name
  shadowed the stdlib `logging` module).
- Dependencies split into extras (`s3`, `db`, `viz`, `loki`, `all`). The core
  install is astropy + numpy only; previously every consumer got boto3,
  sqlalchemy, pandas, matplotlib, pika, python-dotenv and python-logging-loki.
- `db_utils.engine` (module-level) replaced by `db_utils.get_engine()`. The
  engine is now built on first use instead of at import time, and raises a clear
  error when `DB_*` is unset instead of silently building
  `postgresql://None:None@None:5432/None`.

Fixed:
- `check_coord_inside_fits` called `make_cutout` with the wrong arguments and so
  returned `False` for every coordinate.
- `FileBackend` used `os.getenv` without importing `os`, so `FileBackend()`
  raised `NameError`.
- `.env.example` documented `S3_ENDPOINT_URL` / `FILE_STORAGE_PATH` while the
  code read `AWS_ENDPOINT_URL` / `STORAGE_PATH`.
- Dropped unused dependencies `pika` and `python-dotenv`.
- Loosened library pins (`numpy==1.24` → `>=1.24,<3`, `pandas==2.0.3` → `>=2.0`)
  so this package can coexist with torch ≥2.3 in one environment.

Added:
- `__version__` read from installed metadata — cannot drift from the git tag.
- Tagged releases published to a PEP 503 index on GitHub Pages, so an exact
  version can be installed from a notebook or a pod (`==0.2.0`).
- Smoke tests, run in CI against both the core install and `[all]`.
- LICENSE (MIT).

## 0.1.0

Initial version, installed via `git+ssh` at `rev = "main"` — untagged.
