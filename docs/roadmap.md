# Roadmap

## Fix first

- `kids.py` queries the old `kids_multiband_catalogs` table and DR4 Kepler paths.
  It should take a data release (`dr4` / `dr5`).
- `load_cutout` documents NaN filling, but its default `mode="trim"` returns a
  smaller array at tile edges.
- `get_fits_and_wcs` has a fixed cache size and does not strip SIP keywords.

## Modules for pipelines (planned)

| module | contents |
|---|---|
| `cutouts` (batch) | many objects at once, grouped by tile; bands read in parallel; bad-pixel mask with a report |
| database writes | idempotent batch insert / upsert, streaming reads, atomic table swap with a row-count check |
| `queue` | RabbitMQ: publish, consume in batches, acknowledge after the database commit |
| `tracking` | MLflow parent and child runs, tags, git provenance |
| `inference` | model-server client: binary batches, retries, isolating a bad sample |
| `run` | configuration from YAML and environment, splitting work into batches |

Each gets its own extra. KFP component definitions, Argo templates and Kubernetes
API helpers stay out, so the library does not depend on an orchestrator.
