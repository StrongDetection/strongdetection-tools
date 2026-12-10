"""KiDS catalogue lookups: object -> tile -> FITS paths.

Needs the 'db' extra and the DB_* environment. Kept here rather than copied into
every pipeline because the two joins below are where cutout builders silently
lose objects, and they should be wrong in only one place.
"""
from __future__ import annotations

from .teglie.channels import TEGLIE_CHANNELS
from .db_utils import query_df


def tile_for_object(kids_id: str) -> str | None:
    """Which KiDS tile an object sits on, or None if it is not in the catalogue.

    KiDS IDs are stored as 'KiDSDR4 J2358...' in Postgres but published as plain
    'J2358...' in VizieR, so both spellings are accepted.
    """
    if not kids_id:
        return None
    df = query_df(
        "SELECT kids_tile FROM kids_multiband_catalogs "
        "WHERE id = :i OR id = 'KiDSDR4 ' || :i LIMIT 1",
        params={"i": str(kids_id)},
    )
    return None if df.empty else df.iat[0, 0]


def fits_paths(tile: str, channels: tuple = TEGLIE_CHANNELS) -> dict:
    """Best-seeing FITS file per band for one tile.

    A tile is observed more than once per band, so without an explicit choice the
    result depends on row order. Lowest FWHM wins — the sharpest exposure.
    Bands with no usable file are simply absent from the mapping.
    """
    df = query_df(
        "SELECT DISTINCT ON (filter) filter, kepler_file_path "
        "FROM kids_dr4_observations "
        "WHERE kids_tile = :t AND file_exists_on_kepler "
        "ORDER BY filter, fwhm",
        params={"t": tile},
    )
    paths = dict(df.itertuples(index=False, name=None))
    return {band: paths[band] for band in channels if band in paths}
