"""ADQL over VizieR, the third catalogue source next to Postgres and Parquet.

    from strongdetection_tools import vizier_table_df

    lenses = vizier_table_df("J/A+A/688/A34/tablea1")     # TEGLIE grade 1

pyvo rather than astroquery, deliberately: astroquery.Vizier defaults to
ROW_LIMIT=50 and truncates without a warning, which silently returns 50 of the
71 grade-1 lenses. There is no such default here.

Needs the 'vizier' extra: pip install 'strongdetection-tools[vizier]'
"""
from __future__ import annotations

import logging

TAP_URL = "https://tapvizier.cds.unistra.fr/TAPVizieR/tap"

log = logging.getLogger(__name__)


def query_vizier_df(adql: str, url: str = TAP_URL):
    """Run ADQL against a TAP service and return a cleaned DataFrame.

    Cleaning is not cosmetic: VizieR returns CHAR columns space-padded, so a tile
    arrives as '  KIDS_0.0_-28.2'. Joined against a database as-is it matches
    nothing and the objects look absent rather than mis-keyed. Empty text becomes
    NA instead of a string of spaces, so "no comment" is distinguishable from a
    comment made of whitespace.
    """
    try:
        import pyvo
    except ImportError as exc:
        raise ImportError(
            "query_vizier requires the 'vizier' extra: "
            "pip install 'strongdetection-tools[vizier]'"
        ) from exc
    import pandas as pd

    log.info("TAP %s: %s", url, adql)
    df = pyvo.dal.TAPService(url).search(adql).to_table().to_pandas()

    for col in df.select_dtypes("object").columns:
        df[col] = df[col].astype("string").str.strip().replace("", pd.NA)
    return df


def vizier_table_df(table: str, columns: str = "*", where: str | None = None,
                    url: str = TAP_URL):
    """Whole VizieR table (or a filtered slice) as a DataFrame.

    `table` is the catalogue path, e.g. 'J/A+A/688/A34/tablea1'. It is quoted for
    you — VizieR table names contain slashes and plus signs and are not valid
    bare identifiers.
    """
    adql = f'SELECT {columns} FROM "{table}"' + (f" WHERE {where}" if where else "")
    return query_vizier_df(adql, url=url)


def vizier_tables(catalog: str, url: str = TAP_URL):
    """Tables published under a catalogue, with their descriptions.

    Useful before writing a query: a paper's candidate grades usually live in
    separate tables whose names ('tablea1', 'tablec1') say nothing on their own.
    """
    return query_vizier_df(
        "SELECT table_name, description FROM TAP_SCHEMA.tables "
        f"WHERE table_name LIKE '%{catalog}%'",
        url=url,
    )
