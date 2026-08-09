"""SQL over Parquet files, mirroring db_utils but with no server involved.

DuckDB reads Parquet directly — local paths, globs and s3:// URLs — so dataset
metadata can be queried the same way catalogue tables are:

    from strongdetection_tools import query_parquet_df

    query_parquet_df("SELECT series, count(*) FROM meta GROUP BY series",
                     meta="/datasets/kids_lens_cutouts/v1/metadata.parquet")

Any keyword argument is registered as a table name, which keeps paths out of the
SQL string and makes the same query reusable across dataset versions. Paths may
also be written inline (``FROM '/path/*.parquet'``) when that reads better.

Needs the 'parquet' extra: pip install 'strongdetection-tools[parquet]'
"""
from __future__ import annotations

import os

# DuckDB uses $name for named parameters and ? for positional ones, unlike the
# :name style db_utils inherits from SQLAlchemy. Passing a dict gets you $name.


def connect(read_only_s3: bool = True):
    """A DuckDB connection that can read s3:// paths using the usual env vars.

    Reads AWS_S3_ENDPOINT_URL / AWS_ENDPOINT_URL, since the cluster's S3 is not
    AWS and DuckDB will otherwise happily try the real thing.
    """
    try:
        import duckdb
    except ImportError as exc:
        raise ImportError(
            "query_parquet requires the 'parquet' extra: "
            "pip install 'strongdetection-tools[parquet]'"
        ) from exc

    con = duckdb.connect()
    endpoint = os.getenv("AWS_S3_ENDPOINT_URL") or os.getenv("AWS_ENDPOINT_URL")
    key = os.getenv("AWS_ACCESS_KEY_ID")

    if endpoint or key:
        con.execute("INSTALL httpfs; LOAD httpfs;")
        if endpoint:
            # DuckDB wants a bare host, not a scheme.
            host = endpoint.split("://", 1)[-1].rstrip("/")
            con.execute(f"SET s3_endpoint='{host}'")
            con.execute(f"SET s3_use_ssl={'true' if endpoint.startswith('https') else 'false'}")
            # Non-AWS gateways generally need path-style addressing.
            con.execute("SET s3_url_style='path'")
        if key:
            con.execute(f"SET s3_access_key_id='{key}'")
            con.execute(f"SET s3_secret_access_key='{os.getenv('AWS_SECRET_ACCESS_KEY', '')}'")
        region = os.getenv("AWS_REGION_NAME") or os.getenv("AWS_DEFAULT_REGION")
        if region:
            con.execute(f"SET s3_region='{region}'")
    return con


def _prepare(con, tables: dict):
    for name, path in tables.items():
        if not name.isidentifier():
            raise ValueError(f"table name {name!r} is not a valid identifier")
        # DuckDB refuses bound parameters in CREATE VIEW, so the path is inlined;
        # quotes are doubled so a path cannot terminate the literal early.
        literal = str(path).replace("'", "''")
        # read_parquet() rather than a bare path so globs and lists both work.
        con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet('{literal}')")


def query_parquet(sql: str, params=None, **tables):
    """Run `sql` over the given Parquet files; returns a list of tuples."""
    con = connect()
    try:
        _prepare(con, tables)
        return con.execute(sql, params).fetchall()
    finally:
        con.close()


def query_parquet_df(sql: str, params=None, **tables):
    """Run `sql` over the given Parquet files; returns a pandas DataFrame."""
    con = connect()
    try:
        _prepare(con, tables)
        return con.execute(sql, params).df()
    finally:
        con.close()


def describe_parquet(path: str):
    """Columns and types of a Parquet file — the first thing you want to know."""
    return query_parquet_df("DESCRIBE SELECT * FROM t", t=path)
