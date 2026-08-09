# db_utils.py
import os
from contextlib import contextmanager
from functools import cache

from sqlalchemy import create_engine, text


@cache
def get_engine():
    """Build the PostgreSQL engine on first use, not at import time.

    Importing this module must not require DB_* to be set — a notebook that only
    wants cutouts should not pay for a database connection string.
    """
    db_user = os.environ.get('DB_USER')
    db_password = os.environ.get('DB_PASSWORD')
    db_host = os.environ.get('DB_HOST')
    db_port = os.environ.get('DB_PORT', '5432')
    db_name = os.environ.get('DB_NAME')

    missing = [k for k, v in {
        'DB_USER': db_user, 'DB_PASSWORD': db_password,
        'DB_HOST': db_host, 'DB_NAME': db_name,
    }.items() if not v]
    if missing:
        raise RuntimeError(f"Missing database environment variables: {', '.join(missing)}")

    return create_engine(
        f'postgresql://{db_user}:{db_password}@{db_host}:{db_port}/{db_name}'
    )


@contextmanager
def get_connection():
    conn = get_engine().connect()
    try:
        yield conn
    finally:
        conn.close()

def query(sql, params=None):
    """Szybkie zapytanie - zwraca wyniki"""
    with get_connection() as conn:
        result = conn.execute(text(sql), params or {})
        return result.fetchall()

def query_df(sql, params=None):
    """Zwraca pandas DataFrame"""
    import pandas as pd
    with get_connection() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})

def query_scalar(sql, params=None):
    """Zwraca pojedynczą wartość"""
    with get_connection() as conn:
        result = conn.execute(text(sql), params or {})
        return result.scalar()
