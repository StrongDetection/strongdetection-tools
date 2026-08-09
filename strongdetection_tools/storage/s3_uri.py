"""Moving whole files to and from s3:// URIs.

The cluster mounts its buckets read-only on purpose, so anything that produces a
file writes it to local disk and uploads it afterwards. mountpoint-s3 could not
serve HDF5 writes anyway — it has no random access.

    from strongdetection_tools import upload_dir

    upload_dir(Path("/tmp/out"), "s3://datasets/kids_lens_cutouts/v1")

Needs the 's3' extra: pip install 'strongdetection-tools[s3]'
"""
from __future__ import annotations

import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)


def s3_client():
    """boto3 S3 client pointed at the cluster's object store.

    boto3 reads neither AWS_S3_ENDPOINT_URL nor AWS_REGION_NAME on its own — the
    names the cluster secrets use — so a bare client() quietly talks to the real
    AWS instead. Both spellings of the endpoint are accepted, since
    S3Backend has always read AWS_ENDPOINT_URL.
    """
    import boto3

    return boto3.client(
        "s3",
        endpoint_url=os.getenv("AWS_S3_ENDPOINT_URL") or os.getenv("AWS_ENDPOINT_URL"),
        region_name=os.getenv("AWS_REGION_NAME") or os.getenv("AWS_DEFAULT_REGION"),
    )


def split_uri(uri: str) -> tuple[str, str]:
    """'s3://bucket/a/b' -> ('bucket', 'a/b'). Raises on anything else."""
    if not uri.startswith("s3://"):
        raise ValueError(f"not an s3:// URI: {uri!r}")
    bucket, _, key = uri[len("s3://"):].partition("/")
    if not bucket:
        raise ValueError(f"no bucket in URI: {uri!r}")
    return bucket, key.strip("/")


def upload_file(local: str | Path, uri: str, client=None) -> str:
    """Upload one file to an s3:// URI. Returns the URI it was written to."""
    local = Path(local)
    bucket, key = split_uri(uri)
    log.info("upload %s -> %s (%.1f MB)", local.name, uri, local.stat().st_size / 1e6)
    (client or s3_client()).upload_file(str(local), bucket, key)
    return uri


def upload_dir(local: str | Path, uri: str, client=None) -> list[str]:
    """Upload a directory's files (non-recursively) under an s3:// prefix.

    Deliberately flat: dataset outputs are a handful of files next to each other,
    and silently walking subdirectories makes it hard to see what was published.
    """
    local = Path(local)
    client = client or s3_client()
    prefix = uri.rstrip("/")
    return [
        upload_file(path, f"{prefix}/{path.name}", client=client)
        for path in sorted(local.iterdir())
        if path.is_file()
    ]


def download_file(uri: str, local: str | Path, client=None) -> Path:
    """Download an s3:// URI to a local path, creating parent directories."""
    local = Path(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    bucket, key = split_uri(uri)
    (client or s3_client()).download_file(bucket, key, str(local))
    return local
