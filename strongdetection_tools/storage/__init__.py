"""Storage backends. S3Backend needs the 's3' extra; FileBackend is dependency-free."""
from importlib import import_module

__all__ = ["S3Backend", "FileBackend", "s3_client", "split_uri",
           "upload_file", "upload_dir", "download_file"]

_MODULES = {
    "S3Backend": ("s3", "s3"),
    "FileBackend": ("file", None),
    "s3_client": ("s3_uri", "s3"),
    "split_uri": ("s3_uri", None),
    "upload_file": ("s3_uri", "s3"),
    "upload_dir": ("s3_uri", "s3"),
    "download_file": ("s3_uri", "s3"),
}


def __getattr__(name):
    try:
        module_name, extra = _MODULES[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    try:
        module = import_module(f"{__name__}.{module_name}")
    except ImportError as exc:
        if extra is None:
            raise
        raise ImportError(
            f"{name} requires the '{extra}' extra: "
            f"pip install 'strongdetection-tools[{extra}]'"
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_MODULES))
