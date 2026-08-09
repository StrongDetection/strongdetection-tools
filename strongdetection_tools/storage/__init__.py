"""Storage backends. S3Backend needs the 's3' extra; FileBackend is dependency-free."""
from importlib import import_module

__all__ = ["S3Backend", "FileBackend"]

_MODULES = {"S3Backend": ("s3", "s3"), "FileBackend": ("file", None)}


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
