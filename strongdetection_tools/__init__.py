"""Astronomy utilities for the strong lensing detection pipeline.

Imports are lazy (PEP 562): the core install pulls only astropy + numpy, and each
optional subpackage is imported on first attribute access. A missing extra raises
an ImportError naming the extra to install rather than a bare ModuleNotFoundError.
"""
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version as _pkg_version

try:
    __version__ = _pkg_version("strongdetection-tools")
except PackageNotFoundError:  # running from a source tree without an install
    __version__ = "0.0.0.dev0"

# public name -> (submodule, extra required to import it)
_EXPORTS = {
    "get_fits_and_wcs": ("cutout", None),
    "make_cutout": ("cutout", None),
    "check_coord_inside_fits": ("cutout", None),
    "TEGLIE_CHANNELS": ("teglie.channels", None),
    "WAVELENGTH_ORDER": ("teglie.channels", None),
    "VALID_BANDS": ("teglie.channels", None),
    "validate_channels": ("teglie.channels", None),
    "kids_cutout_to_rgb": ("rgb", None),
    "RGB_BANDS": ("rgb", None),
    "TEGLIE_RGB_SCALES": ("rgb", None),
    "overlay_heatmap": ("heatmap", None),
    "CutoutError": ("tensors", None),
    "load_cutout": ("tensors", None),
    "load_tensor": ("tensors", None),
    "query_vizier_df": ("vizier", "vizier"),
    "vizier_table_df": ("vizier", "vizier"),
    "vizier_tables": ("vizier", "vizier"),
    "query_parquet": ("parquet", "parquet"),
    "query_parquet_df": ("parquet", "parquet"),
    "describe_parquet": ("parquet", "parquet"),
    "tile_for_object": ("kids", "db"),
    "fits_paths": ("kids", "db"),
    "S3Backend": ("storage", "s3"),
    "FileBackend": ("storage", None),
    "upload_file": ("storage", "s3"),
    "upload_dir": ("storage", "s3"),
    "download_file": ("storage", "s3"),
    "s3_client": ("storage", "s3"),
    "split_uri": ("storage", None),
    "query": ("db_utils", "db"),
    "query_df": ("db_utils", "db"),
    "query_scalar": ("db_utils", "db"),
    "get_connection": ("db_utils", "db"),
    "plot_cutout": ("plotting", "viz"),
    "get_logger": ("logging_config", None),
}

# subpackages reachable as attributes: sd.teglie.normalize(...)
_SUBPACKAGES = {"teglie"}

__all__ = [*_EXPORTS, *sorted(_SUBPACKAGES)]


def __getattr__(name):
    if name in _SUBPACKAGES:
        return import_module(f"{__name__}.{name}")
    try:
        module_name, extra = _EXPORTS[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    try:
        module = import_module(f"{__name__}.{module_name}")
    except ImportError as exc:
        missing = getattr(exc, "name", None) or ""
        # Only blame the extra when a third-party module is genuinely absent.
        # An ImportError raised from inside our own package means something else
        # broke, and telling the caller to install an extra they already have
        # sends them chasing the wrong thing.
        if extra is None or missing.startswith(__name__):
            raise
        raise ImportError(
            f"{name} requires the '{extra}' extra (missing {missing!r}): "
            f"pip install 'strongdetection-tools[{extra}]'"
        ) from exc
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
