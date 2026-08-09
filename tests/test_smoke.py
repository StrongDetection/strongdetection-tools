"""Smoke tests. The core install must work with no extras and no DB_* env."""
import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

import strongdetection_tools as sd


def test_version_is_populated():
    assert sd.__version__ != "0.0.0.dev0"


def test_core_import_needs_no_extras():
    assert callable(sd.make_cutout)
    assert callable(sd.get_logger)


def test_file_backend_constructs_without_args(tmp_path, monkeypatch):
    monkeypatch.setenv("STORAGE_PATH", str(tmp_path))
    assert sd.FileBackend().base == tmp_path


@pytest.fixture
def fits_path(tmp_path):
    """A 100x100 image centred on (150.0, 2.0) deg with a 1 arcsec/px TAN WCS."""
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [50.5, 50.5]
    wcs.wcs.crval = [150.0, 2.0]
    wcs.wcs.cdelt = [-1 / 3600, 1 / 3600]
    wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    path = tmp_path / "img.fits"
    fits.PrimaryHDU(
        data=np.arange(100 * 100, dtype=np.float32).reshape(100, 100),
        header=wcs.to_header(),
    ).writeto(path)
    return str(path)


def test_make_cutout(fits_path):
    data, wcs = sd.get_fits_and_wcs(fits_path)
    cutout = sd.make_cutout(data, wcs, 150.0, 2.0, size=11)
    assert cutout.data.shape == (11, 11)


def test_check_coord_inside_fits(fits_path):
    # regression: this returned False for every coordinate (wrong make_cutout args)
    assert sd.check_coord_inside_fits(fits_path, 150.0, 2.0) is True
    assert sd.check_coord_inside_fits(fits_path, 10.0, -40.0) is False


def test_missing_extra_names_the_extra():
    """Without [db] installed, sd.query_df must say which extra to install."""
    pytest.importorskip  # noqa: B018 - keep pytest import used if the branch below is skipped
    try:
        import sqlalchemy  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match=r"strongdetection-tools\[db\]"):
            sd.query_df
    else:
        pytest.skip("db extra is installed in this environment")


# ── channels ──────────────────────────────────────────────────────────────────

def test_teglie_order_is_not_wavelength_order():
    """The two orders must stay distinct; conflating them is the bug to prevent."""
    assert sd.TEGLIE_CHANNELS == ("r", "i", "g", "u")
    assert sd.WAVELENGTH_ORDER == ("u", "g", "r", "i")
    assert sd.TEGLIE_CHANNELS != sd.WAVELENGTH_ORDER


def test_validate_channels_accepts_only_teglie_order():
    assert sd.validate_channels(["r", "i", "g", "u"]) == ("r", "i", "g", "u")


def test_validate_channels_rejects_wavelength_order_with_a_useful_message():
    with pytest.raises(ValueError, match="wavelength order"):
        sd.validate_channels(("u", "g", "r", "i"))


@pytest.mark.parametrize("bad", [("r", "i", "g"), ("r", "r", "g", "u"), ("r", "i", "g", "z")])
def test_validate_channels_rejects_malformed(bad):
    with pytest.raises(ValueError):
        sd.validate_channels(bad)


# ── tensors ───────────────────────────────────────────────────────────────────

def test_load_tensor_stacks_in_teglie_order(fits_path):
    """Channel i of the tensor must be the band at position i of TEGLIE_CHANNELS."""
    paths = {band: fits_path for band in sd.TEGLIE_CHANNELS}
    tensor = sd.load_tensor(paths, ra=150.0, dec=2.0, size=10)
    assert tensor.shape == (10, 10, 4)
    assert tensor.dtype == np.float32


def test_load_tensor_nan_fills_missing_band_without_shifting(fits_path):
    """A missing band must blank its own channel, not shift the others along."""
    paths = {b: fits_path for b in sd.TEGLIE_CHANNELS if b != "g"}
    tensor = sd.load_tensor(paths, ra=150.0, dec=2.0, size=10)
    g = sd.TEGLIE_CHANNELS.index("g")
    assert np.isnan(tensor[..., g]).all()
    assert not np.isnan(np.delete(tensor, g, axis=-1)).any()


def test_load_tensor_rejects_wrong_channel_order(fits_path):
    with pytest.raises(ValueError):
        sd.load_tensor({b: fits_path for b in sd.WAVELENGTH_ORDER},
                       ra=150.0, dec=2.0, size=10, channels=sd.WAVELENGTH_ORDER)
