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
