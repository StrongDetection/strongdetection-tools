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


@pytest.mark.parametrize("absent,found", [("g", "r, i, u"), ("riu", "g"), ("rigu", "none")])
def test_load_tensor_missing_band_raises_and_names_it(fits_path, absent, found):
    paths = {b: fits_path for b in sd.TEGLIE_CHANNELS if b not in absent}
    message = f"no image in band {', '.join(absent)}; needed: r, i, g, u, found: {found}"
    with pytest.raises(sd.CutoutError, match=message):
        sd.load_tensor(paths, ra=150.0, dec=2.0, size=10)


def test_load_tensor_empty_path_counts_as_missing(fits_path):
    paths = {b: fits_path for b in sd.TEGLIE_CHANNELS} | {"u": None}
    with pytest.raises(sd.CutoutError, match="no image in band u"):
        sd.load_tensor(paths, ra=150.0, dec=2.0, size=10)


def test_load_tensor_rejects_wrong_channel_order(fits_path):
    with pytest.raises(ValueError):
        sd.load_tensor({b: fits_path for b in sd.WAVELENGTH_ORDER},
                       ra=150.0, dec=2.0, size=10, channels=sd.WAVELENGTH_ORDER)


def _sky(fits_path, x, y):
    _, wcs = sd.get_fits_and_wcs(fits_path)
    ra, dec = wcs.all_pix2world(x, y, 0)
    return float(ra), float(dec)


@pytest.mark.parametrize("x,y,side", [(3, 50, "left"), (96, 50, "right"),
                                      (50, 3, "bottom"), (50, 96, "top")])
def test_object_near_the_edge_raises_and_says_why(fits_path, x, y, side):
    ra, dec = _sky(fits_path, x, y)
    with pytest.raises(sd.CutoutError, match=rf"3 px from the {side} edge of img.fits; "
                                             r"a 11x11 cutout needs 5 px"):
        sd.load_cutout(fits_path, ra, dec, size=11)


def test_object_outside_the_image_raises_and_says_so(fits_path):
    with pytest.raises(sd.CutoutError, match="lies outside img.fits"):
        sd.load_cutout(fits_path, 150.2, 2.0, size=11)


def test_just_enough_room_is_accepted(fits_path):
    ra, dec = _sky(fits_path, 5, 50)
    assert sd.load_cutout(fits_path, ra, dec, size=11).shape == (11, 11)


def test_partial_mode_fills_with_nan(fits_path):
    ra, dec = _sky(fits_path, 3, 50)
    cut = sd.load_cutout(fits_path, ra, dec, size=11, mode="partial")
    assert cut.shape == (11, 11)
    assert np.isnan(cut[:, :2]).all() and not np.isnan(cut[:, 2:]).any()


def test_load_tensor_passes_the_edge_error_on(fits_path):
    ra, dec = _sky(fits_path, 3, 50)
    with pytest.raises(sd.CutoutError):
        sd.load_tensor({b: fits_path for b in sd.TEGLIE_CHANNELS}, ra, dec, size=11)


# ── parquet ───────────────────────────────────────────────────────────────────

@pytest.fixture
def meta_parquet(tmp_path):
    """Written with DuckDB rather than pandas, so the test needs no pyarrow."""
    duckdb = pytest.importorskip("duckdb")

    path = tmp_path / "metadata.parquet"
    duckdb.connect().execute(
        f"""COPY (
              SELECT * FROM (VALUES
                ('a', 'teglie_grade1', 1, 0.42),
                ('b', 'teglie_grade1', 1, 0.31),
                ('c', 'teglie_grade2', 1, 0.17)
              ) AS t(kids_id, series, label, zphot)
            ) TO '{path}' (FORMAT PARQUET)"""
    )
    return str(path)


def test_query_parquet_df_registers_keyword_tables(meta_parquet):
    df = sd.query_parquet_df(
        "SELECT series, count(*) AS n FROM meta GROUP BY series ORDER BY series",
        meta=meta_parquet,
    )
    assert list(df["series"]) == ["teglie_grade1", "teglie_grade2"]
    assert list(df["n"]) == [2, 1]


def test_query_parquet_takes_bound_params(meta_parquet):
    rows = sd.query_parquet(
        "SELECT kids_id FROM meta WHERE zphot > ? ORDER BY kids_id",
        [0.2], meta=meta_parquet,
    )
    assert rows == [("a",), ("b",)]


def test_describe_parquet_lists_columns(meta_parquet):
    assert "zphot" in set(sd.describe_parquet(meta_parquet)["column_name"])


def test_db_utils_work_on_sqlalchemy_2x():
    """The db extra no longer pins <2.0, so the helpers must run on 2.x."""
    sqlalchemy = pytest.importorskip("sqlalchemy")  # only with the db extra
    from sqlalchemy import create_engine

    import strongdetection_tools.db_utils.db_utils as du

    engine = create_engine("sqlite://")
    with engine.begin() as con:
        con.exec_driver_sql("CREATE TABLE t (tile TEXT, fwhm REAL)")
        con.exec_driver_sql("INSERT INTO t VALUES ('KIDS_0.0_-28.2', 0.7)")

    original = du.get_engine
    du.get_engine = lambda: engine
    try:
        assert du.query("SELECT * FROM t WHERE tile = :t", {"t": "KIDS_0.0_-28.2"})
        assert len(du.query_df("SELECT * FROM t")) == 1
        assert du.query_scalar("SELECT fwhm FROM t") == 0.7
    finally:
        du.get_engine = original
    assert int(sqlalchemy.__version__.split(".")[0]) >= 1


# ── vizier ────────────────────────────────────────────────────────────────────

@pytest.mark.network
def test_vizier_table_df_returns_the_whole_table():
    """71 rows, not the 50 astroquery would silently stop at."""
    pytest.importorskip("pyvo")  # only with the vizier extra
    df = sd.vizier_table_df("J/A+A/688/A34/tablea1")
    assert len(df) == 71


@pytest.mark.network
def test_vizier_strips_padded_char_columns():
    """Tiles arrive as '  KIDS_0.0_-28.2'; unstripped they join to nothing."""
    pytest.importorskip("pyvo")  # only with the vizier extra
    df = sd.vizier_table_df("J/A+A/688/A34/tablea1", columns="KiDSTile")
    tiles = df["KiDSTile"].dropna()
    assert len(tiles) and not any(t != t.strip() for t in tiles)


def test_extra_hint_names_the_missing_module(monkeypatch):
    """The hint must say what is actually missing, not just which extra."""
    import strongdetection_tools as pkg

    def boom(name):
        raise ImportError("No module named 'duckdb'", name="duckdb")

    monkeypatch.setattr(pkg, "import_module", boom)
    monkeypatch.delitem(pkg.__dict__, "query_parquet_df", raising=False)
    with pytest.raises(ImportError, match=r"missing 'duckdb'"):
        pkg.__getattr__("query_parquet_df")


def test_internal_import_error_is_not_reported_as_a_missing_extra(monkeypatch):
    """A broken submodule must surface its own error, not 'install the extra'."""
    import strongdetection_tools as pkg

    def boom(name):
        raise ImportError("circular import", name="strongdetection_tools.parquet")

    monkeypatch.setattr(pkg, "import_module", boom)
    monkeypatch.delitem(pkg.__dict__, "query_parquet_df", raising=False)
    with pytest.raises(ImportError, match="circular import"):
        pkg.__getattr__("query_parquet_df")


# ── s3 URIs ───────────────────────────────────────────────────────────────────

def test_split_uri():
    assert sd.split_uri("s3://datasets/kids_lens_cutouts/v1") == (
        "datasets", "kids_lens_cutouts/v1")
    assert sd.split_uri("s3://bucket") == ("bucket", "")


@pytest.mark.parametrize("bad", ["/datasets/v1", "http://x/y", "s3://"])
def test_split_uri_rejects_non_s3(bad):
    with pytest.raises(ValueError):
        sd.split_uri(bad)


def test_upload_dir_is_flat_and_keeps_filenames(tmp_path):
    """Files land directly under the prefix; subdirectories are not walked."""
    (tmp_path / "tensors.h5").write_bytes(b"x")
    (tmp_path / "metadata.parquet").write_bytes(b"y")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "ignored.txt").write_bytes(b"z")

    calls = []

    class FakeClient:
        def upload_file(self, local, bucket, key):
            calls.append((bucket, key))

    written = sd.upload_dir(tmp_path, "s3://datasets/kids_lens_cutouts/v1",
                            client=FakeClient())
    assert calls == [
        ("datasets", "kids_lens_cutouts/v1/metadata.parquet"),
        ("datasets", "kids_lens_cutouts/v1/tensors.h5"),
    ]
    assert written[0].startswith("s3://datasets/")


def test_s3_client_uses_the_cluster_endpoint_env(monkeypatch):
    """AWS_S3_ENDPOINT_URL is the cluster's spelling; boto3 ignores it by itself."""
    import strongdetection_tools.storage.s3_uri as mod

    monkeypatch.setenv("AWS_S3_ENDPOINT_URL", "https://s3.example.test")
    monkeypatch.setenv("AWS_REGION_NAME", "WAW4-1")
    captured = {}

    class FakeBoto:
        @staticmethod
        def client(service, **kwargs):
            captured.update(service=service, **kwargs)

    monkeypatch.setitem(__import__("sys").modules, "boto3", FakeBoto)
    mod.s3_client()
    assert captured["endpoint_url"] == "https://s3.example.test"
    assert captured["region_name"] == "WAW4-1"
