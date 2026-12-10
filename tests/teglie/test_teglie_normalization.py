"""normalize must match upstream TEGLIE."""
import numpy as np
import pytest

from strongdetection_tools import teglie


def upstream_scaling_clipping(X):
    """Reference: TEGLIE preprocessing.py::scaling_clipping at c1ddfe9."""
    mask = np.where(X == 100)
    X[mask] = 0
    X = np.clip(X, -1e-9, 1e-9) / 1e-9 * 100
    X[mask] = 0
    return X


def test_matches_upstream():
    raw = np.random.default_rng(0).normal(0, 1e-9, (3, 101, 101, 4))
    raw[0, 5, 5, 0] = 100
    expected = upstream_scaling_clipping(raw.copy()).astype(np.float32)
    np.testing.assert_array_equal(teglie.normalize(raw), expected)


def test_range_sentinel_and_dtype():
    raw = np.array([-1.0, -1e-9, 0.0, 5e-10, 1e-9, 1.0, 100.0, 0.0], dtype=np.float32).reshape(2, 4)
    out = teglie.normalize(raw)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[-100, -100, 0, 50], [100, 100, 0, 0]], rtol=1e-5)


def test_input_is_not_modified():
    raw = np.array([100.0, 1.0, np.nan, 0.0])
    before = raw.copy()
    teglie.normalize(raw, nan=0)
    np.testing.assert_array_equal(raw, before)


def test_nan_is_kept_unless_a_fill_is_given():
    raw = np.array([np.nan, 1e-9, 0.0, 0.0])
    assert np.isnan(teglie.normalize(raw)[0])
    np.testing.assert_allclose(teglie.normalize(raw, nan=0), [0, 100, 0, 0])


@pytest.mark.parametrize("order", ["riug", "irgu", "ugri", "guir"])
def test_any_band_order_becomes_r_i_g_u(order):
    flux = {"r": 1e-10, "i": 2e-10, "g": 3e-10, "u": 4e-10}
    raw = np.broadcast_to([flux[b] for b in order], (2, 5, 5, 4))
    out = teglie.normalize(raw, channels=tuple(order))
    np.testing.assert_allclose(out[1, 2, 3], [10, 20, 30, 40], rtol=1e-5)


@pytest.mark.parametrize("bad", [("r", "i", "g"), ("r", "r", "g", "u"), ("r", "i", "g", "z")])
def test_bad_bands_are_rejected(bad):
    with pytest.raises(ValueError, match="bands"):
        teglie.normalize(np.zeros((5, 5, 4)), channels=bad)


def test_channels_first_is_rejected():
    with pytest.raises(ValueError, match="last axis"):
        teglie.normalize(np.zeros((4, 101, 101)))
