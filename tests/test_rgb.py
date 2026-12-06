import numpy as np
import pytest

from strongdetection_tools import TEGLIE_CHANNELS, kids_cutout_to_rgb


def _bands(shape=(11, 11)):
    rng = np.random.default_rng(0)
    return {b: rng.normal(1e-11, 3e-12, shape) for b in "riug"}


def test_input_forms_give_the_same_image():
    bands = _bands()
    expected = kids_cutout_to_rgb(bands)
    stacked = np.stack([bands[b] for b in TEGLIE_CHANNELS])
    assert expected.shape == (11, 11, 3) and expected.dtype == np.uint8
    np.testing.assert_array_equal(kids_cutout_to_rgb(stacked), expected)
    np.testing.assert_array_equal(kids_cutout_to_rgb(np.moveaxis(stacked, 0, -1)), expected)
    np.testing.assert_array_equal(kids_cutout_to_rgb(list(stacked)), expected)
    three = [bands[b] for b in "irg"]
    np.testing.assert_array_equal(kids_cutout_to_rgb(three, channels=("i", "r", "g")), expected)


def test_band_to_colour_and_orientation():
    bands = {b: np.zeros((5, 5)) for b in "irg"}
    bands["g"][0, 2] = 1e-10  # bottom row in FITS order
    rgb = kids_cutout_to_rgb(bands)
    assert rgb[4, 2, 2] == 255 and rgb[..., :2].max() == 0
    assert kids_cutout_to_rgb(bands, north_up=False)[0, 2, 2] == 255


@pytest.mark.parametrize("method", ["lupton", "marshall"])
@pytest.mark.parametrize("bad", [np.nan, np.inf, 2.3e38, -2.3e38])
def test_bad_pixels_do_not_blacken_the_image(method, bad):
    bands = _bands()
    bands["r"][3, 3] = bad
    assert kids_cutout_to_rgb(bands, method=method).max() > 0


def test_blank_cutout_is_black():
    assert kids_cutout_to_rgb({b: np.zeros((4, 5)) for b in "irg"}).max() == 0


def test_errors():
    with pytest.raises(ValueError, match="missing"):
        kids_cutout_to_rgb({"i": np.ones((3, 3)), "r": np.ones((3, 3))})
    with pytest.raises(ValueError, match="no axis"):
        kids_cutout_to_rgb(np.ones((3, 8, 8)))  # three images, four default bands
    with pytest.raises(ValueError, match="method"):
        kids_cutout_to_rgb(_bands(), method="linear")
