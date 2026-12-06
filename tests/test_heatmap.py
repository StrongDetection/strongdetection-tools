import numpy as np
import pytest

from strongdetection_tools import overlay_heatmap


def test_cold_pixels_keep_the_image_and_hot_ones_are_flipped_north_up():
    rgb = np.full((4, 4, 3), 100, dtype=np.uint8)
    heat = np.zeros((4, 4))
    heat[0, 1] = 1.0
    out = overlay_heatmap(rgb, heat, alpha=1.0)
    assert (out[3, 1] == 255).all() and (out[0, 1] == 100).all()
    assert (overlay_heatmap(rgb, heat, alpha=1.0, north_up=False)[0, 1] == 255).all()


def test_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        overlay_heatmap(np.zeros((4, 4, 3), dtype=np.uint8), np.zeros((3, 3)))


def test_single_colour_and_contour():
    rgb = np.zeros((7, 7, 3), dtype=np.uint8)
    heat = np.zeros((7, 7))
    heat[1:6, 1:6] = 1.0
    out = overlay_heatmap(rgb, heat, alpha=0.5, color="green", contour=0.5)
    assert tuple(out[1, 1]) == (0, 255, 0)  # outline: full colour
    assert tuple(out[3, 3]) == (0, 128, 0)  # inside: blended
    assert out[0, 0].max() == 0
