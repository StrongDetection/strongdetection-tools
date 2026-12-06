"""Draw a heatmap over an RGB cutout (numpy only)."""
from __future__ import annotations

import numpy as np

# black -> red -> yellow -> white
_STOPS = np.array([0.0, 0.4, 0.75, 1.0])
_COLOURS = np.array([[0, 0, 0], [230, 30, 0], [255, 210, 0], [255, 255, 255]], dtype=float)
_NAMED = {"green": (0, 255, 0), "red": (255, 0, 0), "magenta": (255, 0, 255)}


def _outline(mask: np.ndarray) -> np.ndarray:
    """Pixels of a mask that touch a pixel outside it (or the image border)."""
    pad = np.pad(mask, 1)
    inner = pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    return mask & ~inner


def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.6,
                    north_up: bool = True, color=None, contour: float | None = None) -> np.ndarray:
    """Blend a [0, 1] heatmap into an (H, W, 3) uint8 image.

    The opacity grows with the heat, up to `alpha`, so cold regions keep the
    original image. `north_up=True` matches `kids_cutout_to_rgb`: the heatmap is
    in FITS orientation (as the model saw the cutout) and is flipped to match.

    color    None for the black-red-yellow-white scale, or one colour for all
             heat: "green", "red", "magenta" or an (r, g, b) triple.
    contour  if given (0..1], outline the region with heat >= contour at full opacity.
    """
    heat = np.clip(np.nan_to_num(np.asarray(heatmap, dtype=float)), 0.0, 1.0)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or heat.shape != rgb.shape[:2]:
        raise ValueError(f"need (H, W, 3) image and (H, W) heatmap, got {rgb.shape} and {heat.shape}")
    if north_up:
        heat = np.flipud(heat)
    if color is None:
        colour = np.stack([np.interp(heat, _STOPS, _COLOURS[:, c]) for c in range(3)], axis=-1)
        edge_colour = _COLOURS[-1]
    else:
        edge_colour = np.array(_NAMED[color] if isinstance(color, str) else color, dtype=float)
        colour = np.broadcast_to(edge_colour, rgb.shape)
    weight = alpha * heat[..., None]
    out = np.clip(rgb * (1 - weight) + colour * weight, 0, 255).round().astype(np.uint8)
    if contour is not None:
        out[_outline(heat >= contour)] = edge_colour.astype(np.uint8)
    return out
