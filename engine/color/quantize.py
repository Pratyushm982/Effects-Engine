"""Color matching helpers shared by all dither families (vectorised NumPy).

Error diffusion uses its own Numba loop (engine/dither/_ed_core.py) with the
same rules, so every family picks colors the same way.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from .space import luma, srgb_to_oklab


def sort_by_lightness(pal: np.ndarray) -> np.ndarray:
    """Palette sorted dark -> light by Oklab L (stable)."""
    L = srgb_to_oklab(pal)[:, 0]
    return pal[np.argsort(L, kind="stable")]


def _nearest_brute(flat: np.ndarray, pal: np.ndarray, metric: str,
                   chunk: int = 1 << 16) -> np.ndarray:
    target = srgb_to_oklab(pal) if metric == "oklab" else pal.astype(np.float32)
    out = np.empty(len(flat), dtype=np.int32)
    for s in range(0, len(flat), chunk):
        block = flat[s:s + chunk]
        if metric == "oklab":
            block = srgb_to_oklab(block)
        d = ((block[:, None, :] - target[None, :, :]) ** 2).sum(2)
        out[s:s + chunk] = d.argmin(1)
    return out


LUT_SIZE = 64
_LUTS: "OrderedDict[tuple, np.ndarray]" = OrderedDict()


def _lut(pal: np.ndarray, metric: str) -> np.ndarray:
    """64^3 table: quantised RGB -> nearest palette index (built once per palette)."""
    key = (pal.astype(np.float32).tobytes(), metric)
    lut = _LUTS.get(key)
    if lut is None:
        g = np.linspace(0.0, 1.0, LUT_SIZE, dtype=np.float32)
        grid = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        lut = _nearest_brute(grid, pal, metric).astype(np.uint16).reshape((LUT_SIZE,) * 3)
        _LUTS[key] = lut
        while len(_LUTS) > 16:
            _LUTS.popitem(last=False)
    else:
        _LUTS.move_to_end(key)
    return lut


def nearest_index(img: np.ndarray, pal: np.ndarray, metric: str = "oklab") -> np.ndarray:
    """Index of the nearest palette color for each pixel (HxW int32).

    Large images use a 64-level-per-channel lookup table (exact palette colors
    out, decisions rounded to 1/63); small ones are matched exactly."""
    h, w = img.shape[:2]
    flat = np.clip(img.reshape(-1, 3), 0.0, 1.0)
    if len(flat) < 50_000:
        return _nearest_brute(flat, pal, metric).reshape(h, w)
    lut = _lut(pal, metric)
    q = np.rint(flat * (LUT_SIZE - 1)).astype(np.intp)
    return lut[q[:, 0], q[:, 1], q[:, 2]].astype(np.int32).reshape(h, w)


def ramp_value(img: np.ndarray) -> np.ndarray:
    """Tone used when a palette acts as a dark->light ramp (brightness order)."""
    return np.clip(luma(img), 0.0, 1.0)
