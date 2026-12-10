"""Pattern dithers: tileable threshold maps whose shapes grow with darkness.

Each map is built for one tile (vectorised) and rank-normalised, so a flat
50% gray always covers exactly half the tile. No per-pixel Python loops.
"""
from functools import lru_cache

import numpy as np

from ._threshold import rank_normalize

PATTERNS = {
    "checkers": "Checkers",
    "grid": "Grid",
    "diamonds": "Diamonds",
    "crosshatch": "Crosshatch",
    "diagonal_lines": "Diagonal lines",
    "dots": "Dots",
    "stipple": "Stipple",
    "bricks": "Bricks",
}


def _coords(n: int):
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    return yy + 0.5, xx + 0.5


def _line_dist(v, period):
    """Distance to the nearest line at multiples of `period` (0 on the line)."""
    r = np.mod(v, period)
    return np.minimum(r, period - r) / (period / 2.0)


@lru_cache(maxsize=64)
def pattern_tile(name: str, size: int) -> np.ndarray:
    """Raw (not yet normalised) map for one tile; low values turn dark first."""
    s = max(2, int(size))
    if name == "checkers":
        n = 2 * s
        yy, xx = _coords(n)
        parity = ((yy // s + xx // s) % 2)
        cy, cx = (yy // s) * s + s / 2.0, (xx // s) * s + s / 2.0
        cheb = np.maximum(np.abs(yy - cy), np.abs(xx - cx)) / (s / 2.0)
        return parity + cheb * 0.999  # one set of squares fills, then the other
    if name == "grid":
        yy, xx = _coords(s)
        return np.minimum(_line_dist(yy, s), _line_dist(xx, s))
    if name == "diamonds":
        yy, xx = _coords(s)
        c = s / 2.0
        return (np.abs(yy - c) + np.abs(xx - c)) / s
    if name == "dots":
        yy, xx = _coords(s)
        c = s / 2.0
        return np.hypot(yy - c, xx - c)
    if name == "diagonal_lines":
        yy, xx = _coords(s)
        return _line_dist(xx + yy, s)
    if name == "crosshatch":
        # engraving-style layers: first one diagonal, then the other, then horizontals
        yy, xx = _coords(s)
        d1 = _line_dist(xx + yy, s)
        d2 = _line_dist(xx - yy, s)
        d3 = _line_dist(yy, s)
        return np.minimum.reduce([d1, 1.0 + d2, 2.0 + d3])
    if name == "bricks":
        # rows of height s/2 (4 per tile), every other row shifted by half a brick
        yy, xx = _coords(2 * s)
        rh = max(1.0, s / 2.0)
        horiz = _line_dist(yy, rh)
        shift = np.where((yy // rh) % 2 == 0, 0.0, s / 2.0)
        vert = _line_dist(xx + shift, s)
        return np.minimum(horiz, vert)
    if name == "stipple":
        from .noise import blue_noise
        return blue_noise()
    raise KeyError(name)


def pattern_map(name: str, size: int) -> np.ndarray:
    if name == "stipple":
        # blue-noise dots enlarged to the chosen dot size
        tex = pattern_tile("stipple", 2)
        k = max(1, int(round(size / 4)))
        return np.kron(tex, np.ones((k, k), np.float32)) if k > 1 else tex
    return rank_normalize(pattern_tile(name, size))
