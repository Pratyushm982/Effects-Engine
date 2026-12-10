"""Ordered threshold matrices: Bayer and clustered dot (data helpers)."""
from functools import lru_cache

import numpy as np

from ._threshold import rank_normalize


@lru_cache(maxsize=None)
def bayer(n: int) -> np.ndarray:
    """Bayer index matrix of size n (power of two), normalised to (i + 0.5) / n^2."""
    m = np.zeros((1, 1), dtype=np.int64)
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return ((m + 0.5) / m.size).astype(np.float32)


@lru_cache(maxsize=None)
def cluster_dot(n: int) -> np.ndarray:
    """Clustered-dot map: cells fill outward from the centre (round dots).

    Two half-cells are interleaved diagonally (45° screen), so the dots sit on
    a checkerboard like a classic halftone screen."""
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) + 0.5
    c = n / 2.0
    d1 = np.hypot(yy - c, xx - c)                      # dot at the cell centre
    d2 = np.minimum.reduce([np.hypot(yy - a, xx - b) for a in (0, n) for b in (0, n)])
    # cells near the centre grow first; corner dots (the interleaved screen) second
    m = np.where(d1 <= d2, d1 / c, 1.0 + d2 / c)
    return rank_normalize(m)
