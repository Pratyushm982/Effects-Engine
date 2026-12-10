"""Threshold-map dithering shared by ordered, noise and pattern methods (vectorised).

A threshold map M (values in [0, 1), mean 0.5) is tiled over the picture. The
output color for each pixel is picked after offsetting the pixel by (M - 0.5)
times one color step, so flat areas turn into the map's pattern and the
average tone is preserved.
"""
from __future__ import annotations

import cv2
import numpy as np

from engine.color.quantize import nearest_index

from .common import pct, tone


def rank_normalize(m: np.ndarray) -> np.ndarray:
    """Map any array to evenly spread thresholds (rank + 0.5) / N.

    Ties are broken in scan order, so equal values still give a full ramp."""
    flat = np.asarray(m, dtype=np.float64).ravel()
    order = np.argsort(flat, kind="stable")
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(flat))
    return ((ranks + 0.5) / len(flat)).reshape(np.shape(m)).astype(np.float32)


def tile(m: np.ndarray, h: int, w: int, dy: int = 0, dx: int = 0) -> np.ndarray:
    th, tw = m.shape
    if dy or dx:
        m = np.roll(m, (dy % th, dx % tw), axis=(0, 1))
    reps = (-(-h // th), -(-w // tw))
    return np.tile(m, reps)[:h, :w]


def palette_step(pal: np.ndarray) -> float:
    """Typical distance between palette colors (RGB), used to size the offset."""
    if len(pal) < 2:
        return 1.0
    d = np.sqrt(((pal[:, None, :] - pal[None, :, :]) ** 2).sum(2))
    np.fill_diagonal(d, np.inf)
    return float(np.mean(d.min(1)))


def edge_strength(img: np.ndarray) -> np.ndarray:
    """0-1 local contrast map (Sobel magnitude, softened)."""
    t = tone(img)
    gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.GaussianBlur(np.sqrt(gx * gx + gy * gy), (0, 0), 1.0)
    hi = float(np.percentile(mag, 99)) + 1e-6
    return np.clip(mag / hi, 0.0, 1.0)


def apply_map(work: np.ndarray, color, m: np.ndarray, spread=1.0) -> np.ndarray:
    """Dither `work` (HxWx3 float) with threshold map `m` (HxW) onto `color`."""
    off = (m - 0.5) * spread  # spread may be a scalar or an HxW array
    if color.kind == "ramp":
        k = color.size - 1
        q = np.floor(tone(work) * k + 0.5 + off)
        idx = np.clip(q, 0, k).astype(np.intp)
        return color.palette[idx]
    if color.kind == "levels":
        n = color.levels.reshape(1, 1, 3) - 1.0
        q = np.floor(np.clip(work, 0, 1) * n + 0.5 + off[..., None]) / n
        return np.clip(q, 0.0, 1.0).astype(np.float32)
    step = palette_step(color.palette)
    shifted = np.clip(work + (off * step)[..., None], 0.0, 1.0)
    idx = nearest_index(shifted, color.palette, color.metric)
    return color.palette[idx]


def pattern_strength() -> list:
    """Shared by the threshold-map methods: how strong the pattern is, and
    how much it backs off on edges so outlines stay crisp."""
    return [pct("strength", 100, "Pattern strength", advanced=True,
                help="0 = flat color steps, 100 = the full pattern."),
            pct("edge_modulation", 0, "Edge modulation", advanced=True,
                help="Weakens the pattern on edges so outlines stay crisp.")]


def strength_map(work, p):
    s = p["strength"] / 100.0
    if p["edge_modulation"] > 0:
        return s * (1.0 - p["edge_modulation"] / 100.0 * edge_strength(work))
    return s
