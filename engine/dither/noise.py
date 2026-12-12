"""Grain family, threshold and space-filling methods: Blue Noise, White Noise,
Dot Diffusion (class matrices) and Riemersma (error carried along a curve)."""
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.core import Choice, Int, effect

from ._sf_core import dot_diffuse, hilbert_path, riemersma
from ._threshold import apply_map, tile
from .common import COLOR_PARAMS, details, pct, run_dither, tone
from .ordered import bayer

DATA = Path(__file__).resolve().parents[1] / "data"


@lru_cache(maxsize=1)
def blue_noise() -> np.ndarray:
    """64x64 void-and-cluster texture made by tools/gen_blue_noise.py."""
    return np.load(DATA / "blue_noise_64.npy").astype(np.float32)


def interleaved_gradient(h: int, w: int, ox: float = 0.0, oy: float = 0.0) -> np.ndarray:
    """Interleaved gradient noise (Jimenez 2014): fract(52.98 * fract(0.0671 x + 0.00584 y))."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    v = 0.06711056 * (xx + ox) + 0.00583715 * (yy + oy)
    return np.mod(52.9829189 * np.mod(v, 1.0), 1.0).astype(np.float32)


# Class matrix after Knuth, "Digital halftones by dot diffusion" (ACM TOG, 1987).
KNUTH_CLASSES = np.array([
    [34, 48, 40, 32, 29, 15, 23, 31],
    [42, 58, 56, 53, 21, 5, 7, 10],
    [50, 62, 61, 45, 13, 1, 2, 18],
    [38, 46, 54, 37, 25, 17, 9, 26],
    [28, 14, 22, 30, 35, 49, 41, 33],
    [20, 4, 6, 11, 43, 59, 57, 52],
    [12, 0, 3, 19, 51, 63, 60, 44],
    [24, 16, 8, 27, 39, 47, 55, 36],
], dtype=np.int64)


def _mode_args(work, color):
    """Arguments for the Numba color chooser. A ramp runs as a 1-channel tone
    image quantised to k even levels (then mapped onto the palette)."""
    if color.kind == "ramp":
        dummy = np.zeros((1, 3), np.float32)
        return tone(work)[..., None], 2, dummy, dummy, np.array([color.size], np.float32)
    if color.kind == "levels":
        dummy = np.zeros((1, 3), np.float32)
        return work, 2, dummy, dummy, color.levels.astype(np.float32)
    mode = 1 if color.metric == "oklab" else 0
    return work, mode, color.palette.astype(np.float32), color.lab.astype(np.float32), \
        np.zeros(3, np.float32)


@lru_cache(maxsize=4)
def _curve(h: int, w: int):
    return hilbert_path(h, w)


def _finish(out, color):
    if color.kind == "ramp":
        idx = np.clip(np.rint(out[..., 0] * (color.size - 1)), 0, color.size - 1).astype(np.intp)
        return color.palette[idx]
    return out




def _classes(name: str) -> np.ndarray:
    if name == "knuth":
        return KNUTH_CLASSES
    n = {"compact": 4, "bayer8": 8, "bayer16": 16}[name]
    return np.argsort(np.argsort(bayer(n).ravel())).reshape(n, n).astype(np.int64)


def _peano_block(k: int) -> np.ndarray:
    """(N, 2) x, y of a Peano curve of order k (3^k square), start (0,0)."""
    pts = np.zeros((1, 2), np.int64)
    n = 1
    for _ in range(k):
        parts = []
        for bc in range(3):
            rows = range(3) if bc % 2 == 0 else range(2, -1, -1)
            for br in rows:
                q = pts.copy()
                if bc % 2 == 1:
                    q[:, 1] = n - 1 - q[:, 1]
                if br % 2 == 1:
                    q[:, 0] = n - 1 - q[:, 0]
                q[:, 0] += bc * n
                q[:, 1] += br * n
                parts.append(q)
        pts = np.concatenate(parts)
        n *= 3
    return pts


def _tiled_path(h, w, block: np.ndarray, n: int):
    """Cover the image with copies of a square block path, blocks in serpentine order."""
    ys, xs = [], []
    for by in range(-(-h // n)):
        cols = range(-(-w // n))
        for bx in (cols if by % 2 == 0 else reversed(list(cols))):
            x = block[:, 0] + bx * n
            y = block[:, 1] + by * n
            keep = (x < w) & (y < h)
            xs.append(x[keep])
            ys.append(y[keep])
    return np.concatenate(ys).astype(np.int32), np.concatenate(xs).astype(np.int32)


def _spiral(h, w):
    ys, xs = [], []
    top, left, bottom, right = 0, 0, h - 1, w - 1
    while top <= bottom and left <= right:
        xs.append(np.arange(left, right + 1)); ys.append(np.full(right - left + 1, top))
        if bottom > top:
            ys.append(np.arange(top + 1, bottom + 1)); xs.append(np.full(bottom - top, right))
        if bottom > top and right > left:
            xs.append(np.arange(right - 1, left - 1, -1)); ys.append(np.full(right - left, bottom))
        if right > left and bottom - top > 1:
            ys.append(np.arange(bottom - 1, top, -1)); xs.append(np.full(bottom - top - 1, left))
        top, left, bottom, right = top + 1, left + 1, bottom - 1, right - 1
    return np.concatenate(ys).astype(np.int32), np.concatenate(xs).astype(np.int32)


@lru_cache(maxsize=4)
def curve_path(name: str, h: int, w: int):
    if name == "hilbert":
        return hilbert_path(h, w)
    if name == "peano":
        return _tiled_path(h, w, _peano_block(5), 243)
    if name == "spiral":
        return _spiral(h, w)
    raise KeyError(name)


@effect(id="dither.blue_noise", label="Blue Noise", category="Noise & space-filling", stage="dither", order=3,
        summary="Even grain with no visible pattern", time_budget_s=0.6)
class BlueNoise:
    """Thresholds from a blue-noise texture: smooth, pattern-free grain."""

    params = [Int("pattern_size", 1, 12, 1, unit="×", label="Pattern size",
                  help="Enlarges the noise texture for coarser grain."),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        tex = blue_noise()
        k = int(p["pattern_size"])
        if k > 1:
            tex = np.kron(tex, np.ones((k, k), np.float32))
        dy, dx = (int(v) for v in ctx.rng("noise").integers(0, tex.shape[0], 2))
        return apply_map(work, color, tile(tex, h, w, dy, dx))


@effect(id="dither.white_noise", label="White Noise", category="Noise & space-filling", stage="dither", order=4,
        summary="Rough, random grain like film or sand", time_budget_s=0.6)
class WhiteNoise:
    """Random thresholds (seeded): rough, film-like grain."""

    params = [pct("grain", 100, "Grain amount", help="Strength of the noise. 0 = flat steps."),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        m = ctx.rng("noise").random(work.shape[:2], dtype=np.float32)
        return apply_map(work, color, m, p["grain"] / 100.0)


@effect(id="dither.interleaved_gradient", label="Interleaved Gradient", category="Noise & space-filling",
        stage="dither", order=8, more=True,
        summary="Fine diagonal noise from a formula, very even", time_budget_s=0.6)
class InterleavedGradient:
    """Thresholds from interleaved gradient noise (a short formula, Jimenez
    2014): a fine, even grain with a faint diagonal weave."""

    params = [pct("grain", 100, "Grain amount", help="Strength of the noise. 0 = flat steps."),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        ox, oy = (float(v) for v in ctx.rng("noise").integers(0, 4096, 2))
        return apply_map(work, color, interleaved_gradient(h, w, ox, oy), p["grain"] / 100.0)


@effect(id="dither.dot_diffusion", label="Dot Diffusion", category="Noise & space-filling", stage="dither",
        order=5, summary="Fine grain spread in class order", time_budget_s=1.0)
class DotDiffusion:
    """Knuth's dot diffusion: pixels are processed by class inside each tile and
    pass their error to neighbours of a higher class."""

    params = [Choice("class_matrix", ["knuth", "compact", "bayer8", "bayer16"], "knuth",
                     label="Class matrix", labels={"knuth": "Knuth 8×8", "compact": "Compact 4×4",
                                                   "bayer8": "Ordered 8×8",
                                                   "bayer16": "Ordered 16×16"},
                     help="The order in which pixels inside a tile pass on their error."),
              *details(columns=False), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        img, mode, pal, lab, levels = _mode_args(np.ascontiguousarray(work), color)
        out = dot_diffuse(np.ascontiguousarray(img, dtype=np.float32), mode, pal, lab, levels,
                          _classes(p["class_matrix"]), 1.0, 0.5)
        return _finish(out, color)


@effect(id="dither.riemersma", label="Riemersma", category="Noise & space-filling", stage="dither", order=6,
        summary="Grain that follows a winding curve", time_budget_s=1.5)
class Riemersma:
    """Error diffusion along a space-filling curve: organic, worm-free texture."""

    params = [Choice("curve", ["hilbert", "peano", "spiral"], "hilbert", label="Curve",
                     labels={"hilbert": "Hilbert", "peano": "Peano", "spiral": "Spiral"}),
              Choice("queue", ["16", "8"], "16", label="Error queue",
                     labels={"16": "Long (16)", "8": "Short (8)"},
                     help="How many pixels along the curve share each error."),
              *details(columns=False), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        img, mode, pal, lab, levels = _mode_args(np.ascontiguousarray(work), color)
        img = np.ascontiguousarray(img, dtype=np.float32)
        ys, xs = curve_path(p["curve"], *img.shape[:2])
        n = int(p["queue"])
        out = riemersma(img, ys, xs, mode, pal, lab, levels, n, float(n), 1.0)
        return _finish(out, color)
