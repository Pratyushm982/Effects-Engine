"""Ordered & threshold family (Tile Pattern and Pattern sit in Pattern): Bayer, 4-Shade Handheld, Attribute Cells, Threshold,
Posterize and Tile Pattern."""
from __future__ import annotations

from functools import lru_cache

import numba as nb
import numpy as np

from engine.color.palettes import to_array
from engine.color.space import srgb_to_oklab
from engine.core import Bool, Choice, Int, effect

from ._threshold import apply_map, pattern_strength, rank_normalize, strength_map, tile
from .common import COLOR_PARAMS, details, emphasize, pct, run_dither, tone
from .ordered import bayer
from .patterns import PATTERNS, _line_dist, pattern_map, pattern_tile


def _fixed_columns(default=128, lo=16, hi=512):
    return Int("columns", lo, hi, default, label="Columns",
               help="Picture width in pixels before it is enlarged back (like a low-res screen).")


def _ramp_n(color, n: int) -> np.ndarray:
    """n colors evenly spread along the output ramp (dark -> light)."""
    r = color.ramp()
    t = np.linspace(0, len(r) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(r) - 1)
    f = (t - i0)[:, None]
    return (r[i0] * (1 - f) + r[i1] * f).astype(np.float32)


# -- Bayer ------------------------------------------------------------------------
@effect(id="dither.bayer", label="Bayer", category="Ordered & threshold", stage="dither", order=1,
        summary="The classic ordered pixel grid", time_budget_s=0.5)
class Bayer:
    """Ordered dithering with a Bayer matrix: the regular cross-hatch of old screens."""

    params = [Choice("matrix", ["2", "4", "8", "16"], "4", label="Matrix size",
                     labels={"2": "2×2", "4": "4×4", "8": "8×8", "16": "16×16"}),
              Int("pattern_size", 1, 12, 1, unit="×", label="Pattern size",
                  help="Enlarges each cell of the matrix."),
              Bool("phase", False, label="Bayer phase",
                   help="Shifts every other row of tiles by half a tile."),
              *pattern_strength(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        m = bayer(int(p["matrix"]))
        k = int(p["pattern_size"])
        if k > 1:
            m = np.kron(m, np.ones((k, k), np.float32))
        if p["phase"]:
            n = m.shape[0]
            m = np.vstack([m, np.roll(m, n // 2, axis=1)])
        return apply_map(work, color, tile(m, h, w), strength_map(work, p))


# -- 4-Shade Handheld -------------------------------------------------------------------
@effect(id="dither.handheld", label="4-Shade Handheld", category="Ordered & threshold", stage="dither",
        order=2, summary="Low-res 4-shade photo like an old handheld camera", time_budget_s=0.5)
class Handheld:
    """A tiny 4-shade photo: exposure and contrast, edge boost, a 4×4 ordered
    dither and four shades from the Color group (gray by default)."""

    params = [Choice("light_level", ["bright", "dim"], "bright", label="Light level",
                     labels={"bright": "Bright", "dim": "Dim"}),
              Int("contrast", 1, 16, 5, label="Camera contrast"),
              Int("exposure", -32, 32, 0, label="Exposure"),
              Int("edge_boost", 0, 8, 1, unit="×", label="Edge boost"),
              Int("threshold_bias", -128, 128, 0, label="Threshold bias"),
              _fixed_columns(128), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, dict(p, by_columns=True), ctx, self._core, bias_in_core=True)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        if p["light_level"] == "dim":
            t = t ** 1.35
        t = t + p["exposure"] / 64.0
        t = (t - 0.5) * (0.5 + 0.1 * p["contrast"]) + 0.5 + p["threshold_bias"] / 255.0
        t = emphasize(np.repeat(t[..., None], 3, 2), min(1.0, p["edge_boost"] / 4.0))[..., 0]
        h, w = t.shape
        q = np.floor(np.clip(t, 0, 1) * 3 + tile(bayer(4), h, w))
        return _ramp_n(color, 4)[np.clip(q, 0, 3).astype(np.intp)]


# -- Attribute Cells ------------------------------------------------------------------
MACHINES = {
    "zx": (["#000000", "#0000d7", "#d70000", "#d700d7", "#00d700", "#00d7d7", "#d7d700",
            "#d7d7d7", "#000000", "#0000ff", "#ff0000", "#ff00ff", "#00ff00", "#00ffff",
            "#ffff00", "#ffffff"], [0] * 8 + [1] * 8),
    "msx": (["#000000", "#3eb849", "#74d07d", "#5955e0", "#8076f1", "#b95e51", "#65dbef",
             "#db6559", "#ff897d", "#ccc35e", "#ded087", "#3aa241", "#b766b5", "#cccccc",
             "#ffffff"], [0] * 15),
    "c64": (["#000000", "#ffffff", "#68372b", "#70a4b2", "#6f3d86", "#588d43", "#352879",
             "#b8c76f", "#6f4f25", "#433900", "#9a6759", "#444444", "#6c6c6c", "#9ad284",
             "#6c5eb5", "#959595"], [0] * 16),
}


@nb.njit(cache=True, nogil=True)
def _cells(lab, pal_lab, groups, allowed, cw, ch, thr, flat):
    """Pick the best two colors (same group) per cw x ch cell; returns indices."""
    h, w, _ = lab.shape
    k = pal_lab.shape[0]
    out = np.zeros((h, w), np.int32)
    for cy in range(0, h, ch):
        for cx in range(0, w, cw):
            y1 = min(h, cy + ch)
            x1 = min(w, cx + cw)
            n = (y1 - cy) * (x1 - cx)
            m0 = 0.0
            m1 = 0.0
            m2 = 0.0
            for y in range(cy, y1):
                for x in range(cx, x1):
                    m0 += lab[y, x, 0]
                    m1 += lab[y, x, 1]
                    m2 += lab[y, x, 2]
            m0 /= n
            m1 /= n
            m2 /= n
            var = 0.0
            for y in range(cy, y1):
                for x in range(cx, x1):
                    var += (lab[y, x, 0] - m0) ** 2 + (lab[y, x, 1] - m1) ** 2 + \
                        (lab[y, x, 2] - m2) ** 2
            var /= n
            best_e = 1e30
            bi = 0
            bj = 0
            if var < flat:
                for i in range(k):
                    if not allowed[groups[i]]:
                        continue
                    d = (pal_lab[i, 0] - m0) ** 2 + (pal_lab[i, 1] - m1) ** 2 + \
                        (pal_lab[i, 2] - m2) ** 2
                    if d < best_e:
                        best_e = d
                        bi = i
                        bj = i
            else:
                for i in range(k):
                    if not allowed[groups[i]]:
                        continue
                    for j in range(i, k):
                        if groups[j] != groups[i]:
                            continue
                        dx0 = pal_lab[j, 0] - pal_lab[i, 0]
                        dx1 = pal_lab[j, 1] - pal_lab[i, 1]
                        dx2 = pal_lab[j, 2] - pal_lab[i, 2]
                        ll = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + 1e-9
                        e = 0.0
                        for y in range(cy, y1):
                            for x in range(cx, x1):
                                t = ((lab[y, x, 0] - pal_lab[i, 0]) * dx0 +
                                     (lab[y, x, 1] - pal_lab[i, 1]) * dx1 +
                                     (lab[y, x, 2] - pal_lab[i, 2]) * dx2) / ll
                                c = j if t > thr[y, x] else i
                                e += (lab[y, x, 0] - pal_lab[c, 0]) ** 2 + \
                                    (lab[y, x, 1] - pal_lab[c, 1]) ** 2 + \
                                    (lab[y, x, 2] - pal_lab[c, 2]) ** 2
                            if e >= best_e:
                                break
                        if e < best_e:
                            best_e = e
                            bi = i
                            bj = j
            dx0 = pal_lab[bj, 0] - pal_lab[bi, 0]
            dx1 = pal_lab[bj, 1] - pal_lab[bi, 1]
            dx2 = pal_lab[bj, 2] - pal_lab[bi, 2]
            ll = dx0 * dx0 + dx1 * dx1 + dx2 * dx2 + 1e-9
            for y in range(cy, y1):
                for x in range(cx, x1):
                    t = ((lab[y, x, 0] - pal_lab[bi, 0]) * dx0 +
                         (lab[y, x, 1] - pal_lab[bi, 1]) * dx1 +
                         (lab[y, x, 2] - pal_lab[bi, 2]) * dx2) / ll
                    out[y, x] = bj if t > thr[y, x] else bi
    return out


@effect(id="dither.attribute_cells", label="Attribute Cells", category="Ordered & threshold",
        stage="dither", order=3, summary="8-bit computer look: two colors per cell",
        time_budget_s=1.0)
class AttributeCells:
    """Each 8-pixel-wide cell may use only two colors of a fixed home-computer
    style palette, like 1980s attribute-based graphics (colour clash and all)."""

    params = [Choice("machine", ["zx", "msx", "c64", "custom"], "zx", label="Machine",
                     labels={"zx": "ZX-style", "msx": "MSX-style", "c64": "C64-style hires",
                             "custom": "Color group palette"}),
              Choice("cell", ["8", "4", "2", "1"], "8", label="Cell size",
                     labels={"8": "8×8", "4": "8×4", "2": "8×2", "1": "8×1"}),
              Choice("color_range", ["both", "darker", "brighter"], "both", label="Color range",
                     labels={"both": "Both", "darker": "Darker", "brighter": "Brighter"},
                     show_if={"machine": ["zx"]},
                     help="Which brightness set a cell may use (cells never mix the two)."),
              Choice("pattern", ["none", "2", "4", "8"], "4", label="Dither",
                     labels={"none": "None", "2": "2×2", "4": "4×4", "8": "8×8"}),
              pct("flat", 25, "Flat areas", help="Cells this even use one solid color."),
              Int("threshold_bias", -128, 128, 0, label="Threshold bias"),
              _fixed_columns(128), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, dict(p, by_columns=True), ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        if p["machine"] == "custom":
            pal = color.ramp() if color.kind != "nearest" else color.palette
            groups = np.zeros(len(pal), np.int64)
        else:
            cols, g = MACHINES[p["machine"]]
            pal, groups = to_array(cols), np.array(g, np.int64)
        allowed = np.ones(2, np.bool_)
        if p["machine"] == "zx" and p["color_range"] != "both":
            allowed[:] = False
            allowed[0 if p["color_range"] == "darker" else 1] = True
        thr = (tile(bayer(int(p["pattern"])), h, w) if p["pattern"] != "none"
               else np.full((h, w), 0.5, np.float32)).astype(np.float64)
        flat = (p["flat"] / 100.0) ** 2 * 0.02
        idx = _cells(srgb_to_oklab(np.clip(work, 0, 1)).astype(np.float64),
                     srgb_to_oklab(pal).astype(np.float64), groups, allowed, 8, int(p["cell"]),
                     thr, flat)
        return pal[idx]


# -- Threshold / Posterize ---------------------------------------------------------
@effect(id="dither.threshold", label="Threshold", category="Ordered & threshold", stage="dither",
        order=4, summary="Hard cut to the nearest color, no texture", time_budget_s=0.4)
class Threshold:
    """Every pixel takes the nearest output color past a threshold level."""

    params = [Int("level", 0, 255, 128, label="Threshold level",
                  help="Tone where dark turns to light."), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        shifted = work + np.float32((128 - p["level"]) / 255.0)
        return apply_map(shifted, color, np.full(work.shape[:2], 0.5, np.float32))


@effect(id="dither.posterize", label="Posterize", category="Ordered & threshold", stage="dither",
        order=5, summary="A few flat tones, no texture", time_budget_s=0.4)
class Posterize:
    """Flat bands of color with no dither texture."""

    params = [Int("tones", 2, 16, 4, label="Tones", show_if={"color_mode": ["grayscale"]},
                  help="How many flat tones between ink and paper."),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        if color.kind == "ramp" and p["color_mode"] == "grayscale":
            pal = _ramp_n(color, int(p["tones"]))
            q = np.clip(np.floor(tone(work) * len(pal)), 0, len(pal) - 1).astype(np.intp)
            return pal[q]
        return apply_map(work, color, np.full(work.shape[:2], 0.5, np.float32))


# -- Tile Pattern -----------------------------------------------------------------
@lru_cache(maxsize=16)
def tile_map(name: str) -> np.ndarray:
    if name == "classic":
        return bayer(2)
    if name == "spiral":
        n = 6
        order = np.zeros((n, n))
        y, x, dy, dx = n // 2, n // 2 - 1, 0, 1
        seen = set()
        steps = 1
        k = 0
        while len(seen) < n * n:
            for _ in range(2):
                for _ in range(steps):
                    if 0 <= y < n and 0 <= x < n and (y, x) not in seen:
                        order[y, x] = k
                        seen.add((y, x))
                        k += 1
                    y, x = y + dy, x + dx
                dy, dx = dx, -dy
            steps += 1
        return rank_normalize(order)
    if name == "weave":
        yy, xx = np.mgrid[0:8, 0:8] + 0.5
        quad = ((yy // 4) + (xx // 4)) % 2
        d = np.where(quad == 0, _line_dist(yy, 2), _line_dist(xx, 2))
        return rank_normalize(d + 0.01 * np.where(quad == 0, xx, yy))
    if name == "brick":
        return rank_normalize(pattern_tile("bricks", 4))
    if name == "fishnet":
        yy, xx = np.mgrid[0:8, 0:8] + 0.5
        return rank_normalize(np.minimum(_line_dist(xx + yy, 8), _line_dist(xx - yy, 8)))
    if name == "grid":
        return rank_normalize(pattern_tile("grid", 4))
    raise KeyError(name)


TILES = {"classic": "Classic 2×2", "spiral": "Spiral", "weave": "Weave", "brick": "Brick",
         "fishnet": "Fishnet", "grid": "Grid", "mixed": "Mixed motifs"}


@effect(id="dither.tile_pattern", label="Tile Pattern", category="Pattern", stage="dither",
        order=6, summary="Small motifs fill each tone", time_budget_s=0.5)
class TilePattern:
    """Tones are drawn with small repeating motifs (spirals, weave, bricks …)."""

    params = [Choice("tile", list(TILES), "classic", label="Tile", labels=TILES),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        if p["tile"] != "mixed":
            return apply_map(work, color, tile(tile_map(p["tile"]), h, w))
        names = ["spiral", "weave", "brick", "fishnet", "grid"]
        maps = [tile(tile_map(n), h, w) for n in names]
        by, bx = np.mgrid[0:h, 0:w] // 24
        rng = ctx.rng("motifs")
        lut = rng.integers(0, len(names), (by.max() + 1, bx.max() + 1))
        which = lut[by, bx]
        m = np.choose(which, maps)
        return apply_map(work, color, m.astype(np.float32))


# -- Pattern -------------------------------------------------------------------------
@effect(id="dither.pattern", label="Pattern", category="Pattern", stage="dither",
        order=7, more=True, summary="Graphic patterns: checkers, grid, hatching, dots",
        time_budget_s=0.6, scale_tolerance=0.1)
class PatternDither:
    """Graphic patterns that thicken in the shadows."""

    params = [Choice("pattern", list(PATTERNS), "crosshatch", label="Pattern", labels=PATTERNS),
              Int("size", 2, 64, 8, pixel_unit=True, label="Pattern size",
                  help="Pattern cell size in image pixels."),
              *pattern_strength(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        # the size is in image pixels; the work image may be shrunk by Scale / columns
        size = max(2, int(round(p["size"] * p["_work_scale"])))
        return apply_map(work, color, tile(pattern_map(p["pattern"], size), h, w),
                         strength_map(work, p))
