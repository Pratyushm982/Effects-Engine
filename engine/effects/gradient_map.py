"""Tone → color effects: Gradient Map, Duotone / Tritone, Palette Map and
Posterize (the "Color" category).

Gradient Map: any number of stops (positions 0-1, with midpoints), from the
gradient library or custom, mixed in Oklab, linear RGB or sRGB. A pixel's tone
is measured in the same space the gradient is mixed in (Oklab lightness, linear
luminance or sRGB luma), so a black → white gradient leaves grays unchanged in
every space (D36). Replaces the legacy Gradient Map+ (positions 0-10, at most 5
stops, BGR colors).

Palette Map is the port of the legacy Solid Palette Map+: tone bands → palette
colors, without dithering.
"""
from __future__ import annotations

import numba as nb
import numpy as np

from engine.color.gradients import get_gradient, lut
from engine.color.palettes import get_palette, to_array
from engine.color.quantize import nearest_index, sort_by_lightness
from engine.core import Bool, Choice, Color, Int, effect
from engine.core.image import luminance
from engine.core.params import Gradient, Palette
from engine.dither.common import gradient_choice, palette_choice

CATEGORY = "Color"
G = "Colors"
LUT_SIZE = 4096
SPACES = {"oklab": "Perceptual (Oklab)", "linear": "Linear RGB", "srgb": "Classic (sRGB)"}
DEFAULT_GRADIENT = "sunset_strip"

_SPACE_CODE = {"oklab": 0, "linear": 1, "srgb": 2}
_M1_INV = np.linalg.inv(np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                                  [0.2119034982, 0.6806995451, 0.1073969566],
                                  [0.0883024619, 0.2817188376, 0.6299787005]]))
_OPTS = dict(cache=True, nogil=True, parallel=True)


@nb.njit(inline="always")
def _lin(c):
    c = min(1.0, max(0.0, c))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


@nb.njit(inline="always")
def _enc(c):
    c = min(1.0, max(0.0, c))
    return c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1.0 / 2.4) - 0.055


@nb.njit(inline="always")
def _lms_cbrt(r, g, b):
    """Linear sRGB -> cube-rooted LMS (the Oklab M1 step)."""
    l_ = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_ = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_ = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    return max(l_, 0.0) ** (1.0 / 3.0), max(m_, 0.0) ** (1.0 / 3.0), max(s_, 0.0) ** (1.0 / 3.0)


@nb.njit(**_OPTS)
def _tone_kernel(img, space, out):
    h, w = out.shape
    for y in nb.prange(h):
        for x in range(w):
            r, g, b = img[y, x, 0], img[y, x, 1], img[y, x, 2]
            if space == 2:
                t = 0.2126 * r + 0.7152 * g + 0.0722 * b
            else:
                r, g, b = _lin(r), _lin(g), _lin(b)
                if space == 1:
                    t = 0.2126 * r + 0.7152 * g + 0.0722 * b
                else:
                    l_, m_, s_ = _lms_cbrt(r, g, b)
                    t = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720406 * s_
            out[y, x] = min(1.0, max(0.0, t))


@nb.njit(**_OPTS)
def _map_kernel(t, table, reverse, out):
    h, w = t.shape
    top = table.shape[0] - 1
    for y in nb.prange(h):
        for x in range(w):
            v = t[y, x]
            if reverse:
                v = 1.0 - v
            f = v * top
            i = min(int(f), top - 1)
            f -= i
            for c in range(3):
                out[y, x, c] = table[i, c] * (1.0 - f) + table[i + 1, c] * f


@nb.njit(**_OPTS)
def _posterize_lightness(img, n, inv, out):
    """Quantise Oklab L to n steps, keeping a and b. In Oklab every cube-rooted
    LMS channel moves by exactly the change in L when a and b stay put."""
    h, w = img.shape[:2]
    for y in nb.prange(h):
        for x in range(w):
            l_, m_, s_ = _lms_cbrt(_lin(img[y, x, 0]), _lin(img[y, x, 1]), _lin(img[y, x, 2]))
            L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720406 * s_
            d = np.rint(min(1.0, max(0.0, L)) * (n - 1)) / (n - 1) - L
            l3, m3, s3 = (l_ + d) ** 3, (m_ + d) ** 3, (s_ + d) ** 3
            for c in range(3):
                out[y, x, c] = _enc(inv[c, 0] * l3 + inv[c, 1] * m3 + inv[c, 2] * s3)


def tone_in(img: np.ndarray, space: str) -> np.ndarray:
    """Tone 0-1 measured in a gradient space: Oklab lightness, linear
    luminance or sRGB luma. For grays, black → white in that space is the
    identity."""
    out = np.empty(img.shape[:2], np.float32)
    _tone_kernel(np.ascontiguousarray(img, dtype=np.float32), _SPACE_CODE[space], out)
    return out


def map_tone(t: np.ndarray, stops, space: str, reverse: bool = False) -> np.ndarray:
    """Tone (HxW, 0-1) → colors along the gradient (HxWx3 float32)."""
    out = np.empty(t.shape + (3,), np.float32)
    _map_kernel(np.ascontiguousarray(t, dtype=np.float32), lut(stops, LUT_SIZE, space),
                bool(reverse), out)
    return out


def _space_param():
    return Choice("space", list(SPACES), "oklab", labels=SPACES, label="Mix colors in",
                  help="Perceptual: smooth, even steps. Linear RGB: like mixing light. "
                       "Classic: like most image editors.")


# -- Gradient Map ----------------------------------------------------------------------
@effect(id="color.gradient_map", label="Gradient Map", category=CATEGORY, order=1,
        summary="Recolor the picture along a gradient, dark to light", time_budget_s=1.0,
        scale_tolerance=0.02)
class GradientMap:
    """Every pixel's tone picks a color along the gradient: dark tones take the
    left end, light tones the right end."""

    params = [gradient_choice(DEFAULT_GRADIENT, group=G, show_if={}),
              Gradient("stops", get_gradient(DEFAULT_GRADIENT), group=G,
                       label="Stops and midpoints", custom_of="gradient",
                       help="Drag the stops below the bar to move colors, and the dots above "
                            "it to change how much room each color gets."),
              _space_param(),
              Bool("reverse", False, label="Reverse", help="Light tones take the left end.")]

    def apply(self, img, p, ctx):
        return map_tone(tone_in(img, p["space"]), p["stops"], p["space"], p["reverse"])


# -- Duotone / Tritone ------------------------------------------------------------------
@effect(id="color.duotone", label="Duotone", category=CATEGORY, order=2,
        summary="Two or three colors for shadows, midtones and highlights",
        time_budget_s=1.0, scale_tolerance=0.02)
class Duotone:
    """A quick gradient map: shadows and highlights (and midtones for a
    tritone) each get a color."""

    params = [Choice("tones", ["duo", "tri"], "duo", label="Colors",
                     labels={"duo": "Duotone (2)", "tri": "Tritone (3)"}),
              Color("shadows", "#1d1a3a", group=G, label="Shadows"),
              Color("midtones", "#d1477a", group=G, label="Midtones",
                    show_if={"tones": ["tri"]}),
              Color("highlights", "#ffe3b3", group=G, label="Highlights"),
              Int("balance", 5, 95, 50, unit="%", label="Balance",
                  help="Where the colors meet. Lower gives the highlight color more room."),
              _space_param()]

    @staticmethod
    def stops(p) -> list:
        b = p["balance"] / 100.0
        if p["tones"] == "tri":
            return [[0.0, p["shadows"]], [b, p["midtones"]], [1.0, p["highlights"]]]
        return [[0.0, p["shadows"], b], [1.0, p["highlights"]]]

    def apply(self, img, p, ctx):
        return map_tone(tone_in(img, p["space"]), self.stops(p), p["space"])


# -- Palette Map ------------------------------------------------------------------------
@effect(id="color.palette_map", label="Palette Map", category=CATEGORY, order=3,
        summary="Flat bands of palette colors, no dithering", time_budget_s=1.0)
class PaletteMap:
    """Splits the tones into even bands, one per palette color (no dithering),
    or snaps every pixel to its nearest palette color."""

    params = [palette_choice("ember5", group=G, show_if={}),
              Palette("colors", get_palette("ember5"), group=G, label="Colors",
                      custom_of="palette",
                      help="Click a swatch to edit it, right-click to remove it, + to add one."),
              Choice("order", ["brightness", "palette", "nearest"], "brightness", label="Mapping",
                     labels={"brightness": "By brightness", "palette": "Palette order",
                             "nearest": "Nearest color"},
                     help="By brightness: dark tones take the darkest color. Palette order: "
                          "the first color takes the darkest band. Nearest color: each pixel "
                          "keeps its closest palette color.")]

    def apply(self, img, p, ctx):
        pal = to_array(p["colors"])
        if p["order"] == "nearest":
            return pal[nearest_index(img, pal, "oklab")]
        if p["order"] == "brightness":
            pal = sort_by_lightness(pal)
        n = len(pal)
        band = np.clip((luminance(img) * n).astype(np.int32), 0, n - 1)
        return pal[band].astype(np.float32)


# -- Posterize --------------------------------------------------------------------------
@effect(id="color.posterize", label="Posterize", category=CATEGORY, order=4,
        summary="Fewer tone steps per channel or in lightness", time_budget_s=1.0)
class Posterize:
    """Cuts the picture down to a few flat tone steps."""

    params = [Choice("mode", ["channels", "lightness"], "channels", label="Mode",
                     labels={"channels": "Per channel", "lightness": "Lightness only"},
                     help="Per channel: red, green and blue each get the steps (colors shift). "
                          "Lightness only: steps in brightness, hues kept."),
              Int("levels", 2, 32, 4, label="Steps", widget="stepper")]

    def apply(self, img, p, ctx):
        n = np.float32(p["levels"] - 1)
        if p["mode"] == "channels":
            return (np.rint(np.clip(img, 0, 1) * n) / n).astype(np.float32)
        out = np.empty_like(img, dtype=np.float32)
        _posterize_lightness(np.ascontiguousarray(img, dtype=np.float32), p["levels"],
                             _M1_INV, out)
        return out
