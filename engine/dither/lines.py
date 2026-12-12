"""Lines family: Line Screen, Crosshatch, Streak Diffusion, Wavy Lines,
Diagonal Streak, Rings, Spiral, Sunburst and Wave Scanlines.

Most are threshold maps whose lines thicken with darkness (so they work with
every Color mode). Streak Diffusion and Diagonal Streak are directional error
diffusion. Wave Scanlines is the port of the legacy `wave_x`/`wave_y` styles:
the picture is darkened by a bent stripe pattern, then dithered with grain. Counts (lines, rings, rays) are relative to the picture size, so the
look does not change with resolution.
"""
from __future__ import annotations

import numpy as np

from engine.core import Choice, Float, Int, effect

from ._threshold import apply_map
from .common import COLOR_PARAMS, ED_PARAMS, details, pct, run_dither, tone
from .grain import diffuse, taps
from .patterns import _line_dist


def _grid(work):
    h, w = work.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return yy + 0.5, xx + 0.5, h, w


def _centre(p, h, w):
    return p["center_y"] / 100.0 * h, p["center_x"] / 100.0 * w


def _phase(p, ctx=None):
    """Pattern shift in line periods: a quarter step for Flow, plus one whole
    period per animation loop (ctx.t 0-1), so loops are seamless."""
    sign = {"off": 0.0, "forward": 1.0, "reverse": -1.0}[p.get("flow", "off")]
    t = getattr(ctx, "t", 0.0) if ctx is not None else 0.0
    return sign * (0.25 + t)


FLOW = Choice("flow", ["off", "forward", "reverse"], "off", label="Flow",
              labels={"off": "Off", "forward": "Forward", "reverse": "Reverse"},
              help="Shifts the pattern a quarter step (animation moves it continuously).")


def _centre_params():
    return [pct("center_x", 50, "Center X"), pct("center_y", 50, "Center Y")]


# -- Line Screen ------------------------------------------------------------------
DIRS4 = {"horizontal": "Horizontal", "vertical": "Vertical", "diag_up": "Diagonal up",
         "diag_down": "Diagonal down"}


@effect(id="dither.line_screen", label="Line Screen", category="Lines & modulation", stage="dither", order=1,
        summary="Parallel lines that thicken with darkness", time_budget_s=0.5)
class LineScreen:
    """An engraving-style line screen: one line per step, as thick as the tone."""

    params = [Choice("direction", list(DIRS4), "horizontal", label="Direction", labels=DIRS4),
              Int("spacing", 2, 8, 4, label="Line spacing"),
              Int("pattern_size", 1, 12, 1, unit="×", label="Pattern size"),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        c = {"horizontal": yy, "vertical": xx, "diag_up": (xx - yy) / np.sqrt(2),
             "diag_down": (xx + yy) / np.sqrt(2)}[p["direction"]]
        # a quarter-pixel shift makes the thresholds across one line evenly
        # spread (sampling at pixel centres would give pairs of equal values)
        return apply_map(work, color, _line_dist(c + 0.25, p["spacing"] * p["pattern_size"]))


# -- Crosshatch -------------------------------------------------------------------
@effect(id="dither.crosshatch", label="Crosshatch", category="Lines & modulation", stage="dither", order=2,
        summary="Pen-and-ink hatching, more layers in shadows", time_budget_s=0.5)
class Crosshatch:
    """Hatching: each darker tone adds another layer of lines."""

    params = [Choice("style", ["diagonal", "square", "layered"], "diagonal", label="Style",
                     labels={"diagonal": "Diagonal", "square": "Square", "layered": "Layered"}),
              Int("spacing", 3, 12, 5, label="Line spacing"),
              Int("weight", 1, 4, 1, label="Line weight"),
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        s, wt = float(p["spacing"]), float(p["weight"])
        sets = {"diagonal": [xx + yy, xx - yy], "square": [yy, xx],
                "layered": [xx + yy, xx - yy, yy, xx]}[p["style"]]
        n = len(sets)
        # layer k starts at tone L_k (lighter tones first) with a line of the set
        # weight; as the tone darkens the line widens until it fills its gap.
        best = np.zeros((h, w), np.float32)       # highest tone at which a pixel turns ink
        for k, coord in enumerate(sets):
            per = s * (np.sqrt(2) if p["style"] != "square" and k < 2 else 1.0)
            d = _line_dist(coord, per)             # 0 on the line .. 1 mid-gap
            dw = min(0.95, (wt / 2.0 + 0.25) / (per / 2.0))
            lk = 0.85 - 0.6 * k / max(1, n - 1) if n > 1 else 0.7
            grow = np.clip((d - dw) / (1.0 - dw), 0.0, 1.0)
            best = np.maximum(best, np.where(d <= dw, lk, lk * 0.55 * (1.0 - grow)))
        m = 1.0 - best
        return apply_map(work, color, m)


# -- Streak Diffusion ------------------------------------------------------------------
@effect(id="dither.streaks", label="Streak Diffusion", category="Lines & modulation", stage="dither",
        order=3, summary="Error pushed one way: scanline or rain streaks", time_budget_s=1.5)
class Streaks:
    """Error diffusion that only travels in one direction, so the grain lines up
    into streaks. Horizontal error makes vertical stripes in flat tones, vertical
    error makes horizontal ones; Woven alternates both in blocks."""

    params = [Choice("direction", ["horizontal", "vertical", "woven"], "horizontal",
                     label="Direction", labels={"horizontal": "Horizontal", "vertical": "Vertical",
                                                "woven": "Woven"}),
              Int("dash", 1, 4, 1, label="Dash length", help="How far each error reaches."),
              *ED_PARAMS[:2],
              Int("bleed", 0, 25, 0, unit="%", label="Bleed",
                  help="Share of the error that leaks across the streaks."),
              pct("sway", 0, "Sway", help="Lets streaks wander diagonally at random."),
              *ED_PARAMS[3:], *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core, bias_in_core=True)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        g = int(p["grain_size"])
        n = int(p["dash"])
        b = p["bleed"] / 100.0

        def line(dx, dy):
            k = [(dx * i * g, dy * i * g, (1 - b) / n) for i in range(1, n + 1)]
            return k + [(dy * g, dx * g, b)] if b > 0 else k

        kernels = [line(1, 0), line(0, 1), [(1, 1, 1.0)], [(-1, 1, 1.0)]]
        sel = np.zeros((h, w), np.int8)
        if p["direction"] == "vertical":
            sel[:] = 1
        elif p["direction"] == "woven":
            yy, xx = np.mgrid[0:h, 0:w]
            sel = (((yy // 8) + (xx // 8)) % 2).astype(np.int8)
        if p["sway"] > 0:
            rng = ctx.rng("sway")
            r = rng.random((h, w))
            q = p["sway"] / 200.0
            sel = np.where(r < q, 2, np.where(r < 2 * q, 3, sel)).astype(np.int8)
        return diffuse(work, color, p, kernels, sel=sel)


# -- Wavy Lines -------------------------------------------------------------------------
@effect(id="dither.wavy_lines", label="Wavy Lines", category="Lines & modulation", stage="dither", order=4,
        summary="Rippling lines, thick in shadows, thin in highlights", time_budget_s=0.5)
class WavyLines:
    """A line screen bent into waves: lines thicken with darkness."""

    params = [Int("lines", 4, 200, 40, label="Lines", help="Lines across the picture."),
              Int("angle", -90, 90, 0, unit="°", label="Angle"),
              Int("height", 0, 400, 35, unit="%", label="Wave height",
                  help="Wave height as a share of the line spacing."),
              Int("waves", 1, 40, 6, label="Waves", help="Wave cycles across the picture."),
              FLOW, *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        a = np.deg2rad(p["angle"])
        u = yy * np.cos(a) - xx * np.sin(a)          # across the lines
        v = yy * np.sin(a) + xx * np.cos(a)          # along the lines
        size = abs(h * np.cos(a)) + abs(w * np.sin(a))
        length = abs(w * np.cos(a)) + abs(h * np.sin(a))
        period = max(2.0, size / p["lines"])
        amp = p["height"] / 100.0 * period
        u = u + amp * np.sin(2 * np.pi * (p["waves"] * v / length + _phase(p, ctx)))
        return apply_map(work, color, _line_dist(u, period))


# -- Diagonal Streak ---------------------------------------------------------------------
@effect(id="dither.diagonal_streak", label="Diagonal Streak", category="Lines & modulation", stage="dither",
        order=5, summary="Hard contrast with slanted streaks", time_budget_s=1.5)
class DiagonalStreak:
    """Error diffusion that only travels diagonally."""

    params = [Choice("direction", ["down_left", "down_right"], "down_right", label="Direction",
                     labels={"down_left": "Down-left", "down_right": "Down-right"}),
              *ED_PARAMS[:2], *ED_PARAMS[3:], *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core, bias_in_core=True)

    @staticmethod
    def _core(work, color, p, ctx):
        g = int(p["grain_size"])
        dx = 1 if p["direction"] == "down_right" else -1
        k = [(dx * g, g, 0.75), (dx * 2 * g, 2 * g, 0.25)]
        return diffuse(work, color, dict(p, scan="raster"), [k])


# -- Rings / Spiral / Sunburst -------------------------------------------------------------
@effect(id="dither.rings", label="Rings", category="Lines & modulation", stage="dither", order=6,
        summary="Circles around a point, like ripples or a target", time_budget_s=0.5)
class Rings:
    params = [Int("rings", 4, 200, 40, label="Rings"), *_centre_params(), FLOW,
              *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        cy, cx = _centre(p, h, w)
        r = np.hypot(yy - cy, xx - cx)
        period = max(2.0, np.hypot(h, w) / 2.0 / p["rings"])
        return apply_map(work, color, _line_dist(r + _phase(p, ctx) * period, period))


@effect(id="dither.spiral", label="Spiral", category="Lines & modulation", stage="dither", order=7,
        summary="Lines winding out from a point", time_budget_s=0.5)
class Spiral:
    params = [Int("turns", 4, 200, 40, label="Turns"),
              Int("arms", -8, 8, 4, label="Arms", help="Number of spiral arms (− winds the other way)."),
              *_centre_params(), FLOW, *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        cy, cx = _centre(p, h, w)
        r = np.hypot(yy - cy, xx - cx)
        th = np.arctan2(yy - cy, xx - cx) / (2 * np.pi)
        period = max(2.0, np.hypot(h, w) / 2.0 / p["turns"])
        return apply_map(work, color, _line_dist(r / period - p["arms"] * th + _phase(p, ctx), 1.0))


@effect(id="dither.sunburst", label="Sunburst", category="Lines & modulation", stage="dither", order=8,
        summary="Rays fanning out from a point", time_budget_s=0.5)
class Sunburst:
    params = [Int("rays", 16, 360, 96, label="Rays"), Int("angle", -180, 180, 0, unit="°",
                                                          label="Angle"),
              *_centre_params(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        yy, xx, h, w = _grid(work)
        cy, cx = _centre(p, h, w)
        th = (np.arctan2(yy - cy, xx - cx) / (2 * np.pi) + p["angle"] / 360.0) * p["rays"]
        return apply_map(work, color, _line_dist(th, 1.0))


# -- Wave Scanlines (legacy wave_x / wave_y) ------------------------------------------------
def band_target(t: np.ndarray, bands: int) -> np.ndarray:
    """The nearest of `bands` evenly spaced tones (0 and 1 included)."""
    n = max(2, int(bands)) - 1
    return np.round(np.clip(t, 0.0, 1.0) * n) / n


def wave_field(t: np.ndarray, axis: str, spacing: float, waves: float, amp: float,
               bands: int, darkness: float, phase: float = 0.0,
               style: str = "darken") -> np.ndarray:
    """The legacy wave styles without their grain ("darken" is the same math).

    `t` is HxW or HxWx3 in 0-1. Lines run along `axis` every `spacing` pixels;
    `waves` cycles of a sine bend them by `amp` radians of phase. Tones are
    first pulled a quarter of the way toward the nearest of `bands` tones.
    "darken": the stripe pattern darkens the picture by up to `darkness`, so
    shadows go solid. "mix": the stripes are mixed in by `darkness`, so light
    lines also cross the shadows (dark lines on light, light lines on dark)."""
    h, w = t.shape[:2]
    y = np.arange(h, dtype=np.float32).reshape(-1, 1)
    x = np.arange(w, dtype=np.float32).reshape(1, -1)
    across, along, length = (y, x, w) if axis == "horizontal" else (x, y, h)
    spacing = max(float(spacing), 1.0)
    base = across / spacing * (2.0 * np.pi) + phase * 2.0 * np.pi
    wave = np.sin(base + np.sin(along * (waves * 2.0 * np.pi / max(length, 1))) * amp)
    wave = ((wave + 1.0) * 0.5).astype(np.float32)
    if t.ndim == 3:
        wave = wave[..., None]
    quant = t + (band_target(t, bands) - t) * 0.25
    if style == "mix":
        out = quant * (1.0 - darkness) + wave * darkness
    else:
        out = quant * (1.0 - darkness * (1.0 - wave))
    return np.clip(out, 0.0, 1.0).astype(np.float32)


@effect(id="dither.wave_lines", label="Wave Scanlines", category="Lines & modulation", stage="dither",
        order=9, summary="Scanlines bent by a wave that darken the picture",
        time_budget_s=0.8)
class WaveScanlines:
    """Scanlines that ripple across the picture, finished with a fine grain:
    thin dark lines in the light areas, thin light lines in the shadows (the
    1-bit wavy-scanline portrait look). "Darken" keeps the original wave
    styles' look, where shadows swallow the lines."""

    params = [Choice("direction", ["horizontal", "vertical"], "horizontal", label="Lines",
                     labels={"horizontal": "Horizontal", "vertical": "Vertical"}),
              Choice("style", ["mix", "darken"], "mix", label="Style",
                     labels={"mix": "Mix (lines in every tone)",
                             "darken": "Darken (shadows go solid)"},
                     help="Mix: dark lines on light areas and light lines on dark ones. "
                          "Darken: the lines only darken, as in the original wave styles."),
              Float("spacing", 2, 60, 6, step=0.5, pixel_unit=True, label="Line spacing",
                    help="Distance between lines in image pixels."),
              Float("waves", 0, 60, 20, step=0.5, label="Waves",
                    help="Wave cycles across the picture (0 = straight lines)."),
              Int("height", 0, 400, 35, unit="%", label="Wave height",
                  help="How far the lines bend, as a share of the line spacing."),
              pct("darkness", 60, "Line strength", help="How strongly the lines show."),
              Int("bands", 2, 8, 2, label="Tone bands",
                  help="Tones are pulled toward this many even steps before the lines "
                       "are drawn (2 = punchy, 8 = smooth)."),
              pct("grain", 100, "Grain", help="Random grain where tones fall between steps."),
              FLOW, *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        spacing = p["spacing"] * p["_work_scale"]
        amp = p["height"] / 100.0 * 2.0 * np.pi
        out = wave_field(work, p["direction"], spacing, p["waves"], amp, p["bands"],
                         p["darkness"] / 100.0, _phase(p, ctx), p["style"])
        t = tone(out)
        step = 1.0 / (max(2, p["bands"]) - 1)
        dist = np.clip(np.abs(t - band_target(t, p["bands"])) / step, 0.0, 1.0)
        noise = ctx.rng("wave").random((h, w), dtype=np.float32) - 0.5
        m = 0.5 + noise * (p["grain"] / 100.0) * dist ** 1.2
        return apply_map(out, color, m)
