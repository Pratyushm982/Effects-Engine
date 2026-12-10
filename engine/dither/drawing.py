"""Drawing family: Outline, Contour Lines, Ridgeline, Waveform and Displaced Contour.

Ridgeline is amplitude modulation (stacked lines lifted by brightness, with the
lines in front hiding the ones behind); Waveform is frequency modulation
(stripes that bunch up in the shadows). In Color mode the lines take their
color from the Color group by local tone (a gradient map on the lines), on the
darkest (or lightest) color as background.
"""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Choice, Int, effect

from .common import COLOR_PARAMS, bias_param, paint_mask, pct, run_dither, scale_param, tone

FILL = Choice("fill", ["lines", "lines_threshold"], "lines", label="Fill",
              labels={"lines": "Lines only", "lines_threshold": "Lines + threshold"})
BACKGROUND = Choice("background", ["light", "dark"], "light", label="Background",
                    labels={"light": "Light", "dark": "Dark"})


def _dilate(mask: np.ndarray, weight: float) -> np.ndarray:
    r = int(round(weight)) - 1
    if r <= 0:
        return mask
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k) > 0


def _paint(mask, color, p, line_tone=None):
    """Ink lines on paper (or the reverse on a dark background). In Color mode
    with more than two colors, lines are colored by `line_tone`."""
    ink, paper = color.ends()
    if p["background"] == "dark":
        ink, paper = paper, ink
    ramp = color.ramp()
    if p["color_mode"] == "color" and line_tone is not None and len(ramp) > 2:
        lo = 1 if p["background"] == "dark" else 0
        sub = ramp[lo:] if lo else ramp[:-1]
        idx = np.clip((line_tone * (len(sub) - 1) + 0.5).astype(int), 0, len(sub) - 1)
        out = np.empty(mask.shape + (3,), np.float32)
        out[:] = paper
        out[mask] = sub[idx[mask]]
        return out
    m = mask.astype(np.float32)
    return (paper * (1 - m[..., None]) + ink * m[..., None]).astype(np.float32)


def _threshold_fill(t, p):
    return t < 0.5 if p["background"] == "light" else t >= 0.5


# -- Outline ------------------------------------------------------------------------
@effect(id="dither.outline", label="Outline", category="Drawing", stage="dither", order=1,
        summary="Inked edges, like a line drawing", time_budget_s=0.6)
class Outline:
    params = [FILL, BACKGROUND, pct("sensitivity", 40, "Sensitivity", lo=1),
              Int("weight", 1, 4, 2, label="Line weight"), bias_param(), scale_param(),
              *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        b = cv2.GaussianBlur(t, (0, 0), 1.0)
        gx = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(b, cv2.CV_32F, 0, 1, ksize=3)
        mag = np.sqrt(gx * gx + gy * gy)
        hi = float(np.percentile(mag, 99.5)) + 1e-6
        thr = hi * (1.05 - p["sensitivity"] / 100.0) * 0.6
        # thin the edges: keep local maxima across the gradient (cheap non-max suppression)
        edge = mag > thr
        edge &= mag >= cv2.dilate(mag, np.ones((3, 3), np.uint8)) * 0.85
        mask = _dilate(edge, p["weight"])
        if p["fill"] == "lines_threshold":
            mask |= _threshold_fill(t, p) if p["background"] == "light" else ~_threshold_fill(t, p)
        return _paint(mask, color, p, t)


# -- Contour Lines ---------------------------------------------------------------------
@effect(id="dither.contour_lines", label="Contour Lines", category="Drawing", stage="dither",
        order=2, summary="Map-style lines around tone levels", time_budget_s=0.6)
class ContourLines:
    params = [FILL, BACKGROUND, Int("bands", 2, 24, 8, label="Bands"),
              Int("weight", 1, 6, 1, label="Line weight"),
              Int("smoothing", 0, 20, 4, label="Smoothing"),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        s = cv2.GaussianBlur(t, (0, 0), 0.5 + p["smoothing"]) if p["smoothing"] else t
        q = np.floor(np.clip(s, 0, 0.9999) * p["bands"]).astype(np.int32)
        edge = np.zeros(q.shape, bool)
        edge[:, 1:] |= q[:, 1:] != q[:, :-1]
        edge[1:, :] |= q[1:, :] != q[:-1, :]
        mask = _dilate(edge, p["weight"])
        if p["fill"] == "lines_threshold":
            mask |= _threshold_fill(t, p) if p["background"] == "light" else ~_threshold_fill(t, p)
        return _paint(mask, color, p, (q + 0.5) / p["bands"])


# -- Ridgeline ----------------------------------------------------------------------------
@effect(id="dither.ridgeline", label="Ridgeline", category="Drawing", stage="dither", order=3,
        summary="Stacked lines lifted by brightness", time_budget_s=1.0)
class Ridgeline:
    """Evenly spaced lines whose height follows the picture's brightness, drawn
    back to front so nearer lines hide the ones behind (amplitude modulation)."""

    params = [Choice("direction", ["horizontal", "vertical"], "horizontal", label="Direction",
                     labels={"horizontal": "Horizontal", "vertical": "Vertical"}),
              Choice("background", ["light", "dark"], "dark", label="Background",
                     labels={"light": "Light", "dark": "Dark"}),
              Int("spacing", 3, 40, 8, label="Line spacing"),
              Int("height", -100, 100, 60, label="Ridge height",
                  help="How far bright areas lift the lines (− pushes them down)."),
              Int("weight", 1, 6, 2, label="Line weight"),
              Int("smoothing", 0, 20, 4, label="Smoothing"),
              pct("cutoff", 0, "Tone cutoff", help="Tones darker than this stay flat."),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        if p["direction"] == "vertical":
            t = t.T
        if p["smoothing"]:
            t = cv2.GaussianBlur(t, (0, 0), 0.5 + p["smoothing"] * 0.5)
        cut = p["cutoff"] / 100.0
        lift = np.where(t < cut, 0.0, (t - cut) / max(1e-6, 1 - cut))
        h, w = t.shape
        sp = float(p["spacing"])
        amp = p["height"] / 100.0 * sp * 4.0
        half = p["weight"] / 2.0
        mask = np.zeros((h, w), bool)
        tone_at = np.zeros((h, w), np.float32)
        cols = np.arange(w)
        rows = np.arange(h)[:, None]
        for y0 in np.arange(sp / 2, h + abs(amp), sp):
            yi = int(min(h - 1, y0))
            curve = y0 - amp * lift[yi, cols]                     # (w,)
            lo = int(max(0, np.floor(min(curve.min(), y0) - half - 1)))
            hi = int(min(h, np.ceil(max(curve.max(), y0) + half + sp + 1)))
            if lo >= hi:
                continue
            band = rows[lo:hi]
            d = band - curve[None, :]
            # what is below this line (until the next line's base) is hidden behind it
            hide = (d > half) & (band <= y0 + sp + half)
            mask[lo:hi][hide] = False
            on = np.abs(d) <= half
            mask[lo:hi][on] = True
            tone_at[lo:hi][on] = np.broadcast_to(t[yi, cols][None, :], on.shape)[on]
        if p["direction"] == "vertical":
            mask, tone_at = mask.T, tone_at.T
        return _paint(mask, color, p, tone_at)


# -- Waveform ----------------------------------------------------------------------------
@effect(id="dither.waveform", label="Waveform", category="Drawing", stage="dither", order=4,
        summary="Stripes that bunch together in the shadows", time_budget_s=0.6)
class Waveform:
    """Stripes whose spacing follows the tone: dense in shadows, sparse in
    highlights (frequency modulation)."""

    params = [Choice("direction", ["horizontal", "vertical"], "vertical", label="Direction",
                     labels={"horizontal": "Horizontal", "vertical": "Vertical"}),
              BACKGROUND,
              Int("stripes", 1, 12, 8, label="Stripes", help="Base stripe density."),
              pct("edge_warp", 0, "Edge warp", help="Bends stripes around edges."),
              pct("response", 100, "Tone response",
                  help="How strongly darkness packs the stripes together."),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        vertical = p["direction"] == "vertical"
        if not vertical:
            t = t.T                       # stripes run along the image's rows
        t = cv2.GaussianBlur(t, (0, 0), 1.0)
        base = p["stripes"] / 64.0        # cycles per pixel at mid tone
        k = p["response"] / 100.0
        freq = base * (1.0 + 3.0 * k * (1.0 - t)) / (1.0 + 1.5 * k)
        phase = np.cumsum(freq, axis=1)   # integrate across: stripes run along axis 0
        if p["edge_warp"]:
            gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=5)
            phase = phase + gy * (p["edge_warp"] / 100.0) * 0.5
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * phase)
        mask = wave > 0.5 + 0.35 * (t - 0.5)  # stripes thin out a little in the light
        if not vertical:
            mask, t = mask.T, t.T
        return _paint(mask, color, p, t)


# -- Displaced Contour (legacy displace_contour) ----------------------------------------
def _contour_mask(s, bands, weight):
    q = np.floor(np.clip(s, 0, 0.9999) * bands).astype(np.int32)
    edge = np.zeros(q.shape, bool)
    edge[:, 1:] |= q[:, 1:] != q[:, :-1]
    edge[1:, :] |= q[1:, :] != q[:-1, :]
    return _dilate(edge, weight), q


@effect(id="dither.displaced_contour", label="Displaced Contour", category="Drawing",
        stage="dither", order=5, summary="Contour lines pushed off the shapes they trace",
        time_budget_s=0.8)
class DisplacedContour:
    """Contour lines whose tone map is pushed along its slopes before the lines
    are traced, so they swell, wobble and slip off the picture underneath
    (most visible with "Lines + threshold")."""

    params = [FILL, BACKGROUND, Int("bands", 2, 24, 8, label="Bands"),
              Int("displacement", 0, 80, 12, pixel_unit=True, label="Displacement",
                  help="How far the lines are pushed, in image pixels."),
              pct("edge_bias", 50, "Edge bias",
                  help="Push harder on strong edges and less in flat areas."),
              Int("weight", 1, 6, 1, label="Line weight"),
              Int("smoothing", 0, 20, 4, label="Smoothing"),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work)
        s = cv2.GaussianBlur(t, (0, 0), 0.5 + p["smoothing"]) if p["smoothing"] else t
        k = p["displacement"] * p["_work_scale"]
        if k > 0:
            # unit normals of a softer copy, so the push direction is stable
            soft = cv2.GaussianBlur(s, (0, 0), 2.0 + p["smoothing"])
            gx = cv2.Sobel(soft, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(soft, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy)
            rel = np.clip(mag / (float(np.percentile(mag, 99)) + 1e-6), 0.0, 1.0)
            eb = p["edge_bias"] / 100.0
            push = k * ((1.0 - eb) + eb * rel) / (mag + 1e-6)
            h, w = s.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            s = cv2.remap(s, xx + gx * push, yy + gy * push, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT)
        mask, q = _contour_mask(s, p["bands"], p["weight"])
        if p["fill"] == "lines_threshold":
            mask |= _threshold_fill(t, p) if p["background"] == "light" else ~_threshold_fill(t, p)
        return _paint(mask, color, p, (q + 0.5) / p["bands"])
