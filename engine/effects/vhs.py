"""VHS: a worn videotape.

The picture is split into brightness (luma) and color (chroma) like a video
signal. Tape has little color bandwidth, so the color smears sideways (bleed)
and slips off the picture (shift). Rows jitter and the whole frame wobbles
slowly sideways; a tracking band near the bottom tears and fills with static;
color noise streaks along the rows. Everything is seeded.

Random values are drawn per full-resolution row (and in full-resolution
pixels across), so a half-size preview shows the same damage as the export.
"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from engine.core import Float, Int, effect
from engine.dither.common import pct

from ._filters import f32


def _rows(ctx, h):
    """Full-resolution row index of every working row."""
    fh = ctx.full_size[0] if ctx.full_size and ctx.full_size[0] else h
    return np.minimum((np.arange(h) * fh / h).astype(np.int64), fh - 1), fh


@nb.njit(cache=True, nogil=True, parallel=True)
def _add_static(ycc, field, rows, x0, fx, amp, band, t):
    """Static streaks (the row's noise cells, interpolated along the row) added
    to luma and (half) to chroma in place; bright speckles in the tracking band."""
    h, w = ycc.shape[:2]
    for y in nb.prange(h):
        r = rows[y]
        a = amp[y]
        for x in range(w):
            i = x0[x]
            f = fx[x]
            s0 = field[r, i, 0] * (np.float32(1.0) - f) + field[r, i + 1, 0] * f
            s1 = field[r, i, 1] * (np.float32(1.0) - f) + field[r, i + 1, 1] * f
            s2 = field[r, i, 2] * (np.float32(1.0) - f) + field[r, i + 1, 2] * f
            v = ycc[y, x, 0] + s0 * a
            if t > 0 and s0 > 1.6:
                v = max(v, band[y] * t)
            elif t > 0:
                v = max(v, np.float32(0.0))
            ycc[y, x, 0] = v
            ycc[y, x, 1] += s1 * a * np.float32(0.5)
            ycc[y, x, 2] += s2 * a * np.float32(0.5)


def _hblur(a, px):
    """Horizontal blur about `px` pixels wide (gaussian along rows only)."""
    if px < 0.3:
        return a
    return cv2.GaussianBlur(a, (int(px * 3) | 1, 1), px / 2.0, borderType=cv2.BORDER_REPLICATE)


@effect(id="signal.vhs", label="VHS Tape", category="Signal", order=2,
        summary="Smeared color, jittery rows and tracking noise", time_budget_s=1.5)
class VHS:
    """Looks like a picture played from an old, worn videotape."""

    params = [
        Float("color_bleed", 0, 60, 8, step=0.5, pixel_unit=True, label="Color bleed",
              group="Color", help="How far colors smear sideways, in image pixels."),
        Float("color_shift", -40, 40, 4, step=0.5, pixel_unit=True, label="Color shift",
              group="Color", help="How far the colors slip off the picture."),
        Float("softness", 0, 10, 1.5, step=0.1, pixel_unit=True, label="Softness",
              group="Color", help="Horizontal blur of the picture itself."),
        pct("saturation", 85, "Saturation", hi=200, group="Color"),
        Float("jitter", 0, 30, 2, step=0.5, pixel_unit=True, label="Row jitter",
              group="Motion", help="Random sideways jumps of single rows, in image pixels."),
        Float("wobble", 0, 60, 4, step=0.5, pixel_unit=True, label="Wobble",
              group="Motion", help="Slow sideways waving of the whole frame."),
        pct("tracking", 40, "Tracking noise", group="Tracking",
            help="Strength of the torn, noisy band."),
        pct("tracking_pos", 88, "Band position", group="Tracking"),
        pct("tracking_height", 6, "Band height", group="Tracking"),
        pct("noise", 15, "Static", group="Noise", help="Color noise streaking along the rows."),
        Int("variation", 0, 9999, 0, label="Variation",
            help="Pick another random tape with the same settings."),
    ]

    def apply(self, img, p, ctx):
        h, w = img.shape[:2]
        rows, fh = _rows(ctx, h)
        scale = w / (ctx.full_size[1] if ctx.full_size and ctx.full_size[1] else w)
        rng = ctx.rng(f"vhs|{p['variation']}")
        row_noise = rng.standard_normal(fh).astype(np.float32)
        row_u = rng.random(fh).astype(np.float32)
        phase = float(rng.random()) * 2 * np.pi

        # 1. luma / chroma split, softness, chroma bleed and shift
        ycc = cv2.cvtColor(f32(np.clip(img, 0, 1)), cv2.COLOR_RGB2YCrCb)
        y = _hblur(np.ascontiguousarray(ycc[..., 0]), p["softness"])
        chroma = _hblur(np.ascontiguousarray(ycc[..., 1:]), p["color_bleed"])
        if abs(p["color_shift"]) >= 0.05:
            m = np.float32([[1, 0, p["color_shift"]], [0, 1, 0]])
            chroma = cv2.warpAffine(chroma, m, (w, h), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        sat = np.float32(p["saturation"] / 100.0)
        chroma = (chroma - 0.5) * sat + 0.5

        # 2. per-row sideways offsets: jitter + wobble + tracking tear
        yf = rows.astype(np.float32)
        shift = row_noise[rows] * np.float32(p["jitter"])
        shift += np.float32(p["wobble"]) * np.sin(yf / fh * 2 * np.pi * 3 + phase).astype(np.float32)
        band = np.zeros(h, np.float32)
        t = p["tracking"] / 100.0
        if t > 0:
            centre = p["tracking_pos"] / 100.0 * fh
            half = max(p["tracking_height"] / 100.0 * fh / 2, 1.0)
            band = np.clip(1.0 - np.abs(yf - centre) / half, 0.0, 1.0) ** 0.7
            tear = (row_u[rows] - 0.3) * 60.0 * scale * t
            shift += (band * tear).astype(np.float32)
        ycc = np.dstack([y, chroma]).astype(np.float32)
        if np.abs(shift).max() >= 0.05:
            mx = (np.arange(w, dtype=np.float32)[None, :] - shift[:, None]).astype(np.float32)
            my = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, 1)
            ycc = cv2.remap(ycc, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # 3. static: streaks along rows (cells 8 full-res px wide), stronger in the band
        n = p["noise"] / 100.0
        if n > 0 or t > 0:
            cell = 8.0
            gw = int(np.ceil((ctx.full_size[1] if ctx.full_size[1] else w) / cell)) + 2
            field = rng.standard_normal((fh, gw, 3)).astype(np.float32)
            xs = np.arange(w, dtype=np.float32) / scale / cell
            x0 = np.minimum(xs.astype(np.int64), gw - 2)
            fx = (xs - x0).astype(np.float32)
            amp = (n * 0.12 + band * t * 0.5).astype(np.float32)
            ycc = np.ascontiguousarray(ycc, dtype=np.float32)
            _add_static(ycc, field, rows, x0, fx, amp, band.astype(np.float32), np.float32(t))
        out = cv2.cvtColor(f32(ycc), cv2.COLOR_YCrCb2RGB)
        return f32(np.clip(out, 0.0, 1.0))
