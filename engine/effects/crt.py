"""CRT: a picture shown on an old tube screen.

Scanlines (dark gaps between lines), a phosphor mask (Aperture grille: RGB
stripes; Shadow mask: staggered RGB dots; Slot mask: stripes broken into
slots), phosphor bloom (the glow's bright pass and blur), barrel curvature
and a vignette. Line and mask profiles are smooth (cosine), so they keep the
same average brightness at any preview size; when a pattern gets finer than
about two preview pixels it fades to that average instead of aliasing.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numba as nb
import numpy as np

from engine.core import Choice, Float, effect
from engine.dither.common import pct

from ._filters import f32, gaussian, screen
from .glow import bright_pass

MASKS = {"none": "None", "aperture": "Aperture grille (stripes)",
         "shadow": "Shadow mask (dots)", "slot": "Slot mask"}


def _fade(period_px: float) -> float:
    """1 for patterns at least 3 px wide, 0 below 1.5 px (they would alias)."""
    return float(np.clip((period_px - 1.5) / 1.5, 0.0, 1.0))


def _wave(x, period, phase=0.0):
    """0-1 cosine bump, 1 at the stripe centre."""
    return 0.5 + 0.5 * np.cos(2 * np.pi * (x / period - phase))


def phosphor_mask(h, w, kind, size, strength):
    """HxWx3 multiplier (1 = no change) for a phosphor mask whose RGB triad is
    `size` px wide. Cached per size and settings (read-only: don't modify it)."""
    return _mask(int(h), int(w), kind, float(size), float(strength))


@lru_cache(maxsize=2)
def _mask(h, w, kind, size, strength):
    s = strength * _fade(size / 3.0)
    if kind == "none" or s <= 0:
        return None
    xx = np.arange(w, dtype=np.float32)[None, :] + 0.5
    yy = np.arange(h, dtype=np.float32)[:, None] + 0.5
    m = np.empty((h, w, 3), np.float32)
    for c in range(3):
        if kind == "shadow":
            # dots on a staggered grid: every other row of triads shifts half a triad
            row = np.floor(yy / size)
            stripe = _wave(xx + (row % 2) * size / 2, size, c / 3.0) ** 2
            dots = _wave(yy, size, 0.0)
            v = stripe * (0.4 + 0.6 * dots)
        else:
            v = _wave(xx, size, c / 3.0) ** 2 * np.ones_like(yy)
            if kind == "slot":
                col = np.floor(xx / size)
                gaps = _wave(yy + (col % 2) * size * 1.5, size * 3, 0.0) ** 0.25
                v = v * gaps
        # normalise to an average of 1, so a gray keeps its brightness
        v = v / max(float(v.mean()), 1e-6)
        m[..., c] = 1.0 - s + s * v
    m.flags.writeable = False
    return m


@nb.njit(cache=True, nogil=True, parallel=True)
def _tube(img, line, mask, gain):
    """clip(img * scanline[y] * mask[y, x, c] * gain) in one pass (mask may be
    1x1x3 = none)."""
    h, w, c = img.shape
    use_mask = mask.shape[0] == h
    out = np.empty_like(img)
    for y in nb.prange(h):
        f = line[y] * gain
        for x in range(w):
            for k in range(c):
                v = img[y, x, k] * f
                if use_mask:
                    v *= mask[y, x, k]
                out[y, x, k] = min(max(v, np.float32(0.0)), np.float32(1.0))
    return out


@lru_cache(maxsize=2)
def _tube_geometry(h, w, k, v):
    """Barrel remap maps (or None) and the edge x vignette factor (or None)."""
    u = (np.arange(w, dtype=np.float32) + 0.5) / w * 2 - 1
    t = (np.arange(h, dtype=np.float32) + 0.5) / h * 2 - 1
    uu, vv = np.meshgrid(u, t)
    factor = None
    maps = None
    if k > 0:
        r2 = uu * uu + vv * vv
        f = 1.0 + k * r2
        su, sv = uu * f, vv * f
        maps = (((su + 1) * 0.5 * w - 0.5).astype(np.float32),
                ((sv + 1) * 0.5 * h - 0.5).astype(np.float32))
        # soften the tube edge by about one pixel
        factor = np.clip(np.minimum(np.minimum((1 - np.abs(su)) * w,
                                               (1 - np.abs(sv)) * h) * 0.5, 1.0), 0, 1)
    if v > 0:
        r2 = uu ** 2 * 0.5 + vv ** 2 * 0.5
        vig = 1.0 - v * np.clip(r2, 0, 1) ** 1.5
        factor = vig if factor is None else factor * vig
    if factor is not None:
        factor = np.ascontiguousarray(factor, dtype=np.float32)
        factor.flags.writeable = False
    return maps, factor


@effect(id="signal.crt", label="CRT Screen", category="Signal", order=1,
        summary="Scanlines, phosphor mask and a curved tube", time_budget_s=1.5)
class CRT:
    """The picture as an old tube TV or monitor shows it."""

    params = [
        Float("line_spacing", 1, 24, 4, step=0.5, pixel_unit=True, label="Line spacing",
              group="Scanlines", help="Distance between scanlines in image pixels."),
        pct("line_darkness", 45, "Line darkness", group="Scanlines"),
        Choice("mask", list(MASKS), "aperture", labels=MASKS, label="Phosphor mask",
               group="Mask"),
        Float("mask_size", 1.5, 24, 3, step=0.5, pixel_unit=True, label="Mask size",
              group="Mask", show_if={"mask": ["aperture", "shadow", "slot"]},
              help="Width of one red-green-blue triad in image pixels."),
        pct("mask_strength", 45, "Mask strength", group="Mask",
            show_if={"mask": ["aperture", "shadow", "slot"]}),
        pct("bloom", 35, "Phosphor bloom", group="Tube"),
        Float("bloom_radius", 1, 100, 10, step=1, pixel_unit=True, label="Bloom radius",
              group="Tube"),
        pct("curvature", 20, "Curvature", group="Tube"),
        pct("vignette", 35, "Vignette", group="Tube"),
        pct("brightness", 25, "Brightness boost", group="Tube",
            help="Makes up for the light the lines and mask take away."),
    ]

    def apply(self, img, p, ctx):
        h, w = img.shape[:2]
        # scanlines: dark gaps, measured in full-resolution rows
        d = p["line_darkness"] / 100.0 * _fade(p["line_spacing"])
        yy = np.arange(h, dtype=np.float32) + 0.5
        line = (1.0 - d * (1.0 - _wave(yy, p["line_spacing"])) ** 1.5).astype(np.float32)             if d > 0 else np.ones(h, np.float32)
        m = phosphor_mask(h, w, p["mask"], p["mask_size"], p["mask_strength"] / 100.0)
        gain = np.float32(1.0 + p["brightness"] / 100.0)
        out = _tube(f32(img), line, m if m is not None else np.ones((1, 1, 3), np.float32),
                    gain)
        if p["bloom"] > 0:
            light = img * bright_pass(img, 0.45, 0.5)[..., None]
            glow = gaussian(f32(light), p["bloom_radius"]) * np.float32(p["bloom"] / 100.0 * 1.5)
            out = screen(out, glow)
        k = p["curvature"] / 100.0 * 0.25
        maps, factor = _tube_geometry(h, w, round(k, 6), round(p["vignette"] / 100.0, 6))
        if maps is not None:
            out = cv2.remap(out, maps[0], maps[1], cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        if factor is not None:
            out = out * factor[..., None]
        return f32(out)
