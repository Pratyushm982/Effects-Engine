"""Pixel sort: runs of pixels are sorted by brightness, hue or saturation,
smearing the picture into streaks.

Which pixels are sorted:
  - Threshold: runs of pixels whose brightness lies between the low and high
    limits (or outside them, with Invert);
  - Random: every pixel, in random runs of about "Run length" pixels;
  - Whole line: every row (or column) is one run.
Direction: right, left, down or up (the way the sorted values increase).
The sort runs in a Numba kernel, one row per thread.
"""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from engine.core import Bool, Choice, Float, Int, effect
from engine.dither.common import pct

from ._filters import f32, gray

DIRS = {"right": "Right", "left": "Left", "down": "Down", "up": "Up"}
KEYS = {"luma": "Brightness", "hue": "Hue", "saturation": "Saturation"}
INTERVALS = {"threshold": "Brightness range", "random": "Random runs", "whole": "Whole lines"}


@nb.njit(cache=True, nogil=True, parallel=True)
def _sort_runs(img, key, mask, breaks, out):
    h, w = key.shape
    for y in nb.prange(h):
        x = 0
        while x < w:
            if not mask[y, x]:
                for c in range(3):
                    out[y, x, c] = img[y, x, c]
                x += 1
                continue
            s = x
            x += 1
            while x < w and mask[y, x] and not breaks[y, x]:
                x += 1
            order = np.argsort(key[y, s:x], kind="mergesort")   # stable
            for i in range(x - s):
                j = s + order[i]
                for c in range(3):
                    out[y, s + i, c] = img[y, j, c]


def _orient(a, direction):
    """Turn `a` so the sort runs left → right along rows."""
    if direction == "left":
        return a[:, ::-1]
    if direction == "down":
        return a.swapaxes(0, 1)
    if direction == "up":
        return a.swapaxes(0, 1)[:, ::-1]
    return a


def _unorient(a, direction):
    if direction == "left":
        return a[:, ::-1]
    if direction == "down":
        return a.swapaxes(0, 1)
    if direction == "up":
        return a[:, ::-1].swapaxes(0, 1)
    return a


@effect(id="glitch.pixel_sort", label="Pixel Sort", category="Glitch", order=3,
        summary="Runs of pixels sorted into streaks", time_budget_s=1.5)
class PixelSort:
    """Sorts runs of pixels by brightness, hue or saturation."""

    params = [Choice("interval", list(INTERVALS), "threshold", labels=INTERVALS,
                     label="Sort which pixels"),
              pct("low", 25, "Low limit", show_if={"interval": ["threshold"]},
                  help="Pixels darker than this are left alone."),
              pct("high", 85, "High limit", show_if={"interval": ["threshold"]},
                  help="Pixels brighter than this are left alone."),
              Bool("invert", False, label="Invert range", show_if={"interval": ["threshold"]},
                   help="Sort the pixels outside the range instead."),
              Float("run", 2, 2000, 120, step=1, pixel_unit=True, label="Run length",
                    show_if={"interval": ["random"]}, help="Average run length in image pixels."),
              Choice("key", list(KEYS), "luma", labels=KEYS, label="Sort by"),
              Choice("direction", list(DIRS), "right", labels=DIRS, label="Direction",
                     help="The way the sorted values increase."),
              Bool("reverse", False, label="Reverse order"),
              Int("variation", 0, 9999, 0, label="Variation",
                  show_if={"interval": ["random"]})]

    def apply(self, img, p, ctx):
        d = p["direction"]
        src = np.ascontiguousarray(_orient(img, d), dtype=np.float32)
        h, w = src.shape[:2]
        lum = gray(src)
        if p["key"] == "luma":
            key = lum
        else:
            hsv = cv2.cvtColor(np.clip(src, 0, 1), cv2.COLOR_RGB2HSV)
            key = hsv[..., 0] / 360.0 if p["key"] == "hue" else hsv[..., 1]
        if p["reverse"]:
            key = -key
        if p["interval"] == "threshold":
            lo, hi = p["low"] / 100.0, p["high"] / 100.0
            mask = (lum >= lo) & (lum <= hi)
            if p["invert"]:
                mask = ~mask
        else:
            mask = np.ones((h, w), bool)
        if p["interval"] == "random":
            rng = ctx.rng(f"sort|{p['variation']}")
            breaks = rng.random((h, w), dtype=np.float32) < 1.0 / max(p["run"], 1.0)
        else:
            breaks = np.zeros((h, w), bool)
        out = np.empty_like(src)
        _sort_runs(src, np.ascontiguousarray(key, dtype=np.float32), np.ascontiguousarray(mask),
                   np.ascontiguousarray(breaks), out)
        return f32(_unorient(out, d))
