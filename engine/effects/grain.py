"""Grain and noise: port of the legacy Noise+ modes (film, gaussian, color,
salt, pepper, and the line pattern), now seeded and with the grain size in
image pixels.

Noise is drawn on a grid whose cells are `size` image pixels and scaled up
smoothly, so a half-size preview shows the same grain as the export. When a
cell is smaller than one preview pixel the amplitude is lowered to match what
averaging those pixels would give."""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Angle, Choice, Float, Int, effect
from engine.dither.common import pct

from ._filters import f32, gray, motion

MODES = {"film": "Film", "gaussian": "Gaussian", "color": "Color", "salt": "Salt (white specks)",
         "pepper": "Pepper (black specks)", "salt_pepper": "Salt and pepper",
         "lines": "Scratches"}


@effect(id="texture.grain", label="Grain", category="Texture", order=3,
        summary="Film grain, noise, specks or scratches", time_budget_s=1.0)
class Grain:
    """Adds grain or noise. Film grain is strongest in the midtones, like
    real film; Gaussian is even everywhere; Color has a different grain per
    channel; Salt/Pepper scatter white/black specks; Scratches draws short
    streaks."""

    params = [Choice("mode", list(MODES), "film", labels=MODES, label="Type"),
              pct("strength", 30, "Strength", help="0 turns the grain off."),
              Float("size", 0.5, 16, 1.0, step=0.1, pixel_unit=True, label="Grain size",
                    help="Size of one grain in image pixels."),
              pct("density", 10, "Density", show_if={"mode": ["salt", "pepper", "salt_pepper",
                                                              "lines"]},
                  help="How many specks or scratches."),
              Float("length", 2, 200, 24, step=1, pixel_unit=True, label="Scratch length",
                    show_if={"mode": ["lines"]}),
              Angle("angle", 0, label="Scratch angle", show_if={"mode": ["lines"]}),
              Int("variation", 0, 9999, 0, label="Variation",
                  help="Pick another random grain with the same settings.")]

    def apply(self, img, p, ctx):
        k = p["strength"] / 100.0
        if k <= 0:
            return img
        h, w = img.shape[:2]
        rng = ctx.rng(f"grain|{p['variation']}")
        mode, cell = p["mode"], p["size"]
        if mode in ("salt", "pepper", "salt_pepper"):
            return self._specks(img, p, rng, cell, k)
        if mode == "lines":
            return self._scratches(img, p, rng, k)
        chans = 3 if mode == "color" else 1
        noise = self._field(rng, h, w, cell, chans)
        if mode == "film":
            lum = np.clip(gray(img), 0, 1)[..., None]
            noise = np.tanh(noise * 0.8) * (0.35 + 2.6 * lum * (1 - lum)) * np.float32(0.25)
        else:
            noise = noise * np.float32(0.22)
        return f32(np.clip(img + noise * np.float32(k), 0.0, 1.0))

    @staticmethod
    def _field(rng, h, w, cell, chans):
        """Unit-variance noise with grains `cell` px across (HxWx1 or HxWx3)."""
        c = max(cell, 1.0)
        gh, gw = max(1, int(np.ceil(h / c))) + 1, max(1, int(np.ceil(w / c))) + 1
        n = rng.standard_normal((gh, gw, chans), dtype=np.float32)
        if c > 1.0:
            n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC) if (gh, gw) != (h, w) \
                else n
            n = n.reshape(h, w, chans)
            n = n / np.float32(max(n.std(), 1e-6))
        else:
            n = n[:h, :w]
        return n * np.float32(min(1.0, cell))   # sub-pixel grains average out

    @staticmethod
    def _specks(img, p, rng, cell, k):
        h, w = img.shape[:2]
        c = max(cell, 1.0)
        gh, gw = max(1, int(np.ceil(h / c))), max(1, int(np.ceil(w / c)))
        share = p["density"] / 100.0 * 0.15 * min(1.0, cell) ** 2
        u = rng.random((gh, gw), dtype=np.float32)
        out = img.copy()
        mode = p["mode"]
        each = share / 2 if mode == "salt_pepper" else share
        salt = u < each if mode in ("salt", "salt_pepper") else None
        pepper = u > 1 - each if mode in ("pepper", "salt_pepper") else None
        for mask, val in ((salt, 1.0), (pepper, 0.0)):
            if mask is None:
                continue
            m = cv2.resize(mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) \
                if (gh, gw) != (h, w) else mask.astype(np.uint8)
            m = m.astype(bool)
            out[m] = out[m] * np.float32(1 - k) + np.float32(val * k)
        return f32(out)

    @staticmethod
    def _scratches(img, p, rng, k):
        h, w = img.shape[:2]
        share = p["density"] / 100.0 * 0.004
        seeds = (rng.random((h, w), dtype=np.float32) < share).astype(np.float32)
        seeds *= rng.uniform(-1, 1, (h, w)).astype(np.float32)
        length = max(p["length"], 1.0)
        streak = motion(seeds, length, p["angle"]) * np.float32(length)   # keep brightness
        if p["size"] > 1.5:
            streak = cv2.GaussianBlur(streak, (0, 0), p["size"] / 3.0)
        return f32(np.clip(img + np.clip(streak, -1, 1)[..., None] * np.float32(0.6 * k),
                           0.0, 1.0))
