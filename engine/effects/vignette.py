"""Vignette: darken (or lighten, or fade to a color) toward the edges."""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Color, effect
from engine.core.params import hex_to_rgb01
from engine.dither.common import pct

from ._filters import f32, mix_to


@effect(id="light.vignette", label="Vignette", category="Light", order=3,
        summary="Darker (or lighter) toward the edges", time_budget_s=0.5,
        scale_tolerance=0.01)
class Vignette:
    """Fades the edges of the picture toward a color (black by default)."""

    params = [pct("amount", 50, "Amount", lo=-100,
                  help="How strong the fade is. Below 0 fades toward white instead."),
              pct("size", 55, "Size", help="How much of the middle stays clear."),
              pct("softness", 60, "Softness", help="How gradual the fade is."),
              pct("roundness", 0, "Roundness",
                  help="0: follows the picture's shape. 100: a perfect circle."),
              pct("center_x", 50, "Center X"), pct("center_y", 50, "Center Y"),
              Color("color", "#000000", label="Color", help="The color the edges fade to.")]

    def apply(self, img, p, ctx):
        amt = p["amount"] / 100.0
        if amt == 0:
            return img
        h, w = img.shape[:2]
        # the fade is a smooth ramp: work it out on a grid 4x smaller, then scale up
        q = 4 if min(h, w) >= 64 else 1
        gh, gw = -(-h // q), -(-w // q)
        cx, cy = p["center_x"] / 100.0 * w, p["center_y"] / 100.0 * h
        yy = (np.arange(gh, dtype=np.float32) * q + (q - 1) / 2)[:, None]
        xx = (np.arange(gw, dtype=np.float32) * q + (q - 1) / 2)[None, :]
        # ellipse fitted to the picture, blended toward a circle by Roundness
        rnd = p["roundness"] / 100.0
        rx = (w / 2) * (1 - rnd) + (min(w, h) / 2) * rnd
        ry = (h / 2) * (1 - rnd) + (min(w, h) / 2) * rnd
        d = np.sqrt(((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2)
        inner = p["size"] / 100.0
        soft = max(p["softness"] / 100.0, 0.01)
        t = np.clip((d - inner) / soft, 0.0, 1.0)
        m = f32(t * t * (3 - 2 * t) * np.float32(abs(amt)))
        if q > 1:
            m = cv2.resize(m, (gw * q, gh * q), interpolation=cv2.INTER_LINEAR)[:h, :w]
        target = np.ones(3, np.float32) if amt < 0 else np.array(hex_to_rgb01(p["color"]),
                                                                 np.float32)
        return mix_to(img, m, target)
