"""Bevel / Emboss: port of the legacy Bevel+. The picture's brightness is
treated as a height map and lit from one side. Bevel shades the picture;
Emboss shows only the relief, in gray."""
from __future__ import annotations

import math

import cv2
import numpy as np

from engine.core import Angle, Bool, Choice, Float, effect
from engine.dither.common import pct

from ._filters import f32, gaussian, gray


@effect(id="light.bevel", label="Bevel / Emboss", category="Light", order=2,
        summary="Raised, lit relief from the picture's brightness", time_budget_s=0.8)
class Bevel:
    """Bright parts stand up, dark parts sink, and a light from one side
    shades the slopes."""

    params = [Choice("type", ["bevel", "emboss"], "bevel", label="Type",
                     labels={"bevel": "Bevel (shade the picture)", "emboss": "Emboss (gray relief)"}),
              Float("depth", 0.1, 20, 3, step=0.1, label="Depth", help="Height of the relief."),
              Angle("light_angle", 135, label="Light from",
                    help="Direction the light comes from (135° = top left)."),
              Float("softness", 0, 20, 1, step=0.5, pixel_unit=True, label="Softness",
                    help="Rounds the relief, in image pixels."),
              Bool("hard", False, label="Hard light", help="Harsher, more metallic shading."),
              pct("strength", 100, "Strength", hi=200, help="0 turns it off.")]

    def apply(self, img, p, ctx):
        k = p["strength"] / 100.0
        if k <= 0:
            return img
        height = gaussian(gray(img), p["softness"])
        # slope per full-resolution pixel, so previews match the export
        gx = cv2.Sobel(height, cv2.CV_32F, 1, 0, ksize=3) / 8.0 * ctx.scale
        gy = cv2.Sobel(height, cv2.CV_32F, 0, 1, ksize=3) / 8.0 * ctx.scale
        d = p["depth"] * 4.0
        nx, ny = -gx * d, -gy * d
        norm = np.sqrt(nx * nx + ny * ny + 1.0)
        a = math.radians(p["light_angle"])
        lx, ly, lz = math.cos(a), -math.sin(a), 1.0
        ln = math.sqrt(lx * lx + ly * ly + lz * lz)
        # shading relative to a flat surface: 0 flat, + lit, − in shadow
        shade = (nx * lx + ny * ly + lz) / (norm * ln) - lz / ln
        shade = np.clip(shade / (1 - lz / ln), -1.0, 1.0)
        if p["hard"]:
            shade = np.sign(shade) * np.abs(shade) ** 0.5
        shade = f32(shade)[..., None]
        if p["type"] == "emboss":
            relief = np.repeat(np.clip(0.5 + shade * 0.5, 0, 1), 3, axis=2)
            k = min(k, 1.0)
            return f32(img * (1 - k) + relief * k)
        lit = np.clip(shade, 0, None) * np.float32(k)
        dark = np.clip(-shade, 0, None) * np.float32(k)
        out = img + lit * (1.0 - img)
        return f32(np.clip(out * (1.0 - dark), 0.0, 1.0))
