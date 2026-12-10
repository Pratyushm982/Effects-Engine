"""Blur (gaussian, box, motion, radial zoom, edge-preserving) and Sharpen
(unsharp mask). Port of the legacy Blur+ (its "surface"/"smart" modes become
the edge-preserving mode, a guided filter), plus motion and zoom blur."""
from __future__ import annotations

import numpy as np

from engine.core import Angle, Choice, Float, effect
from engine.dither.common import pct

from ._filters import box, f32, gaussian, guided, motion, zoom

MODES = {"gaussian": "Gaussian", "box": "Box", "motion": "Motion", "radial": "Radial (zoom)",
         "edge": "Edge-preserving"}


@effect(id="texture.blur", label="Blur", category="Texture", order=1,
        summary="Soften: gaussian, box, motion, zoom or edge-preserving", time_budget_s=1.0)
class Blur:
    """Softens the picture. Motion blurs along one direction; Radial (zoom)
    streaks outward from a point; Edge-preserving smooths flat areas but
    keeps edges."""

    params = [Choice("mode", list(MODES), "gaussian", labels=MODES, label="Mode"),
              Float("radius", 0, 200, 6, step=0.5, pixel_unit=True, label="Radius",
                    help="Blur size in image pixels (Motion and Radial: streak length). "
                         "0 turns the blur off."),
              Angle("angle", 0, label="Angle", show_if={"mode": ["motion"]}),
              pct("center_x", 50, "Center X", show_if={"mode": ["radial"]}),
              pct("center_y", 50, "Center Y", show_if={"mode": ["radial"]}),
              pct("edges", 70, "Keep edges", show_if={"mode": ["edge"]},
                  help="Higher keeps softer edges too; lower smooths more of them away.")]

    def apply(self, img, p, ctx):
        r, mode = p["radius"], p["mode"]
        if r <= 0:
            return img
        if mode == "gaussian":
            return gaussian(img, r / 2.0)
        if mode == "box":
            return box(img, r)
        if mode == "motion":
            return motion(img, r * 2.0, p["angle"])
        if mode == "radial":
            h, w = img.shape[:2]
            return zoom(img, p["center_x"] / 100.0 * w, p["center_y"] / 100.0 * h, r * 2.0)
        keep = p["edges"] / 100.0
        eps = (0.25 * (1.0 - keep) + 0.002) ** 2
        return f32(np.clip(guided(img, r, eps), 0.0, 1.0))


@effect(id="texture.sharpen", label="Sharpen", category="Texture", order=2,
        summary="Crisper edges (unsharp mask)", time_budget_s=0.8)
class Sharpen:
    """Unsharp mask: adds back the difference between the picture and a
    blurred copy, so edges get crisper."""

    params = [pct("amount", 100, "Amount", hi=500, help="0 turns sharpening off."),
              Float("radius", 0.3, 20, 1.5, step=0.1, pixel_unit=True, label="Radius",
                    help="Size of the edges to sharpen, in image pixels."),
              Float("threshold", 0, 50, 0, step=1, label="Threshold",
                    help="Leave differences smaller than this (in 0-255 steps) alone, so "
                         "flat areas and noise are not sharpened.")]

    def apply(self, img, p, ctx):
        if p["amount"] <= 0:
            return img
        detail = img - gaussian(img, p["radius"])
        if p["threshold"] > 0:
            mag = np.abs(detail).max(axis=-1, keepdims=True)
            detail = detail * (mag > p["threshold"] / 255.0)
        return f32(np.clip(img + detail * np.float32(p["amount"] / 100.0), 0.0, 1.0))
