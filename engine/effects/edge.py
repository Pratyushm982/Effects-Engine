"""Edge detect: port of the legacy Edge+ (Sobel, Scharr, and the Laplacian
"sketch"). Edges are measured on a fixed scale (a hard black/white edge is
full strength) instead of the legacy per-picture maximum, so a picture's
edges don't change strength when another part of it changes."""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Choice, Float, effect
from engine.dither.common import pct

from ._filters import f32, gray

# operator -> response of a hard 0 -> 1 edge
OPS = {"sobel": 4.0, "scharr": 16.0, "laplacian": 1.0}
STYLES = {"light": "Light edges on black", "dark": "Dark edges on white",
          "color": "Colored edges on black"}


@effect(id="texture.edge", label="Edge Detect", category="Texture", order=5,
        summary="Outlines only", time_budget_s=0.8)
class EdgeDetect:
    """Keeps only the outlines of the picture."""

    params = [Choice("operator", list(OPS), "sobel", label="Method",
                     labels={"sobel": "Sobel", "scharr": "Scharr (finer)",
                             "laplacian": "Laplacian (sketchy)"}),
              Float("sensitivity", 0.5, 5.0, 1.5, step=0.1, label="Sensitivity"),
              pct("cutoff", 25, "Cutoff", help="Edges weaker than this are dropped."),
              pct("softness", 0, "Softness", help="0: hard on/off edges. Higher: gradual."),
              Choice("style", list(STYLES), "light", labels=STYLES, label="Style"),
              pct("strength", 100, "Strength", help="Mix with the original picture.")]

    def apply(self, img, p, ctx):
        k = p["strength"] / 100.0
        if k <= 0:
            return img
        g = gray(img)
        op = p["operator"]
        if op == "laplacian":
            mag = np.abs(cv2.Laplacian(g, cv2.CV_32F))
        else:
            f = cv2.Sobel if op == "sobel" else (lambda a, d, x, y, **kw: cv2.Scharr(a, d, x, y))
            gx, gy = f(g, cv2.CV_32F, 1, 0), f(g, cv2.CV_32F, 0, 1)
            mag = cv2.magnitude(gx, gy)
        mag = np.clip(mag / OPS[op] * p["sensitivity"], 0.0, 1.0)
        cut, soft = p["cutoff"] / 100.0, p["softness"] / 100.0
        e = (mag > cut).astype(np.float32) if soft <= 0 else np.clip((mag - cut) / soft, 0, 1)
        e = f32(e)[..., None]
        style = p["style"]
        if style == "light":
            out = np.repeat(e, 3, axis=2)
        elif style == "dark":
            out = np.repeat(1.0 - e, 3, axis=2)
        else:
            out = img * e
        out = f32(out)
        return out if k >= 1 else f32(img * (1 - k) + out * k)
