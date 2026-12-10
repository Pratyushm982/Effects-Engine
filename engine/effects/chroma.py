"""Chromatic aberration: an RGB split.

Linear: color channels slide apart along one direction (angle, offset in image
pixels). Radial: they slide apart outward from a centre point, growing toward
the edges like a cheap lens. One channel group moves one way, the other group
the opposite way; Offset is the shift of each group, so the two fringes are
2 × Offset apart.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from engine.core import Angle, Choice, Float, Int, effect

# channels -> (moved forward, moved backward); the rest stay put
SPLITS = {"red_blue": ((0,), (2,)), "red_cyan": ((0,), (1, 2)),
          "green_magenta": ((1,), (0, 2))}
SPLIT_LABELS = {"red_blue": "Red / Blue", "red_cyan": "Red / Cyan",
                "green_magenta": "Green / Magenta"}


@effect(id="color.chromatic_aberration", label="Chromatic Aberration", category="Color",
        order=5, summary="Split the color channels apart, like a cheap lens",
        time_budget_s=1.0)
class ChromaticAberration:
    """Shifts the color channels apart in a straight line or outward from a point."""

    params = [Choice("mode", ["linear", "radial"], "linear", label="Mode",
                     labels={"linear": "Linear", "radial": "Radial"},
                     help="Linear: one direction everywhere. Radial: outward from a point, "
                          "stronger toward the edges."),
              Choice("split", list(SPLITS), "red_blue", labels=SPLIT_LABELS, label="Channels"),
              Float("offset", 0, 100, 6, step=0.5, pixel_unit=True, label="Offset",
                    help="How far each channel moves, in image pixels (radial: at the "
                         "farthest corner)."),
              Angle("angle", 0, label="Angle", show_if={"mode": ["linear"]}),
              Float("falloff", 0.5, 4.0, 1.5, step=0.1, label="Falloff",
                    show_if={"mode": ["radial"]},
                    help="Higher keeps the middle clean and pushes the split to the edges."),
              Int("center_x", 0, 100, 50, unit="%", label="Center X",
                  show_if={"mode": ["radial"]}),
              Int("center_y", 0, 100, 50, unit="%", label="Center Y",
                  show_if={"mode": ["radial"]})]

    def apply(self, img, p, ctx):
        if p["offset"] <= 0:
            return img
        fwd, back = SPLITS[p["split"]]
        out = img.copy()
        if p["mode"] == "linear":
            a = math.radians(p["angle"])
            dx, dy = p["offset"] * math.cos(a), -p["offset"] * math.sin(a)  # 90° = up
            for chans, s in ((fwd, 1.0), (back, -1.0)):
                m = np.float32([[1, 0, s * dx], [0, 1, s * dy]])
                for c in chans:
                    out[..., c] = cv2.warpAffine(np.ascontiguousarray(img[..., c]), m, img.shape[1::-1],
                                                 flags=cv2.INTER_LINEAR,
                                                 borderMode=cv2.BORDER_REPLICATE)
            return out
        h, w = img.shape[:2]
        cx, cy = p["center_x"] / 100.0 * w, p["center_y"] / 100.0 * h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        vx, vy = xx - cx, yy - cy
        r = np.sqrt(vx * vx + vy * vy)
        far = max(math.hypot(max(cx, w - cx), max(cy, h - cy)), 1e-6)
        # shift along the radius: offset * (r / far) ** falloff, as a share of r
        k = p["offset"] * (r / far) ** p["falloff"] / np.maximum(r, 1e-6)
        for chans, s in ((fwd, 1.0), (back, -1.0)):
            mx, my = xx - s * k * vx, yy - s * k * vy   # sample from nearer the centre
            for c in chans:
                out[..., c] = cv2.remap(np.ascontiguousarray(img[..., c]), mx, my, cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REPLICATE)
        return out
