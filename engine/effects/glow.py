"""Glow: our own bloom, made for dithered pictures (thin bright lines and dots
should light up their surroundings, not just get blurry).

1. Light source: a bright pass (threshold with a soft knee), or the edges.
2. Bloom: the light blurred at five radii (radius/8 … radius×2) and summed,
   with "Spread" deciding how much the wide halos weigh. A tight core keeps
   lines crisp, the wide halos give the haze.
3. Optional light rays: the light zoom-blurred outward from a point.
4. Tint (the source colors, or one color), then Screen or Add over the picture.

"Classic" mode is the port of the legacy Glow+ multiscale glow (D37).
A black picture has no light, so it stays black.
"""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Bool, Choice, Color, Float, effect
from engine.core.params import hex_to_rgb01
from engine.dither.common import pct

from ._filters import f32, gaussian, gray, screen, zoom

MODES = {"bloom": "Bloom", "edges": "Edge glow", "classic": "Classic (multiscale)"}


def bright_pass(img: np.ndarray, threshold: float, softness: float) -> np.ndarray:
    """Coverage 0-1 of pixels brighter than `threshold`, with a soft knee."""
    knee = max(softness, 0.01)
    lo = threshold - knee / 2
    t = np.clip((gray(img) - lo) / knee, 0.0, 1.0)
    return f32(t * t * (3.0 - 2.0 * t))


def edge_light(img: np.ndarray) -> np.ndarray:
    """0-1 edge strength (Sobel; a hard black/white edge is about 1)."""
    g = gray(img)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return f32(np.clip(np.sqrt(gx * gx + gy * gy) / 2.0, 0.0, 1.0))


def _weighted_blurs(light, sigmas, weights):
    acc = np.zeros_like(light)
    for sg, wt in zip(sigmas, weights):
        if wt:
            acc += gaussian(light, sg) * np.float32(wt)
    return acc


@effect(id="light.glow", label="Glow", category="Light", order=1,
        summary="Bright parts light up their surroundings", time_budget_s=1.0)
class Glow:
    """Bloom made for dithers and line art: bright lines and dots spill light
    into the dark around them."""

    params = [
        Choice("mode", list(MODES), "bloom", labels=MODES, label="Mode",
               help="Bloom: bright parts glow. Edge glow: edges glow. Classic: the "
                    "original multiscale glow."),
        pct("threshold", 50, "Threshold", help="Only parts brighter than this glow.",
            show_if={"mode": ["bloom", "classic"]}),
        pct("softness", 30, "Softness", help="Fades the glow in gently around the threshold.",
            show_if={"mode": ["bloom", "classic"]}),
        Float("radius", 1, 400, 30, step=1, pixel_unit=True, label="Radius",
              help="Size of the glow in image pixels."),
        pct("spread", 60, "Spread", help="Low: a tight glow. High: a wide haze.",
            show_if={"mode": ["bloom", "edges"]}),
        Float("intensity", 0, 5, 1.2, step=0.05, label="Intensity",
              help="0 turns the glow off."),
        Choice("tint", ["source", "color"], "source", label="Glow color", group="Color",
               labels={"source": "From the picture", "color": "One color"}),
        Color("color", "#4aa3ff", label="Color", group="Color", show_if={"tint": ["color"]}),
        pct("saturation", 100, "Saturation", hi=200, group="Color",
            help="Saturation of the glow (100 = as the picture)."),
        Choice("blend", ["screen", "add"], "screen", label="Blend", group="Color",
               labels={"screen": "Screen (soft)", "add": "Add (hot)"},
               help="Add burns out to white faster."),
        pct("rays", 0, "Light rays", group="Rays",
            help="Streaks of light from a point, like light through mist."),
        pct("ray_length", 40, "Ray length", group="Rays"),
        pct("center_x", 50, "Rays from X", group="Rays"),
        pct("center_y", 50, "Rays from Y", group="Rays"),
        Bool("glow_only", False, label="Glow only",
             help="Show only the glow (for a separate layer with its own blend mode)."),
    ]

    def apply(self, img, p, ctx):
        H, W = img.shape[:2]
        if p["intensity"] <= 0:
            return np.zeros_like(img) if p["glow_only"] else img
        mode, r = p["mode"], p["radius"]
        if mode == "edges":
            light = img * edge_light(img)[..., None]
        else:
            light = img * bright_pass(img, p["threshold"] / 100.0, p["softness"] / 100.0)[..., None]
        light = f32(light)
        # The glow is soft: with its tightest blur at least 2 px wide it is
        # computed on a half (or quarter) size copy and scaled up once.
        tight = r / 8 if mode != "classic" else max(1.0, r / 4) * 0.5
        d = 4 if tight >= 8 else 2 if tight >= 2 else 1
        d = max(1, min(d, H // 8 or 1, W // 8 or 1))
        if d > 1:
            light = f32(cv2.resize(light, (max(1, round(W / d)), max(1, round(H / d))),
                                   interpolation=cv2.INTER_AREA))
            r = r * light.shape[1] / W
        h, w = light.shape[:2]

        if mode == "classic":
            # legacy Glow+ multiscale: four radii, fixed weights, clipped, then added
            glow = _weighted_blurs(light, [max(1.0, rr) * 0.5 for rr in (r / 4, r, r * 2, r * 4)],
                                   [1.4, 1.0, 0.8, 0.4])
            glow = np.clip(glow, 0.0, 1.0) * np.float32(p["intensity"] ** 1.6)
        else:
            s = p["spread"] / 100.0
            weights = np.array([s ** k for k in range(5)], np.float32)
            weights /= weights.sum()
            glow = _weighted_blurs(light, [r / 8, r / 4, r / 2, r, r * 2],
                                   weights * np.float32(p["intensity"] * 2.0))

        if p["rays"] > 0:
            cx, cy = p["center_x"] / 100.0 * w, p["center_y"] / 100.0 * h
            far = float(np.hypot(max(cx, w - cx), max(cy, h - cy)))
            # rays are soft: trace them on a quarter-size copy (of the full picture)
            q = max(1, 4 // d) if min(h, w) >= 64 else 1
            small = cv2.resize(light, (max(1, w // q), max(1, h // q)), interpolation=cv2.INTER_AREA)
            sh, sw = small.shape[:2]
            rays = zoom(small, cx * sw / w, cy * sh / h, p["ray_length"] / 100.0 * far * sw / w)
            rays = cv2.resize(rays, (w, h), interpolation=cv2.INTER_LINEAR)
            glow += rays * np.float32(p["rays"] / 100.0 * 3.0 * p["intensity"])

        glow = f32(glow)
        if p["tint"] == "color":
            glow = gray(glow)[..., None] * np.array(hex_to_rgb01(p["color"]), np.float32)
        if p["saturation"] != 100:
            g = gray(glow)[..., None]
            glow = np.maximum(g + (glow - g) * np.float32(p["saturation"] / 100.0), 0.0)
        glow = f32(glow)
        if d > 1:
            glow = f32(cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR))

        if p["glow_only"]:
            return f32(np.clip(glow, 0.0, 1.0))
        if mode == "classic" or p["blend"] == "add":
            return f32(np.clip(img + glow, 0.0, 1.0))
        return screen(img, glow)
