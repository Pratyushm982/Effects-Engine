"""Glitch dither family: Block Shift, Artifact Blocks, Tape Wobble, Threshold
Noise and Radial Threshold.

Ports of the legacy glitch styles (renamed per D7), now seeded and resolution
independent. Each one breaks the picture up (shifted bands, flattened blocks,
jittered rows, noise) and then picks the output colors from the Color group.
The untouched parts are dithered with the method's "Dither" choice; glitched
parts can be hard cut (no dither, just the nearest color).

Randomness comes from the render seed, the node and the "Variation" number, so
the same settings always give the same glitch, at any preview scale.
"""
from __future__ import annotations

import numpy as np

from engine.core import Bool, Choice, Float, Int, effect

from ._threshold import apply_map, edge_strength, tile
from .common import COLOR_PARAMS, details, paint_mask, pct, run_dither, tone
from .noise import blue_noise
from .ordered import bayer

CATEGORY = "Glitch dither"
BASES = {"none": "None (hard)", "bayer": "Bayer", "noise": "Blue noise"}


def base_param(default: str) -> Choice:
    return Choice("base", list(BASES), default, label="Dither", labels=BASES,
                  help="How the untouched parts are dithered.")


def variation_param() -> Int:
    return Int("variation", 0, 9999, 0, label="Variation",
               help="Pick another random layout with the same settings.")


def base_map(base: str, h: int, w: int) -> np.ndarray:
    if base == "bayer":
        return tile(bayer(4), h, w)
    if base == "noise":
        return tile(blue_noise(), h, w)
    return np.full((h, w), 0.5, np.float32)


def _rng(ctx, p, salt):
    return ctx.rng(f"{salt}|{p['variation']}")


def _px(p, name, minimum=1):
    """A pixel-unit param in working pixels."""
    return max(minimum, int(round(p[name] * p["_work_scale"])))


# -- Block Shift -----------------------------------------------------------------------
@effect(id="dither.block_shift", label="Block Shift", category=CATEGORY, stage="dither",
        order=1, summary="Bands torn sideways, like a broken signal", time_budget_s=0.8)
class BlockShift:
    """Random bands slide sideways (or up and down) with a hard cut."""

    params = [Choice("direction", ["horizontal", "vertical"], "horizontal", label="Direction",
                     labels={"horizontal": "Horizontal", "vertical": "Vertical"}),
              Int("band", 2, 200, 24, pixel_unit=True, label="Band size",
                  help="Height of each band in image pixels."),
              pct("amount", 40, "Amount", help="Share of bands that are shifted."),
              pct("shift", 15, "Max shift", help="Largest shift, as a share of the width."),
              Bool("hard_cut", True, label="Hard-cut shifted bands",
                   help="Shifted bands lose their dither and snap to the nearest color."),
              base_param("noise"), variation_param(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        vertical = p["direction"] == "vertical"
        src = work.transpose(1, 0, 2) if vertical else work
        h, w = src.shape[:2]
        band = _px(p, "band")
        n = -(-h // band)
        rng = _rng(ctx, p, "block")
        hit = rng.random(n) < p["amount"] / 100.0
        reach = int(round(p["shift"] / 100.0 * w))
        shifts = rng.integers(-reach, reach + 1, n) if reach else np.zeros(n, np.int64)
        out = src.copy()
        m = base_map(p["base"], h, w)
        for i in np.flatnonzero(hit):
            rows = slice(i * band, min(h, (i + 1) * band))
            out[rows] = np.roll(src[rows], int(shifts[i]), axis=1)
            if p["hard_cut"]:
                m[rows] = 0.5
        if vertical:
            out, m = out.transpose(1, 0, 2), m.T
        return apply_map(np.ascontiguousarray(out), color, np.ascontiguousarray(m))


# -- Artifact Blocks -------------------------------------------------------------------
@effect(id="dither.artifact_blocks", label="Artifact Blocks", category=CATEGORY,
        stage="dither", order=2, summary="Random squares flattened to one color",
        time_budget_s=0.8)
class ArtifactBlocks:
    """Like a stream that lost data: random blocks collapse to a single color."""

    params = [Int("block", 2, 200, 16, pixel_unit=True, label="Block size",
                  help="Block size in image pixels."),
              pct("amount", 60, "Amount", help="Share of blocks that are flattened."),
              Choice("fill", ["flat", "threshold"], "flat", label="Block fill",
                     labels={"flat": "Average color", "threshold": "Ink or paper"},
                     help="Average color: the block's mean, matched to the palette. "
                          "Ink or paper: the darkest or lightest color."),
              base_param("noise"), variation_param(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        b = _px(p, "block", 2)
        ny, nx = -(-h // b), -(-w // b)
        pad = np.pad(work, ((0, ny * b - h), (0, nx * b - w), (0, 0)), mode="edge")
        means = pad.reshape(ny, b, nx, b, 3).mean(axis=(1, 3))
        hit = _rng(ctx, p, "artifact").random((ny, nx)) < p["amount"] / 100.0

        def up(a):
            return np.repeat(np.repeat(a, b, 0), b, 1)[:h, :w]

        mask = up(hit)
        flat = up(means).astype(np.float32)
        m = np.where(mask, np.float32(0.5), base_map(p["base"], h, w))
        out = apply_map(np.where(mask[..., None], flat, work), color, m)
        if p["fill"] == "threshold":
            ink = paint_mask((tone(flat) < 0.5).astype(np.float32), color)
            out = np.where(mask[..., None], ink, out)
        return out


# -- Tape Wobble -----------------------------------------------------------------------
@effect(id="dither.tape_wobble", label="Tape Wobble", category=CATEGORY, stage="dither",
        order=3, summary="Jittery rows and noise, like a worn tape", time_budget_s=0.8)
class TapeWobble:
    """Rows jump left and right in bands, with a veil of noise, then snap to
    the colors (a hard, high-contrast look by default)."""

    params = [Int("band", 1, 200, 32, pixel_unit=True, label="Band size",
                  help="Height of each jittering band in image pixels."),
              Int("wobble", 0, 200, 50, unit="%", label="Wobble",
                  help="How far bands jump, as a share of the band size."),
              pct("noise", 15, "Noise", help="Veil of random noise over the picture."),
              base_param("none"), variation_param(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        band = _px(p, "band")
        n = -(-h // band)
        rng = _rng(ctx, p, "tape")
        jitter = np.rint(rng.standard_normal(n) * band * p["wobble"] / 100.0).astype(np.int64)
        out = work.copy()
        for i in np.flatnonzero(jitter):
            rows = slice(i * band, min(h, (i + 1) * band))
            out[rows] = np.roll(work[rows], int(jitter[i]), axis=1)
        k = p["noise"] / 100.0
        if k > 0:
            veil = rng.random((h, w, 1), dtype=np.float32)
            out = out * (1.0 - k) + veil * k
        return apply_map(out.astype(np.float32), color, base_map(p["base"], h, w))


# -- Threshold Noise -------------------------------------------------------------------
@effect(id="dither.threshold_noise", label="Threshold Noise", category=CATEGORY,
        stage="dither", order=4, summary="Hard threshold broken up by static",
        time_budget_s=0.8)
class ThresholdNoise:
    """Random static added before a hard threshold. Low strength gives a
    speckled edge; high strength dissolves the picture into noise."""

    params = [pct("strength", 25, "Strength", help="Strength of the static."),
              pct("coverage", 100, "Coverage", help="Share of pixels that get static."),
              pct("edge_focus", 0, "Edge focus",
                  help="Puts the static on edges and keeps flat areas clean."),
              base_param("none"), variation_param(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        rng = _rng(ctx, p, "static")
        noise = rng.standard_normal((h, w), dtype=np.float32) * (p["strength"] / 100.0)
        if p["coverage"] < 100:
            noise *= rng.random((h, w), dtype=np.float32) < p["coverage"] / 100.0
        if p["edge_focus"] > 0:
            ef = p["edge_focus"] / 100.0
            noise *= (1.0 - ef) + ef * edge_strength(work)
        out = np.clip(work + noise[..., None], 0.0, 1.0)
        return apply_map(out, color, base_map(p["base"], h, w))


# -- Radial Threshold ------------------------------------------------------------------
@effect(id="dither.radial_threshold", label="Radial Threshold", category=CATEGORY,
        stage="dither", order=5, summary="Static that bursts out from a point",
        time_budget_s=0.8)
class RadialThreshold:
    """Static that is strongest at a centre point and fades outward (or the
    reverse), before a hard threshold."""

    params = [pct("strength", 30, "Strength", help="Strength of the static at its peak."),
              Float("falloff", 0.5, 4.0, 1.6, step=0.1, label="Falloff",
                    help="Higher = the static fades faster away from the centre."),
              pct("center_x", 50, "Center X"), pct("center_y", 50, "Center Y"),
              Bool("invert", False, label="Static at the edges",
                   help="Clean centre, static toward the edges."),
              base_param("none"), variation_param(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        cy, cx = p["center_y"] / 100.0 * h, p["center_x"] / 100.0 * w
        yy, xx = np.ogrid[0:h, 0:w]
        dist = np.hypot(yy + 0.5 - cy, xx + 0.5 - cx)
        far = max(np.hypot(max(cy, h - cy), max(cx, w - cx)), 1e-6)
        mask = np.clip(1.0 - dist / far, 0.0, 1.0) ** p["falloff"]
        if p["invert"]:
            mask = 1.0 - mask
        s = p["strength"] / 100.0
        noise = _rng(ctx, p, "radial").uniform(-s, s, (h, w)).astype(np.float32)
        out = np.clip(work + (noise * mask)[..., None], 0.0, 1.0)
        return apply_map(out.astype(np.float32), color, base_map(p["base"], h, w))
