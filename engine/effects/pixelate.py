"""Pixelate: port of the legacy Pixelate+ (block average, median "poster",
centre sample "grid", and the contrast-adaptive mode, now a quadtree:
detailed areas get smaller blocks). Blocks are measured in image pixels."""
from __future__ import annotations

import numpy as np

from engine.core import Choice, Int, effect
from engine.dither.common import pct

from ._filters import f32

MODES = {"average": "Average", "median": "Median (posterized)", "center": "Center sample",
         "adaptive": "Adaptive (detail)"}


def _blocks(img, b):
    """Padded picture reshaped to (rows, b, cols, b, 3)."""
    h, w = img.shape[:2]
    ny, nx = -(-h // b), -(-w // b)
    pad = np.pad(img, ((0, ny * b - h), (0, nx * b - w), (0, 0)), mode="edge")
    return pad.reshape(ny, b, nx, b, img.shape[2])


def _up(a, b, h, w):
    return np.repeat(np.repeat(a, b, 0), b, 1)[:h, :w]


@effect(id="texture.pixelate", label="Pixelate", category="Texture", order=4,
        summary="Big flat pixels", time_budget_s=1.0)
class Pixelate:
    """Turns the picture into square blocks of one color each."""

    params = [Choice("mode", list(MODES), "average", labels=MODES, label="Mode",
                     help="Adaptive uses smaller blocks where there is detail."),
              Int("size", 1, 256, 8, pixel_unit=True, label="Block size",
                  help="Block size in image pixels. 1 turns it off."),
              pct("detail", 50, "Detail", show_if={"mode": ["adaptive"]},
                  help="Higher splits more blocks to keep detail."),
              pct("strength", 100, "Strength", help="Mix with the original picture.")]

    def apply(self, img, p, ctx):
        b = int(round(p["size"]))
        k = p["strength"] / 100.0
        if b <= 1 or k <= 0:
            return img
        h, w = img.shape[:2]
        mode = p["mode"]
        if mode == "adaptive":
            out = self._adaptive(img, b, p["detail"] / 100.0)
        else:
            blk = _blocks(img, b)
            if mode == "average":
                cell = blk.mean(axis=(1, 3))
            elif mode == "median":
                ny, _, nx, _, c = blk.shape
                cell = np.median(blk.transpose(0, 2, 4, 1, 3).reshape(ny, nx, c, b * b), -1)
            else:
                c = b // 2
                cell = blk[:, c, :, c]
            out = _up(cell, b, h, w)
        out = f32(out)
        return out if k >= 1 else f32(img * (1 - k) + out * k)

    @staticmethod
    def _adaptive(img, b, detail):
        """Quadtree: a block is split in four while its colors vary more than
        the Detail limit allows, down to an eighth of the size (min 2 px).
        Decisions are made on the grid of the smallest blocks, from their
        means and mean squares, then scaled up once."""
        h, w = img.shape[:2]
        limit = np.float32(0.25 * (1.0 - detail) ** 2 + 0.002)
        sizes = [b]
        while sizes[-1] // 2 >= max(2, b // 8):
            sizes.append(sizes[-1] // 2)
        s0 = sizes[-1]
        H, W = -(-h // b) * b, -(-w // b) * b       # pad to the coarse grid
        pad = np.pad(img, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
        blk = pad.reshape(H // s0, s0, W // s0, s0, 3)
        m1 = blk.mean(axis=(1, 3))
        m2 = (blk * blk).mean(axis=(1, 3))
        out = m1
        gh, gw = m1.shape[:2]
        for s in sizes[-2::-1]:                     # coarser blocks win if flat enough
            f = s // s0
            e1 = m1.reshape(gh // f, f, gw // f, f, 3).mean(axis=(1, 3))
            e2 = m2.reshape(gh // f, f, gw // f, f, 3).mean(axis=(1, 3))
            flat = (e2 - e1 * e1).max(-1) <= limit
            out = np.where(_up(flat, f, gh, gw)[..., None], _up(e1, f, gh, gw), out)
        return _up(out, s0, H, W)[:h, :w]
