"""Layer blend modes (E1). `below` is the picture under the layer, `above` the
layer's output; both float32 RGB 0-1. Formulas follow the W3C compositing spec
(separable modes), so they match common image editors."""
from __future__ import annotations

import numpy as np


def _soft_light(b, a):
    d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
    return np.where(a <= 0.5, b - (1 - 2 * a) * b * (1 - b), b + (2 * a - 1) * (d - b))


def _hard_light(b, a):
    return np.where(a <= 0.5, 2 * a * b, 1 - 2 * (1 - a) * (1 - b))


def _dodge(b, a):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(1.0, b / np.maximum(1e-6, 1 - a))
    return np.where(b <= 0, 0.0, np.where(a >= 1, 1.0, r))


def _burn(b, a):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = 1 - np.minimum(1.0, (1 - b) / np.maximum(1e-6, a))
    return np.where(b >= 1, 1.0, np.where(a <= 0, 0.0, r))


MODES = {  # id -> (label, fn(below, above))
    "normal": ("Normal", lambda b, a: a),
    "multiply": ("Multiply", lambda b, a: a * b),
    "screen": ("Screen", lambda b, a: 1 - (1 - a) * (1 - b)),
    "overlay": ("Overlay", lambda b, a: _hard_light(a, b)),
    "soft_light": ("Soft Light", _soft_light),
    "hard_light": ("Hard Light", _hard_light),
    "color_dodge": ("Color Dodge", _dodge),
    "color_burn": ("Color Burn", _burn),
    "darken": ("Darken", np.minimum),
    "lighten": ("Lighten", np.maximum),
    "difference": ("Difference", lambda b, a: np.abs(a - b)),
    "exclusion": ("Exclusion", lambda b, a: a + b - 2 * a * b),
    "linear_burn": ("Linear Burn", lambda b, a: np.maximum(0.0, a + b - 1)),
    "add": ("Linear Dodge (Add)", lambda b, a: np.minimum(1.0, a + b)),
}
BLEND_MODES = tuple(MODES)


def blend(below: np.ndarray, above: np.ndarray, mode: str = "normal",
          opacity: float = 1.0) -> np.ndarray:
    """Composite `above` over `below` with a blend mode and an opacity 0-1."""
    if mode not in MODES:
        raise ValueError(f"unknown blend mode {mode!r}")
    if mode == "normal":
        mixed = above
    else:
        b = np.clip(below, 0.0, 1.0)
        mixed = MODES[mode][1](b, np.clip(above, 0.0, 1.0)).astype(np.float32)
    if opacity >= 1.0:
        return mixed
    if opacity <= 0.0:
        return below
    return below + (mixed - below) * np.float32(opacity)
