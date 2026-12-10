"""Error diffusion ("Grain" family): textbook kernels (D5), one method each.

Kernel data: Floyd–Steinberg, Jarvis–Judice–Ninke, Stucki, Burkes, Sierra,
Stevenson–Arce and Atkinson are the published kernels; Diagonal, Kist, Pigeon,
Shiau–Fan 1/3, Xot, the 2-D and "false" Floyd–Steinberg kernels follow the
tables published with the open-source libdither library (data only; our code).
Ostromoukhov uses the SIGGRAPH 2001 variable-coefficient table.

Every method shares: diffusion amount, grain size (spreads taps further),
line emphasis, raster/serpentine scan, error jitter + seed, threshold bias and
scale (or size by columns), then the Color group.
"""
from __future__ import annotations

import numpy as np

from engine.core import Choice, effect

from ._ed_core import diffuse_color, diffuse_ramp
from .common import COLOR_PARAMS, ED_PARAMS, details, run_dither, tone

# name -> (divisor, [(dx, dy, weight), ...]); dx is relative to the scan direction.
KERNELS = {
    "floyd_steinberg": (16, [(1, 0, 7), (-1, 1, 3), (0, 1, 5), (1, 1, 1)]),
    "atkinson": (8, [(1, 0, 1), (2, 0, 1), (-1, 1, 1), (0, 1, 1), (1, 1, 1), (0, 2, 1)]),
    "burkes": (32, [(1, 0, 8), (2, 0, 4), (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4),
                    (2, 1, 2)]),
    "diagonal": (16, [(1, 0, 5), (-1, 1, 2), (0, 1, 3), (1, 1, 6)]),
    "simple_2d": (2, [(1, 0, 1), (0, 1, 1)]),
    "simple_1d": (1, [(1, 0, 1)]),
    "false_floyd_steinberg": (8, [(1, 0, 3), (0, 1, 3), (1, 1, 2)]),
    "jarvis_judice_ninke": (48, [
        (1, 0, 7), (2, 0, 5),
        (-2, 1, 3), (-1, 1, 5), (0, 1, 7), (1, 1, 5), (2, 1, 3),
        (-2, 2, 1), (-1, 2, 3), (0, 2, 5), (1, 2, 3), (2, 2, 1)]),
    "kist": (220, [(1, 0, 90),
                   (-2, 1, 10), (-1, 1, 20), (0, 1, 30), (1, 1, 20), (2, 1, 10),
                   (-2, 2, 10), (-1, 2, 5), (0, 2, 10), (1, 2, 5), (2, 2, 10)]),
    "pigeon": (14, [(1, 0, 2), (2, 0, 1), (-1, 1, 2), (0, 1, 2), (1, 1, 2),
                    (-2, 2, 1), (0, 2, 1), (2, 2, 1)]),
    "fan": (16, [(1, 0, 7), (-2, 1, 1), (-1, 1, 3), (0, 1, 5)]),
    "shiau_fan_1": (16, [(1, 0, 8), (-3, 1, 1), (-2, 1, 1), (-1, 1, 2), (0, 1, 4)]),
    "shiau_fan_3": (8, [(1, 0, 4), (-2, 1, 1), (-1, 1, 1), (0, 1, 2)]),
    "sierra": (32, [(1, 0, 5), (2, 0, 3),
                    (-2, 1, 2), (-1, 1, 4), (0, 1, 5), (1, 1, 4), (2, 1, 2),
                    (-1, 2, 2), (0, 2, 3), (1, 2, 2)]),
    "sierra_lite": (4, [(1, 0, 2), (-1, 1, 1), (0, 1, 1)]),
    "stevenson_arce": (200, [
        (2, 0, 32),
        (-3, 1, 12), (-1, 1, 26), (1, 1, 30), (3, 1, 16),
        (-2, 2, 12), (0, 2, 26), (2, 2, 12),
        (-3, 3, 5), (-1, 3, 12), (1, 3, 12), (3, 3, 5)]),
    "stucki": (42, [(1, 0, 8), (2, 0, 4),
                    (-2, 1, 2), (-1, 1, 4), (0, 1, 8), (1, 1, 4), (2, 1, 2),
                    (-2, 2, 1), (-1, 2, 2), (0, 2, 4), (1, 2, 2), (2, 2, 1)]),
    "two_row_sierra": (16, [(1, 0, 4), (2, 0, 3),
                            (-2, 1, 1), (-1, 1, 2), (0, 1, 3), (1, 1, 2), (2, 1, 1)]),
    "xot": (355, [
        (6, 0, 4), (7, 0, 4),
        (4, 1, 7), (5, 1, 7), (6, 1, 7), (7, 1, 7),
        (3, 2, 4), (4, 2, 7), (5, 2, 7), (6, 2, 7), (7, 2, 7), (8, 2, 4),
        (3, 3, 4), (4, 3, 7), (5, 3, 7), (6, 3, 7), (7, 3, 7), (8, 3, 4),
        (-3, 4, 2), (-2, 4, 2), (1, 4, 3), (2, 4, 3), (4, 4, 7), (5, 4, 8), (6, 4, 8),
        (7, 4, 7),
        (-4, 5, 3), (-3, 5, 3), (-2, 5, 3), (-1, 5, 5), (0, 5, 6), (1, 5, 5), (2, 5, 5),
        (3, 5, 5), (4, 5, 7), (5, 5, 5), (6, 5, 5), (7, 5, 4),
        (-5, 6, 2), (-4, 6, 3), (-3, 6, 3), (-2, 6, 3), (-1, 6, 7), (0, 6, 6), (1, 6, 5),
        (2, 6, 5), (3, 6, 4), (4, 6, 6), (5, 6, 1), (6, 6, 1), (7, 6, 1),
        (-5, 7, 2), (-4, 7, 3), (-3, 7, 3), (-2, 7, 3), (-1, 7, 7), (0, 7, 6), (1, 7, 5),
        (2, 7, 5), (3, 7, 4), (4, 7, 6), (5, 7, 1), (6, 7, 1), (7, 7, 1), (8, 7, 1),
        (-4, 8, 3), (-3, 8, 3), (-2, 8, 3), (-1, 8, 5), (0, 8, 6), (1, 8, 5), (2, 8, 5),
        (3, 8, 5), (4, 8, 5), (5, 8, 1), (6, 8, 1), (7, 8, 1), (8, 8, 1),
        (-3, 9, 2), (-2, 9, 2), (1, 9, 3), (2, 9, 3), (6, 9, 1), (7, 9, 1)]),
}

# Ostromoukhov, "A Simple and Efficient Error-Diffusion Algorithm", SIGGRAPH 2001:
# coefficients (right, down-left, down) for input levels 0..127; mirrored above.
from .error_tables import OSTROMOUKHOV  # noqa: E402


def five_band_table() -> np.ndarray:
    """Ostromoukhov's table averaged over 5 tone bands (smoother switching)."""
    t = OSTROMOUKHOV / OSTROMOUKHOV.sum(1, keepdims=True)
    out = np.empty_like(t)
    for lo, hi in zip(np.linspace(0, 128, 6)[:-1].astype(int), np.linspace(0, 128, 6)[1:].astype(int)):
        out[lo:hi] = t[lo:hi].mean(0)
    return out * 1000.0


def taps(name: str, grain: int = 1) -> list[tuple[int, int, float]]:
    div, tl = KERNELS[name]
    g = max(1, int(grain))
    return [(dx * g, dy * g, w / div) for dx, dy, w in tl]


def pack(kernels: list[list[tuple]]):
    """List of tap lists -> padded (K, T) arrays dxs, dys, ws."""
    t = max(len(k) for k in kernels)
    dxs = np.zeros((len(kernels), t), np.int64)
    dys = np.zeros((len(kernels), t), np.int64)
    ws = np.zeros((len(kernels), t), np.float32)
    for i, k in enumerate(kernels):
        for j, (dx, dy, w) in enumerate(k):
            dxs[i, j], dys[i, j], ws[i, j] = dx, dy, w
    return dxs, dys, ws


NO_SEL = np.zeros((1, 1), np.int8)
NO_JIT = np.zeros((1, 1), np.float32)


def jitter(p: dict, shape) -> np.ndarray:
    amt = p.get("error_jitter", 0) / 100.0
    if amt <= 0:
        return NO_JIT
    rng = np.random.default_rng(int(p.get("jitter_seed", 0)) + 7919)
    return (rng.standard_normal(shape) * 0.25 * amt).astype(np.float32)


def diffuse(work, color, p, kernels, sel=NO_SEL, ostro_table=None) -> np.ndarray:
    """Run error diffusion on `work` with the given kernels and the shared params."""
    dxs, dys, ws = pack(kernels)
    ostro = ostro_table is not None
    table = ostro_table if ostro else OSTROMOUKHOV
    args = (dxs, dys, ws, np.ascontiguousarray(sel, dtype=np.int8), jitter(p, work.shape[:2]),
            p.get("scan", "raster") == "serpentine", p.get("amount", 100) / 100.0,
            p.get("threshold_bias", 0) / 255.0, 0.5, ostro, table)
    if color.kind == "ramp":
        idx = diffuse_ramp(tone(work), color.size, *args)
        return color.palette[idx]
    mode = 2 if color.kind == "levels" else (1 if color.metric == "oklab" else 0)
    pal = color.palette if len(color.palette) else np.zeros((1, 3), np.float32)
    lab = color.lab if len(color.lab) else np.zeros((1, 3), np.float32)
    return diffuse_color(work, mode, pal.astype(np.float32), lab.astype(np.float32),
                         color.levels.astype(np.float32), *args)


# id suffix, label, summary, kernel, order, more
METHODS = [
    ("floyd_steinberg", "Floyd–Steinberg", "The classic: fine, even grain", 1, False),
    ("atkinson", "Atkinson", "Crisp and bright, loses some shadow detail", 2, False),
    ("burkes", "Burkes", "Medium grain, well balanced", 10, True),
    ("diagonal", "Diagonal Diffusion", "Woven, maze-like texture", 11, True),
    ("simple_2d", "Simple 2-D", "Tight checkerboard grain, many specks", 12, True),
    ("false_floyd_steinberg", "False Floyd–Steinberg", "Fine grain with a more regular pattern", 13, True),
    ("jarvis_judice_ninke", "Jarvis–Judice–Ninke", "Soft and smooth, widely spread", 14, True),
    ("kist", "Kist", "Even grain from a wide kernel", 15, True),
    ("ostromoukhov", "Ostromoukhov", "Adapts to each tone for cleaner grain", 16, True),
    ("pigeon", "Pigeon", "Bold clumps, few loose specks", 17, True),
    ("shiau_fan_1", "Shiau–Fan 1", "Fine and even, close to Floyd–Steinberg", 18, True),
    ("shiau_fan_3", "Shiau–Fan 3", "Fine grain, a little more speckled", 19, True),
    ("sierra", "Sierra", "Smooth, few diagonal streaks", 20, True),
    ("sierra_lite", "Sierra Lite", "Simple and crisp, fine grain", 21, True),
    ("stevenson_arce", "Stevenson–Arce", "Widest classic spread: coarse and even", 22, True),
    ("stucki", "Stucki", "Smooth and wide, clean edges", 23, True),
    ("two_row_sierra", "Two-Row Sierra", "Balanced, slightly stringy", 24, True),
    ("xot", "Xot", "Large solid shapes, almost no fine grain", 25, True),
    ("fan", "Fan", "Fine grain, spread a little wider to the left", 26, True),
    ("simple_1d", "Simple 1-D", "Error only goes right: rough horizontal runs", 27, True),
]


def _make(key: str, label: str, summary: str, order: int, more: bool):
    extra = []
    if key == "ostromoukhov":
        extra = [Choice("coefficients", ["five_bands", "published"], "five_bands",
                        label="Coefficients", labels={"five_bands": "Five bands",
                                                      "published": "Published table"},
                        help="Published: the full per-tone table. Five bands: averaged into "
                             "five tone bands for smoother transitions.")]

    class _ED:
        __doc__ = f"{label}: {summary.lower()}."
        params = [*ED_PARAMS[:3], *extra, *ED_PARAMS[3:], *details(), *COLOR_PARAMS]

        def apply(self, img, p, ctx):
            return run_dither(img, p, ctx, self._core, bias_in_core=True)

        @staticmethod
        def _core(work, color, p, ctx):
            if key == "ostromoukhov":
                table = OSTROMOUKHOV if p["coefficients"] == "published" else five_band_table()
                return diffuse(work, color, p, [taps("floyd_steinberg")], ostro_table=table)
            return diffuse(work, color, p, [taps(key, p["grain_size"])])

    _ED.__name__ = _ED.__qualname__ = "ED_" + key
    return effect(id=f"dither.{key}", label=label, category="Grain", stage="dither",
                  summary=summary, order=order, more=more, time_budget_s=1.5,
                  scale_tolerance=0.08)(_ED)


for _m in METHODS:
    _make(*_m)
