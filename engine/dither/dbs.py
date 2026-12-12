"""Direct Binary Search (Analoui & Allebach): start from an error-diffused
black-and-white picture, then flip single pixels whenever that lowers the
difference between the blurred result and the blurred picture (a Gaussian
model of the eye). The objective filter sets that blur. Toggle-only search,
at most a few passes: fine, very even black-and-white grain."""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np

from engine.core import Choice, effect

from ._ed_core import diffuse_ramp
from .common import COLOR_PARAMS, details, paint_mask, run_dither, tone
from .grain import NO_JIT, NO_SEL, pack, taps
from .error_tables import OSTROMOUKHOV

SIGMAS = {str(i + 1): s for i, s in enumerate((0.7, 1.0, 1.3, 1.6, 2.0, 2.5, 3.0))}


@nb.njit(cache=True, nogil=True)
def _search(halftone, cep, cpp, r, passes):
    h, w = halftone.shape
    c0 = cpp[r, r]
    for _ in range(passes):
        changed = 0
        for y in range(h):
            for x in range(w):
                a0 = 1.0 - 2.0 * halftone[y, x]        # +1 turns ink on, -1 turns it off
                de = 2.0 * a0 * cep[y, x] + c0
                if de < -1e-9:
                    halftone[y, x] = 1.0 - halftone[y, x]
                    changed += 1
                    for dy in range(-r, r + 1):
                        yy = y + dy
                        if yy < 0 or yy >= h:
                            continue
                        for dx in range(-r, r + 1):
                            xx = x + dx
                            if 0 <= xx < w:
                                cep[yy, xx] += a0 * cpp[r + dy, r + dx]
        if changed == 0:
            break
    return halftone


@effect(id="dither.dbs", label="Direct Binary Search", category="Noise & space-filling", stage="dither",
        order=7, summary="Refined, very even black-and-white grain", time_budget_s=3.0)
class DirectBinarySearch:
    params = [Choice("filter", list(SIGMAS), "2", label="Objective filter",
                     labels={k: f"Filter {k}" for k in SIGMAS},
                     help="Blur of the eye model: higher = smoother, rounder clusters."),
              *details(columns=False), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        t = tone(work).astype(np.float64)
        dxs, dys, ws = pack([taps("floyd_steinberg")])
        ink_idx = diffuse_ramp(t.astype(np.float32), 2, dxs, dys, ws, NO_SEL, NO_JIT, True, 1.0,
                               0.0, 0.5, False, OSTROMOUKHOV)
        ht = ink_idx.astype(np.float64)                 # 1 = light (paper), 0 = ink
        sigma = SIGMAS[p["filter"]]
        sa = sigma * np.sqrt(2.0)
        r = int(np.ceil(3 * sa))
        g = cv2.getGaussianKernel(2 * r + 1, sa)
        cpp = (g @ g.T)
        cpp = cpp / cpp[r, r]
        err = ht - t
        cep = cv2.filter2D(err, -1, cpp, borderType=cv2.BORDER_CONSTANT)
        ht = _search(ht, cep, cpp, r, 4)
        return paint_mask((1.0 - ht).astype(np.float32), color)
