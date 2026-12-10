"""Tone and color adjustments (the Source tab)."""
import cv2
import numba as nb
import numpy as np

from engine.core import Float, effect
from engine.core.image import luminance


@nb.njit(cache=True, nogil=True, parallel=True)
def _adjust_kernel(img, levels, bp, span, gamma_on, inv_gamma, bright, contrast_on, k,
                   shadows, highlights, mid_on, mid_exp, sat, invert, clip_end):
    """Adjust's per-pixel steps in order (levels, gamma, brightness, contrast,
    shadows/highlights, midtones, saturation, invert), one pass."""
    h, w, _ = img.shape
    out = np.empty_like(img)
    zero, one, half = np.float32(0.0), np.float32(1.0), np.float32(0.5)
    for y in nb.prange(h):
        for xx in range(w):
            r, g, b = img[y, xx, 0], img[y, xx, 1], img[y, xx, 2]
            if levels:
                r = min(max((r - bp) / span, zero), one)
                g = min(max((g - bp) / span, zero), one)
                b = min(max((b - bp) / span, zero), one)
            if gamma_on:
                r = min(max(r, zero), one) ** inv_gamma
                g = min(max(g, zero), one) ** inv_gamma
                b = min(max(b, zero), one) ** inv_gamma
            r += bright
            g += bright
            b += bright
            if contrast_on:
                r = (r - half) * k + half
                g = (g - half) * k + half
                b = (b - half) * k + half
            if shadows != 0.0 or highlights != 0.0:
                lum = r * np.float32(0.2126) + g * np.float32(0.7152) + b * np.float32(0.0722)
                lum = min(max(lum, zero), one)
                d = half * (shadows * (one - lum) ** 2 + highlights * lum * lum)
                r += d
                g += d
                b += d
            if mid_on:
                r = min(max(r, zero), one) ** mid_exp
                g = min(max(g, zero), one) ** mid_exp
                b = min(max(b, zero), one) ** mid_exp
            if sat != 0.0:
                lum = r * np.float32(0.2126) + g * np.float32(0.7152) + b * np.float32(0.0722)
                r = lum + (r - lum) * (one + sat)
                g = lum + (g - lum) * (one + sat)
                b = lum + (b - lum) * (one + sat)
            if invert > 0.0:
                r = r + (one - np.float32(2.0) * r) * invert
                g = g + (one - np.float32(2.0) * g) * invert
                b = b + (one - np.float32(2.0) * b) * invert
            if clip_end:
                r = min(max(r, zero), one)
                g = min(max(g, zero), one)
                b = min(max(b, zero), one)
            out[y, xx, 0] = r
            out[y, xx, 1] = g
            out[y, xx, 2] = b
    return out


@effect(id="tone.adjust", label="Adjust", category="Tone", stage="source",
        time_budget_s=0.5, scale_tolerance=0.01)
class Adjust:
    """Levels, gamma, brightness/contrast, tone ranges, hue/saturation, invert."""

    params = [
        Float("black_point", 0.0, 1.0, 0.0, group="Levels"),
        Float("white_point", 0.0, 1.0, 1.0, group="Levels"),
        Float("gamma", 0.2, 5.0, 1.0, group="Levels"),
        Float("brightness", -1.0, 1.0, 0.0),
        Float("contrast", -1.0, 1.0, 0.0),
        Float("shadows", -1.0, 1.0, 0.0, group="Tone ranges"),
        Float("midtones", -1.0, 1.0, 0.0, group="Tone ranges"),
        Float("highlights", -1.0, 1.0, 0.0, group="Tone ranges"),
        Float("hue", -180.0, 180.0, 0.0, step=1.0, unit="°", group="Color"),
        Float("saturation", -1.0, 1.0, 0.0, group="Color"),
        Float("invert", 0.0, 1.0, 0.0, label="Invert amount"),
    ]

    def apply(self, img, p, ctx):
        if img.ndim == 3 and img.shape[2] == 3 and img.size >= 3 * 4096:
            return self._fast(img, p)
        return self._numpy(img, p)

    @staticmethod
    def _fast(img, p):
        """The same steps, fused into one or two passes (Numba)."""
        bp, wp = p["black_point"], p["white_point"]
        levels = bp > 0.0 or wp < 1.0
        wp = max(wp, bp + 1e-3)
        c = p["contrast"]
        k = 1.0 + c if c < 0 else 1.0 + 3.0 * c
        f = np.float32
        first = (levels, f(bp), f(wp - bp), p["gamma"] != 1.0, f(1.0 / p["gamma"]),
                 f(0.5 * p["brightness"]), c != 0.0, f(k), f(p["shadows"]), f(p["highlights"]),
                 p["midtones"] != 0.0, f(2.0 ** (-p["midtones"])))
        x = np.ascontiguousarray(img, dtype=np.float32)
        if p["hue"] != 0.0:
            x = _adjust_kernel(x, *first, f(0.0), f(0.0), True)
            hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + p["hue"]) % 360.0
            x = np.ascontiguousarray(cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB))
            return _adjust_kernel(x, False, f(0), f(1), False, f(1), f(0), False, f(1), f(0),
                                  f(0), False, f(1), f(p["saturation"]), f(p["invert"]), True)
        return _adjust_kernel(x, *first, f(p["saturation"]), f(p["invert"]), True)

    @staticmethod
    def _numpy(img, p):
        x = img
        bp, wp = p["black_point"], p["white_point"]
        if bp > 0.0 or wp < 1.0:
            wp = max(wp, bp + 1e-3)
            x = np.clip((x - bp) / (wp - bp), 0.0, 1.0)
        if p["gamma"] != 1.0:
            x = np.power(np.clip(x, 0.0, 1.0), 1.0 / p["gamma"])
        if p["brightness"] != 0.0:
            x = x + 0.5 * p["brightness"]
        c = p["contrast"]
        if c != 0.0:
            k = 1.0 + c if c < 0 else 1.0 + 3.0 * c
            x = (x - 0.5) * k + 0.5
        s, m, h = p["shadows"], p["midtones"], p["highlights"]
        if s or h:
            lum = np.clip(luminance(x), 0.0, 1.0)[..., None]
            x = x + 0.5 * (s * (1.0 - lum) ** 2 + h * lum ** 2)
        if m:
            x = np.power(np.clip(x, 0.0, 1.0), 2.0 ** (-m))
        if p["hue"] != 0.0:
            hsv = cv2.cvtColor(np.clip(x, 0, 1).astype(np.float32), cv2.COLOR_RGB2HSV)
            hsv[..., 0] = (hsv[..., 0] + p["hue"]) % 360.0
            x = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        if p["saturation"] != 0.0:
            lum = luminance(x)[..., None]
            x = lum + (x - lum) * (1.0 + p["saturation"])
        if p["invert"] > 0.0:
            x = x + (1.0 - 2.0 * x) * p["invert"]
        return np.clip(x, 0.0, 1.0).astype(np.float32, copy=False)
