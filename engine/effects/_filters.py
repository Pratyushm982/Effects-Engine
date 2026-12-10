"""Shared filters for the light and texture effects (not an effect module: the
leading underscore keeps it out of discovery).

All take and return float32 HxW or HxWxC arrays. Large blurs run on a smaller
copy and are scaled back up, so their cost does not grow with the radius.
"""
from __future__ import annotations

import math

import cv2
import numba as nb
import numpy as np


def f32(a: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float32)


def gaussian(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur. Sigmas above 6 px are blurred on a copy shrunk so the
    sigma there is about 3-6 px, then scaled back up (smooth for such radii)."""
    if sigma <= 0.05:
        return img
    h, w = img.shape[:2]
    d = int(sigma // 3) if sigma > 6 else 1
    d = max(1, min(d, h // 2 or 1, w // 2 or 1))
    if d == 1:
        return f32(cv2.GaussianBlur(img, (0, 0), sigma, borderType=cv2.BORDER_REFLECT))
    small = cv2.resize(img, (max(1, round(w / d)), max(1, round(h / d))),
                       interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    small = cv2.GaussianBlur(small, (0, 0), sigma * sw / w, borderType=cv2.BORDER_REFLECT)
    return f32(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR))


def box(img: np.ndarray, radius: float) -> np.ndarray:
    k = int(round(radius)) * 2 + 1
    if k <= 1:
        return img
    return f32(cv2.blur(img, (k, k), borderType=cv2.BORDER_REFLECT))


def _passes(length: float) -> int:
    """Number of halving passes so samples are at most ~1 px apart."""
    return max(1, min(9, math.ceil(math.log2(max(2.0, length)))))


def motion(img: np.ndarray, length: float, angle_deg: float, centered: bool = True) -> np.ndarray:
    """Straight motion blur: the average over a line `length` px long.

    Done by repeated halving: each pass averages the picture with a copy moved
    by half the previous step, so k passes give 2**k evenly spaced samples."""
    if length < 0.5:
        return img
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), -math.sin(a)          # 90° = up
    h, w = img.shape[:2]
    out = img
    step = length
    n = 2 ** _passes(length)
    if centered:   # start half a line back so the blur is centred on the pixel
        sx, sy = -ux * length * (n - 1) / (2 * n), -uy * length * (n - 1) / (2 * n)
        out = cv2.warpAffine(out, np.float32([[1, 0, sx], [0, 1, sy]]), (w, h),
                             flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    for _ in range(_passes(length)):
        step /= 2
        m = np.float32([[1, 0, ux * step], [0, 1, uy * step]])
        moved = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
        out = (out + moved) * np.float32(0.5)
    return f32(out)


def zoom(img: np.ndarray, cx: float, cy: float, length: float) -> np.ndarray:
    """Radial (zoom) blur from (cx, cy): each pixel averages the picture along
    the line toward the centre, `length` px long at the farthest corner and
    shorter nearer the centre. Repeated halving, as in `motion`."""
    h, w = img.shape[:2]
    far = max(math.hypot(max(cx, w - cx), max(cy, h - cy)), 1.0)
    if length < 0.5:
        return img
    total = max(0.02, 1.0 - min(length, far * 0.98) / far)   # smallest sample scale
    out = img
    k = _passes(length)
    for i in range(1, k + 1):
        s = total ** (1.0 / 2 ** i)
        # inverse map: output p samples centre + (p - centre) * s
        m = np.float32([[s, 0, cx * (1 - s)], [0, s, cy * (1 - s)]])
        moved = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderMode=cv2.BORDER_REPLICATE)
        out = (out + moved) * np.float32(0.5)
    return f32(out)


def guided(img: np.ndarray, radius: float, eps: float) -> np.ndarray:
    """Edge-preserving smoothing (guided filter, guided by the picture's own
    gray): flat areas are smoothed, edges stronger than about sqrt(eps) stay."""
    r = int(round(radius))
    if r < 1:
        return img
    k = (2 * r + 1, 2 * r + 1)
    g = f32(img @ np.float32([0.2126, 0.7152, 0.0722])) if img.ndim == 3 else img
    mean_g = cv2.blur(g, k)
    var_g = cv2.blur(g * g, k) - mean_g * mean_g
    out = np.empty_like(img)
    chans = range(img.shape[2]) if img.ndim == 3 else [None]
    for c in chans:
        p = img[..., c] if c is not None else img
        p = f32(p)
        mean_p = cv2.blur(p, k)
        cov = cv2.blur(g * p, k) - mean_g * mean_p
        a = cov / (var_g + eps)
        b = mean_p - a * mean_g
        res = cv2.blur(a, k) * g + cv2.blur(b, k)
        if c is None:
            out = res
        else:
            out[..., c] = res
    return f32(out)


def gray(img: np.ndarray) -> np.ndarray:
    return f32(img @ np.float32([0.2126, 0.7152, 0.0722]))


@nb.njit(cache=True, nogil=True, parallel=True)
def _screen_kernel(below, light):
    h, w, c = below.shape
    out = np.empty_like(below)
    for y in nb.prange(h):
        for x in range(w):
            for k in range(c):
                lv = min(max(light[y, x, k], np.float32(0.0)), np.float32(1.0))
                out[y, x, k] = np.float32(1.0) - (np.float32(1.0) - below[y, x, k]) * \
                    (np.float32(1.0) - lv)
    return out


def screen(below: np.ndarray, light: np.ndarray) -> np.ndarray:
    """Screen blend (light clipped to 0-1), in one pass."""
    if below.ndim == 3 and light.shape == below.shape:
        return _screen_kernel(f32(below), f32(light))
    light = np.clip(light, 0.0, 1.0)
    return f32(1.0 - (1.0 - below) * (1.0 - light))


@nb.njit(cache=True, nogil=True, parallel=True)
def _mix_kernel(img, m, target):
    h, w, c = img.shape
    out = np.empty_like(img)
    for y in nb.prange(h):
        for x in range(w):
            a = m[y, x]
            for k in range(c):
                out[y, x, k] = img[y, x, k] + (target[k] - img[y, x, k]) * a
    return out


def mix_to(img: np.ndarray, mask: np.ndarray, color) -> np.ndarray:
    """img + (color - img) * mask, in one pass (mask HxW, color 3 floats)."""
    return _mix_kernel(f32(img), f32(mask), np.asarray(color, np.float32))
