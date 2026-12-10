"""Color-space conversions (sRGB <-> linear <-> Oklab). Arrays are float32, last axis = 3."""
from __future__ import annotations

import numba as nb
import numpy as np

_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929],
                [0.2119034982, 0.6806995451, 0.1073969566],
                [0.0883024619, 0.2817188376, 0.6299787005]], dtype=np.float64)
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720406],
                [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]], dtype=np.float64)
_M2_INV = np.linalg.inv(_M2)
_M1_INV = np.linalg.inv(_M1)


def srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float64), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


_BIG = 4096          # pixels; larger arrays use the parallel kernel


@nb.njit(cache=True, nogil=True, parallel=True)
def _oklab_kernel(flat, m1, m2):
    n = flat.shape[0]
    out = np.empty((n, 3), np.float32)
    third = 1.0 / 3.0
    for i in nb.prange(n):
        lin0 = 0.0
        lin1 = 0.0
        lin2 = 0.0
        for c in range(3):
            v = min(max(np.float64(flat[i, c]), 0.0), 1.0)
            v = v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4
            if c == 0:
                lin0 = v
            elif c == 1:
                lin1 = v
            else:
                lin2 = v
        l_ = (m1[0, 0] * lin0 + m1[0, 1] * lin1 + m1[0, 2] * lin2) ** third
        m_ = (m1[1, 0] * lin0 + m1[1, 1] * lin1 + m1[1, 2] * lin2) ** third
        s_ = (m1[2, 0] * lin0 + m1[2, 1] * lin1 + m1[2, 2] * lin2) ** third
        for c in range(3):
            out[i, c] = m2[c, 0] * l_ + m2[c, 1] * m_ + m2[c, 2] * s_
    return out


def srgb_to_oklab(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb)
    if arr.ndim >= 2 and arr.shape[-1] == 3 and arr.size >= 3 * _BIG:
        flat = np.ascontiguousarray(arr.reshape(-1, 3), dtype=np.float32)
        return _oklab_kernel(flat, _M1, _M2).reshape(arr.shape)
    lin = srgb_to_linear(arr)
    lms = np.cbrt(lin @ _M1.T)
    return (lms @ _M2.T).astype(np.float32)


def oklab_to_srgb(lab: np.ndarray) -> np.ndarray:
    lms = (np.asarray(lab, dtype=np.float64) @ _M2_INV.T) ** 3
    return linear_to_srgb(lms @ _M1_INV.T).astype(np.float32)


def luma(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of gamma-encoded RGB."""
    rgb = np.asarray(rgb, dtype=np.float32)
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722
