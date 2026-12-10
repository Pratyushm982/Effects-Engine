"""Image format helpers. Internally the engine uses float32 RGB in 0-1 (D2)."""
from __future__ import annotations

import cv2
import numba as nb
import numpy as np


def check_image(img: np.ndarray) -> None:
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError("image must be an HxWx3 (RGB) or HxWx4 (RGBA) array")
    if img.shape[0] < 1 or img.shape[1] < 1:
        raise ValueError("image is empty")


def split_alpha(img: np.ndarray):
    """uint8 RGB(A) -> (float32 RGB 0-1, alpha uint8 or None)."""
    check_image(img)
    alpha = img[..., 3].copy() if img.shape[2] == 4 else None
    rgb = img[..., :3]
    if rgb.dtype == np.uint8:
        f = rgb.astype(np.float32) * (1.0 / 255.0)
    else:
        f = np.clip(rgb.astype(np.float32), 0.0, 1.0)
    return np.ascontiguousarray(f), alpha


@nb.njit(cache=True, nogil=True, parallel=True)
def _to_u8(rgb, alpha, has_alpha):
    h, w = rgb.shape[:2]
    c = 4 if has_alpha else 3
    out = np.empty((h, w, c), np.uint8)
    for y in nb.prange(h):
        for x in range(w):
            for k in range(3):
                v = rgb[y, x, k]
                if not (v > np.float32(0.0)):                       # NaN -> 0
                    v = np.float32(0.0)
                elif v > np.float32(1.0):
                    v = np.float32(1.0)
                out[y, x, k] = np.uint8(v * np.float32(255.0) + np.float32(0.5))
            if has_alpha:
                out[y, x, 3] = alpha[y, x]
    return out


_NO_ALPHA = np.zeros((1, 1), np.uint8)


def to_uint8(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    """float RGB 0-1 (+ uint8 alpha) -> uint8 RGB(A), rounded, in one pass."""
    if rgb.ndim == 3 and rgb.shape[2] == 3 and rgb.dtype == np.float32:
        a = _NO_ALPHA if alpha is None else np.ascontiguousarray(alpha, dtype=np.uint8)
        return _to_u8(np.ascontiguousarray(rgb), a, alpha is not None)
    out = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    if alpha is not None:
        out = np.dstack([out, alpha])
    return out


def resize(img: np.ndarray, scale: float) -> np.ndarray:
    """Downscale (area) or upscale (nearest) an image by a factor."""
    if abs(scale - 1.0) < 1e-9:
        return img
    h, w = img.shape[:2]
    nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST
    return cv2.resize(img, (nw, nh), interpolation=interp)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 709 luma of float RGB (gamma-encoded), HxW float32."""
    return (rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722).astype(np.float32)
