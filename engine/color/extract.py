"""Palette extraction: median cut, k-means and Wu's quantizer (all public algorithms)."""
from __future__ import annotations

import cv2
import numpy as np

from .palettes import to_array, to_hex

METHODS = ("median_cut", "kmeans", "wu")
_FIXED = {
    "bw": ["#000000", "#ffffff"],
    "rgb": ["#ff0000", "#00ff00", "#0000ff"],
    "cmy": ["#00ffff", "#ff00ff", "#ffff00"],
}


def _sample(img: np.ndarray, max_side: int = 64) -> np.ndarray:
    """Pixels of a small area-downscaled copy, as (N, 3) float32.

    The copy is small and rounded to 6 bits per channel, so a half-size preview
    and the full-resolution export extract the same palette."""
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    px = np.asarray(img[..., :3], dtype=np.float32).reshape(-1, 3)
    return np.ascontiguousarray(np.round(np.clip(px, 0, 1) * 63.0) / 63.0, dtype=np.float32)


def median_cut(px: np.ndarray, n: int) -> np.ndarray:
    boxes = [px]
    while len(boxes) < n:
        # split the box with the largest (range x pixel count)
        scores = [(np.ptp(b, axis=0).max() * len(b)) if len(b) > 1 else -1 for b in boxes]
        i = int(np.argmax(scores))
        if scores[i] <= 0:
            break
        b = boxes.pop(i)
        ch = int(np.argmax(np.ptp(b, axis=0)))
        b = b[np.argsort(b[:, ch], kind="stable")]
        mid = len(b) // 2
        boxes += [b[:mid], b[mid:]]
    return np.array([b.mean(axis=0) for b in boxes], dtype=np.float32)


def kmeans(px: np.ndarray, n: int, seed: int = 0, iters: int = 12) -> np.ndarray:
    rng = np.random.default_rng(seed)
    uniq = np.unique(px, axis=0)
    if len(uniq) <= n:
        return uniq.astype(np.float32)
    # k-means++ initialisation
    centers = [px[rng.integers(len(px))]]
    d2 = ((px - centers[0]) ** 2).sum(1)
    for _ in range(1, n):
        probs = d2 / d2.sum() if d2.sum() > 0 else None
        c = px[rng.choice(len(px), p=probs)]
        centers.append(c)
        d2 = np.minimum(d2, ((px - c) ** 2).sum(1))
    c = np.array(centers, dtype=np.float32)
    for _ in range(iters):
        lab = ((px[:, None, :] - c[None]) ** 2).sum(2).argmin(1)
        new = np.array([px[lab == k].mean(0) if np.any(lab == k) else c[k] for k in range(n)],
                       dtype=np.float32)
        if np.allclose(new, c, atol=1e-4):
            break
        c = new
    return c


def wu(px: np.ndarray, n: int) -> np.ndarray:
    """Xiaolin Wu's greedy orthogonal bipartition on a 32^3 moment histogram."""
    q = np.clip((px * 31.999).astype(np.int64), 0, 31) + 1  # 1..32, 0 is the empty border
    idx = (q[:, 0] * 33 + q[:, 1]) * 33 + q[:, 2]
    shape = (33, 33, 33)
    wt = np.bincount(idx, minlength=33 ** 3).reshape(shape).astype(np.float64)
    mr = np.bincount(idx, px[:, 0], 33 ** 3).reshape(shape)
    mg = np.bincount(idx, px[:, 1], 33 ** 3).reshape(shape)
    mb = np.bincount(idx, px[:, 2], 33 ** 3).reshape(shape)
    m2 = np.bincount(idx, (px.astype(np.float64) ** 2).sum(1), 33 ** 3).reshape(shape)
    moments = [wt, mr, mg, mb, m2]
    for m in moments:
        for ax in range(3):
            np.cumsum(m, axis=ax, out=m)

    def vol(box, m):
        r0, r1, g0, g1, b0, b1 = box
        return (m[r1, g1, b1] - m[r1, g1, b0] - m[r1, g0, b1] + m[r1, g0, b0]
                - m[r0, g1, b1] + m[r0, g1, b0] + m[r0, g0, b1] - m[r0, g0, b0])

    def var(box):
        w = vol(box, wt)
        if w <= 0:
            return 0.0
        s = vol(box, mr) ** 2 + vol(box, mg) ** 2 + vol(box, mb) ** 2
        return vol(box, m2) - s / w

    def cut(box):
        whole = [vol(box, m) for m in moments[:4]]
        best, best_box = 0.0, None
        for d in range(3):
            lo, hi = box[2 * d], box[2 * d + 1]
            for pos in range(lo + 1, hi):
                sub = list(box)
                sub[2 * d + 1] = pos
                half = [vol(sub, m) for m in moments[:4]]
                other = [a - b for a, b in zip(whole, half)]
                if half[0] <= 0 or other[0] <= 0:
                    continue
                score = (half[1] ** 2 + half[2] ** 2 + half[3] ** 2) / half[0] + \
                        (other[1] ** 2 + other[2] ** 2 + other[3] ** 2) / other[0]
                if score > best:
                    a, b = list(box), list(box)
                    a[2 * d + 1] = pos
                    b[2 * d] = pos
                    best, best_box = score, (tuple(a), tuple(b))
        return best_box

    boxes = [(0, 32, 0, 32, 0, 32)]
    variances = [var(boxes[0])]
    while len(boxes) < n:
        i = int(np.argmax(variances))
        if variances[i] <= 1e-12:
            break
        split = cut(boxes[i])
        if split is None:
            variances[i] = 0.0
            continue
        boxes[i], new = split
        variances[i] = var(boxes[i])
        boxes.append(new)
        variances.append(var(new))
    cols = []
    for b in boxes:
        w = vol(b, wt)
        if w > 0:
            cols.append([vol(b, mr) / w, vol(b, mg) / w, vol(b, mb) / w])
    return np.clip(np.array(cols, dtype=np.float32), 0, 1)


def extract_palette(img: np.ndarray, n: int = 8, method: str = "median_cut", seed: int = 0,
                    include: tuple = (), locked: list | tuple = ()) -> list[str]:
    """Extract up to n colors from a float RGB image.

    `include`: any of "bw", "rgb", "cmy" (always added). `locked`: hex colors
    that are always kept. Fixed colors count toward n; the rest is extracted.
    """
    if method not in METHODS:
        raise ValueError(f"unknown extraction method {method!r}")
    fixed: list[str] = []
    for c in list(locked) + [c for key in include for c in _FIXED[key]]:
        if c not in fixed:
            fixed.append(c)
    free = max(0, n - len(fixed))
    out = list(fixed)
    if free:
        px = _sample(img)
        k = free
        while True:   # ask for a few more if some extracted colors equal fixed ones
            if method == "median_cut":
                cols = median_cut(px, k)
            elif method == "kmeans":
                cols = kmeans(px, k, seed=seed)
            else:
                cols = wu(px, k)
            new = [c for c in dict.fromkeys(to_hex(cols)) if c not in out]
            if len(new) >= free or k >= free + len(fixed) or len(cols) < k:
                break
            k += 1
        out += new[:free]
    if len(out) < 2:  # a flat image: make sure there are two colors
        out = list(dict.fromkeys(out + ["#000000", "#ffffff"]))[:2]
    return out


def palette_array(colors) -> np.ndarray:
    return to_array(colors)
