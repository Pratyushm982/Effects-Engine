"""Numba loops for dot diffusion and Riemersma (Hilbert-curve) dithering.

Both pick colors exactly like error diffusion: mode 0 = nearest palette color
in RGB, 1 = nearest in Oklab, 2 = levels per channel. Images may have 1 or 3
channels: tone-ramp palettes run as a 1-channel tone image in levels mode.
"""
import numba as nb
import numpy as np

from ._ed_core import _oklab

_OPTS = dict(cache=True, nogil=True)


@nb.njit(cache=True, nogil=True, inline="always")
def _choose(v, mode, pal, pal_lab, levels, out):
    if mode == 2:
        for c in range(v.shape[0]):
            n = levels[c] - 1.0
            q = np.floor(v[c] * n + 0.5) / n
            out[c] = min(1.0, max(0.0, q))
        return
    r, g, b = float(v[0]), float(v[1]), float(v[2])
    ref = pal
    if mode == 1:
        r, g, b = _oklab(r, g, b)
        ref = pal_lab
    best, bd = 0, 1e30
    for k in range(pal.shape[0]):
        d = (r - ref[k, 0]) ** 2 + (g - ref[k, 1]) ** 2 + (b - ref[k, 2]) ** 2
        if d < bd:
            bd, best = d, k
    for c in range(3):
        out[c] = pal[best, c]


@nb.njit(cache=True, nogil=True, parallel=True)
def _dot_diffuse_tiled(lay, h, w, mode, pal, pal_lab, levels, classes, amount, clamp):
    """Core loop on a tile-major layout lay[py, px, ty, tx, c].

    Pixels of one class sit 8 apart, so their neighbour sets never overlap and
    they only write to higher classes: every class is processed in parallel
    over tile rows without races, and the result is deterministic."""
    cs = classes.shape[0]
    nc = lay.shape[4]
    nty = lay.shape[2]
    ntx = lay.shape[3]
    res = np.zeros_like(lay)
    n_cls = cs * cs
    pos_y = np.empty(n_cls, np.int64)
    pos_x = np.empty(n_cls, np.int64)
    for yy in range(cs):
        for xx in range(cs):
            pos_y[classes[yy, xx]] = yy
            pos_x[classes[yy, xx]] = xx
    ndy = np.empty(8, np.int64)
    ndx = np.empty(8, np.int64)
    nwt = np.empty(8, np.float64)
    for k in range(n_cls):
        py = pos_y[k]
        px = pos_x[k]
        nn = 0
        for dy in range(-1, 2):
            for dx in range(-1, 2):
                if dy == 0 and dx == 0:
                    continue
                if classes[(py + dy) % cs, (px + dx) % cs] > k:
                    ndy[nn] = dy
                    ndx[nn] = dx
                    nwt[nn] = 2.0 if (dy == 0 or dx == 0) else 1.0
                    nn += 1
        for ty in nb.prange(nty):
            y = ty * cs + py
            if y >= h:
                continue
            v = np.empty(nc, np.float32)
            q = np.empty(nc, np.float32)
            for tx in range(ntx):
                x = tx * cs + px
                if x >= w:
                    continue
                for c in range(nc):
                    v[c] = min(1.0 + clamp, max(-clamp, lay[py, px, ty, tx, c]))
                _choose(v, mode, pal, pal_lab, levels, q)
                for c in range(nc):
                    res[py, px, ty, tx, c] = q[c]
                wsum = 0.0
                for i in range(nn):
                    yy = y + ndy[i]
                    xx = x + ndx[i]
                    if 0 <= yy < h and 0 <= xx < w:
                        wsum += nwt[i]
                if wsum == 0.0:
                    continue
                for i in range(nn):
                    yy = y + ndy[i]
                    xx = x + ndx[i]
                    if 0 <= yy < h and 0 <= xx < w:
                        f = nwt[i] / wsum * amount
                        qy = yy % cs
                        qx = xx % cs
                        ty2 = yy // cs
                        tx2 = xx // cs
                        for c in range(nc):
                            lay[qy, qx, ty2, tx2, c] += (v[c] - q[c]) * f
    return res


def dot_diffuse(img, mode, pal, pal_lab, levels, classes, amount, clamp):
    """Knuth-style dot diffusion: pixels are processed in class order inside each
    tile; error goes only to neighbours with a higher class (orthogonal weight 2,
    diagonal weight 1)."""
    h, w, nc = img.shape
    cs = classes.shape[0]
    hp, wp = -(-h // cs) * cs, -(-w // cs) * cs
    padded = np.zeros((hp, wp, nc), np.float32)
    padded[:h, :w] = img
    lay = np.ascontiguousarray(padded.reshape(hp // cs, cs, wp // cs, cs, nc).transpose(1, 3, 0, 2, 4))
    res = _dot_diffuse_tiled(lay, h, w, mode, pal, pal_lab, levels, classes,
                             float(amount), float(clamp))
    return np.ascontiguousarray(res.transpose(2, 0, 3, 1, 4).reshape(hp, wp, nc)[:h, :w])


@nb.njit(**_OPTS)
def _hilbert_d2xy(order_n, d):
    x = 0
    y = 0
    t = d
    s = 1
    while s < order_n:
        rx = 1 & (t // 2)
        ry = 1 & (t ^ rx)
        if ry == 0:
            if rx == 1:
                x = s - 1 - x
                y = s - 1 - y
            x, y = y, x
        x += s * rx
        y += s * ry
        t //= 4
        s *= 2
    return x, y


@nb.njit(**_OPTS)
def hilbert_path(h, w):
    """(ys, xs) of the Hilbert curve that covers an h x w image, in curve order."""
    n = 1
    while n < max(h, w):
        n *= 2
    ys = np.empty(h * w, np.int32)
    xs = np.empty(h * w, np.int32)
    j = 0
    for d in range(n * n):
        x, y = _hilbert_d2xy(n, d)
        if x < w and y < h:
            ys[j] = y
            xs[j] = x
            j += 1
    return ys, xs


@nb.njit(**_OPTS)
def riemersma(img, ys, xs, mode, pal, pal_lab, levels, history, ratio, amount):
    """Error diffusion along a Hilbert curve. Each error is shared by the next
    `history` pixels with weights falling geometrically from 1 to 1/ratio
    (normalised to sum 1). The weighted sum is updated in O(1) per pixel."""
    h, w, nc = img.shape
    q_len = history
    rho = ratio ** (-1.0 / max(1, q_len - 1))
    norm = 0.0
    for i in range(q_len):
        norm += rho ** i
    rho_q1 = rho ** (q_len - 1)
    ring = np.zeros((q_len, nc), np.float64)   # last q_len errors
    acc = np.zeros(nc, np.float64)             # sum_i rho^i * e[t-1-i]
    out = np.empty((h, w, nc), np.float32)
    v = np.zeros(nc, np.float32)
    q = np.zeros(nc, np.float32)
    head = 0
    for t in range(len(ys)):
        y = ys[t]
        x = xs[t]
        for c in range(nc):
            v[c] = img[y, x, c] + acc[c] / norm * amount
        _choose(v, mode, pal, pal_lab, levels, q)
        for c in range(nc):
            out[y, x, c] = q[c]
            e = v[c] - q[c]
            oldest = ring[head, c]          # e[t - q_len]
            acc[c] = e + rho * (acc[c] - rho_q1 * oldest)
            ring[head, c] = e
        head += 1
        if head == q_len:
            head = 0
    return out
