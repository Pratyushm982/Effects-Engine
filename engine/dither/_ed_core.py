"""Numba error-diffusion loops (one for tone ramps, one for color).

Kernels are data: arrays (K, T) of dx, dy and weight for K kernels of T taps
(unused taps have weight 0). `sel` (H, W) picks the kernel for each pixel
(shape (1, 1) = kernel 0 everywhere), which gives directional, woven and
swaying streaks. `jit` (H, W) is added to the threshold (error jitter; (1, 1)
= none). `dx` is mirrored on serpentine rows. Ostromoukhov's variable
coefficients are passed as a 128x3 table.
"""
import numba as nb
import numpy as np

_OPTS = dict(cache=True, nogil=True, fastmath=False)


@nb.njit(**_OPTS)
def _ostro_taps(table, tone):
    i = int(tone * 255.9999)
    if i < 0:
        i = 0
    if i > 255:
        i = 255
    if i > 127:
        i = 255 - i
    r = table[i, 0]
    dl = table[i, 1]
    d = table[i, 2]
    s = r + dl + d
    return r / s, dl / s, d / s


@nb.njit(**_OPTS)
def diffuse_ramp(tone, n_levels, dxs, dys, ws, sel, jit, serpentine, amount, bias, clamp,
                 use_ostro, ostro_table):
    """1-D diffusion of a tone image onto n evenly spaced levels -> level index."""
    h, w = tone.shape
    buf = tone.astype(np.float32).copy()
    idx = np.zeros((h, w), dtype=np.int32)
    top = n_levels - 1
    nt = ws.shape[1]
    many = sel.shape[0] > 1
    jj = jit.shape[0] > 1
    for y in range(h):
        rev = serpentine and (y % 2 == 1)
        step = -1 if rev else 1
        for xi in range(w):
            x = w - 1 - xi if rev else xi
            v = buf[y, x]
            if v < -clamp:
                v = -clamp
            elif v > 1.0 + clamp:
                v = 1.0 + clamp
            b = bias + (jit[y, x] if jj else 0.0)
            q = int(np.floor((v + b) * top + 0.5))
            if q < 0:
                q = 0
            elif q > top:
                q = top
            idx[y, x] = q
            err = (v - q / top) * amount
            if err == 0.0:
                continue
            if use_ostro:
                t = tone[y, x] * top
                frac = t - np.floor(t)
                a, b, c = _ostro_taps(ostro_table, frac)
                nx = x + step
                if 0 <= nx < w:
                    buf[y, nx] += err * a
                if y + 1 < h:
                    nx = x - step
                    if 0 <= nx < w:
                        buf[y + 1, nx] += err * b
                    buf[y + 1, x] += err * c
            else:
                kk = sel[y, x] if many else 0
                for k in range(nt):
                    wk = ws[kk, k]
                    if wk == 0.0:
                        continue
                    nx = x + dxs[kk, k] * step
                    ny = y + dys[kk, k]
                    if 0 <= nx < w and 0 <= ny < h:
                        buf[ny, nx] += err * wk
    return idx


@nb.njit(**_OPTS)
def _srgb_lin(c):
    if c <= 0.0:
        return 0.0
    if c >= 1.0:
        return 1.0
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


@nb.njit(**_OPTS)
def _oklab(r, g, b):
    r = _srgb_lin(r)
    g = _srgb_lin(g)
    b = _srgb_lin(b)
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720406 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)


@nb.njit(**_OPTS)
def diffuse_color(img, mode, pal, pal_lab, levels, dxs, dys, ws, sel, jit, serpentine,
                  amount, bias, clamp, use_ostro, ostro_table):
    """Per-channel error diffusion.

    mode 0: nearest palette color in RGB; 1: nearest in Oklab; 2: levels per channel.
    Returns the output image (H, W, 3) float32.
    """
    h, w, _ = img.shape
    buf = img.astype(np.float32).copy()
    out = np.empty((h, w, 3), dtype=np.float32)
    k_count = pal.shape[0]
    nt = ws.shape[1]
    many = sel.shape[0] > 1
    jj = jit.shape[0] > 1
    e = np.zeros(3, dtype=np.float32)
    for y in range(h):
        rev = serpentine and (y % 2 == 1)
        step = -1 if rev else 1
        for xi in range(w):
            x = w - 1 - xi if rev else xi
            for c in range(3):
                v = buf[y, x, c]
                if v < -clamp:
                    v = -clamp
                elif v > 1.0 + clamp:
                    v = 1.0 + clamp
                buf[y, x, c] = v
            bj = bias + (jit[y, x] if jj else 0.0)
            if mode == 2:
                for c in range(3):
                    n = levels[c] - 1.0
                    q = np.floor((buf[y, x, c] + bj) * n + 0.5) / n
                    if q < 0.0:
                        q = 0.0
                    elif q > 1.0:
                        q = 1.0
                    out[y, x, c] = q
            else:
                r = float(buf[y, x, 0]) + bj
                g = float(buf[y, x, 1]) + bj
                b = float(buf[y, x, 2]) + bj
                if mode == 1:
                    r, g, b = _oklab(r, g, b)
                    ref = pal_lab
                else:
                    ref = pal
                best = 0
                bd = 1e30
                for k in range(k_count):
                    dr = r - ref[k, 0]
                    dg = g - ref[k, 1]
                    db = b - ref[k, 2]
                    d = dr * dr + dg * dg + db * db
                    if d < bd:
                        bd = d
                        best = k
                for c in range(3):
                    out[y, x, c] = pal[best, c]
            for c in range(3):
                e[c] = (buf[y, x, c] - out[y, x, c]) * amount
            if use_ostro:
                t = 0.2126 * img[y, x, 0] + 0.7152 * img[y, x, 1] + 0.0722 * img[y, x, 2]
                a, b2, c2 = _ostro_taps(ostro_table, t)
                nx = x + step
                if 0 <= nx < w:
                    for c in range(3):
                        buf[y, nx, c] += e[c] * a
                if y + 1 < h:
                    nx = x - step
                    if 0 <= nx < w:
                        for c in range(3):
                            buf[y + 1, nx, c] += e[c] * b2
                    for c in range(3):
                        buf[y + 1, x, c] += e[c] * c2
            else:
                kk = sel[y, x] if many else 0
                for k in range(nt):
                    wk = ws[kk, k]
                    if wk == 0.0:
                        continue
                    nx = x + dxs[kk, k] * step
                    ny = y + dys[kk, k]
                    if 0 <= nx < w and 0 <= ny < h:
                        for c in range(3):
                            buf[ny, nx, c] += e[c] * wk
    return out
