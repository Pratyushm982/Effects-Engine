"""Halftone family (and Turing Pattern, in Pattern): Halftone, Riso Overprint, Pop Art, Photocopy, Clustered
Dot, Coarse Dots, Turing Pattern, Dot Grid and Square Halftone."""
from __future__ import annotations

from functools import lru_cache

import cv2
import numba as nb
import numpy as np

from engine.color.palettes import to_array
from engine.color.quantize import nearest_index
from engine.color.space import srgb_to_oklab
from engine.core import Bool, Choice, Int, effect

from ._threshold import apply_map, pattern_strength, strength_map, tile
from .common import COLOR_PARAMS, bias_param, details, paint_mask, pct, run_dither, scale_param, tone
from .noise import blue_noise
from .ordered import cluster_dot

PROCESS_INKS = {"c": "#00a3e0", "m": "#e6007e", "y": "#ffe600", "k": "#1a1a1a"}


# -- screens ----------------------------------------------------------------------
def _spot(shape: str, fu, fv):
    """Spot function on cell coordinates fu, fv in [-0.5, 0.5): low = inks first."""
    if shape == "round":
        return fu * fu + fv * fv
    if shape == "square":
        return np.maximum(np.abs(fu), np.abs(fv))
    if shape == "ellipse":
        return fu * fu + (fv * 1.7) ** 2
    if shape == "diamond":
        return np.abs(fu) + np.abs(fv)
    if shape == "interlock":  # round dots that turn into round holes past 50% (checkerboard at 50%)
        s1 = fu * fu + fv * fv
        s2 = (0.5 - np.abs(fu)) ** 2 + (0.5 - np.abs(fv)) ** 2
        return np.where(s1 <= s2, s1, 1.0 - s2)
    raise KeyError(shape)


# Shapes drawn upright in the picture, whatever the screen angle: without this
# a diamond on the usual 45° screen came out as a square (and a square as a
# diamond). Round and interlocking dots are the same at any angle.
UPRIGHT = {"square", "ellipse", "diamond"}


def _upright(shape: str, fu, fv, angle_deg: float):
    """Cell offsets (along the rotated screen) turned back to picture axes."""
    if shape not in UPRIGHT or angle_deg % 360 == 0:
        return fu, fv
    a = np.deg2rad(angle_deg)
    c, s = np.float32(np.cos(a)), np.float32(np.sin(a))
    return fu * c - fv * s, fu * s + fv * c


@lru_cache(maxsize=64)
def _cdf(shape: str, angle_deg: float = 0.0):
    """(spot values, area) table: the share of a cell whose spot value is below."""
    g = (np.arange(256) + 0.5) / 256 - 0.5
    fu, fv = np.meshgrid(g, g)
    vals = np.sort(_spot(shape, *_upright(shape, fu, fv, angle_deg)).ravel())
    q = np.linspace(0.0, 1.0, 513)
    return vals[np.minimum(len(vals) - 1, (q * len(vals)).astype(int))], q


@lru_cache(maxsize=4)
def _axes(h: int, w: int):
    return (np.arange(h, dtype=np.float32) + 0.5)[:, None], (np.arange(w, dtype=np.float32) + 0.5)[None, :]


def screen(h, w, cell, angle_deg, shape, offset=(0.0, 0.0), sub=(0.0, 0.0)):
    """Per-pixel area rank (0-1) of a rotated dot screen: ink where rank < coverage."""
    a = np.deg2rad(angle_deg)
    ys, xs = _axes(h, w)
    ca, sa = np.float32(np.cos(a) / cell), np.float32(np.sin(a) / cell)
    yy, xx = ys + np.float32(sub[0]), xs + np.float32(sub[1])
    u = xx * ca + yy * sa + np.float32(offset[0])
    v = yy * ca - xx * sa + np.float32(offset[1])
    fu, fv = u - np.floor(u) - 0.5, v - np.floor(v) - 0.5
    akey = round(float(angle_deg), 1)
    s = _spot(shape, *_upright(shape, fu, fv, akey))
    vals, q = _cdf(shape, akey)
    return np.interp(s, vals, q).astype(np.float32), u, v


SHAPE_IDS = {"round": 0, "square": 1, "ellipse": 2, "diamond": 3, "interlock": 4}
LUT_SIZE = 4096


@lru_cache(maxsize=64)
def _rank_lut(shape: str, angle_deg: float = 0.0):
    """The spot -> area-rank table of `_cdf` resampled on a uniform grid, so a
    kernel can look it up instead of searching (np.interp)."""
    vals, q = _cdf(shape, angle_deg)
    lo, hi = float(vals[0]), float(vals[-1])
    grid = np.linspace(lo, hi, LUT_SIZE)
    return np.interp(grid, vals, q).astype(np.float32), lo, (LUT_SIZE - 1) / max(hi - lo, 1e-12)


@nb.njit(cache=True, nogil=True, inline="always")
def _spot1(shape, fu, fv):
    if shape == 0:
        return fu * fu + fv * fv
    if shape == 1:
        return max(abs(fu), abs(fv))
    if shape == 2:
        g = fv * np.float32(1.7)
        return fu * fu + g * g
    if shape == 3:
        return abs(fu) + abs(fv)
    s1 = fu * fu + fv * fv
    a, b = np.float32(0.5) - abs(fu), np.float32(0.5) - abs(fv)
    s2 = a * a + b * b
    return s1 if s1 <= s2 else np.float32(1.0) - s2


@nb.njit(cache=True, nogil=True, parallel=True)
def _layer_kernel(cov, cell, ca, sa, off_u, off_v, subs, lut, lo, k, shape, jamt, seed, soft,
                  rc, rs):
    """One ink layer of a rotated dot screen, all in one pass: for every pixel
    (and edge sub-sample) the cell position, spot value, area rank (table
    lookup), per-cell jitter and ink coverage. Same math as `screen` + `_ink`
    + `_cell_jitter` without the full-size temporaries."""
    h, w = cov.shape
    out = np.empty((h, w), np.float32)
    n = subs.shape[0]
    last = lut.shape[0] - 1
    for y in nb.prange(h):
        for x in range(w):
            acc = np.float32(0.0)
            for si in range(n):
                yy = np.float32(y) + np.float32(0.5) + subs[si, 0]
                xx = np.float32(x) + np.float32(0.5) + subs[si, 1]
                u = xx * ca + yy * sa + off_u
                v = yy * ca - xx * sa + off_v
                fu_ = np.floor(u)
                fv_ = np.floor(v)
                du = u - fu_ - np.float32(0.5)
                dv = v - fv_ - np.float32(0.5)
                if shape == 1 or shape == 2 or shape == 3:   # upright in the picture
                    du, dv = du * rc - dv * rs, du * rs + dv * rc
                s = _spot1(shape, du, dv)
                t = (s - lo) * k
                if t <= 0.0:
                    rank = lut[0]
                elif t >= last:
                    rank = lut[last]
                else:
                    i = int(t)
                    f = t - i
                    rank = lut[i] + (lut[i + 1] - lut[i]) * f
                c = cov[y, x]
                if jamt > 0.0:
                    hsh = (np.int64(fu_) * 73856093) ^ (np.int64(fv_) * 19349663) ^ \
                        (np.int64(seed) * 83492791)
                    r = np.float32((hsh & 0xFFFF) / 65535.0) - np.float32(0.5)
                    c = c + r * np.float32(0.35) * jamt
                c = min(max(c, np.float32(0.0)), np.float32(1.0))
                if soft <= 1e-4:
                    acc += np.float32(1.0) if rank < c else np.float32(0.0)
                else:
                    acc += min(max((c - rank) / soft + np.float32(0.5), np.float32(0.0)),
                               np.float32(1.0))
            out[y, x] = acc / np.float32(n)
    return out


def screen_layer(cov, cell, angle_deg, shape, offset=(0.0, 0.0), subs=((0.0, 0.0),),
                 jitter=0.0, seed=0, soft=0.0) -> np.ndarray:
    """Ink coverage (h, w) of one rotated dot screen for per-pixel coverage `cov`."""
    a = np.deg2rad(angle_deg)
    akey = round(float(angle_deg), 1)
    lut, lo, k = _rank_lut(shape, akey if shape in UPRIGHT else 0.0)
    ra = np.deg2rad(akey)
    return _layer_kernel(np.ascontiguousarray(cov, dtype=np.float32),
                         np.float32(cell), np.float32(np.cos(a) / cell),
                         np.float32(np.sin(a) / cell), np.float32(offset[0]),
                         np.float32(offset[1]), np.asarray(subs, np.float32), lut,
                         np.float32(lo), np.float32(k), SHAPE_IDS[shape], np.float32(jitter),
                         int(seed), np.float32(soft), np.float32(np.cos(ra)),
                         np.float32(np.sin(ra)))


def _ink(rank, coverage, soft):
    if soft <= 1e-4:
        return (rank < coverage).astype(np.float32)
    return np.clip((coverage - rank) / soft + 0.5, 0.0, 1.0).astype(np.float32)


def _cell_jitter(u, v, amount, rng_seed):
    if amount <= 0:
        return 0.0
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    hsh = (iu * 73856093) ^ (iv * 19349663) ^ (rng_seed * 83492791)
    r = ((hsh & 0xFFFF) / 65535.0).astype(np.float32) - 0.5
    return r * 0.35 * amount


PURE_INKS = {"c": "#00ffff", "m": "#ff00ff", "y": "#ffff00", "k": "#000000"}


def cmyk(rgb, gcr: float = 1.0):
    """RGB -> CMYK coverages. `gcr` (0-1) is how much of the gray part of the
    color moves to the black ink (0 = no black, 1 = full black generation);
    the CMY inks are reduced to match (under color removal), so the overprinted
    result stays the same color."""
    c0, m0, y0 = 1.0 - rgb[..., 0], 1.0 - rgb[..., 1], 1.0 - rgb[..., 2]
    k = np.minimum(np.minimum(c0, m0), y0) * np.float32(gcr)
    d = np.maximum(1e-6, 1.0 - k)
    return {"c": np.clip((c0 - k) / d, 0, 1), "m": np.clip((m0 - k) / d, 0, 1),
            "y": np.clip((y0 - k) / d, 0, 1), "k": k}


def _finish_palette(out, color, influence):
    """Pull a continuous-color result toward the Color group's colors."""
    if influence <= 0:
        return out
    if color.kind == "levels":
        n = color.levels.reshape(1, 1, 3) - 1.0
        snapped = np.round(np.clip(out, 0, 1) * n) / n
    else:
        snapped = color.palette[nearest_index(out, color.palette, color.metric)]
    return out + (snapped - out) * np.float32(influence)


HT_SHAPES = {"round": "Round", "square": "Square", "ellipse": "Ellipse", "diamond": "Diamond"}
_AM = {"mode": ["am", "interlocking"]}
_AM_COLOR = {"mode": ["am", "interlocking"], "color_mode": ["color"]}
_CMYK = {"channels": ["cmyk"]}


@effect(id="dither.halftone", label="Halftone", category="Halftone", stage="dither", order=1,
        summary="Ink dots like a newspaper or CMYK print", time_budget_s=3.0)
class Halftone:
    """Printed dot screens. AM screening: one rotated screen per ink. In Color
    the channels are CMYK (with black generation), RGB (light dots on black)
    or Mono (one screen in the darkest and lightest colors); Grayscale is one
    black screen. Interlocking: dots that join into a checkerboard at 50%.
    Color dots: one screen of dots in each cell's color."""

    params = [
        Choice("mode", ["am", "interlocking", "color_dots"], "am", label="Halftone mode",
               labels={"am": "AM screening", "interlocking": "Interlocking",
                       "color_dots": "Color dots"}),
        Choice("shape", list(HT_SHAPES), "round", label="Dot shape", labels=HT_SHAPES),
        Choice("channels", ["cmyk", "rgb", "mono"], "cmyk", label="Channels", show_if=_AM_COLOR,
               labels={"cmyk": "CMYK", "rgb": "RGB", "mono": "Mono"},
               help="CMYK: four ink screens. RGB: red, green and blue light dots on black "
                    "(they use the cyan, magenta and yellow angles and gains). Mono: one "
                    "screen in the darkest and lightest colors."),
        pct("gcr", 100, "Black generation", show_if={**_AM_COLOR, **_CMYK},
            help="How much of the gray in each color is printed with the black ink instead "
                 "of the three color inks (GCR/UCR). 0 = no black ink."),
        Choice("inks", ["process", "pure"], "process", label="Inks", show_if={**_AM_COLOR, **_CMYK},
               labels={"process": "Process (print-like)", "pure": "Pure (accurate color)"},
               help="Process: printing-ink hues. Pure: ideal cyan, magenta and yellow, "
                    "which average back to the original colors."),
        Choice("background", ["light", "dark"], "light", label="Background",
               labels={"light": "Light", "dark": "Dark"}, show_if={"mode": ["color_dots"]}),
        Int("frequency", 20, 600, 90, label="Dot frequency",
            help="Dots across the long side of the picture. Fewer dots = bigger dots whose "
                 "shape you can see; many dots = a fine print look."),
        Int("density", 1, 4, 1, unit="×", label="Density"),
        Int("dot_scale", 0, 200, 100, unit="%", label="Color dot scale", show_if=_AM,
            help="Dot gain: grows or shrinks every dot."),
        pct("softness", 18, "Softness"),
        Choice("sampling", ["single", "2x2"], "single", label="Edge sampling",
               labels={"single": "Single", "2x2": "2×2"}, help="2×2 smooths dot edges."),
        Int("angle_c", -180, 180, 15, unit="°", label="Cyan angle", show_if=_AM, advanced=True),
        Int("angle_m", -180, 180, 75, unit="°", label="Magenta angle", show_if=_AM, advanced=True),
        Int("angle_y", -180, 180, 0, unit="°", label="Yellow angle", show_if=_AM, advanced=True),
        Int("angle_k", -180, 180, 45, unit="°", label="Key angle", show_if=_AM, advanced=True),
        Int("gain_c", 0, 200, 100, unit="%", label="Cyan gain", show_if=_AM, advanced=True),
        Int("gain_m", 0, 200, 100, unit="%", label="Magenta gain", show_if=_AM, advanced=True),
        Int("gain_y", 0, 200, 100, unit="%", label="Yellow gain", show_if=_AM, advanced=True),
        Int("gain_k", 0, 200, 100, unit="%", label="Key gain", show_if=_AM, advanced=True),
        Int("angle", -180, 180, 45, unit="°", label="Angle", show_if={"mode": ["color_dots"]}),
        Int("max_dot", 40, 100, 75, unit="%", label="Max dot", show_if={"mode": ["color_dots"]}),
        pct("influence", 100, "Palette influence",
            help="How strongly the result is pulled to the Color group's colors."),
        pct("jitter", 4, "Jitter", help="Random variation in dot size."),
        bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core, resize_back=cv2.INTER_LINEAR)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        cell = max(1.5, max(h, w) / (p["frequency"] * p["density"]))
        soft = p["softness"] / 100.0 * 0.35
        subs = [(0.0, 0.0)] if p["sampling"] == "single" else \
            [(-0.25, -0.25), (-0.25, 0.25), (0.25, -0.25), (0.25, 0.25)]
        seed = int(ctx.seed) & 0xFFFF
        shape = "interlock" if p["mode"] == "interlocking" else p["shape"]

        def layer(cov, angle, off=(0.0, 0.0)):
            cov = np.broadcast_to(np.asarray(cov, np.float32), (h, w))
            return screen_layer(cov, cell, angle, shape, off, subs, p["jitter"] / 100.0, seed,
                                soft)

        ink, paper = color.ends()
        if p["mode"] == "color_dots":
            a = p["angle"]
            rank, u, v = screen(h, w, cell, a, p["shape"])
            ar = np.deg2rad(a)
            cu, cv_ = (np.floor(u) + 0.5) * cell, (np.floor(v) + 0.5) * cell
            cx = cu * np.cos(ar) - cv_ * np.sin(ar)
            cy = cu * np.sin(ar) + cv_ * np.cos(ar)
            blur = cv2.blur(work, (max(1, int(cell)), max(1, int(cell))))
            sx = np.clip(cx, 0, w - 1).astype(np.intp)
            sy = np.clip(cy, 0, h - 1).astype(np.intp)
            dot_col = blur[sy, sx]
            t = tone(dot_col)
            dark_bg = p["background"] == "dark"
            cov = (t if dark_bg else 1.0 - t) * (p["max_dot"] / 100.0)
            m = layer(cov, a)
            bg = ink if dark_bg else paper
            dot_col = _finish_palette(dot_col, color, p["influence"] / 100.0) \
                if p["color_mode"] == "color" else np.broadcast_to(paper if dark_bg else ink,
                                                                   dot_col.shape)
            return bg * (1 - m[..., None]) + dot_col * m[..., None]

        gain = p["dot_scale"] / 100.0
        if p["color_mode"] == "grayscale" or p["channels"] == "mono":
            m = layer(np.clip((1.0 - tone(work)) * gain * p["gain_k"] / 100.0, 0, 1),
                      p["angle_k"])
            return paint_mask(m, color)
        src = np.clip(work, 0, 1)
        if p["channels"] == "rgb":
            out = np.zeros((h, w, 3), np.float32)
            for i, ch in enumerate("cmy"):           # red, green, blue screens
                out[..., i] = layer(np.clip(src[..., i] * gain * p[f"gain_{ch}"] / 100.0, 0, 1),
                                    p[f"angle_{ch}"])
            return _finish_palette(out, color, p["influence"] / 100.0)
        inks = PROCESS_INKS if p["inks"] == "process" else PURE_INKS
        out = np.ones((h, w, 3), np.float32)
        for ch, cov in cmyk(src, p["gcr"] / 100.0).items():
            m = layer(np.clip(cov * gain * p[f"gain_{ch}"] / 100.0, 0, 1), p[f"angle_{ch}"])
            inkc = to_array([inks[ch]])[0]
            out *= 1.0 - m[..., None] * (1.0 - inkc)
        return _finish_palette(out, color, p["influence"] / 100.0)


# -- Riso Overprint ---------------------------------------------------------------------
@effect(id="dither.riso", label="Riso Overprint", category="Halftone", stage="dither",
        order=2, summary="Spot inks that overprint, slightly off register", time_budget_s=2.0)
class Riso:
    """Stencil-printer look: the picture is split into a few spot inks (the
    Color group's colors; the lightest is the paper), each printed as grain or
    dots, a little off register, with uneven ink and paper texture."""

    params = [
        Choice("separation", ["closest", "split"], "closest", label="Separation",
               labels={"closest": "Closest colors", "split": "Split tones"},
               help="Closest: each area uses its nearest ink. Split: inks share the tones."),
        Choice("texture", ["grain", "dots"], "grain", label="Texture",
               labels={"grain": "Grain", "dots": "Dots"}),
        Int("speck", 1, 6, 2, unit="×", label="Speck size"),
        pct("punch", 50, "Ink punch", help="Contrast of each ink layer."),
        Int("spread", 0, 50, 6, unit="%", label="Ink spread"),
        Int("shift", 0, 20, 4, label="Ink shift", help="Misregistration in pixels."),
        Bool("fill_edges", True, label="Fill edges"),
        pct("uneven", 10, "Uneven ink"),
        pct("paper", 30, "Paper texture"),
        bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        ramp = color.ramp() if color.kind != "nearest" else color.palette
        lab = srgb_to_oklab(ramp)
        paper = ramp[int(np.argmax(lab[:, 0]))]
        inks = [c for i, c in enumerate(ramp) if i != int(np.argmax(lab[:, 0]))][:4]
        if not inks:
            inks = [np.zeros(3, np.float32)]
        inks_arr = np.array(inks, np.float32)
        t = tone(work)
        if p["separation"] == "closest":
            near = nearest_index(work, inks_arr, "oklab")
            pl = srgb_to_oklab(paper[None])[0, 0]
            il = srgb_to_oklab(inks_arr)[:, 0]
            wl = srgb_to_oklab(work)[..., 0]
            # each pixel's coverage of its nearest ink (0 for the other inks)
            den = np.maximum(np.float32(1e-3), np.float32(pl) - il.astype(np.float32))[near]
            cov = np.clip((np.float32(pl) - wl) / den, 0, 1).astype(np.float32)
            covs = [np.where(near == k, cov, np.float32(0.0)) for k in range(len(inks))]
        else:
            order = np.argsort(srgb_to_oklab(inks_arr)[:, 0])[::-1]  # lightest ink first
            n = len(inks)
            covs = [None] * n
            for rank, k in enumerate(order):
                lo = rank / n
                covs[k] = np.clip(((1 - t) - lo) * n, 0, 1)
        rng = ctx.rng("riso")
        bn = blue_noise()
        sp = int(p["speck"])
        tex = np.kron(bn, np.ones((sp, sp), np.float32)) if sp > 1 else bn
        out = np.empty((h, w, 3), np.float32)
        out[:] = paper
        if p["paper"]:
            grain = cv2.GaussianBlur(rng.random((h, w), dtype=np.float32), (0, 0), 0.7)
            out *= (1.0 - (p["paper"] / 100.0) * 0.12 * (grain - 0.5) * 2)[..., None]
        punch = 1.0 + p["punch"] / 50.0
        for k, ink in enumerate(inks):
            c = np.clip((covs[k] - 0.5) * punch + 0.5, 0, 1) * (covs[k] > 0.02)
            if p["texture"] == "grain":
                dy, dx = (int(v) for v in rng.integers(0, tex.shape[0], 2))
                m = (c > tile(tex, h, w, dy, dx)).astype(np.float32)
            else:
                rank, _, _ = screen(h, w, 3.0 * sp + 1, 15 + 30 * k, "round")
                m = (rank < c).astype(np.float32)
            if p["spread"]:
                m = np.clip(cv2.GaussianBlur(m, (0, 0), 0.5 + p["spread"] / 25.0) * (1 + p["spread"] / 25.0), 0, 1)
            if p["shift"]:
                ang = rng.random() * 2 * np.pi
                dx, dy = p["shift"] * np.cos(ang) * (k > 0 or len(inks) == 1), p["shift"] * np.sin(ang)
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                border = cv2.BORDER_REPLICATE if p["fill_edges"] else cv2.BORDER_CONSTANT
                m = cv2.warpAffine(m, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=border,
                                   borderValue=0)
            if p["uneven"]:
                low = cv2.resize(rng.random((max(2, h // 64), max(2, w // 64)), dtype=np.float32),
                                 (w, h), interpolation=cv2.INTER_CUBIC)
                m = m * (1.0 - p["uneven"] / 100.0 * 0.6 * np.clip(low, 0, 1))
            _overprint(out, np.ascontiguousarray(m, dtype=np.float32),
                       np.asarray(ink, np.float32))
        return out


@nb.njit(cache=True, nogil=True, parallel=True)
def _overprint(out, m, ink):
    """out *= 1 - m * (1 - ink), in place (an ink layer printed over the page)."""
    h, w, c = out.shape
    for y in nb.prange(h):
        for x in range(w):
            a = m[y, x]
            if a != 0.0:
                for k in range(c):
                    out[y, x, k] *= np.float32(1.0) - a * (np.float32(1.0) - ink[k])


# -- Pop Art ----------------------------------------------------------------------------
@effect(id="dither.pop_art", label="Pop Art", category="Halftone", stage="dither", order=3,
        summary="Comic dots, flat inks and bold outlines", time_budget_s=1.5)
class PopArt:
    """Comic-book printing: flat color areas, Ben-Day dots in the midtones,
    solid black shadows and inked outlines."""

    params = [
        Int("dot_spacing", 10, 60, 22, label="Dot spacing"),
        Int("dot_amount", -10, 20, 5, label="Dot amount"),
        pct("line_weight", 25, "Line weight"),
        Int("line_amount", 5, 40, 20, label="Line amount", help="More = more outlines."),
        pct("black", 40, "Black level"),
        Int("flatten", 2, 12, 5, label="Flatten", help="Number of flat tone steps."),
        Bool("auto_levels", True, label="Auto levels"),
        bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        sm = cv2.bilateralFilter(np.clip(work, 0, 1), 9, 0.15, 5)
        t = tone(sm)
        if p["auto_levels"]:
            lo, hi = np.percentile(t, (1, 99))
            t = np.clip((t - lo) / max(1e-3, hi - lo), 0, 1).astype(np.float32)
        n = int(p["flatten"])
        tq = np.floor(np.clip(t, 0, 0.9999) * n) / (n - 1)
        ink, paper = color.ends()
        if p["color_mode"] == "color" and color.kind != "levels":
            flat = color.palette[nearest_index(sm, color.palette, color.metric)] \
                if color.kind == "nearest" else color.ramp()[
                    np.clip((tq * (color.size - 1) + 0.5).astype(int), 0, color.size - 1)]
        else:
            flat = paper * tq[..., None] + ink * (1 - tq[..., None])
        out = flat.astype(np.float32).copy()
        sp = float(p["dot_spacing"])
        rank, _, _ = screen(h, w, sp, 45, "round")
        mid = (t > 0.15) & (t < 0.85)
        cov = np.clip((1 - t) * 0.6 + p["dot_amount"] / 40.0, 0, 0.9)
        dots = (rank < cov) & mid
        out[dots] = out[dots] * 0.35 + ink * 0.65
        out[t < p["black"] / 200.0] = ink
        if p["line_weight"]:
            g = cv2.GaussianBlur(t, (0, 0), 1.2)
            mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
            thr = np.percentile(mag, 100 - p["line_amount"] * 0.5)
            e = (mag > thr).astype(np.uint8)
            r = int(round(p["line_weight"] / 25.0))
            if r > 0:
                e = cv2.dilate(e, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
            out[e > 0] = ink
        return out


# -- Photocopy ---------------------------------------------------------------------------
@effect(id="dither.photocopy", label="Photocopy", category="Halftone", stage="dither",
        order=4, summary="Zine copy: harsh toner, specks and streaks", time_budget_s=1.5)
class Photocopy:
    """A copy of a copy: contrast blows out, edges darken, toner specks, dirt
    and streaks appear."""

    params = [
        Choice("background", ["light", "dark"], "light", label="Background",
               labels={"light": "Light", "dark": "Dark"}),
        Int("darkness", -100, 100, 0, label="Darkness"),
        pct("washout", 75, "Washout"), pct("edges", 45, "Edge effect"),
        Int("copies", 1, 4, 3, label="Copies"), pct("skew", 50, "Skew"),
        pct("toner", 45, "Toner contrast"), pct("specks", 50, "Toner specks"),
        pct("dirt", 50, "Dirt marks"), pct("streaks", 50, "Streaks"),
        Bool("auto_levels", True, label="Auto levels"),
        bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        rng = ctx.rng("copy")
        t = tone(work)
        if p["auto_levels"]:
            lo, hi = np.percentile(t, (2, 98))
            t = np.clip((t - lo) / max(1e-3, hi - lo), 0, 1)
        t = np.clip(t - p["darkness"] / 250.0, 0, 1)
        k = 4.0 + p["toner"] / 8.0
        for i in range(int(p["copies"])):
            if p["skew"]:
                ang = (rng.random() - 0.5) * p["skew"] / 100.0 * 0.8
                M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
                M[:, 2] += (rng.random(2) - 0.5) * p["skew"] / 100.0 * 3
                t = cv2.warpAffine(t, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
            t = cv2.GaussianBlur(t, (0, 0), 0.6)
            if p["edges"]:
                dog = cv2.GaussianBlur(t, (0, 0), 1.0) - cv2.GaussianBlur(t, (0, 0), 3.0)
                t = t + dog * (p["edges"] / 100.0) * 2.0
            t = t + p["washout"] / 100.0 * 0.25 * np.clip(t - 0.45, 0, 1)
            t = 1.0 / (1.0 + np.exp(-k * (t - 0.5)))
        mask = t < 0.5
        if p["specks"]:
            mask |= rng.random((h, w)) < p["specks"] / 100.0 * 0.006
        if p["dirt"]:
            low = cv2.resize(rng.random((max(2, h // 40), max(2, w // 40)), dtype=np.float32),
                             (w, h), interpolation=cv2.INTER_CUBIC)
            mask |= low > 1.0 - p["dirt"] / 100.0 * 0.06
        if p["streaks"]:
            cols = rng.random(w) < p["streaks"] / 100.0 * 0.01
            fade = cv2.resize(rng.random((max(2, h // 80), 1), dtype=np.float32), (1, h),
                              interpolation=cv2.INTER_LINEAR)[:, 0]
            mask |= cols[None, :] & (fade[:, None] > 0.4)
        if p["background"] == "dark":
            mask = ~mask
        return paint_mask(mask.astype(np.float32), color)


# -- Clustered Dot / Coarse Dots ------------------------------------------------------------
@lru_cache(maxsize=32)
def straight_cluster(n: int) -> np.ndarray:
    from ._threshold import rank_normalize
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64) + 0.5
    return rank_normalize(np.hypot(yy - n / 2, xx - n / 2) + 1e-3 * (yy * n + xx))


@effect(id="dither.clustered_dot", label="Clustered Dot", category="Halftone",
        stage="dither", order=5, summary="Pixel dots that grow with darkness", time_budget_s=0.5)
class ClusteredDot:
    params = [Choice("grid", ["straight", "diagonal"], "diagonal", label="Dot grid",
                     labels={"straight": "Straight", "diagonal": "Diagonal"}),
              Int("dot_size", 1, 12, 3, unit="×", label="Dot size"),
              *pattern_strength(), *details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        n = max(2, 2 * int(p["dot_size"]))
        m = cluster_dot(n) if p["grid"] == "diagonal" else straight_cluster(n)
        return apply_map(work, color, tile(m, h, w), strength_map(work, p))


@effect(id="dither.coarse_dots", label="Coarse Dots", category="Halftone", stage="dither",
        order=6, summary="Chunky dots in a few sizes", time_budget_s=0.5)
class CoarseDots:
    params = [*details(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        t = np.floor(np.clip(tone(work), 0, 0.9999) * 5) / 4.0      # five dot sizes
        step = np.clip(work + (t - tone(work))[..., None], 0, 1)
        return apply_map(step, color, tile(straight_cluster(8), h, w))


# -- Turing Pattern ------------------------------------------------------------------------
@effect(id="dither.turing", label="Turing Pattern", category="Pattern", stage="dither",
        order=7, summary="Organic spots and mazes, like coral", time_budget_s=1.5)
class Turing:
    """Reaction-diffusion style pattern (activator-inhibitor blur loop) steered by
    the picture: dark areas grow mazes of ink, light areas small spots."""

    params = [Int("pattern_size", 1, 6, 1, unit="×", label="Pattern size"),
              Int("seed", 0, 99, 1, label="Seed"),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        t = tone(work)
        rng = np.random.default_rng(int(p["seed"]) + 1000)
        s1 = 1.0 * p["pattern_size"]
        u = np.clip(t + (rng.random((h, w), dtype=np.float32) - 0.5) * 0.5, 0, 1)
        for _ in range(10):
            d = cv2.GaussianBlur(u, (0, 0), s1) - cv2.GaussianBlur(u, (0, 0), s1 * 2.2)
            u = 1.0 / (1.0 + np.exp(-(d * 40.0 + (t - 0.5) * 10.0)))
        return paint_mask((u < 0.5).astype(np.float32), color) if color.kind != "nearest" \
            else np.where((u < 0.5)[..., None], color.ends()[0], color.ends()[1]).astype(np.float32)


# -- grid helpers -----------------------------------------------------------------------
def _cell_means(work, cell):
    """Mean color of each `cell`-pixel square, repeated back to full size, plus
    each pixel's offset from its cell centre (dy, dx) in pixels."""
    h, w = work.shape[:2]
    ny, nx = -(-h // cell), -(-w // cell)
    pad = np.pad(work, ((0, ny * cell - h), (0, nx * cell - w), (0, 0)), mode="edge")
    means = pad.reshape(ny, cell, nx, cell, 3).mean(axis=(1, 3)).astype(np.float32)
    full = np.repeat(np.repeat(means, cell, 0), cell, 1)[:h, :w]
    py = (np.arange(h) % cell)[:, None]
    px = (np.arange(w) % cell)[None, :]
    c = (cell - 1) / 2.0
    iy = (np.arange(h) // cell)[:, None]
    ix = (np.arange(w) // cell)[None, :]
    return full, (py - c).astype(np.float32), (px - c).astype(np.float32), (py, px), (iy + ix) % 2


# -- Dot Grid -------------------------------------------------------------------------------
@effect(id="dither.dot_grid", label="Dot Grid", category="Halftone", stage="dither",
        order=8, summary="Round dots on a fixed grid, like an LED screen", time_budget_s=0.8)
class DotGrid:
    """One round dot per grid cell, never rotated. The dot's size, or its
    brightness, follows the cell's tone; on a dark background it looks like an
    LED board (add Glow on top for the lit look)."""

    params = [Choice("mode", ["size", "brightness"], "size", label="Dots show tone by",
                     labels={"size": "Size", "brightness": "Brightness"}),
              Choice("background", ["dark", "light"], "dark", label="Background",
                     labels={"dark": "Dark", "light": "Light"}),
              Int("cell", 3, 64, 14, pixel_unit=True, label="Grid size",
                  help="Distance between dots in image pixels."),
              pct("dot_size", 80, "Dot size", lo=20, help="Largest dot, as a share of the cell."),
              pct("softness", 15, "Softness"),
              pct("influence", 100, "Palette influence",
                  help="How strongly dot colors are pulled to the Color group's colors."),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        cell = max(3, int(round(p["cell"] * p["_work_scale"])))
        h, w = work.shape[:2]
        ny, nx = -(-h // cell), -(-w // cell)
        pad = np.pad(work, ((0, ny * cell - h), (0, nx * cell - w), (0, 0)), mode="edge")
        means = pad.reshape(ny, cell, nx, cell, 3).mean(axis=(1, 3)).astype(np.float32)
        # everything per cell (ny, nx) and per in-cell offset (cell, cell), then
        # one broadcast to (ny, cell, nx, cell) = the full-size mask
        t = tone(means)
        dark_bg = p["background"] == "dark"
        lit = t if dark_bg else 1.0 - t              # how much each dot shows
        rmax = p["dot_size"] / 100.0 * cell / 2.0
        r = rmax * np.sqrt(lit) if p["mode"] == "size" else np.full_like(t, rmax)
        o = np.arange(cell, dtype=np.float32) - np.float32((cell - 1) / 2.0)
        d = np.sqrt(o[:, None] * o[:, None] + o[None, :] * o[None, :])     # cell, cell
        soft = max(0.35, p["softness"] / 100.0 * cell * 0.4)
        gain = (r > 0.25).astype(np.float32)
        if p["mode"] == "brightness":
            gain = gain * lit
        m = np.clip((r[:, None, :, None] - d[None, :, None, :]) / np.float32(soft) + 0.5,
                    0.0, 1.0) * gain[:, None, :, None]
        m = m.reshape(ny * cell, nx * cell)[:h, :w]
        ink, paper = color.ends()
        bg = ink if dark_bg else paper
        if p["color_mode"] == "color":     # dots in the cell's color, then pulled to the palette
            full = np.repeat(np.repeat(means, cell, 0), cell, 1)[:h, :w]
            out = bg * (1.0 - m[..., None]) + full * m[..., None]
            return _finish_palette(out, color, p["influence"] / 100.0).astype(np.float32)
        dot = paper if dark_bg else ink
        # two colors only: a per-cell lookup would not help, but float32 math halves the work
        bg, dot = np.asarray(bg, np.float32), np.asarray(dot, np.float32)
        m3 = m[..., None]
        return bg * (np.float32(1.0) - m3) + dot * m3


# -- Square Halftone ------------------------------------------------------------------------
@effect(id="dither.square_halftone", label="Square Halftone", category="Halftone",
        stage="dither", order=9, summary="Crisp square dots on a pixel grid",
        time_budget_s=0.8)
class SquareHalftone:
    """Pixel-sharp square dots on a straight grid. Checker layout: light tones
    are sparse squares on every other cell, at mid gray they form a
    checkerboard, and darker tones fill the gaps."""

    params = [Choice("layout", ["checker", "grid"], "checker", label="Layout",
                     labels={"checker": "Checker", "grid": "Grid"},
                     help="Grid: one square per cell. Checker: squares on alternate cells "
                          "first, then the rest (a checkerboard at mid gray)."),
              Choice("background", ["light", "dark"], "light", label="Background",
                     labels={"light": "Light", "dark": "Dark"}),
              Int("cell", 2, 64, 6, pixel_unit=True, label="Cell size",
                  help="Grid cell size in image pixels."),
              Int("dot_gain", -50, 50, 0, unit="%", label="Dot gain",
                  help="Grows (+) or shrinks (−) every square."),
              bias_param(), scale_param(), *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        cell = max(2, int(round(p["cell"] * p["_work_scale"])))
        full, _, _, (py, px), odd = _cell_means(work, cell)
        t = tone(full)
        cov = (1.0 - t) if p["background"] == "light" else t
        cov = np.clip(cov * (1.0 + p["dot_gain"] / 100.0), 0.0, 1.0)
        def square(area):
            """Pixel-sharp square covering `area` (0-1) of its cell, centred
            (odd sides sit half a pixel off centre)."""
            side = np.rint(np.sqrt(np.clip(area, 0, 1)) * cell)
            lo = (cell - side) // 2
            return (py >= lo) & (py < lo + side) & (px >= lo) & (px < lo + side)

        if p["layout"] == "checker":
            # light tones: ink squares grow on "even" cells; at 50% those are full
            # (a checkerboard); darker tones: the "odd" cells fill in around a
            # shrinking light square. The average coverage stays the same.
            mask = np.where(odd == 0, square(cov * 2.0), ~square(2.0 - cov * 2.0))
        else:
            mask = square(cov)
        ink, paper = color.ends()
        if p["background"] == "dark":
            ink, paper = paper, ink
        if p["color_mode"] == "color" and color.kind == "nearest":
            dots = color.palette[nearest_index(full, color.palette, color.metric)]
            dots = np.where((tone(dots) >= tone(paper[None, None]))[..., None], ink, dots)
            out = np.where(mask[..., None], dots, paper)
        else:
            out = np.where(mask[..., None], ink, paper)
        return out.astype(np.float32)
