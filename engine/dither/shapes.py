"""Shape Dither: the picture redrawn as a grid of shapes (hearts, stars, crosses,
lines, typed characters or the user's own images), either one shape that grows
with the tone or a different shape for each tone band. Bands cover adjustable
tone ranges, and each band has its own size, color, turn and an optional second
shape mixed in at random.

Every shape is drawn once as a 256 px anti-aliased base mask; a render looks up
one small mask per (shape, size step, angle step) and a Numba kernel stamps them
into the picture, so shapes can overlap their cell, be jittered and rotated.
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numba as nb
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.color.quantize import nearest_index
from engine.core import Bool, Choice, Color, Float, Int, Splits, Text, effect

from .common import COLOR_PARAMS, bias_param, pct, run_dither, tone

log = logging.getLogger(__name__)

CUSTOM_SLOTS = 3
SHAPES = {"circle": "Circle", "square": "Square", "diamond": "Diamond",
          "triangle": "Triangle", "hexagon": "Hexagon", "star": "Star",
          "sparkle": "Sparkle", "heart": "Heart", "plus": "Plus", "cross": "Cross (×)",
          "ring": "Ring", "line": "Line", "moon": "Moon", "drop": "Drop",
          "flower": "Flower",
          **{f"custom_{i}": f"Custom {i}" for i in range(1, CUSTOM_SLOTS + 1)}}
BAND_SHAPES = {"none": "None", **SHAPES}
BASE = 256                 # base mask size
SIZE_MAX = 1.6             # largest shape, in cells
SIZE_STEPS = 40            # size quantisation steps over 0..SIZE_MAX
ANGLE_STEP = 5             # degrees
MAX_BANDS = 6
CUSTOM = "Custom shapes"
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


# -- base masks ---------------------------------------------------------------------
def _poly(d, pts, R, fill=255):
    d.polygon([((x + 0.5) * R, (y + 0.5) * R) for x, y in pts], fill=fill)


def _ellipse(d, cx, cy, r, R, fill=255):
    d.ellipse([(cx - r + 0.5) * R, (cy - r + 0.5) * R, (cx + r + 0.5) * R, (cy + r + 0.5) * R],
              fill=fill)


def _star(n, outer, inner, rot=-math.pi / 2):
    pts = []
    for i in range(2 * n):
        r = outer if i % 2 == 0 else inner
        a = rot + i * math.pi / n
        pts.append((r * math.cos(a), r * math.sin(a)))
    return pts


def _rotated(pts, deg):
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [(x * ca - y * sa, x * sa + y * ca) for x, y in pts]


def _draw_builtin(name: str, d, R: int) -> None:
    """Draw shape `name` filling the unit square [-0.5, 0.5]² (y down)."""
    if name == "circle":
        _ellipse(d, 0, 0, 0.5, R)
    elif name == "square":
        _poly(d, [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)], R)
    elif name == "diamond":
        _poly(d, [(0, -0.5), (0.5, 0), (0, 0.5), (-0.5, 0)], R)
    elif name == "triangle":
        _poly(d, [(0, -0.5), (0.5, 0.42), (-0.5, 0.42)], R)
    elif name == "hexagon":
        _poly(d, [(0.5 * math.cos(math.pi / 3 * i), 0.5 * math.sin(math.pi / 3 * i))
                  for i in range(6)], R)
    elif name == "star":
        _poly(d, [(x, y + 0.04) for x, y in _star(5, 0.52, 0.21)], R)
    elif name == "sparkle":
        _poly(d, _star(4, 0.5, 0.12), R)
    elif name == "heart":
        t = np.linspace(0, 2 * np.pi, 200, endpoint=False)
        x = 16 * np.sin(t) ** 3
        y = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
        x, y = x / 34.0, (y + 2.5) / 34.0      # about 0.94 wide, centred
        _poly(d, list(zip(x, y)), R)
    elif name in ("plus", "cross"):
        w = 0.15
        bar = [(-0.5, -w), (0.5, -w), (0.5, w), (-0.5, w)]
        rot, k = (45, 1.3) if name == "cross" else (0, 1.0)   # × bars reach the corners
        for extra in (0, 90):
            _poly(d, _rotated([(x * k, y) for x, y in bar], rot + extra), R)
    elif name == "ring":
        _ellipse(d, 0, 0, 0.5, R)
        _ellipse(d, 0, 0, 0.3, R, fill=0)
    elif name == "line":
        _poly(d, [(-0.5, -0.11), (0.5, -0.11), (0.5, 0.11), (-0.5, 0.11)], R)
    elif name == "moon":
        _ellipse(d, 0, 0, 0.5, R)
        _ellipse(d, 0.22, -0.12, 0.4, R, fill=0)
    elif name == "drop":
        _ellipse(d, 0, 0.16, 0.34, R)
        _poly(d, [(0, -0.5), (0.3, 0.0), (-0.3, 0.0)], R)
    elif name == "flower":
        for i in range(5):
            a = -math.pi / 2 + 2 * math.pi * i / 5
            _ellipse(d, 0.25 * math.cos(a), 0.25 * math.sin(a), 0.22, R)
        _ellipse(d, 0, 0, 0.2, R)
    else:
        raise KeyError(name)


def _fit(a: np.ndarray) -> np.ndarray:
    """Crop coverage `a` to its content, centre it in a square, resize to BASE."""
    ys, xs = np.nonzero(a > 0.02)
    if not len(ys):
        return np.zeros((BASE, BASE), np.float32)
    a = a[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = a.shape
    n = max(h, w)
    sq = np.zeros((n, n), np.float32)
    sq[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = a
    return cv2.resize(sq, (BASE, BASE), interpolation=cv2.INTER_AREA)


@lru_cache(maxsize=32)
def base_mask(key: tuple) -> np.ndarray:
    """(BASE, BASE) float32 coverage of a shape key: ("builtin", name),
    ("character", text) or ("image", path, mtime, invert)."""
    kind = key[0]
    if kind == "builtin":
        R = BASE * 4
        im = Image.new("L", (R, R), 0)
        _draw_builtin(key[1], ImageDraw.Draw(im), R)
        a = np.asarray(im, np.float32) / 255.0
        return cv2.resize(a, (BASE, BASE), interpolation=cv2.INTER_AREA)
    if kind == "character":
        text = key[1]
        font = None
        for name in ("seguisym.ttf", "segoeui.ttf", "arial.ttf"):
            try:
                font = ImageFont.truetype(name, 400)
                break
            except OSError:
                continue
        font = font or ImageFont.load_default()
        im = Image.new("L", (800, 800), 0)
        ImageDraw.Draw(im).text((400, 400), text, font=font, fill=255, anchor="mm")
        return _fit(np.asarray(im, np.float32) / 255.0)
    if kind == "image":
        with Image.open(key[1]) as im:
            im.load()
            rgba = np.asarray(im.convert("RGBA"), np.float32) / 255.0
        alpha = rgba[..., 3]
        if alpha.min() < 0.98:            # transparency: the opaque part is the shape
            a = alpha
        else:                             # no transparency: the dark part is the shape
            a = 1.0 - (0.2126 * rgba[..., 0] + 0.7152 * rgba[..., 1] + 0.0722 * rgba[..., 2])
        if key[3]:
            a = alpha - a if alpha.min() < 0.98 else 1.0 - a
        return _fit(np.clip(a, 0, 1).astype(np.float32))
    raise KeyError(kind)


def is_image_path(text: str) -> bool:
    """A custom slot holds an image when its text looks like a file path."""
    return Path(text).suffix.lower() in IMAGE_EXT or "/" in text or "\\" in text


def custom_key(text: str, invert: bool = False) -> tuple:
    """Base-mask key for a custom slot: an image file path, or up to 4 typed
    characters. Empty text, or an image that can't be read, falls back to a circle."""
    text = (text or "").strip().strip('"')
    if not text:
        return ("builtin", "circle")
    if not is_image_path(text):
        return ("character", text[:4])
    path = Path(text)
    try:
        if path.is_file():
            key = ("image", str(path.resolve()), path.stat().st_mtime, bool(invert))
            base_mask(key)                # raises if the file is not an image
            return key
        log.warning("custom shape image %s: file not found", path)
    except Exception as e:  # noqa: BLE001 - any unreadable file falls back
        log.warning("custom shape image %s: %s", path, e)
    return ("builtin", "circle")


def shape_key(name: str, p: dict) -> tuple | None:
    """The base-mask key for a shape choice, or None for "none"."""
    if name == "none":
        return None
    if name.startswith("custom_"):
        return custom_key(p.get(name, ""), bool(p.get("invert_image")))
    return ("builtin", name)


@lru_cache(maxsize=2048)
def stamp(key: tuple, cell: float, q: int, a: int, m: int) -> np.ndarray:
    """(m, m) uint8 mask: shape `key` at size step q (in cells) and angle step a,
    centred in an m×m window."""
    size = q / (SIZE_STEPS - 1) * SIZE_MAX * cell
    if size < 0.3:
        return np.zeros((m, m), np.uint8)
    base = base_mask(key)
    n = max(2, int(round(size * 2)))       # pre-shrink to 2× (anti-aliasing), then warp
    small = cv2.resize(base, (n, n), interpolation=cv2.INTER_AREA)
    s = size / n
    M = cv2.getRotationMatrix2D((n / 2, n / 2), -a * ANGLE_STEP, s)
    M[:, 2] += m / 2 - n / 2
    out = cv2.warpAffine(small, M, (m, m), flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8)


@nb.njit(cache=True, nogil=True)
def _place(cov, col, bank, idx, ty, tx, ccol):
    """Stamp mask bank[idx[r, c]] with its top-left at (ty, tx); where it covers
    more than what is there, take its coverage and the cell's color."""
    H, W = cov.shape
    m = bank.shape[1]
    for r in range(idx.shape[0]):
        for c in range(idx.shape[1]):
            k = idx[r, c]
            if k < 0:
                continue
            y0, x0 = ty[r, c], tx[r, c]
            for i in range(m):
                y = y0 + i
                if y < 0 or y >= H:
                    continue
                for j in range(m):
                    x = x0 + j
                    if x < 0 or x >= W:
                        continue
                    v = bank[k, i, j]
                    if v == 0:
                        continue
                    f = v / 255.0
                    if f > cov[y, x]:
                        cov[y, x] = f
                        col[y, x, 0] = ccol[r, c, 0]
                        col[y, x, 1] = ccol[r, c, 1]
                        col[y, x, 2] = ccol[r, c, 2]


def band_of(need: np.ndarray, p: dict) -> tuple[np.ndarray, int]:
    """Band index (0 = least shape) of every cell from its `need` (0-1), using
    the Band ranges cut points; and the number of bands."""
    n = int(p["bands"])
    cuts = np.asarray(Splits.cuts_for(p["band_ranges"], n), np.float32) / 100.0
    return np.searchsorted(cuts, need, side="right").astype(np.int32), n


# -- effect ---------------------------------------------------------------------------
BAND_COLORS = ["#f2c14e", "#f78154", "#4d9078", "#b4436c", "#3d5a80", "#1b1b3a"]
BAND_DEFAULTS = [("none", 60), ("circle", 45), ("plus", 85), ("heart", 115),
                 ("star", 110), ("square", 125)]


def _band_head_params():
    bands = {"mode": ["bands"]}
    return [
        Int("bands", 2, MAX_BANDS, 4, label="Tone bands", widget="stepper", show_if=bands,
            help="The tone range is split into this many bands, light to dark; "
                 "each band draws its own shape."),
        Splits("band_ranges", [25.0, 50.0, 75.0], count_param="bands", min_gap=2.0,
               max_cuts=MAX_BANDS - 1, label="Band ranges", show_if=bands,
               help="Which tones each band covers: drag the handles between bands. "
                    "Band 1 is the lightest tones (the darkest on a dark background). "
                    "Double-click the bar to split it evenly again."),
        Bool("band_colors", False, label="Color per band", show_if=bands,
             help="Paint each band's shapes in its own color instead of the Color group's."),
    ]


def _band_params():
    out = []
    for k in range(1, MAX_BANDS + 1):
        g = f"Band {k}"
        cond = {"mode": ["bands"]}
        if k > 2:
            cond["bands"] = list(range(k, MAX_BANDS + 1))
        shape, size = BAND_DEFAULTS[k - 1]
        out += [Choice(f"band_{k}", list(BAND_SHAPES), shape, label="Shape", group=g,
                       labels=BAND_SHAPES, show_if=cond,
                       help="The shape drawn in this band's tones (None leaves them empty)."),
                Int(f"band_{k}_size", 10, 160, size, unit="%", label="Size", group=g,
                    show_if=cond, help="Shape size, as a share of the cell."),
                Int(f"band_{k}_angle", -180, 180, 0, unit="°", label="Turn", group=g,
                    show_if=cond, help="Extra rotation for this band, on top of Orientation."),
                Color(f"band_{k}_color", BAND_COLORS[k - 1], label="Color", group=g,
                      show_if={**cond, "band_colors": [True]},
                      help="This band's color (with Color per band on).")]
    return out


MIXABLE = [s for s in BAND_SHAPES if s != "none"]


@effect(id="dither.shapes", label="Shape Dither", category="Halftone", stage="dither",
        aliases=("dither.emoji",),  # Emoji Mosaic was replaced by this (D45)
        order=10, time_budget_s=2.0, version=3,
        summary="A grid of shapes of your choice: hearts, stars, lines, a character or an image")
class ShapeDither:
    """The picture redrawn as a grid of shapes. One shape: every cell draws the
    same shape, its area growing with the cell's tone. Tone bands: the tone
    range is split into 2-6 bands (with adjustable ranges) and each band draws
    its own shape at its own size and turn. A second shape can be mixed in at
    random (one setting for the whole layer). Colors come from the Color
    group, or each band gets its own color (Color per band). Custom shapes (3 slots): typed
    characters (any symbol a Windows font has) or an image file (its opaque
    part, or its dark part when it has no transparency)."""

    params = [
        Choice("mode", ["size", "bands"], "size", label="Shape mode",
               labels={"size": "One shape, sized by tone", "bands": "A shape per tone band"}),
        Choice("shape", list(SHAPES), "heart", label="Shape", labels=SHAPES,
               show_if={"mode": ["size"]}),
        Int("min_size", 0, 160, 0, unit="%", label="Size in light areas",
            show_if={"mode": ["size"]},
            help="How big shapes are where the picture is lightest (0% = no shape there), "
                 "as a share of the cell. Raise it to fill light areas with small shapes."),
        Int("max_size", 10, 160, 110, unit="%", label="Size in dark areas",
            show_if={"mode": ["size"]},
            help="How big shapes are where the picture is darkest. Above 100% shapes "
                 "overlap. Between the two, size follows the tone."),
        *_band_head_params(),
        Choice("mix", list(BAND_SHAPES), "none", label="Mix in", labels=BAND_SHAPES,
               help="A second shape scattered at random among all the shapes, at their "
                    "size and turn (in every band)."),
        pct("mix_share", 30, "Mix share", show_if={"mix": MIXABLE},
            help="How many of the cells draw the Mix in shape instead."),
        Float("cell", 3, 200, 14, step=1, pixel_unit=True, unit="px", label="Cell size",
              help="Distance between shapes, in image pixels."),
        Choice("layout", ["grid", "offset"], "grid", label="Layout",
               labels={"grid": "Grid", "offset": "Offset rows"},
               help="Offset rows shifts every other row by half a cell, like bricks."),
        Choice("orientation", ["fixed", "random", "edges"], "fixed", label="Orientation",
               labels={"fixed": "Fixed", "random": "Random", "edges": "Follow edges"},
               help="Random turns each shape by a random amount (up to Spread); "
                    "Follow edges turns shapes along the picture's outlines."),
        Int("angle", -180, 180, 0, unit="°", label="Angle"),
        pct("spread", 100, "Spread", show_if={"orientation": ["random"]},
            help="How far shapes may turn: 100% is any angle."),
        pct("position_jitter", 0, "Position jitter", help="Moves each shape off its grid spot."),
        pct("size_jitter", 0, "Size jitter", help="Random variation in shape size."),
        Choice("edges", ["crisp", "smooth"], "crisp", label="Edges",
               labels={"crisp": "Crisp", "smooth": "Smooth"},
               help="Crisp: only the chosen colors (exports as SVG). Smooth: anti-aliased "
                    "shape edges."),
        Choice("background", ["light", "dark"], "light", label="Background",
               labels={"light": "Light", "dark": "Dark"},
               help="Dark: light shapes on the darkest color, sized by the light tones."),
        *_band_params(),
        *[Text(f"custom_{i}", d, label=f"Custom {i}", max_length=400, group=CUSTOM,
               widget="file",
               help=f"Used by the Custom {i} shape: up to 4 characters or symbols "
                    "(♥ ★ ✿ ☂ ♪ A …), or an image file (PNG/JPG/WebP; browse with …). "
                    "An image's opaque part, or its dark part when it has no "
                    "transparency, becomes the shape.")
          for i, d in zip(range(1, CUSTOM_SLOTS + 1), ("♥", "✿", "☂"))],
        Bool("invert_image", False, label="Invert images", group=CUSTOM,
             help="Use the other part of custom image shapes."),
        bias_param(), *COLOR_PARAMS]

    @staticmethod
    def migrate(p: dict, from_version: int) -> dict:
        """v1 had one Character and one Image shape (custom_char, custom_image);
        v2 has three custom slots that each hold characters or an image path.
        v3: one Mix in for the whole layer (was one per band); band colors stay."""
        if from_version < 2:
            old = {"character": ("custom_1", p.pop("custom_char", None)),
                   "image": ("custom_2", p.pop("custom_image", None))}
            for name in ["shape"] + [f"band_{k}" for k in range(1, MAX_BANDS + 1)]:
                if p.get(name) in old:
                    p[name] = old[p[name]][0]
            for slot, text in old.values():
                if text:
                    p[slot] = text
        if from_version < 3:
            for k in range(1, MAX_BANDS + 1):
                mix = p.pop(f"band_{k}_mix", "none")
                share = p.pop(f"band_{k}_mix_share", 50)
                if mix not in (None, "none") and p.get("mix", "none") == "none":
                    p["mix"], p["mix_share"] = mix, share
        return p

    def apply(self, img, p, ctx):
        return run_dither(img, p, ctx, self._core, resize_back=cv2.INTER_LINEAR)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        cell = max(3.0, float(p["cell"]) * p["_work_scale"])
        rows, cols = int(math.ceil(h / cell)) + 1, int(math.ceil(w / cell)) + 1
        rng = ctx.rng("shapes")
        # (the first 4 planes are drawn first, so adding the 5th kept old renders)
        jit = rng.uniform(-1, 1, (5, rows, cols)).astype(np.float32)

        # cell centres
        cy = (np.arange(rows, dtype=np.float32)[:, None] + 0.5) * cell + np.zeros((1, cols), np.float32)
        cx = (np.arange(cols, dtype=np.float32)[None, :] + 0.5) * cell + np.zeros((rows, 1), np.float32)
        if p["layout"] == "offset":
            cx[1::2] -= cell / 2
        pj = p["position_jitter"] / 100.0 * cell * 0.5
        cy, cx = cy + jit[0] * pj, cx + jit[1] * pj

        # tone and color at each centre (box-averaged over a cell)
        k = max(1, int(round(cell)))
        soft = cv2.blur(work, (k, k))
        sy = np.clip(cy.astype(int), 0, h - 1)
        sx = np.clip(cx.astype(int), 0, w - 1)
        sample = soft[sy, sx]                               # rows, cols, 3
        t = tone(sample)
        dark_bg = p["background"] == "dark"
        need = np.clip(t if dark_bg else 1.0 - t, 0, 1)    # how much shape a cell needs

        # shape and size per cell
        shape_idx = np.full((rows, cols), -1, np.int32)
        size = np.zeros((rows, cols), np.float32)
        ang = np.full((rows, cols), float(p["angle"]), np.float32)
        keys: list[tuple] = []

        def key_index(key):
            if key not in keys:
                keys.append(key)
            return keys.index(key)

        if p["mode"] == "size":
            lo, hi = p["min_size"] / 100.0, max(p["min_size"], p["max_size"]) / 100.0
            # shape area grows with the tone, from Smallest to Largest
            size = np.where(need > 0.01, lo + (hi - lo) * np.sqrt(need), 0.0).astype(np.float32)
            shape_idx[:] = key_index(shape_key(p["shape"], p))
        else:
            band, n = band_of(need, p)
            for b in range(n):
                k = b + 1
                sel = band == b
                if not sel.any():
                    continue
                size[sel] = p[f"band_{k}_size"] / 100.0
                ang[sel] += p[f"band_{k}_angle"]
                key = shape_key(p[f"band_{k}"], p)
                if key is not None:
                    shape_idx[sel] = key_index(key)
        mix_key = shape_key(p["mix"], p) if p["mix"] != "none" else None
        if mix_key is not None:
            # one Mix in for the whole layer: random cells (that draw a shape)
            # swap to the mix shape, keeping their size and turn
            alt = (shape_idx >= 0) & ((jit[4] + 1.0) * 0.5 < p["mix_share"] / 100.0)
            if alt.any():
                shape_idx[alt] = key_index(mix_key)
        sj = p["size_jitter"] / 100.0
        if sj:
            size = size * (1.0 + jit[2] * sj * 0.6)
        q = np.clip(np.round(size / SIZE_MAX * (SIZE_STEPS - 1)), 0, SIZE_STEPS - 1).astype(np.int32)

        # angle per cell
        if p["orientation"] == "random":
            ang = ang + jit[3] * 180.0 * p["spread"] / 100.0
        elif p["orientation"] == "edges":
            g = cv2.GaussianBlur(tone(work), (0, 0), max(1.0, cell / 2))
            gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)[sy, sx]
            gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)[sy, sx]
            ang = ang + np.degrees(np.arctan2(gy, gx)) + 90.0
        a = (np.round(ang / ANGLE_STEP).astype(np.int32)) % (360 // ANGLE_STEP)

        # mask bank of the (shape, size, angle) combinations in use
        m = int(math.ceil(cell * SIZE_MAX * 1.42)) + 2
        m += m % 2
        live = (shape_idx >= 0) & (q > 0)
        combo = np.where(live, (shape_idx * SIZE_STEPS + q) * 1000 + a, -1)
        uniq, inv = np.unique(combo, return_inverse=True)
        inv = inv.reshape(rows, cols)
        bank = np.zeros((max(1, len(uniq)), m, m), np.uint8)
        for i, u in enumerate(uniq):
            if u < 0:
                continue
            si, rest = divmod(int(u), 1000 * SIZE_STEPS)
            qi, ai = divmod(rest, 1000)
            bank[i] = stamp(keys[si], round(cell, 2), qi, ai, m)
        idx = np.where(live, inv, -1).astype(np.int32)

        # colors
        ink, paper = color.ends()
        if dark_bg:
            ink, paper = paper, ink
        if p["mode"] == "bands" and p["band_colors"]:
            from engine.core.params import hex_to_rgb01
            pal = np.array([hex_to_rgb01(p[f"band_{b + 1}_color"]) for b in range(MAX_BANDS)],
                           np.float32)
            ccol = pal[band]
        elif p["color_mode"] == "color":
            if color.kind == "levels":
                lv = color.levels.reshape(1, 1, 3) - 1.0
                ccol = np.round(np.clip(sample, 0, 1) * lv) / lv
            else:
                ccol = color.palette[nearest_index(sample, color.palette, color.metric)]
        else:
            ccol = np.broadcast_to(ink, (rows, cols, 3))
        ccol = np.ascontiguousarray(ccol, dtype=np.float32)

        cov = np.zeros((h, w), np.float32)
        col = np.zeros((h, w, 3), np.float32)
        ty = np.round(cy - m / 2).astype(np.int32)
        tx = np.round(cx - m / 2).astype(np.int32)
        _place(cov, col, bank, idx, ty, tx, ccol)
        if p["edges"] == "crisp":
            cov = (cov >= 0.5).astype(np.float32)
        c = cov[..., None]
        return (paper[None, None, :] * (1 - c) + col * c).astype(np.float32)
