"""Shared parts of every dither method (§5.7): the Color group, the standard
controls (threshold bias, scale / size by columns) and `run_dither`.

A dither method lists its own params, then `*details(...)` and `*COLOR_PARAMS`,
and calls `run_dither(img, p, ctx, core)`. `core(work, color, p, ctx)` only has
to produce the dithered picture at the working size.

Color group (same for every method):
- Grayscale: two colors (ink and paper, black and white by default).
- Color, limited by a Palette or by a Bit depth.
  - Palette source "palette": a library palette or custom swatches.
  - Palette source "gradient": N colors sampled along a gradient, used as a
    dark-to-light ramp (a dithered gradient map). Stops have midpoints.
  - Palette source "image": N colors extracted from the picture.
  - Bit depth: 3 to 18 bits, or custom bits per channel.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from engine.color.extract import METHODS, extract_palette
from engine.color.gradients import get_gradient, gradient_ids, gradient_labels, sample_n
from engine.color.palettes import get_palette, palette_ids, palette_labels, to_array
from engine.color.quantize import sort_by_lightness
from engine.color.space import luma, srgb_to_oklab
from engine.core.params import Bool, Choice, Color, Float, Gradient, Int, Palette, Splits

G = "Color"
DEFAULT_PALETTE = "ember5"
DEFAULT_GRADIENT = "neon_bloom"
_COLOR = {"color_mode": ["color"]}
_PAL = {"color_limit": ["palette"]}

# id -> (red, green, blue bits, label)
BIT_DEPTHS = {
    "rgb111": (1, 1, 1, "8 colors (3-bit)"),
    "rgb332": (3, 3, 2, "256 colors (8-bit)"),
    "rgb444": (4, 4, 4, "4,096 colors (12-bit)"),
    "rgb555": (5, 5, 5, "32,768 colors (15-bit)"),
    "rgb565": (5, 6, 5, "65,536 colors (16-bit)"),
    "rgb666": (6, 6, 6, "262,144 colors (18-bit)"),
    "custom": (0, 0, 0, "Custom bits per channel"),
}


def palette_choice(default=DEFAULT_PALETTE, *, target="colors", group=G,
                   show_if=None, name="palette"):
    """Library palette picker: picking one fills `target`; editing `target`
    switches it to "Custom". Refreshed when the user saves a palette."""
    ids = palette_ids()
    labels = {**palette_labels(), "custom": "Custom"}
    fills = {i: {target: get_palette(i)} for i in ids}
    c = Choice(name, ids + ["custom"], default, group=group, labels=labels, fills=fills,
               label="Palette", show_if={"source": ["palette"]} if show_if is None else show_if)
    c.library = ("palette", target)
    return c


def gradient_choice(default=DEFAULT_GRADIENT, *, target="stops", group=G,
                    show_if=None, name="gradient"):
    """Library gradient picker (see `palette_choice`)."""
    ids = gradient_ids()
    labels = {**gradient_labels(), "custom": "Custom"}
    fills = {i: {target: get_gradient(i)} for i in ids}
    c = Choice(name, ids + ["custom"], default, group=group, labels=labels, fills=fills,
               label="Gradient",
               show_if={"source": ["gradient"]} if show_if is None else show_if)
    c.library = ("gradient", target)
    return c


COLOR_PARAMS = [
    Choice("color_mode", ["grayscale", "color"], "grayscale", group=G, label="Output",
           labels={"grayscale": "Grayscale", "color": "Color"},
           help="Grayscale: two colors (ink and paper). Color: a palette or a bit depth."),
    Color("dark", "#000000", group=G, label="Ink", show_if={"color_mode": ["grayscale"]}),
    Color("light", "#ffffff", group=G, label="Paper", show_if={"color_mode": ["grayscale"]}),
    Choice("color_limit", ["palette", "bit_depth"], "palette", group=G, label="Color limit",
           labels={"palette": "Palette", "bit_depth": "Bit depth"}, show_if=_COLOR),
    Choice("source", ["image", "gradient", "palette"], "palette", group=G, label="Source",
           labels={"image": "Image", "gradient": "Gradient", "palette": "Palette"}, show_if=_PAL,
           help="Image: colors taken from the picture. Gradient: colors along a gradient, "
                "dark to light. Palette: a fixed set of colors."),
    palette_choice(),
    Palette("colors", get_palette(DEFAULT_PALETTE), group=G, label="Colors", custom_of="palette",
            show_if={"source": ["palette"]},
            help="Click a swatch to edit it, right-click to remove it, + to add one."),
    gradient_choice(),
    Gradient("stops", get_gradient(DEFAULT_GRADIENT), group=G, label="Stops and midpoints",
             custom_of="gradient", show_if={"source": ["gradient"]},
             help="Drag the stops below the bar to move colors, and the dots above it to "
                  "change how much room each color gets. Double-click a stop to change it."),
    Int("count", 2, 64, 8, group=G, label="Colors", widget="stepper",
        show_if={"source": ["image", "gradient"]}, help="How many colors to use."),
    Choice("extract_method", list(METHODS), "median_cut", group=G, advanced=True,
           label="Extract method", labels={"median_cut": "Median cut", "kmeans": "K-means",
                                           "wu": "Wu"}, show_if={"source": ["image"]}),
    Bool("include_bw", False, group=G, advanced=True, label="Always include black and white",
         show_if={"source": ["image"]}),
    Bool("include_rgb", False, group=G, advanced=True, label="Always include red, green, blue",
         show_if={"source": ["image"]}),
    Bool("include_cmy", False, group=G, advanced=True, label="Always include cyan, magenta, yellow",
         show_if={"source": ["image"]}),
    Palette("locked", [], min_colors=0, group=G, advanced=True, label="Pinned colors",
            help="Always kept in the extracted palette.", show_if={"source": ["image"]}),
    Choice("match", ["nearest", "brightness"], "nearest", group=G, advanced=True,
           label="Color matching", labels={"nearest": "Nearest color",
                                           "brightness": "By brightness"},
           show_if={"source": ["image", "palette"]},
           help="By brightness uses the palette as a dark-to-light ramp, like a gradient map."),
    Splits("ranges", [], group=G, label="Color ranges", spacing="ramp", min_gap=1.0,
           count_param={"by": "source", "palette": "colors", "image": "count"},
           show_if={"match": ["brightness"]},
           help="How much of the dark-to-light range each color takes. Drag a divider to "
                "give a color more or less; double-click the bar to reset."),
    Choice("distance", ["oklab", "rgb"], "oklab", group=G, advanced=True, label="Color distance",
           labels={"oklab": "Perceptual (Oklab)", "rgb": "RGB"}, show_if={"match": ["nearest"]}),
    Choice("bit_depth", list(BIT_DEPTHS), "rgb565", group=G, label="Bit depth",
           labels={k: v[3] for k, v in BIT_DEPTHS.items()},
           show_if={"color_limit": ["bit_depth"]}),
    Int("red_bits", 1, 8, 5, group=G, label="Red bits", widget="stepper",
        show_if={"bit_depth": ["custom"]}),
    Int("green_bits", 1, 8, 6, group=G, label="Green bits", widget="stepper",
        show_if={"bit_depth": ["custom"]}),
    Int("blue_bits", 1, 8, 5, group=G, label="Blue bits", widget="stepper",
        show_if={"bit_depth": ["custom"]}),
]


# -- standard controls ----------------------------------------------------------
def pct(name, default, label=None, lo=0, hi=100, **kw) -> Int:
    """A 0-100 % control (the effect reads it as an int percent)."""
    return Int(name, lo, hi, default, unit="%", label=label, **kw)


def bias_param() -> Int:
    return Int("threshold_bias", -128, 128, 0, label="Threshold bias",
               help="Push the result lighter (+) or darker (−), in 0-255 steps.")


def scale_param(default=1, maximum=15, label="Scale") -> Float:
    return Float("scale", 1, maximum, default, step=1, pixel_unit=True, unit="×", label=label,
                 help="Size of one dither dot in image pixels.")


def columns_params(default=160) -> list:
    return [Bool("by_columns", False, label="Size by columns",
                 help="Set the dot size by how many columns fit across the picture."),
            Int("columns", 16, 1024, default, label="Columns", show_if={"by_columns": [True]})]


def details(columns=True, scale_default=1, bias=True) -> list:
    out = [bias_param()] if bias else []
    if columns:
        out += columns_params()
    out.append(scale_param(scale_default) if not columns else
               Float("scale", 1, 15, scale_default, step=1, pixel_unit=True, unit="×",
                     label="Scale", show_if={"by_columns": [False]},
                     help="Size of one dither dot in image pixels."))
    return out


ED_PARAMS = [
    pct("amount", 100, "Diffusion amount",
        help="How much of each pixel's error is passed on. Lower = flatter, posterized."),
    Int("grain_size", 1, 8, 1, unit="×", label="Grain size",
        help="Spreads the error further, for bigger, clumpier grain."),
    Int("line_emphasis", -100, 100, 0, label="Line emphasis",
        help="Sharpen edges before dithering (+) or soften them (−)."),
    Choice("scan", ["raster", "serpentine"], "raster", label="Diffusion scan", advanced=True,
           labels={"raster": "Raster", "serpentine": "Serpentine"},
           help="Serpentine alternates direction every row (fewer diagonal worms)."),
    pct("error_jitter", 0, "Error jitter", advanced=True,
        help="Random wobble of the threshold: breaks up regular patterns."),
    Int("jitter_seed", 0, 9999, 0, label="Jitter seed", advanced=True),
]


# -- color resolution -------------------------------------------------------------
@dataclass
class ColorSpec:
    """Resolved output colors for one render."""
    kind: str                 # "ramp" (1-D tone ramp), "nearest" or "levels"
    palette: np.ndarray       # (K, 3) float32 sRGB (ramp: ordered dark -> light)
    lab: np.ndarray           # (K, 3) Oklab of palette
    levels: np.ndarray        # (3,) levels per channel (levels kind)
    metric: str = "oklab"

    @property
    def size(self) -> int:
        return len(self.palette)

    def ends(self) -> tuple[np.ndarray, np.ndarray]:
        """(ink, paper): darkest and lightest output colors."""
        if self.kind == "levels" or not len(self.palette):
            return np.zeros(3, np.float32), np.ones(3, np.float32)
        if self.kind == "ramp":
            return self.palette[0], self.palette[-1]
        L = self.lab[:, 0]
        return self.palette[int(np.argmin(L))], self.palette[int(np.argmax(L))]

    def ramp(self) -> np.ndarray:
        """The output colors ordered dark -> light (levels: an 8-step gray ramp)."""
        if self.kind == "levels" or not len(self.palette):
            n = int(max(2, self.levels.min())) if len(self.levels) else 2
            g = np.linspace(0, 1, min(n, 8), dtype=np.float32)
            return np.repeat(g[:, None], 3, 1)
        return self.palette if self.kind == "ramp" else sort_by_lightness(self.palette)


def levels_from_bits(p: dict) -> np.ndarray:
    r, g, b, _ = BIT_DEPTHS[p["bit_depth"]]
    if p["bit_depth"] == "custom":
        r, g, b = p["red_bits"], p["green_bits"], p["blue_bits"]
    return np.array([2 ** r, 2 ** g, 2 ** b], dtype=np.float32)


def palette_colors(p: dict, img: np.ndarray, ctx) -> list[str]:
    """The colors the Color group resolves to (before matching)."""
    src = p["source"]
    if src == "palette":
        return list(p["colors"]) if p["palette"] == "custom" else get_palette(p["palette"])
    if src == "gradient":
        stops = p["stops"] if p["gradient"] == "custom" else get_gradient(p["gradient"])
        return sample_n(stops, p["count"])
    include = tuple(k for k in ("bw", "rgb", "cmy") if p[f"include_{k}"])
    return extract_palette(img, p["count"], p["extract_method"], seed=ctx.seed,
                           include=include, locked=p["locked"])


def resolve_color(p: dict, img: np.ndarray, ctx) -> ColorSpec:
    empty = np.zeros((0, 3), np.float32)
    zero = np.zeros(3, np.float32)
    if p["color_mode"] == "grayscale":
        pal = to_array([p["dark"], p["light"]])
        return ColorSpec("ramp", pal, srgb_to_oklab(pal), zero)
    if p["color_limit"] == "bit_depth":
        return ColorSpec("levels", empty, empty, levels_from_bits(p))
    pal = to_array(palette_colors(p, img, ctx))
    if p["source"] == "gradient":  # gradient order = tone order (a gradient map)
        return ColorSpec("ramp", pal, srgb_to_oklab(pal), zero)
    _, first = np.unique(pal, axis=0, return_index=True)
    pal = pal[np.sort(first)]
    if len(pal) < 2:
        pal = np.vstack([pal, 1 - pal]).astype(np.float32)
    if p["match"] == "brightness":
        pal = sort_by_lightness(pal)
        return ColorSpec("ramp", pal, srgb_to_oklab(pal), zero)
    return ColorSpec("nearest", pal, srgb_to_oklab(pal), zero, p["distance"])


# -- helpers for cores ------------------------------------------------------------
def tone(img: np.ndarray) -> np.ndarray:
    """Scalar tone 0-1 used by ramp matching and by threshold maps."""
    return np.clip(luma(img), 0.0, 1.0).astype(np.float32)


def paint_mask(mask: np.ndarray, color: ColorSpec) -> np.ndarray:
    """Coverage 0-1 (1 = ink) -> picture in the ink and paper colors."""
    ink, paper = color.ends()
    m = np.clip(mask, 0.0, 1.0)[..., None].astype(np.float32)
    return (paper * (1 - m) + ink * m).astype(np.float32)


def emphasize(img: np.ndarray, amount: float) -> np.ndarray:
    """Line emphasis: unsharp mask (+) or blur (−); amount in −1..1."""
    if abs(amount) < 1e-6:
        return img
    soft = cv2.GaussianBlur(img, (0, 0), 1.2)
    if amount > 0:
        return np.clip(img + (img - soft) * (2.5 * amount), 0, 1).astype(np.float32)
    return (img + (soft - img) * min(1.0, -amount)).astype(np.float32)


def working_size(p: dict, h: int, w: int) -> tuple[int, int]:
    if p.get("by_columns"):
        cols = max(1, min(w, int(p["columns"])))
        return max(1, round(h * cols / w)), cols
    s = max(1.0, float(p.get("scale", 1.0)))
    return max(1, round(h / s)), max(1, round(w / s))


def apply_ranges(work: np.ndarray, color: ColorSpec, p: dict) -> np.ndarray:
    """Color ranges (By brightness matching): stretch the tone so that color i
    of the ramp covers the i-th part of 0-100 % set by the `ranges` cut points.
    An empty list (or one that doesn't fit the palette) changes nothing."""
    cuts = p.get("ranges") or []
    n = color.size
    if (color.kind != "ramp" or p.get("match") != "brightness" or p.get("color_mode") != "color"
            or p.get("source") == "gradient" or n < 2 or len(cuts) != n - 1):
        return work
    natural = [100.0 * (i - 0.5) / (n - 1) for i in range(1, n)]
    if all(abs(a - b) < 0.011 for a, b in zip(sorted(cuts), natural)):
        return work               # the default split: nothing to change
    src = np.array([0.0, *sorted(cuts), 100.0], np.float32) / 100.0
    dst = np.array([0.0, *natural, 100.0], np.float32) / 100.0
    t = np.interp(tone(work), src, dst).astype(np.float32)
    return np.repeat(t[..., None], 3, axis=2)


def run_dither(img: np.ndarray, p: dict, ctx, core, *, bias_in_core: bool = False,
               resize_back=cv2.INTER_NEAREST) -> np.ndarray:
    """Grayscale, color resolution, line emphasis, threshold bias and working size
    around `core`. Unless `bias_in_core`, the threshold bias shifts the input.
    `core` also gets p["_work_scale"] (working size / render size)."""
    src = img
    if p["color_mode"] == "grayscale":
        src = np.repeat(tone(img)[..., None], 3, axis=2)
    color = resolve_color(p, src, ctx)
    h, w = img.shape[:2]
    sh, sw = working_size(p, h, w)
    work = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_AREA) if (sh, sw) != (h, w) else src
    work = emphasize(np.ascontiguousarray(work, dtype=np.float32),
                     p.get("line_emphasis", 0) / 100.0)
    work = apply_ranges(work, color, p)
    if not bias_in_core and p.get("threshold_bias"):
        work = work + np.float32(p["threshold_bias"] / 255.0)
    # "_work_scale": working size / render size, to turn pixel sizes into work pixels
    p = {**p, "_work_scale": sw / w}
    out = core(np.ascontiguousarray(work, dtype=np.float32), color, p, ctx)
    if out.shape[:2] != (h, w):
        out = cv2.resize(out, (w, h), interpolation=resize_back)
    return np.ascontiguousarray(np.clip(out, 0, 1), dtype=np.float32)


def preview_colors(p: dict, img: np.ndarray | None, seed: int = 1) -> list[str]:
    """Swatches the Color group resolves to (for the UI). `img` may be a small
    thumbnail; without one, image-sourced palettes are empty."""
    from engine.color.palettes import to_hex
    from engine.core.context import RenderContext
    if p["color_mode"] == "grayscale":
        return [p["dark"], p["light"]]
    if p["color_limit"] == "bit_depth":
        return []
    if p["source"] == "image" and img is None:
        return []
    ctx = RenderContext(scale=1.0, seed=seed, node_id="preview", full_size=(1, 1))
    src = img if img is not None else np.zeros((1, 1, 3), np.float32)
    return to_hex(to_array(palette_colors(p, src, ctx)))


def refresh_color_choices() -> None:
    """Re-read the palette and gradient libraries (after the user saved one) and
    update every library Palette / Gradient picker (dither methods and color
    effects alike)."""
    from engine.color import gradients, palettes
    from engine.core.registry import all_effects
    palettes.reload()
    gradients.reload()
    for spec in all_effects():
        for param in spec.params:
            lib = getattr(param, "library", None)
            if not lib:
                continue
            kind, target = lib
            build = palette_choice if kind == "palette" else gradient_choice
            fresh = build(param.default, target=target, name=param.name)
            param.options, param.labels, param.fills = fresh.options, fresh.labels, fresh.fills
