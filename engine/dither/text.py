"""Text family: ASCII Art (tone, outline or braille dots).

Glyphs are rasterised once per size with Pillow from a Windows font (Consolas;
Pillow's built-in font as a fallback) and cached as masks, so a render is array indexing, not text drawing.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from engine.color.quantize import nearest_index
from engine.core import Choice, Int, Text, effect

from .common import COLOR_PARAMS, bias_param, pct, run_dither, tone

CHARSETS = {
    "classic": " .:-=+*#%@",
    "minimal": " .:#@",
    "dense": " .'`^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$",
    "blocks": " ░▒▓█",
    "bars": " ▁▂▃▄▅▆▇█",
    "binary": " 01",
    "hex": " 0123456789ABCDEF",
    "geometry": " .:-=+*◆●■",
    "custom": "",
}
CHARSET_LABELS = {"classic": "Classic", "minimal": "Minimal", "dense": "Dense",
                  "blocks": "Shade blocks", "bars": "Bars", "binary": "Binary",
                  "hex": "Hex", "geometry": "Geometry", "custom": "Custom"}
OUTLINE_CHARS = {0: "-", 1: "\\", 2: "|", 3: "/"}


def _font(name: str, size: int):
    try:
        return ImageFont.truetype(name, size)
    except OSError:
        return ImageFont.load_default()


FALLBACK_FONTS = ("seguisym.ttf", "Nirmala.ttc")   # symbols, then Indic scripts
_UNASSIGNED = "͸"   # no font has it, so it draws as the font's missing-glyph box


def _draw(c: str, font, cw: int, ch: int) -> np.ndarray:
    im = Image.new("L", (cw * 2, ch * 2), 0)
    d = ImageDraw.Draw(im)
    box = d.textbbox((0, 0), c, font=font)
    gw, gh = box[2] - box[0], box[3] - box[1]
    d.text(((cw * 2 - gw) / 2 - box[0], (ch * 2 - gh) / 2 - box[1]), c, font=font, fill=255)
    a = np.asarray(im, np.float32) / 255.0
    return a[ch // 2: ch // 2 + ch, cw // 2: cw // 2 + cw]


@lru_cache(maxsize=32)
def glyph_masks(chars: str, cw: int, ch: int) -> np.ndarray:
    """(N, ch, cw) float32 coverage masks of `chars` in a monospace font.
    A character Consolas lacks (it would draw as the missing-glyph box, the
    same for every such character) comes from Segoe UI Symbol or Nirmala UI.
    Single characters are not shaped: Hindi syllables belong in Devanagari Art."""
    size = max(4, int(ch * 0.95))
    font = _font("consola.ttf", size)
    box = _draw(_UNASSIGNED, font, cw, ch)
    out = np.zeros((len(chars), ch, cw), np.float32)
    for i, c in enumerate(chars):
        out[i] = _draw(c, font, cw, ch)
        if c.strip() and np.array_equal(out[i], box):
            for name in FALLBACK_FONTS:
                try:
                    alt = ImageFont.truetype(name, size)
                except OSError:
                    continue
                m = _draw(c, alt, cw, ch)
                if not np.array_equal(m, _draw(_UNASSIGNED, alt, cw, ch)):
                    out[i] = m
                    break
    return out


def _tile(masks: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Place mask idx[r, c] in every cell -> (rows*ch, cols*cw)."""
    r, c = idx.shape
    _, ch, cw = masks.shape
    return masks[idx].transpose(0, 2, 1, 3).reshape(r * ch, c * cw)


def _cells(work, ch, cw):
    h, w = work.shape[:2]
    rows, cols = max(1, h // ch), max(1, w // cw)
    small = cv2.resize(work, (cols, rows), interpolation=cv2.INTER_AREA)
    return small, rows, cols


def _compose(mask, small, color, p, ch, cw, h, w, cell_bg=None):
    """Glyph mask over paper; glyphs in ink (Grayscale) or the cell's color."""
    ink, paper = color.ends()
    if p.get("background", "light") == "dark":
        ink, paper = paper, ink
    rows, cols = small.shape[:2]
    if p["color_mode"] == "color":
        col = small if color.kind == "levels" else \
            color.palette[nearest_index(small, color.palette, color.metric)]
        if color.kind == "levels":
            n = color.levels.reshape(1, 1, 3) - 1.0
            col = np.round(np.clip(col, 0, 1) * n) / n
        fg = np.repeat(np.repeat(col, ch, 0), cw, 1)
    else:
        fg = np.broadcast_to(ink, (rows * ch, cols * cw, 3))
    bg = np.empty((rows * ch, cols * cw, 3), np.float32)
    bg[:] = paper
    if cell_bg is not None:
        bg = np.repeat(np.repeat(cell_bg, ch, 0), cw, 1)
    m = mask[..., None]
    out = bg * (1 - m) + fg * m
    full = np.empty((h, w, 3), np.float32)
    full[:] = paper
    full[:out.shape[0], :out.shape[1]] = out[:h, :w]
    return full


@effect(id="dither.ascii", label="ASCII Art", category="ASCII / text", stage="dither", order=1,
        summary="Text characters, outlines or braille dots", time_budget_s=1.0)
class AsciiArt:
    """The picture redrawn with characters: by tone (denser glyphs in shadows),
    by edges (line characters that follow outlines) or as braille dots."""

    params = [
        Choice("render", ["tone", "outline", "braille"], "tone", label="Render mode",
               labels={"tone": "Tone", "outline": "Outline", "braille": "Braille"}),
        Choice("charset", list(CHARSETS), "classic", label="Character set",
               labels=CHARSET_LABELS, show_if={"render": ["tone"]}),
        Text("custom_chars", " .oO@", label="Characters", show_if={"charset": ["custom"]},
             help="Light to dark. For Hindi words and syllables use Devanagari Art."),
        Choice("background", ["light", "dark"], "dark", label="Background",
               labels={"light": "Light", "dark": "Dark"}),
        pct("edges", 0, "Edge detection", show_if={"render": ["tone"]},
            help="Draws line characters along strong edges on top of the tone."),
        Int("fill", -100, 100, 0, label="Character fill",
            help="Use denser (+) or lighter (−) characters for the same tone."),
        Choice("cell_style", ["none", "band"], "none", label="Cell style",
               labels={"none": "None", "band": "Tone band"},
               help="Tone band fills each cell's background with a darker shade."),
        bias_param(),
        Int("size", 1, 15, 1, unit="×", label="Character size"),
        *COLOR_PARAMS]

    def apply(self, img, p, ctx):
        return run_dither(img, dict(p, scale=1.0), ctx, self._core)

    @staticmethod
    def _core(work, color, p, ctx):
        h, w = work.shape[:2]
        s = int(p["size"])
        if p["render"] == "braille":
            return AsciiArt._braille(work, color, p, s)
        cw, ch = 6 * s, 10 * s
        small, rows, cols = _cells(work, ch, cw)
        t = tone(small)
        dark_bg = p["background"] == "dark"
        density = t if dark_bg else 1.0 - t     # how much ink a cell needs
        density = np.clip(density + p["fill"] / 200.0, 0, 1)
        if p["render"] == "outline":
            chars = " " + "".join(OUTLINE_CHARS.values())
            masks = glyph_masks(chars, cw, ch)
            idx = AsciiArt._edge_idx(work, rows, cols, keep=0.2)
        else:
            chars = CHARSETS[p["charset"]] if p["charset"] != "custom" else (p["custom_chars"] or " #")
            masks = glyph_masks(chars, cw, ch)
            cov = masks.mean((1, 2))
            order = np.argsort(cov, kind="stable")
            cov_s = (cov[order] - cov.min()) / max(1e-6, cov.max() - cov.min())
            k = np.clip(np.searchsorted(cov_s, density), 0, len(chars) - 1)
            idx = order[k]
            if p["edges"]:
                emask = glyph_masks(" " + "".join(OUTLINE_CHARS.values()), cw, ch)
                e = AsciiArt._edge_idx(work, rows, cols, keep=p["edges"] / 300.0)
                mask = np.maximum(_tile(masks, idx), _tile(emask, e))
                return _compose(mask, small, color, p, ch, cw, h, w)
        cell_bg = None
        if p["cell_style"] == "band":
            ink, paper = color.ends()
            if dark_bg:
                ink, paper = paper, ink
            band = np.floor(density * 4) / 4 * 0.35
            cell_bg = (paper * (1 - band[..., None]) + ink * band[..., None]).astype(np.float32)
        return _compose(_tile(masks, idx), small, color, p, ch, cw, h, w, cell_bg)

    @staticmethod
    def _edge_idx(work, rows, cols, keep):
        """Outline character index per cell (0 = none) for the strongest `keep`
        share of cells."""
        t = cv2.GaussianBlur(tone(work), (0, 0), 1.0)
        gx = cv2.Sobel(t, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(t, cv2.CV_32F, 0, 1, ksize=3)
        mag = cv2.resize(np.hypot(gx, gy), (cols, rows), interpolation=cv2.INTER_AREA)
        sgx = cv2.resize(gx, (cols, rows), interpolation=cv2.INTER_AREA)
        sgy = cv2.resize(gy, (cols, rows), interpolation=cv2.INTER_AREA)
        ang = (np.degrees(np.arctan2(sgy, sgx)) + 90.0) % 180.0   # edge direction
        bucket = (np.round(ang / 45.0).astype(int) % 4)
        strong = mag > max(1e-3, float(np.percentile(mag, 100 * (1 - keep))))
        return np.where(strong, bucket + 1, 0)

    @staticmethod
    def _braille(work, color, p, s):
        """2×4 dots per character cell, each dot on where that sub-area is dark
        (ordered threshold so mid tones get partial cells)."""
        h, w = work.shape[:2]
        dot = 2 * s
        cw, ch = 2 * dot + s, 4 * dot
        small, rows, cols = _cells(work, ch, cw)
        sub = cv2.resize(work, (cols * 2, rows * 4), interpolation=cv2.INTER_AREA)
        t = tone(sub)
        dark_bg = p["background"] == "dark"
        need = t if dark_bg else 1.0 - t
        thr = np.tile(np.array([[0.1, 0.6], [0.85, 0.35], [0.3, 0.95], [0.7, 0.2]]), (rows, cols))
        on = (np.clip(need + p["fill"] / 200.0, 0, 1) > thr).astype(np.float32)
        yy, xx = np.mgrid[0:dot, 0:dot] + 0.5
        disc = ((yy - dot / 2) ** 2 + (xx - dot / 2) ** 2 <= (dot * 0.42) ** 2).astype(np.float32)
        big = np.kron(on, disc)                               # rows*4*dot, cols*2*dot
        mask = np.zeros((rows * ch, cols * cw), np.float32)
        for c in range(cols):
            mask[:, c * cw: c * cw + 2 * dot] = big[:, c * 2 * dot:(c + 1) * 2 * dot]
        return _compose(mask, small, color, p, ch, cw, h, w)
