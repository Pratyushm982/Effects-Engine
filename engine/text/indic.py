"""Devanagari text for text art: syllable splitting, letter sets, shaping and
glyph masks (D51).

A cell of Devanagari text art holds one *syllable* (akshara), not one code point:
कि is क + ि and क्ष is क + ् + ष, and they only look right when shaped
together. Shaping uses HarfBuzz (uharfbuzz) with the Nirmala UI font that ships
with Windows 10 and 11, and HarfBuzz's own rasterizer draws the outlines. Masks
are cached per (syllables, cell size, weight), so a render is array indexing.
"""
from __future__ import annotations

import os
import re
import threading
from functools import lru_cache

import cv2
import numpy as np

# --- syllable splitting -----------------------------------------------------

_C = "[\u0915-\u0939\u0958-\u095F\u0978-\u097F]"            # consonants
_N = "\u093C"                                                # nukta
_H = "\u094D"                                                # virama (halant)
_J = "[\u200C\u200D]"                                        # ZWNJ / ZWJ
_M = "[\u093A\u093B\u093E-\u094C\u094E\u094F\u0955-\u0957\u0962\u0963]"  # vowel signs
_S = "[\u0900-\u0903\u0951-\u0954]"                          # candrabindu, anusvara, visarga, accents
_V = "[\u0904-\u0914\u0960\u0961\u0972-\u0977]"              # vowel letters

_SYLLABLE = re.compile(
    rf"{_C}{_N}?(?:{_H}{_J}?{_C}{_N}?)*(?:{_H}{_J}?)?{_M}*{_S}*"   # consonant cluster
    rf"|{_V}{_N}?{_M}*{_S}*"                                       # vowel letter
    rf"|\s+"                                                       # a run of spaces
    rf"|.", re.S)                                                  # anything else, one by one


def syllables(text: str, keep_spaces: bool = False) -> list[str]:
    """Split text into orthographic syllables (हिंदी -> हिं, दी). A run of
    whitespace becomes one " " when `keep_spaces`, otherwise it is dropped."""
    out = []
    for m in _SYLLABLE.finditer(text or ""):
        s = m.group(0)
        if s.isspace():
            if keep_spaces and out and out[-1] != " ":
                out.append(" ")
            continue
        out.append(s)
    if out and out[-1] == " ":
        out.pop()
    return out


# --- letter sets --------------------------------------------------------------

VOWELS = "अ आ इ ई उ ऊ ऋ ए ऐ ओ औ अं अः".split()
CONSONANTS = ("क ख ग घ ङ च छ ज झ ञ ट ठ ड ढ ण त थ द ध न "
              "प फ ब भ म य र ल व श ष स ह").split()
MATRAS = ["", "ा", "ि", "ी", "ु", "ू", "े", "ै", "ो", "ौ", "ं", "ः"]  # barakhadi order
CONJUNCTS = ("क्ष त्र ज्ञ श्र द्ध द्व प्र क्र ग्र ब्र स्त स्व स्थ न्द न्त "
             "ह्म ट्ट द्य त्त च्च ल्ल श्व ष्ट क्त").split()
NUMERALS = "० १ २ ३ ४ ५ ६ ७ ८ ९".split()
FILLERS = ["ं", "॰", "।"]          # sparse marks for the lightest tones

LETTER_SETS = {
    "consonants": CONSONANTS,
    "vowels": VOWELS,
    "barakhadi": None,              # built from the base letter
    "conjuncts": CONJUNCTS,
    "numerals": NUMERALS,
    "full": list(dict.fromkeys(VOWELS + CONSONANTS + CONJUNCTS + NUMERALS)),
    "custom": None,
}
LETTER_SET_LABELS = {"consonants": "Consonants (व्यंजन)", "vowels": "Vowels (स्वर)",
                     "barakhadi": "Barakhadi (क का कि…)", "conjuncts": "Conjuncts (क्ष त्र ज्ञ…)",
                     "numerals": "Numerals (० १ २…)", "full": "Full", "custom": "Custom"}


def barakhadi(base: str) -> list[str]:
    """The matra forms of one consonant: क का कि की कु कू के कै को कौ कं कः."""
    return [base + m for m in MATRAS]


# Groups for the character picker next to Devanagari text fields (label, items).
PICKER = [
    ["Vowels", VOWELS[:11]],
    ["Consonants", CONSONANTS],
    ["Matras", ["ा", "ि", "ी", "ु", "ू", "ृ", "े", "ै", "ो", "ौ", "्"]],
    ["Signs", ["ं", "ँ", "ः", "़", "।", "॥", "ॐ", " "]],
    ["Numerals", NUMERALS],
    ["Conjuncts", CONJUNCTS[:12]],
]


# --- font and shaping -------------------------------------------------------

WEIGHTS = {"regular": 0, "bold": 1, "semilight": 2}   # face index in Nirmala.ttc
FONT_FILE = "Nirmala.ttc"
_SS = 4                                               # supersampling for clean edges
_lock = threading.Lock()


class FontMissingError(RuntimeError):
    pass


def font_path() -> str:
    for d in (os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
              os.path.join(os.environ.get("LOCALAPPDATA", ""), "Microsoft", "Windows", "Fonts")):
        p = os.path.join(d, FONT_FILE)
        if os.path.isfile(p):
            return p
    raise FontMissingError("Devanagari Art needs the Nirmala UI font (Nirmala.ttc), which "
                           "comes with Windows 10 and 11; it was not found in the Fonts folder.")


@lru_cache(maxsize=1)
def _blob():
    import uharfbuzz as hb
    with open(font_path(), "rb") as f:
        return hb.Blob(f.read())


@lru_cache(maxsize=4)
def _font(weight: str):
    import uharfbuzz as hb
    face = hb.Face(_blob(), WEIGHTS.get(weight, 0))
    return hb.Font(face)


def _shape(font, text: str):
    """Glyphs of one syllable: [(glyph id, x, y)] in font units, and the ink box
    (left, bottom, right, top) in font units (None if nothing is inked)."""
    import uharfbuzz as hb
    buf = hb.Buffer()
    buf.add_str(text)
    buf.direction, buf.script, buf.language = "ltr", "Deva", "hi"
    buf.flags = hb.BufferFlags.DO_NOT_INSERT_DOTTED_CIRCLE
    hb.shape(font, buf, {})
    glyphs, x = [], 0
    l = b = float("inf")
    r = t = float("-inf")
    for info, pos in zip(buf.glyph_infos, buf.glyph_positions):
        gx, gy = x + pos.x_offset, pos.y_offset
        glyphs.append((info.codepoint, gx, gy))
        e = font.get_glyph_extents(info.codepoint)
        if e is not None and e.width and e.height:
            x0, x1 = gx + e.x_bearing, gx + e.x_bearing + e.width
            y1, y0 = gy + e.y_bearing, gy + e.y_bearing + e.height   # height is negative
            l, r, b, t = min(l, x0, x1), max(r, x0, x1), min(b, y0, y1), max(t, y0, y1)
        x += pos.x_advance
    return glyphs, (None if l == float("inf") else (l, b, r, t))


# Syllables that reach highest / lowest: they fix one shared frame per font, so
# every cell has the same baseline and headline row.
_TALL = ["ईं", "किं", "र्कि", "ॐ", "ऊँ", "ठिँ"]
_DEEP = ["कृ", "ट्र", "कु", "कू", "ह्न", "ढ्ढ", "द्ध"]


@lru_cache(maxsize=4)
def _frame(weight: str) -> tuple[float, float]:
    font = _font(weight)
    tops = [_shape(font, s)[1][3] for s in _TALL]
    bots = [_shape(font, s)[1][1] for s in _DEEP]
    top, bot = max(tops), min(bots)
    pad = (top - bot) * 0.03
    return bot - pad, top + pad


def _raster(font, text: str, cw: int, ch: int, frame) -> np.ndarray:
    """One syllable drawn into a (ch*SS, cw*SS) uint8 canvas: the shared frame
    fills the height, the ink is centred and squeezed sideways if too wide."""
    import uharfbuzz as hb
    W, H = cw * _SS, ch * _SS
    canvas = np.zeros((H, W), np.uint8)
    glyphs, box = _shape(font, text)
    if box is None:
        return canvas
    fb, ft = frame
    k = H / (ft - fb)
    l, b, r, t = box
    sy = 1.0
    if t > ft or b < fb:                                   # taller than the frame: shrink
        sy = min(1.0, (ft - fb) / (t - b))
    ink_w = (r - l) * k * sy
    sx = sy * min(1.0, (W * 0.92) / max(1e-6, ink_w))      # squeeze wide syllables
    x_off = (W - (r - l) * k * sx) / 2
    if sy < 1.0:
        y_off, base = (H - (t - b) * k * sy) / 2, b       # centred in the cell
    else:
        y_off, base = 0.0, fb
    rd = hb.RasterDraw()
    for gid, gx, gy in glyphs:
        rd.transform = (k * sx, 0.0, 0.0, k * sy, x_off + k * sx * (gx - l), y_off + k * sy * (gy - base))
        rd.draw_glyph(font, gid)
    img = rd.render()
    if img is None:
        return canvas
    e = img.extents
    if not e.width or not e.height:
        return canvas
    a = np.frombuffer(img.buffer, np.uint8).reshape(e.height, e.stride)[:, :e.width][::-1]
    top_row = H - (e.y_origin + e.height)                  # buffer rows run bottom-up
    r0, c0 = max(0, top_row), max(0, e.x_origin)
    r1, c1 = min(H, top_row + e.height), min(W, e.x_origin + e.width)
    if r1 > r0 and c1 > c0:
        canvas[r0:r1, c0:c1] = np.maximum(
            canvas[r0:r1, c0:c1], a[r0 - top_row:r1 - top_row, c0 - e.x_origin:c1 - e.x_origin])
    return canvas


@lru_cache(maxsize=48)
def syllable_masks(items: tuple, cw: int, ch: int, weight: str = "regular") -> np.ndarray:
    """(N, ch, cw) float32 coverage masks, one per syllable (" " = empty)."""
    font, frame = _font(weight), _frame(weight)
    out = np.zeros((len(items), ch, cw), np.float32)
    with _lock:                                            # one HarfBuzz font object per weight
        for i, s in enumerate(items):
            if s.strip():
                big = _raster(font, s, cw, ch, frame)
                out[i] = cv2.resize(big, (cw, ch), interpolation=cv2.INTER_AREA) / 255.0
    out.setflags(write=False)
    return out


@lru_cache(maxsize=16)
def headline(cw: int, ch: int, weight: str = "regular") -> tuple[int, int, np.ndarray]:
    """The shirorekha (headline) rows (y0, y1 inclusive) in a cell, taken from क,
    and its strength per row."""
    m = syllable_masks(("क",), cw, ch, weight)[0]
    cols = m.max(0) > 0.3
    rows = m[:, cols].mean(1) if cols.any() else m.mean(1)
    upper = rows[: max(1, ch // 2)]
    peak = int(np.argmax(upper))
    lim = 0.5 * upper[peak]
    y0 = y1 = peak
    while y0 > 0 and upper[y0 - 1] >= lim:
        y0 -= 1
    while y1 + 1 < len(upper) and upper[y1 + 1] >= lim:
        y1 += 1
    return y0, y1, np.clip(rows[y0:y1 + 1] / max(1e-6, upper[peak]), 0, 1).astype(np.float32)


def has_headline(masks: np.ndarray, y0: int, y1: int) -> np.ndarray:
    """Which masks carry a headline: ink across most of their width in the
    headline rows."""
    n, ch, cw = masks.shape
    out = np.zeros(n, bool)
    for i in range(n):
        cols = masks[i].max(0) > 0.3
        w = int(cols.sum())
        if w < cw * 0.35:
            continue
        band = masks[i, y0:y1 + 1][:, cols].max(0)
        out[i] = (band > 0.4).mean() > 0.7
    return out
