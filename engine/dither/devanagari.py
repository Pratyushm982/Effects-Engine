"""Devanagari Art: the picture redrawn with shaped Hindi syllables (D51).

Tone mode picks letters by how much ink they carry; Text mode repeats a typed
phrase in reading order and shows the tone through fading and colour. Cells,
tiling and colouring are shared with ASCII Art (`text.py`).
"""
from __future__ import annotations

import numpy as np

from engine.core import Bool, Choice, Int, Text, effect
from engine.text import indic

from .common import COLOR_PARAMS, bias_param, pct, run_dither, tone
from .text import _cells, _compose, _tile

_TONE = {"render": ["tone"]}
_TEXT = {"render": ["text"]}


def _letters(p) -> list[str]:
    """The tone mode's syllables, before ordering (space and fillers added)."""
    s = p["letter_set"]
    if s == "barakhadi":
        items = indic.barakhadi(p["base_letter"])
    elif s == "custom":
        items = indic.syllables(p["custom_letters"]) or ["क"]
    else:
        items = indic.LETTER_SETS[s]
    extra = indic.FILLERS if p["fillers"] else []
    return list(dict.fromkeys([" ", *extra, *items]))


def _joined(items, cw, ch, weight, join: bool) -> np.ndarray:
    """Syllable masks; with `join`, letters that have a headline carry it across
    the whole cell, so neighbouring letters connect."""
    masks = indic.syllable_masks(tuple(items), cw, ch, weight)
    if not join:
        return masks
    y0, y1, prof = indic.headline(cw, ch, weight)
    out = np.array(masks)                                    # cached masks are read-only
    for i in np.flatnonzero(indic.has_headline(masks, y0, y1)):
        out[i, y0:y1 + 1] = np.maximum(out[i, y0:y1 + 1], prof[:, None])
    return out


@effect(id="dither.devanagari", label="Devanagari Art", category="ASCII / text",
        stage="dither", order=2, time_budget_s=1.0,
        summary="Hindi letters and syllables, by tone or as a phrase")
class DevanagariArt:
    """The picture redrawn with properly formed Hindi syllables (क, कि, क्ष, हिं…).
    Tone picks denser letters for darker parts; Text repeats a word or phrase in
    reading order and lets the tone fade it. Uses the Nirmala UI font that comes
    with Windows."""

    params = [
        Choice("script", ["devanagari"], "devanagari", label="Script",
               labels={"devanagari": "Devanagari (Hindi)"}),
        Choice("render", ["tone", "text"], "tone", label="Render mode",
               labels={"tone": "Tone", "text": "Text"}),
        Choice("letter_set", list(indic.LETTER_SETS), "consonants", label="Letter set",
               labels=indic.LETTER_SET_LABELS, show_if=_TONE),
        Choice("base_letter", indic.CONSONANTS, "क", label="Base letter",
               labels={c: c for c in indic.CONSONANTS}, show_if={"letter_set": ["barakhadi"]}),
        Text("custom_letters", "क ख ग घ", label="Letters", picker=indic.PICKER,
             show_if={"letter_set": ["custom"]},
             help="Hindi letters or syllables; their order does not matter (they are "
                  "sorted by ink)."),
        Text("phrase", "नमस्ते", label="Phrase", picker=indic.PICKER, show_if=_TEXT,
             help="Repeated across the picture in reading order."),
        Choice("spacing", ["even", "ink"], "even", label="Spacing",
               labels={"even": "Even", "ink": "By ink"}, show_if=_TONE,
               help="Even gives every letter an equal share of the tones; By ink "
                    "follows how much ink each letter really has."),
        Bool("fillers", True, label="Light fillers", show_if=_TONE,
             help="Adds sparse marks (ं ॰ ।) for the lightest tones."),
        Bool("keep_spaces", True, label="Keep word spaces", show_if=_TEXT),
        pct("fade", 100, "Fade by tone", show_if=_TEXT,
            help="How much the letters fade where the picture needs little ink."),
        pct("hide", 10, "Hide light areas", show_if=_TEXT,
            help="Letters disappear where the picture needs less ink than this."),
        Bool("join_headlines", True, label="Join headlines",
             help="Carries the top line (शिरोरेखा) on through neighbouring letters, "
                  "so rows read like words."),
        Choice("weight", ["regular", "semilight", "bold"], "regular", label="Font weight",
               labels={"regular": "Regular", "semilight": "Light", "bold": "Bold"}),
        pct("cell_width", 75, "Cell width", lo=60, hi=140,
            help="Cell width as a share of its height."),
        Choice("background", ["light", "dark"], "dark", label="Background",
               labels={"light": "Light", "dark": "Dark"}),
        Int("fill", -100, 100, 0, label="Character fill",
            help="Use denser (+) or lighter (−) letters for the same tone."),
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
        ch = 16 * s
        cw = max(4, int(round(ch * p["cell_width"] / 100.0)))
        small, rows, cols = _cells(work, ch, cw)
        t = tone(small)
        dark_bg = p["background"] == "dark"
        density = t if dark_bg else 1.0 - t                 # how much ink a cell needs
        density = np.clip(density + p["fill"] / 200.0, 0, 1).astype(np.float32)
        weight = p["weight"]

        strength = None
        if p["render"] == "text":
            items = indic.syllables(p["phrase"], keep_spaces=p["keep_spaces"]) or ["क"]
            masks = _joined(items, cw, ch, weight, p["join_headlines"])
            idx = (np.arange(rows * cols) % len(items)).reshape(rows, cols)
            fade = p["fade"] / 100.0
            strength = 1.0 - fade * (1.0 - density)
            strength = np.where(density < p["hide"] / 100.0, 0.0, strength).astype(np.float32)
        else:
            items = _letters(p)
            masks = _joined(items, cw, ch, weight, p["join_headlines"])
            cov = masks.mean((1, 2))                         # ink after joining, so the order holds
            order = np.argsort(cov, kind="stable")
            n = len(items)
            if p["spacing"] == "even":
                k = np.clip((density * n).astype(int), 0, n - 1)
            else:
                cov_s = (cov[order] - cov.min()) / max(1e-6, cov.max() - cov.min())
                k = np.clip(np.searchsorted(cov_s, density), 0, n - 1)
            idx = order[k]

        mask = _tile(masks, idx)
        if strength is not None:
            mask = mask * np.repeat(np.repeat(strength, ch, 0), cw, 1)
        cell_bg = None
        if p["cell_style"] == "band":
            ink, paper = color.ends()
            if dark_bg:
                ink, paper = paper, ink
            band = np.floor(density * 4) / 4 * 0.35
            cell_bg = (paper * (1 - band[..., None]) + ink * band[..., None]).astype(np.float32)
        return _compose(mask, small, color, p, ch, cw, h, w, cell_bg)
