"""Every dither method outside error diffusion and noise (Ordered, Pattern, Halftone,
Lines, Drawing, Text, Glitch dither) plus the threshold-map helpers they share."""
import json
import re
import time
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.core.contract import sample_image
from engine.core.registry import all_effects
from engine.dither.noise import KNUTH_CLASSES, blue_noise
from engine.dither.ordered import bayer, cluster_dot
from engine.dither.patterns import PATTERNS, pattern_map

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
SPECS = {s.id: s for s in all_effects() if s.stage == "dither" and s.category not in ("Error diffusion",
                                                                        "Noise & space-filling")}
OTHER = list(SPECS)
# methods that by nature draw more than ink and paper (shades, glyph or shape edges,
# fixed machine palettes or overprinted inks)
MULTI_TONE = {"dither.handheld", "dither.attribute_cells", "dither.posterize", "dither.halftone",
              "dither.dot_grid",
              "dither.riso", "dither.pop_art", "dither.ascii", "dither.devanagari"}
OWN_COLORS = {"dither.attribute_cells", "dither.riso", "dither.pop_art", "dither.ascii", "dither.devanagari"}
# flat gray in, about the same share of light pixels out
TONE_TRUE = ["dither.bayer", "dither.pattern", "dither.square_halftone", "dither.handheld", "dither.tile_pattern", "dither.halftone",
             "dither.clustered_dot", "dither.coarse_dots", "dither.turing", "dither.line_screen",
             "dither.streaks", "dither.wavy_lines", "dither.diagonal_streak", "dither.rings",
             "dither.spiral", "dither.sunburst", "dither.waveform"]


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def colors_of(img):
    return {tuple(c) for c in np.unique(img.reshape(-1, img.shape[2])[:, :3], axis=0)}


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def test_bayer_and_cluster_matrices_are_permutations():
    def ranks(m):
        return sorted(np.argsort(np.argsort(m.ravel())).tolist())

    for n in (2, 4, 8, 16):
        assert bayer(n).shape == (n, n) and len(np.unique(bayer(n))) == n * n
    for n in (4, 8):
        assert cluster_dot(n).shape == (n, n) and len(np.unique(cluster_dot(n))) == n * n
    assert ranks(bayer(4)) == list(range(16))
    assert sorted(KNUTH_CLASSES.ravel().tolist()) == list(range(64))


def test_bayer8_gradient_columns_are_monotonic():
    w = 256
    grad = np.tile(np.linspace(0, 255, w).round().astype(np.uint8)[None, :, None], (64, 1, 3))
    out = engine.render(grad, settings("dither.bayer", matrix="8"))
    cols = (out[..., 0] > 127).mean(0)
    # average over 8-px blocks (one Bayer period) so the pattern itself doesn't count
    blocks = cols.reshape(-1, 8).mean(1)
    assert np.all(np.diff(blocks) >= -0.02)
    assert blocks[0] < 0.05 and blocks[-1] > 0.95


def test_no_python_pixel_loops_in_ordered_and_patterns():
    pat = re.compile(r"for\s+\w+\s+in\s+(range|np\.ndindex)\(|\.item\(|while\s+\w+\s*<\s*[hw]\b")
    for f in ("engine/dither/ordered.py", "engine/dither/patterns.py", "engine/dither/_threshold.py"):
        src = (ROOT / f).read_text(encoding="utf-8")
        assert not pat.search(src), f"{f} has a Python-level loop"


def test_blue_noise_texture_is_blue():
    tex = blue_noise()
    assert tex.shape == (64, 64) and len(np.unique(tex)) == 64 * 64
    spec = np.abs(np.fft.fft2(tex - tex.mean())) ** 2
    white = np.abs(np.fft.fft2(np.random.default_rng(0).random((64, 64)) - 0.5)) ** 2
    low = (slice(0, 6), slice(0, 6))
    assert spec[low].sum() / spec.sum() < 0.25 * white[low].sum() / white.sum()


@pytest.mark.parametrize("name", list(PATTERNS))
def test_pattern_maps_tile_and_cover_evenly(name):
    m = pattern_map(name, 8)
    assert m.ndim == 2 and m.min() >= 0.0 and m.max() <= 1.0
    if name != "stipple":
        assert abs((m < 0.5).mean() - 0.5) <= 0.05


def test_method_catalog():
    assert len(SPECS) == 38
    cats = {}
    for s in SPECS.values():
        cats.setdefault(s.category, []).append(s.id)
    assert {k: len(v) for k, v in cats.items()} == {
        "Ordered & threshold": 5, "Pattern": 3, "Halftone": 9, "Lines & modulation": 9,
        "Drawing": 5, "ASCII / text": 2,
        "Glitch dither": 5}
    assert len([s for s in all_effects() if s.stage == "dither"]) == 64


@pytest.mark.parametrize("effect", sorted(set(OTHER) - MULTI_TONE))
def test_ink_and_paper_only(effect):
    out = engine.render(sample_image(), settings(effect, dark="#1b1f3b", light="#f6c9a8"))
    assert colors_of(out) <= {(0x1b, 0x1f, 0x3b), (0xf6, 0xc9, 0xa8)}


@pytest.mark.parametrize("effect", sorted(set(OTHER) - OWN_COLORS))
def test_custom_palette_only_uses_its_colors(effect):
    pal = ["#1d2340", "#2f5d4a", "#d6394f", "#f2a7c3"]
    out = engine.render(sample_image(), settings(effect, color_mode="color", source="palette",
                                                 palette="custom", colors=pal))
    assert colors_of(out) <= {rgb(h) for h in pal}


@pytest.mark.parametrize("effect", TONE_TRUE)
def test_mid_gray_keeps_its_tone(effect):
    out = engine.render(np.full((128, 128, 3), 128, np.uint8), settings(effect))
    assert abs((out[..., 0] > 127).mean() - 0.5) <= 0.06, effect


@pytest.mark.parametrize("effect", TONE_TRUE + ["dither.crosshatch", "dither.threshold",
                                                "dither.posterize", "dither.ascii",
                                                "dither.shapes", "dither.wave_lines",
                                                "dither.block_shift", "dither.artifact_blocks",
                                                "dither.tape_wobble", "dither.threshold_noise",
                                                "dither.radial_threshold"])
def test_darker_input_gives_darker_output(effect):
    dark = engine.render(np.full((96, 96, 3), 60, np.uint8), settings(effect)).mean()
    light = engine.render(np.full((96, 96, 3), 190, np.uint8), settings(effect)).mean()
    assert dark < light


@pytest.mark.parametrize("effect", ["dither.line_screen", "dither.streaks", "dither.ridgeline",
                                    "dither.waveform", "dither.wave_lines",
                                    "dither.block_shift"])
def test_horizontal_and_vertical_differ(effect):
    opts = [o["value"] for o in next(p for p in engine.get_effect(effect).schema()["params"]
                                     if p["name"] == "direction")["options"]]
    assert {"horizontal", "vertical"} <= set(opts)
    a = engine.render(sample_image(), settings(effect, direction="horizontal"))
    b = engine.render(sample_image(), settings(effect, direction="vertical"))
    assert not np.array_equal(a, b)


def halves(lo, hi, h=120, w=160):
    img = np.full((h, w, 3), lo, np.uint8)
    img[:, w // 2:] = hi
    return img


def test_ridgeline_lines_follow_brightness():
    def column_pair(height):
        out = engine.render(halves(20, 235), settings("dither.ridgeline", smoothing=0,
                                                      spacing=20, height=height))
        lines = out[..., 0] > 127                   # dark background, light lines
        return lines[:, 20], lines[:, 140]
    left, right = column_pair(0)
    assert left.any() and np.array_equal(left, right)      # flat lines without modulation
    left, right = column_pair(50)
    assert left.any() and right.any() and not np.array_equal(left, right)


def test_waveform_packs_stripes_in_shadows():
    out = engine.render(halves(30, 225), settings("dither.waveform", direction="vertical"))
    row = out[60, :, 0] > 127
    flips = lambda r: int(np.count_nonzero(r[1:] != r[:-1]))  # noqa: E731
    assert flips(row[5:75]) > flips(row[85:155])


def test_ascii_custom_characters_render():
    a = engine.render(sample_image(), settings("dither.ascii", charset="custom", custom_chars="@."))
    b = engine.render(sample_image(), settings("dither.ascii"))
    assert not np.array_equal(a, b)


def test_p4_bayer_palette_settings_file():
    from engine.color.palettes import get_palette
    s = json.loads((DATA / "p4_bayer_palette.json").read_text())
    out = engine.render(sample_image(), s)
    assert colors_of(out) <= {rgb(h) for h in get_palette("retro16")}


@pytest.mark.parametrize("effect", OTHER)
def test_renders_test_jpg_within_budget(effect):
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    s = settings(effect)
    engine.render(sample_image(), s)  # JIT / table warm-up
    best = min(_timed(img, s) for _ in range(2))
    assert best < max(1.5, SPECS[effect].time_budget_s), f"{effect} took {best:.2f} s"


def _timed(img, s):
    t = time.perf_counter()
    engine.render(img, s)
    return time.perf_counter() - t


@pytest.mark.parametrize("name", list(PATTERNS))
def test_pattern_method_renders_each_pattern(name):
    out = engine.render(sample_image(), settings("dither.pattern", pattern=name))
    assert colors_of(out) <= {(0, 0, 0), (255, 255, 255)}


@pytest.mark.parametrize("effect", ["dither.bayer", "dither.clustered_dot", "dither.pattern"])
def test_pattern_strength_and_edge_modulation(effect):
    src = sample_image()
    base = engine.render(src, settings(effect))
    flat = engine.render(src, settings(effect, strength=0))
    assert not np.array_equal(base, flat)
    gray = np.full((32, 32, 3), 100, np.uint8)
    assert len(colors_of(engine.render(gray, settings(effect, strength=0)))) == 1   # no pattern
    edges = engine.render(src, settings(effect, edge_modulation=100))
    assert not np.array_equal(base, edges)
