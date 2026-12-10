import numpy as np
import pytest

import engine
from engine.color import extract_palette, get_palette, list_palettes, palette_ids
from engine.color.extract import kmeans, median_cut, wu
from engine.color.palettes import to_array
from engine.color.quantize import nearest_index, sort_by_lightness
from engine.color.space import oklab_to_srgb, srgb_to_oklab
from engine.core.contract import sample_image


def four_blocks():
    img = np.zeros((40, 40, 3), np.float32)
    img[:20, :20] = [1, 0, 0]
    img[:20, 20:] = [0, 1, 0]
    img[20:, :20] = [0, 0, 1]
    img[20:, 20:] = [1, 1, 0]
    return img


def test_library_has_our_palettes():
    ids = palette_ids()
    assert len(ids) >= 16
    for p in list_palettes():
        assert len(p["colors"]) >= 2 and p["name"]
    assert get_palette("bw") == ["#000000", "#ffffff"]


def test_oklab_roundtrip_and_white():
    rgb = np.random.default_rng(1).random((100, 3)).astype(np.float32)
    assert np.allclose(oklab_to_srgb(srgb_to_oklab(rgb)), rgb, atol=1e-4)
    L, a, b = srgb_to_oklab(np.array([1, 1, 1], np.float32))
    assert L == pytest.approx(1.0, abs=1e-3) and abs(a) < 1e-3 and abs(b) < 1e-3


@pytest.mark.parametrize("fn", [median_cut, wu, lambda px, n: kmeans(px, n, seed=3)])
def test_extractors_find_four_blocks(fn):
    px = four_blocks().reshape(-1, 3)
    cols = fn(px, 4)
    assert len(cols) == 4
    expected = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0]], np.float32)
    for e in expected:
        assert np.abs(cols - e).sum(1).min() < 0.05


def test_always_include_and_locked_colors():
    img = four_blocks()
    pal = extract_palette(img, 6, "median_cut", include=("bw",), locked=["#123456"])
    assert pal[0] == "#123456" and "#000000" in pal and "#ffffff" in pal
    assert len(pal) <= 6
    again = extract_palette(img * 0.5, 6, "wu", include=("bw",), locked=["#123456"])
    assert "#123456" in again  # survives re-extraction from a changed image


def test_kmeans_is_seeded():
    px = sample_image().reshape(-1, 3).astype(np.float32) / 255
    assert np.array_equal(kmeans(px, 6, seed=1), kmeans(px, 6, seed=1))


def test_flat_image_still_gives_two_colors():
    flat = np.full((10, 10, 3), 0.3, np.float32)
    assert len(extract_palette(flat, 8)) >= 2


def test_sort_by_lightness_and_nearest():
    pal = to_array(["#ffffff", "#000000", "#808080"])
    assert np.array_equal(sort_by_lightness(pal)[0], [0, 0, 0])
    img = np.array([[[0.1, 0.1, 0.1], [0.9, 0.9, 0.9]]], np.float32)
    assert nearest_index(img, pal, "rgb").tolist() == [[1, 0]]
    assert nearest_index(img, pal, "oklab").tolist() == [[1, 0]]


def test_palette_from_this_image_matches_between_preview_and_full_res():
    from engine.core.image import resize
    src = sample_image(256, 384)
    s = {"seed": 2, "stack": [{"effect": "dither.floyd_steinberg", "params": {
        "color_mode": "color", "source": "image", "count": 6}}]}
    full = engine.render(src, s)
    half = engine.render(resize(src, 0.5), s, scale=0.5)
    cf = {tuple(c) for c in np.unique(full.reshape(-1, 3), axis=0)}
    ch = {tuple(c) for c in np.unique(half.reshape(-1, 3), axis=0)}
    assert len(cf) <= 6 and len(ch) <= 6
    # same extracted palette (allow tiny rounding differences)
    for c in ch:
        assert min(np.abs(np.array(c, int) - np.array(f, int)).max() for f in cf) <= 6


def test_pinned_color_still_gives_the_full_count():
    img = sample_image().astype(np.float32) / 255
    first = extract_palette(img, 6)
    for c in first:
        out = extract_palette(img, 6, locked=[c])
        assert len(out) == 6 and out[0] == c and len(set(out)) == 6
