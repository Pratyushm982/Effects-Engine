"""Phase 8: Halftone channel modes (CMYK with black generation, RGB, Mono),
Dot Grid and Square Halftone."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import engine
from engine.core.contract import sample_image
from engine.dither.print_dots import cmyk

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def colors_of(img):
    return {tuple(c) for c in np.unique(img.reshape(-1, img.shape[2])[:, :3], axis=0)}


def chart(h=240, w=360):
    """Smooth color test chart: red across, green down, blue the other way."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    y, x = y / h, x / w
    c = np.stack([x, y, 1 - 0.5 * (x + y)], -1)
    return (np.clip(c, 0, 1) * 255).astype(np.uint8)


def recombined_error(out, src, cell):
    """Mean color error after averaging the dots (blur about one cell)."""
    a = cv2.GaussianBlur(out[..., :3].astype(np.float32), (0, 0), cell)
    b = cv2.GaussianBlur(src.astype(np.float32), (0, 0), cell)
    m = int(cell) + 2                                  # skip the blurred border
    return float(np.abs(a - b)[m:-m, m:-m].mean())


# -- Halftone -------------------------------------------------------------------------
def test_mono_coverage_of_a_25_percent_patch():
    """A 25% tint (75% gray) gets 25% ink coverage with round dots."""
    img = np.full((256, 256, 3), 191, np.uint8)
    out = engine.render(img, settings("dither.halftone", shape="round", frequency=40,
                                      softness=0, jitter=0))
    assert abs((out[..., 0] < 128).mean() - 0.25) <= 0.03


@pytest.mark.parametrize("gcr", [0.0, 0.5, 1.0])
def test_black_generation_keeps_the_color(gcr):
    rgb = np.random.default_rng(1).random((64, 64, 3)).astype(np.float32)
    ink = cmyk(rgb, gcr)
    for i, ch in enumerate("cmy"):
        assert np.allclose((1 - ink[ch]) * (1 - ink["k"]), rgb[..., i], atol=1e-5)
    if gcr == 0:
        assert (ink["k"] == 0).all()
    if gcr == 1:   # full black generation: one of the color inks is always empty
        assert np.allclose(np.minimum(np.minimum(ink["c"], ink["m"]), ink["y"]), 0, atol=1e-5)


@pytest.mark.parametrize("gcr", [0, 50, 100])
def test_cmyk_recombines_to_the_source(gcr):
    src = chart()
    out = engine.render(src, settings("dither.halftone", color_mode="color", channels="cmyk",
                                      inks="pure", gcr=gcr, influence=0, frequency=60,
                                      jitter=0))
    assert recombined_error(out, src, 360 / 60) < 12


def test_rgb_channels_recombine_to_the_source():
    src = chart()
    out = engine.render(src, settings("dither.halftone", color_mode="color", channels="rgb",
                                      influence=0, frequency=60, jitter=0))
    assert recombined_error(out, src, 360 / 60) < 12


def test_gcr_changes_the_print():
    src = chart()
    a = engine.render(src, settings("dither.halftone", color_mode="color", gcr=0, influence=0))
    b = engine.render(src, settings("dither.halftone", color_mode="color", gcr=100, influence=0))
    assert (a != b).any()


def test_mono_channel_uses_two_colors():
    out = engine.render(sample_image(), settings(
        "dither.halftone", color_mode="color", channels="mono", softness=0, palette="custom",
        source="palette", colors=["#102030", "#e0d0c0", "#ff0000"]))
    assert colors_of(out) <= {(0x10, 0x20, 0x30), (0xe0, 0xd0, 0xc0)}


def test_p8_cmyk_settings_file():
    s = json.loads((DATA / "p8_cmyk.json").read_text())
    out = engine.render(sample_image(), s)
    assert len(colors_of(out)) > 8


# -- Square Halftone --------------------------------------------------------------------------
def test_p8_square_duotone_settings_file():
    """images (5).jpg look: two colors, square dots on a straight grid."""
    s = json.loads((DATA / "p8_square_duotone.json").read_text())
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    out = engine.render(img, s)
    assert colors_of(out) == {(0x1e, 0x33, 0x11), (0xb8, 0xd6, 0x3a)}
    ink = out[..., 0] < 100
    cell = s["stack"][1]["params"]["cell"]
    h, w = (ink.shape[0] // cell) * cell, (ink.shape[1] // cell) * cell
    cells = ink[:h, :w].reshape(h // cell, cell, w // cell, cell).transpose(0, 2, 1, 3)
    # every cell holds one square of ink (or one square hole in the ink)
    assert all(_square(m) or _square(~m) for m in cells.reshape(-1, cell, cell))


def _square(m):
    rows, cols = m.any(1), m.any(0)
    return (m == np.outer(rows, cols)).all() and rows.sum() == cols.sum()


@pytest.mark.parametrize("layout", ["checker", "grid"])
def test_square_halftone_tracks_tone(layout):
    for v, want in ((64, 0.75), (128, 0.5), (191, 0.25)):
        out = engine.render(np.full((128, 128, 3), v, np.uint8),
                            settings("dither.square_halftone", layout=layout, cell=8))
        assert abs((out[..., 0] < 128).mean() - want) <= 0.07, (layout, v)


def test_square_halftone_checker_is_a_checkerboard_at_mid_gray():
    out = engine.render(np.full((64, 64, 3), 128, np.uint8),
                        settings("dither.square_halftone", cell=8))
    ink = (out[..., 0] < 128)[::8, ::8]
    assert (ink != np.roll(ink, 1, 0)).all() and (ink != np.roll(ink, 1, 1)).all()


# -- Dot Grid ------------------------------------------------------------------------------
def test_dot_grid_size_follows_tone():
    dim = engine.render(np.full((96, 96, 3), 60, np.uint8), settings("dither.dot_grid"))
    bright = engine.render(np.full((96, 96, 3), 220, np.uint8), settings("dither.dot_grid"))
    assert (bright[..., 0] > 127).mean() > (dim[..., 0] > 127).mean() > 0


def test_dot_grid_brightness_mode_keeps_dot_size():
    dim = engine.render(np.full((96, 96, 3), 100, np.uint8),
                        settings("dither.dot_grid", mode="brightness", softness=0))
    bright = engine.render(np.full((96, 96, 3), 230, np.uint8),
                           settings("dither.dot_grid", mode="brightness", softness=0))
    assert ((dim[..., 0] > 0).mean() == pytest.approx((bright[..., 0] > 0).mean()))
    assert dim[..., 0].max() < bright[..., 0].max()


def _dots_in_row(out, cell):
    row = out[int(cell // 2), :, 0] > 200          # dot centres only, not soft edges
    return int((np.diff(row.astype(int)) == 1).sum() + row[0])


def test_dot_grid_cell_is_in_image_pixels():
    full = engine.render(np.full((240, 240, 3), 255, np.uint8), settings("dither.dot_grid",
                                                                         cell=8))
    half = engine.render(np.full((120, 120, 3), 255, np.uint8), settings("dither.dot_grid",
                                                                         cell=8), scale=0.5)
    assert _dots_in_row(full, 8) == 30
    assert _dots_in_row(half, 4) == 30


def test_dot_grid_color_dots_use_the_palette():
    pal = ["#0b0d1a", "#2a6df4", "#9fd3ff"]
    out = engine.render(sample_image(), settings("dither.dot_grid", color_mode="color",
                                                 source="palette", palette="custom",
                                                 colors=pal))
    assert colors_of(out) <= {tuple(int(h[i:i + 2], 16) for i in (1, 3, 5)) for h in pal}


@pytest.mark.parametrize("shape,corners_inked", [("square", True), ("diamond", False)])
def test_dot_shapes_stay_upright_on_a_rotated_screen(shape, corners_inked):
    """A diamond on the usual 45° screen is a diamond, not a square (and the
    other way round): shapes are drawn upright in the picture."""
    from engine.dither.print_dots import screen_layer
    cell = 40.0
    m = screen_layer(np.full((200, 200), 0.45, np.float32), cell, 45, shape)
    # the dot nearest the middle, and its bounding box
    _, labels, stats, cents = cv2.connectedComponentsWithStats((m > 0.5).astype(np.uint8))
    k = int(np.argmin(((cents[1:] - [100, 100]) ** 2).sum(1))) + 1
    x, y, w, h = stats[k, :4]
    box = labels[y:y + h, x:x + w] == k
    corner = box[0, 0] or box[0, -1] or box[-1, 0] or box[-1, -1]
    # an upright square fills its bounding box's corners; a diamond doesn't
    assert bool(corner) is corners_inked
    assert abs(int(w) - int(h)) <= 2

