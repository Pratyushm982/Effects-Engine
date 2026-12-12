"""Phase 9: Gradient Map, Duotone / Tritone, Palette Map, Posterize and
Chromatic Aberration."""
import json
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.color.space import oklab_to_srgb, srgb_to_oklab
from engine.core.contract import sample_image
from engine.core.registry import get_effect
from engine.effects.gradient_map import tone_in

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
BW = [[0, "#000000"], [1, "#ffffff"]]


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def colors_of(img):
    return {tuple(c) for c in np.unique(img.reshape(-1, img.shape[2])[:, :3], axis=0)}


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def gray_ramp(h=8):
    v = np.linspace(0, 255, 256).round().astype(np.uint8)
    return np.repeat(np.repeat(v[None, :, None], h, 0), 3, 2)


# -- Gradient Map -------------------------------------------------------------------------
@pytest.mark.parametrize("space", ["oklab", "linear", "srgb"])
def test_black_to_white_gradient_is_the_identity(space):
    ramp = gray_ramp()
    out = engine.render(ramp, settings("color.gradient_map", gradient="custom", stops=BW,
                                       space=space))
    assert np.abs(out[..., :3].astype(int) - ramp).max() <= 2


def test_oklab_tone_is_oklab_lightness():
    img = sample_image().astype(np.float32) / 255.0
    ref = np.clip(srgb_to_oklab(img)[..., 0], 0, 1)
    assert np.abs(tone_in(img, "oklab") - ref).max() < 1e-4


def test_stop_positions_are_zero_to_one():
    """A stop at 0.5 colors the middle tone (the legacy effect used 0-10)."""
    mid = oklab_to_srgb(np.array([0.5, 0.0, 0.0], np.float32))     # Oklab L = 0.5 gray
    img = np.full((8, 8, 3), np.round(mid * 255).astype(np.uint8))
    stops = [[0, "#000000"], [0.5, "#ff0000"], [1, "#ffffff"]]
    out = engine.render(img, settings("color.gradient_map", gradient="custom", stops=stops))
    assert np.abs(out[0, 0, :3].astype(int) - (255, 0, 0)).max() <= 3


def test_any_number_of_stops():
    stops = [[i / 9, c] for i, c in enumerate(
        ["#000000", "#ff0000", "#00ff00", "#0000ff", "#ffff00", "#00ffff", "#ff00ff",
         "#808080", "#ff8000", "#ffffff"])]
    out = engine.render(gray_ramp(), settings("color.gradient_map", gradient="custom",
                                              stops=stops, space="srgb"))
    for i, c in enumerate(stops):
        x = int(round(i / 9 * 255))
        assert np.abs(out[0, x, :3].astype(int) - rgb(c[1])).max() <= 12, c


def test_reverse_flips_the_gradient():
    img = sample_image()
    a = engine.render(img, settings("color.gradient_map", reverse=True))
    stops = engine.reverse_gradient(get_effect("color.gradient_map").defaults()["stops"])
    b =engine.render(img, settings("color.gradient_map", gradient="custom", stops=stops))
    assert np.abs(a.astype(int) - b.astype(int)).max() <= 2


def test_library_gradient_fills_the_stops():
    spec = get_effect("color.gradient_map")
    choice = spec.param_map["gradient"]
    assert len(choice.options) >= 25 and choice.fills["thermal"]["stops"]


def test_saved_gradient_shows_up_in_the_gradient_map_picker():
    gid = engine.save_gradient("Phase nine test", [[0, "#112233"], [1, "#ddeeff"]])
    choice = get_effect("color.gradient_map").param_map["gradient"]
    assert gid in choice.options
    assert choice.fills[gid]["stops"][0][1] == "#112233"


# -- Duotone / Tritone ------------------------------------------------------------------
def test_duotone_is_a_two_stop_gradient_map():
    img = sample_image()
    a = engine.render(img, settings("color.duotone", shadows="#102040", highlights="#ffd0a0"))
    b = engine.render(img, settings("color.gradient_map", gradient="custom",
                                    stops=[[0, "#102040"], [1, "#ffd0a0"]]))
    assert (a == b).all()


def test_tritone_midtones_color_sits_at_the_balance_point():
    mid = oklab_to_srgb(np.array([0.3, 0.0, 0.0], np.float32))
    img = np.full((8, 8, 3), np.round(mid * 255).astype(np.uint8))
    out = engine.render(img, settings("color.duotone", tones="tri", midtones="#00ff00",
                                      balance=30))
    assert np.abs(out[0, 0, :3].astype(int) - (0, 255, 0)).max() <= 8   # 8-bit input rounding


def test_duotone_balance_moves_the_colors():
    img = sample_image()
    a = engine.render(img, settings("color.duotone", balance=20))
    b = engine.render(img, settings("color.duotone", balance=80))
    assert a[..., :3].mean() > b[..., :3].mean()   # low balance: highlights get more room


# -- Palette Map ------------------------------------------------------------------------
PAL = ["#ffffff", "#000000", "#ff0000", "#0000ff"]   # deliberately not dark -> light


@pytest.mark.parametrize("order", ["brightness", "palette", "nearest"])
def test_palette_map_uses_only_palette_colors(order):
    out = engine.render(sample_image(), settings("color.palette_map", palette="custom",
                                                 colors=PAL, order=order))
    assert colors_of(out) <= {rgb(c) for c in PAL}


def test_palette_map_by_brightness_is_a_flat_ramp():
    out = engine.render(gray_ramp(), settings("color.palette_map", palette="custom",
                                              colors=PAL, order="brightness"))
    row = [tuple(c) for c in out[0, :, :3]]
    # dark -> light: black, blue, red, white, in four even bands
    assert [row[i] for i in (10, 80, 170, 250)] == [(0, 0, 0), (0, 0, 255), (255, 0, 0),
                                                     (255, 255, 255)]


def test_palette_map_palette_order_is_the_legacy_band_order():
    """Port of Solid Palette Map+: color 1 takes the darkest band, and so on."""
    out = engine.render(gray_ramp(), settings("color.palette_map", palette="custom",
                                              colors=PAL, order="palette"))
    bands = (np.arange(256) * 4 // 256)
    want = np.array([rgb(PAL[b]) for b in bands])
    assert (out[0, :, :3] == want).all()


def test_palette_map_nearest_keeps_hues():
    img = np.zeros((4, 4, 3), np.uint8)
    img[:2] = (230, 30, 20)      # red-ish
    img[2:] = (20, 30, 200)      # blue-ish
    out = engine.render(img, settings("color.palette_map", palette="custom", colors=PAL,
                                      order="nearest"))
    assert tuple(out[0, 0, :3]) == (255, 0, 0) and tuple(out[3, 0, :3]) == (0, 0, 255)


# -- Posterize --------------------------------------------------------------------------
@pytest.mark.parametrize("levels", [2, 4, 7])
def test_posterize_channels_has_n_steps(levels):
    out = engine.render(sample_image(), settings("color.posterize", levels=levels))
    for c in range(3):
        assert len(np.unique(out[..., c])) <= levels


def test_posterize_lightness_keeps_hue_and_steps_lightness():
    img = sample_image()
    out = engine.render(img, settings("color.posterize", mode="lightness", levels=4))
    lab = srgb_to_oklab(out[..., :3].astype(np.float32) / 255.0)
    src = srgb_to_oklab(img[..., :3].astype(np.float32) / 255.0)
    steps = np.array([0, 1 / 3, 2 / 3, 1.0])
    inside = (out[..., :3] > 2).all(-1) & (out[..., :3] < 253).all(-1)   # not clipped
    near = np.abs(lab[..., 0][..., None] - steps).min(-1)
    assert np.median(near[inside]) < 0.01
    assert np.abs(lab[..., 1:] - src[..., 1:])[inside].mean() < 0.02


# -- Chromatic Aberration -----------------------------------------------------------------
@pytest.mark.parametrize("mode", ["linear", "radial"])
def test_chroma_offset_zero_is_the_identity(mode):
    img = sample_image()
    out = engine.render(img, settings("color.chromatic_aberration", mode=mode, offset=0))
    assert (out == img).all()


def test_linear_split_moves_red_and_blue_opposite_ways():
    img = sample_image()
    out = engine.render(img, settings("color.chromatic_aberration", offset=5, angle=0))
    assert (out[:, 5:, 0] == img[:, :-5, 0]).all()        # red moved right
    assert (out[:, :-5, 2] == img[:, 5:, 2]).all()        # blue moved left
    assert (out[..., 1] == img[..., 1]).all()             # green stays


def test_linear_split_angle_90_moves_up():
    img = sample_image()
    out = engine.render(img, settings("color.chromatic_aberration", offset=3, angle=90))
    assert (out[:-3, :, 0] == img[3:, :, 0]).all()


def test_red_cyan_split_moves_green_and_blue_together():
    img = sample_image()
    out = engine.render(img, settings("color.chromatic_aberration", split="red_cyan",
                                      offset=4))
    assert (out[:, :-4, 1] == img[:, 4:, 1]).all() and (out[:, :-4, 2] == img[:, 4:, 2]).all()


def test_radial_split_is_clean_at_the_centre_and_grows_outward():
    img = sample_image(201, 201)
    out = engine.render(img, settings("color.chromatic_aberration", mode="radial", offset=12,
                                      falloff=1.0))
    diff = np.abs(out[..., 0].astype(int) - img[..., 0])
    assert diff[95:106, 95:106].mean() < diff[:30, :30].mean()
    assert (out[..., 1] == img[..., 1]).all()


# -- the stack ------------------------------------------------------------------------------
def test_p9_neon_partial_stack_renders():
    """p7_ridgeline + gradient map + chroma: the first half of the images (1).jpg look."""
    s = json.loads((DATA / "p9_neon_partial.json").read_text())
    out = engine.render(engine.load_image(ROOT / "tests" / "data" / "sample.jpg"), s)
    px = out[..., :3].reshape(-1, 3).astype(int)
    assert (px.max(1) < 8).mean() > 0.5                   # mostly black background
    assert len(colors_of(out)) > 20                       # colored lines with RGB fringes


def test_color_effects_are_in_the_color_category():
    ids = ["color.gradient_map", "color.duotone", "color.palette_map", "color.posterize",
           "color.chromatic_aberration"]
    assert [get_effect(i).category for i in ids] == ["Color"] * 5
    assert all(get_effect(i).stage == "effect" for i in ids)
