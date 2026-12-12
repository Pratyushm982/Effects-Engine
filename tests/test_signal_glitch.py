"""Phase 11: CRT, VHS, JPEG glitch, slice glitch and pixel sort."""
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import engine
from engine.core.contract import sample_image
from engine.core.registry import get_effect
from engine.effects.glitch import corrupt, jpeg_glitch, scan_range

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def render(img, effect, seed=1, **params):
    return engine.render(img, settings(effect, seed, **params))[..., :3].astype(np.int32)


CASES = [("signal.crt", {}), ("signal.crt", {"mask": "shadow"}), ("signal.crt", {"mask": "slot"}),
         ("signal.vhs", {}), ("glitch.jpeg", {}), ("glitch.jpeg", {"mode": "blocks"}),
         ("glitch.slice", {}), ("glitch.slice", {"direction": "vertical"}),
         ("glitch.pixel_sort", {}), ("glitch.pixel_sort", {"interval": "random"})]


# -- seeds ----------------------------------------------------------------------------------
@pytest.mark.parametrize("effect,params", CASES)
def test_same_seed_same_output(effect, params):
    img = sample_image()
    assert (render(img, effect, 5, **params) == render(img, effect, 5, **params)).all()


@pytest.mark.parametrize("effect,params", [("signal.vhs", {}), ("glitch.jpeg", {}),
                                           ("glitch.slice", {}),
                                           ("glitch.pixel_sort", {"interval": "random"})])
def test_seed_and_variation_reroll(effect, params):
    img = sample_image(192, 256)
    a = render(img, effect, 1, **params)
    assert (a != render(img, effect, 2, **params)).any()
    assert (a != render(img, effect, 1, variation=9, **params)).any()


# -- JPEG glitch ----------------------------------------------------------------------------
def test_jpeg_glitch_never_raises_across_200_seeds():
    img = sample_image(64, 96).astype(np.float32) / 255.0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        out = jpeg_glitch(img, quality=int(rng.integers(1, 96)), count=int(rng.integers(0, 200)),
                          rng=rng, damage_rows=int(rng.integers(0, 5)))
        assert out.shape == img.shape and out.dtype == np.float32
        assert np.isfinite(out).all()


def test_jpeg_glitch_effect_never_raises_across_seeds():
    img = sample_image(64, 96)
    for seed in range(40):
        out = engine.render(img, settings("glitch.jpeg", seed, corruptions=200, damage_rows=0))
        assert out.shape == img.shape


def test_corruption_stays_in_the_scan_data_and_writes_no_markers():
    img = (sample_image(128, 128)).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 30])
    data = enc.tobytes()
    start, end = scan_range(data)
    bad = corrupt(data, np.random.default_rng(0), 300)
    diff = [i for i in range(len(data)) if data[i] != bad[i]]
    assert diff and min(diff) >= start and max(diff) < end
    assert all(bad[i] != 0xFF for i in diff)
    assert bad[:start] == data[:start] and bad[end:] == data[end:]


def test_jpeg_glitch_damages_the_picture():
    img = sample_image(256, 256)
    clean = render(img, "glitch.jpeg", corruptions=0, quality=60)
    bad = render(img, "glitch.jpeg", corruptions=40, quality=60)
    assert np.abs(clean - img).mean() < 6
    assert np.abs(bad - clean).mean() > 2


def test_damage_spread_contains_the_damage():
    """With restart markers the damage stays in bands; without, it runs on."""
    img = sample_image(256, 256)
    clean = render(img, "glitch.jpeg", corruptions=0)
    banded = render(img, "glitch.jpeg", corruptions=3, damage_rows=1)
    spread = render(img, "glitch.jpeg", corruptions=3, damage_rows=0)
    rows_hit = lambda out: (np.abs(out - clean).mean(axis=(1, 2)) > 3).mean()
    assert rows_hit(banded) < rows_hit(spread)


def test_block_codec_flattens_blocks():
    img = sample_image(128, 128)
    out = render(img, "glitch.jpeg", mode="blocks", quality=1, block="8", chroma=8)
    blocks = out.reshape(16, 8, 16, 8, 3).astype(float)
    within = blocks.std(axis=(1, 3)).mean()
    assert within < 0.35 * img.astype(float).reshape(16, 8, 16, 8, 3).std(axis=(1, 3)).mean() + 3
    gentle = render(img, "glitch.jpeg", mode="blocks", quality=95, chroma=1)
    assert np.abs(gentle - img).mean() < 3


# -- Slice glitch ---------------------------------------------------------------------------
def test_slice_rows_are_rolled_not_changed():
    img = sample_image()
    out = render(img, "glitch.slice", amount=100, split=0)
    for y in range(img.shape[0]):
        row = img[y].astype(np.int32)
        assert any((np.roll(row, d, axis=0) == out[y]).all() for d in range(img.shape[1]))


def test_slice_amount_zero_changes_nothing():
    img = sample_image()
    assert (render(img, "glitch.slice", amount=0) == img).all()
    assert (render(img, "glitch.slice", amount=100, shift=0, split=0) == img).all()


def test_slice_split_pulls_red_and_blue_apart():
    img = sample_image()
    out = render(img, "glitch.slice", amount=100, shift=0, split=5)
    assert (out[..., 0] == np.roll(img[..., 0], 5, axis=1)).all()
    assert (out[..., 2] == np.roll(img[..., 2], -5, axis=1)).all()
    assert (out[..., 1] == img[..., 1]).all()


def test_vertical_slices_move_columns():
    img = sample_image()
    out = render(img, "glitch.slice", direction="vertical", amount=100, split=0)
    for x in range(0, img.shape[1], 7):
        col = img[:, x].astype(np.int32)
        assert any((np.roll(col, d, axis=0) == out[:, x]).all() for d in range(img.shape[0]))


# -- Pixel sort ------------------------------------------------------------------------------
def _luma(a):
    return a[..., 0] * 0.2126 + a[..., 1] * 0.7152 + a[..., 2] * 0.0722


def test_pixel_sort_keeps_every_pixel_of_a_row():
    img = sample_image()
    out = render(img, "glitch.pixel_sort", interval="whole")
    for y in range(0, img.shape[0], 5):
        a = np.sort(img[y].astype(np.int32).view([("", np.int32)] * 3).ravel())
        b = np.sort(out[y].view([("", np.int32)] * 3).ravel())
        assert (a == b).all()


@pytest.mark.parametrize("direction,axis,sign", [("right", 1, 1), ("left", 1, -1),
                                                 ("down", 0, 1), ("up", 0, -1)])
def test_whole_line_sort_runs_in_the_direction(direction, axis, sign):
    out = render(sample_image(), "glitch.pixel_sort", interval="whole", direction=direction)
    d = np.diff(_luma(out.astype(np.float32)), axis=axis) * sign
    assert (d >= -1.0).all()                       # increases along the direction


def test_threshold_leaves_out_of_range_pixels_alone():
    img = sample_image()
    out = render(img, "glitch.pixel_sort", low=30, high=70)
    lum = _luma(img.astype(np.float32) / 255.0)
    outside = (lum < 0.29) | (lum > 0.71)
    assert (out[outside] == img[outside]).all()
    assert (out != img).any()
    inv = render(img, "glitch.pixel_sort", low=30, high=70, invert=True)
    inside = (lum > 0.31) & (lum < 0.69)
    assert (inv[inside] == img[inside]).all()


def test_sort_by_hue_and_saturation():
    img = sample_image()
    for key in ("hue", "saturation"):
        out = render(img, "glitch.pixel_sort", interval="whole", key=key)
        hsv = cv2.cvtColor(out.astype(np.float32) / 255.0, cv2.COLOR_RGB2HSV)
        v = hsv[..., 0] / 360.0 if key == "hue" else hsv[..., 1]
        assert (np.diff(v, axis=1) >= -0.02).mean() > 0.97, key


def test_reverse_flips_the_order():
    out = render(sample_image(), "glitch.pixel_sort", interval="whole", reverse=True)
    assert (np.diff(_luma(out.astype(np.float32)), axis=1) <= 1.0).all()


def test_pixel_sort_full_size_under_2_seconds():
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    assert img.shape[:2] == (1442, 1920)
    for params in ({}, {"interval": "whole"}, {"interval": "random", "direction": "down"}):
        s = settings("glitch.pixel_sort", **params)
        engine.render(img, s)                      # warm-up (JIT)
        t0 = time.perf_counter()
        engine.render(img, s)
        dt = time.perf_counter() - t0
        assert dt < 2.0, (params, dt)


# -- CRT ------------------------------------------------------------------------------------
OFF = dict(line_darkness=0, mask="none", bloom=0, curvature=0, vignette=0, brightness=0)


def test_crt_with_everything_off_is_the_identity():
    img = sample_image()
    assert np.abs(render(img, "signal.crt", **OFF) - img).max() <= 1


def test_scanlines_repeat_every_line_spacing():
    img = np.full((96, 96, 3), 160, np.uint8)
    out = render(img, "signal.crt", **{**OFF, "line_darkness": 80, "line_spacing": 6})
    rows = out[:, 48, 1].astype(float)
    assert np.abs(rows[:-6] - rows[6:]).max() <= 1
    assert rows.max() - rows.min() > 60


@pytest.mark.parametrize("mask", ["aperture", "shadow", "slot"])
def test_phosphor_mask_keeps_gray_brightness_and_splits_channels(mask):
    img = np.full((96, 96, 3), 128, np.uint8)
    out = render(img, "signal.crt", **{**OFF, "mask": mask, "mask_strength": 60,
                                       "mask_size": 6})
    assert abs(out.mean() - 128) < 6
    assert (out[..., 0] != out[..., 1]).mean() > 0.5


def test_curvature_blacks_out_the_corners():
    img = np.full((120, 160, 3), 200, np.uint8)
    out = render(img, "signal.crt", **{**OFF, "curvature": 60})
    assert out[0, 0].max() == 0 and out[60, 80].min() == 200


def test_crt_bloom_glows_around_bright_parts():
    img = np.zeros((96, 96, 3), np.uint8)
    img[44:52, 44:52] = 255
    out = render(img, "signal.crt", **{**OFF, "bloom": 100, "bloom_radius": 6})
    assert out[40, 48].mean() > 10


def test_tiny_patterns_fade_instead_of_aliasing():
    """A 1-px mask at half scale would alias; it fades toward plain gray."""
    img = np.full((96, 96, 3), 128, np.uint8)
    half = engine.render(img, settings("signal.crt", **{**OFF, "mask": "aperture",
                                                        "mask_size": 2, "mask_strength": 100}),
                         scale=0.5)
    assert half[..., :3].astype(int).std() < 4


# -- VHS ------------------------------------------------------------------------------------
VHS_OFF = dict(color_bleed=0, color_shift=0, softness=0, saturation=100, jitter=0, wobble=0,
               tracking=0, noise=0)


def test_vhs_with_everything_off_is_the_identity():
    img = sample_image()
    assert np.abs(render(img, "signal.vhs", **VHS_OFF) - img).max() <= 1


def test_color_bleed_smears_sideways_only():
    img = np.full((64, 64, 3), 128, np.uint8)
    img[:, 30:34] = (255, 0, 0)
    img[30:34, :] = (0, 0, 255)
    out = render(img, "signal.vhs", **{**VHS_OFF, "color_bleed": 20})
    red_left = out[10, 20, 0] - out[10, 20, 2]           # red smeared to the left
    blue_up = out[20, 10, 2] - out[20, 10, 0]            # blue not smeared upward
    assert red_left > 15 and blue_up < 5


def test_tracking_band_sits_at_its_position():
    img = np.full((200, 120, 3), 100, np.uint8)
    out = render(img, "signal.vhs", **{**VHS_OFF, "tracking": 100, "tracking_pos": 75,
                                       "tracking_height": 10})
    noise = np.abs(out - 100).mean(axis=(1, 2))
    assert noise[142:158].mean() > 5 * (noise[:100].mean() + 0.1)


def test_row_jitter_shifts_rows_sideways():
    img = sample_image()
    out = render(img, "signal.vhs", **{**VHS_OFF, "jitter": 6})
    assert (out != img).any()
    # rows move sideways, so each row still holds its own colors (mean kept)
    assert np.abs(out.mean(axis=1) - img.mean(axis=1)).mean() < 6


# -- the stack ------------------------------------------------------------------------------
def test_p11_vhs_glitch_stack():
    s = json.loads((DATA / "p11_vhs_glitch.json").read_text())
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    a = engine.render(img, s)
    assert a.shape == img.shape
    assert (a == engine.render(img, s)).all()       # seeded
    assert a[0, 0, :3].max() < 10                   # curved tube: black corners


def test_categories():
    assert {get_effect(i).category for i in ("signal.crt", "signal.vhs")} == {"Signal"}
    assert {get_effect(i).category for i in ("glitch.jpeg", "glitch.slice",
                                             "glitch.pixel_sort")} == {"Glitch"}
