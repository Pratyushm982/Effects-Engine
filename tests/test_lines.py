"""Phase 7: Wave Scanlines (port of the legacy wave styles), Displaced Contour
and the Glitch dither family."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import engine
from engine.color.gradients import get_gradient, sample_n
from engine.core.contract import sample_image
from engine.dither.lines import wave_field

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
GLITCH = ["dither.block_shift", "dither.artifact_blocks", "dither.tape_wobble",
          "dither.threshold_noise", "dither.radial_threshold"]


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def colors_of(img):
    return {tuple(c) for c in np.unique(img.reshape(-1, img.shape[2])[:, :3], axis=0)}


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


POSTER = ROOT / "assets" / "test.jpg"   # the owner's own picture, kept only on their PC


def legacy_gray():
    """assets/test.jpg at 256 px, as the legacy baseline used it."""
    if not POSTER.is_file():
        pytest.skip("needs the original test poster (kept off GitHub)")
    img = cv2.imread(str(POSTER))
    h, w = img.shape[:2]
    s = 256 / max(h, w)
    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0


# -- Wave Scanlines ---------------------------------------------------------------------
@pytest.mark.parametrize("axis,depth", [("horizontal", 3), ("vertical", 4)])
def test_wave_field_matches_legacy(axis, depth):
    """The port is the legacy wave_x / wave_y math. tests/data/legacy_wave_ref.npz
    holds a 96 x 96 crop (rows 80-175, columns 40-135) of the legacy output
    (grain switched off, the audit preset: pattern 4, glitch 30, density 15,
    luminance 0.8), saved before the legacy code was deleted in Phase 14."""
    ref = np.load(DATA / "legacy_wave_ref.npz")[f"{axis}_{depth}"]
    new = wave_field(legacy_gray(), axis, spacing=15, waves=30, amp=4, bands=depth,
                     darkness=0.8)[80:176, 40:136]
    assert np.abs(ref - new).max() < 1e-4


def test_wave_bands_param_is_live():
    """The legacy `depth` did nothing (clamped to 2); Tone bands changes the result."""
    img = sample_image()
    a = engine.render(img, settings("dither.wave_lines", bands=2, grain=0))
    b = engine.render(img, settings("dither.wave_lines", bands=6, grain=0))
    assert (a != b).any()


def test_wave_is_seeded():
    img = sample_image()
    a = engine.render(img, settings("dither.wave_lines", seed=3))
    b = engine.render(img, settings("dither.wave_lines", seed=3))
    c = engine.render(img, settings("dither.wave_lines", seed=4))
    assert (a == b).all() and (a != c).any()


def _transitions(img):
    col = (img[:, img.shape[1] // 2, 0] > 127).astype(int)
    return int(np.abs(np.diff(col)).sum())


def test_wave_spacing_is_in_image_pixels():
    """A half-size preview shows the same number of lines as the full render."""
    s = settings("dither.wave_lines", waves=0, grain=0, spacing=10, style="darken")
    full = engine.render(np.full((240, 240, 3), 200, np.uint8), s)
    half = engine.render(np.full((120, 120, 3), 200, np.uint8), s, scale=0.5)
    assert _transitions(full) >= 40
    assert abs(_transitions(full) - _transitions(half)) <= 2


def test_mix_style_draws_lines_in_the_shadows():
    dark = np.full((96, 96, 3), 15, np.uint8)
    mix = engine.render(dark, settings("dither.wave_lines", style="mix", grain=0))
    darken = engine.render(dark, settings("dither.wave_lines", style="darken", grain=0))
    assert (mix > 127).mean() > 0.05
    assert (darken > 127).mean() == 0


def test_p7_wave_mono_settings_file():
    """images (2).jpg look: 1-bit output made of horizontal wavy lines."""
    s = json.loads((DATA / "p7_wave_mono.json").read_text())
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    out = engine.render(img, s)
    assert colors_of(out) == {(0, 0, 0), (255, 255, 255)}
    g = out[..., 0].astype(np.float32)
    down = np.abs(np.diff(g, axis=0)).mean()     # crossing lines
    across = np.abs(np.diff(g, axis=1)).mean()   # along lines
    assert down > 1.5 * across


def test_p7_ridgeline_settings_file():
    s = json.loads((DATA / "p7_ridgeline.json").read_text())
    out = engine.render(sample_image(), s)
    allowed = {rgb(h) for h in sample_n(get_gradient("neon_bloom"), 8)}
    assert colors_of(out) <= allowed
    assert len(colors_of(out)) >= 3


# -- Displaced Contour ---------------------------------------------------------------------
def test_displaced_contour_without_displacement_is_contour_lines():
    img = sample_image()
    a = engine.render(img, settings("dither.displaced_contour", displacement=0))
    b = engine.render(img, settings("dither.contour_lines"))
    assert (a == b).all()
    c = engine.render(img, settings("dither.displaced_contour", displacement=20))
    assert (a != c).any()


# -- Glitch dithers ---------------------------------------------------------------------
@pytest.mark.parametrize("effect", GLITCH)
def test_glitch_is_seeded_and_variation_rerolls(effect):
    img = sample_image()
    a = engine.render(img, settings(effect))
    b = engine.render(img, settings(effect))
    c = engine.render(img, settings(effect, variation=7))
    assert (a == b).all()
    assert (a != c).any()


def test_block_shift_without_shift_changes_nothing():
    img = sample_image()
    base = engine.render(img, settings("dither.block_shift", amount=0))
    same = engine.render(img, settings("dither.block_shift", amount=100, shift=0,
                                       hard_cut=False))
    assert (base == same).all()
    torn = engine.render(img, settings("dither.block_shift", amount=100))
    assert (base != torn).any()


def test_artifact_blocks_are_flat():
    img = sample_image(128, 192)
    out = engine.render(img, settings("dither.artifact_blocks", amount=100, block=16,
                                      fill="threshold"))
    blocks = out[..., :3].reshape(8, 16, 12, 16, 3)
    assert (blocks == blocks[:, :1, :, :1]).all()


def test_tape_wobble_at_rest_is_a_plain_threshold():
    img = sample_image()
    a = engine.render(img, settings("dither.tape_wobble", wobble=0, noise=0))
    b = engine.render(img, settings("dither.threshold_noise", strength=0))
    assert (a == b).all()


def _flip_share(out, region):
    return (out[region][..., 0] > 127).mean()


def test_radial_threshold_peaks_at_the_centre():
    img = np.full((200, 200, 3), 90, np.uint8)   # dark: only static turns pixels white
    centre = (slice(80, 120), slice(80, 120))
    corner = (slice(0, 40), slice(0, 40))
    out = engine.render(img, settings("dither.radial_threshold", strength=60))
    assert _flip_share(out, centre) > 0.2 > _flip_share(out, corner)
    inv = engine.render(img, settings("dither.radial_threshold", strength=60, invert=True))
    assert _flip_share(inv, corner) > _flip_share(inv, centre)


def test_threshold_noise_edge_focus_keeps_flat_areas_clean():
    img = np.full((128, 128, 3), 90, np.uint8)
    img[:, 64:] = 220
    flat = (slice(None), slice(8, 48))
    plain = engine.render(img, settings("dither.threshold_noise", strength=50))
    edged = engine.render(img, settings("dither.threshold_noise", strength=50,
                                        edge_focus=100))
    assert _flip_share(edged, flat) < 0.5 * _flip_share(plain, flat)
