"""Grain family: error diffusion kernels, noise, dot diffusion, Riemersma, DBS,
and the shared Color group (grayscale, palette, gradient, image, bit depth)."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.color.gradients import get_gradient, sample_n
from engine.core.contract import sample_image
from engine.core.registry import all_effects
from engine.dither.error_tables import OSTROMOUKHOV
from engine.dither.grain import KERNELS, METHODS
from engine.dither.noise import curve_path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"
GRAIN_FAMILIES = ("Error diffusion", "Noise & space-filling")  # the old Grain family
GRAIN = [s.id for s in all_effects() if s.category in GRAIN_FAMILIES]
KERNEL_METHODS = [f"dither.{m[0]}" for m in METHODS]


def st(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def colors_of(img):
    return {tuple(c) for c in np.unique(img.reshape(-1, img.shape[2])[:, :3], axis=0)}


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def test_grain_family_is_complete():
    assert len(KERNEL_METHODS) == 20
    assert {"dither.blue_noise", "dither.white_noise", "dither.dot_diffusion",
            "dither.riemersma", "dither.dbs", "dither.interleaved_gradient"} <= set(GRAIN)
    assert len(GRAIN) == 26
    # every kernel in the table is a method (Phase 3 promised all of them)
    assert {f"dither.{k}" for k in KERNELS} <= set(KERNEL_METHODS)


def test_kernel_weights_and_direction():
    textbook = ["floyd_steinberg", "burkes", "jarvis_judice_ninke", "stucki", "sierra",
                "sierra_lite", "two_row_sierra", "stevenson_arce", "false_floyd_steinberg"]
    for name, (div, taps) in KERNELS.items():
        total = sum(w for *_, w in taps) / div
        assert all(dy > 0 or dx > 0 for dx, dy, _ in taps), f"{name} diffuses backwards"
        assert 0.7 <= total <= 1.0 + 1e-9, name
        if name in textbook:
            assert total == pytest.approx(1.0), name
    assert sum(w for *_, w in KERNELS["atkinson"][1]) / KERNELS["atkinson"][0] == 0.75
    assert OSTROMOUKHOV.shape == (128, 3)


@pytest.mark.parametrize("effect", GRAIN)
def test_mid_gray_gives_half_ink(effect):
    out = engine.render(np.full((128, 128, 3), 128, np.uint8), st(effect))
    assert colors_of(out) <= {(0, 0, 0), (255, 255, 255)}
    assert abs((out[..., 0] > 127).mean() - 128 / 255) <= 0.03, effect


@pytest.mark.parametrize("effect", GRAIN)
def test_ink_and_paper_colors(effect):
    out = engine.render(sample_image(), st(effect, dark="#1b1f3b", light="#f6c9a8"))
    assert colors_of(out) == {(0x1b, 0x1f, 0x3b), (0xf6, 0xc9, 0xa8)}


@pytest.mark.parametrize("effect", ["dither.floyd_steinberg", "dither.atkinson",
                                    "dither.blue_noise", "dither.riemersma"])
@pytest.mark.parametrize("match", ["nearest", "brightness"])
def test_custom_palette_only_uses_its_colors(effect, match):
    pal = ["#1d2340", "#2f5d4a", "#d6394f", "#f2a7c3"]
    out = engine.render(sample_image(), st(effect, color_mode="color", source="palette",
                                           palette="custom", colors=pal, match=match))
    assert colors_of(out) <= {rgb(h) for h in pal}
    assert len(colors_of(out)) >= 3


def test_library_palette_is_used_by_id():
    from engine.color.palettes import get_palette
    out = engine.render(sample_image(), st("dither.floyd_steinberg", color_mode="color",
                                           palette="neon6"))
    assert colors_of(out) <= {rgb(h) for h in get_palette("neon6")}


@pytest.mark.parametrize("count", [2, 5, 9])
def test_gradient_source_samples_count_colors(count):
    stops = get_gradient("thermal")
    out = engine.render(sample_image(), st("dither.floyd_steinberg", color_mode="color",
                                           source="gradient", gradient="thermal", count=count))
    allowed = {rgb(h) for h in sample_n(stops, count)}
    assert colors_of(out) <= allowed and len(colors_of(out)) >= min(count, 3)


def test_gradient_midpoint_changes_output():
    base = [[0, "#000000"], [1, "#ffffff"]]
    a = engine.render(sample_image(), st("dither.bayer", color_mode="color", source="gradient",
                                         gradient="custom", stops=base, count=3))
    b = engine.render(sample_image(), st("dither.bayer", color_mode="color", source="gradient",
                                         gradient="custom", stops=[[0, "#000000", 0.2],
                                                                   [1, "#ffffff"]], count=3))
    assert not np.array_equal(a, b)


def test_image_source_count():
    out = engine.render(sample_image(), st("dither.floyd_steinberg", color_mode="color",
                                           source="image", count=5))
    assert 2 <= len(colors_of(out)) <= 5


@pytest.mark.parametrize("depth,levels", [("rgb111", (2, 2, 2)), ("rgb332", (8, 8, 4))])
def test_bit_depth_levels(depth, levels):
    out = engine.render(sample_image(), st("dither.floyd_steinberg", color_mode="color",
                                           color_limit="bit_depth", bit_depth=depth))
    for c, n in enumerate(levels):
        assert len(np.unique(out[..., c])) <= n


def test_custom_bits_per_channel():
    out = engine.render(sample_image(), st("dither.atkinson", color_mode="color",
                                           color_limit="bit_depth", bit_depth="custom",
                                           red_bits=1, green_bits=2, blue_bits=3))
    for c, n in enumerate((2, 4, 8)):
        assert len(np.unique(out[..., c])) <= n


def test_scale_makes_blocks():
    out = engine.render(sample_image(128, 192), st("dither.floyd_steinberg", scale=4))
    blocks = out[::4, ::4]
    assert np.array_equal(np.repeat(np.repeat(blocks, 4, 0), 4, 1), out)


def test_size_by_columns():
    out = engine.render(sample_image(128, 192), st("dither.floyd_steinberg", by_columns=True,
                                                   columns=48))
    assert np.array_equal(out[:, ::4].repeat(4, 1), out)


def test_shared_options_change_output():
    src = sample_image()
    base = engine.render(src, st("dither.floyd_steinberg"))
    for p in [dict(grain_size=2), dict(line_emphasis=60), dict(line_emphasis=-60),
              dict(scan="serpentine"), dict(error_jitter=50), dict(amount=50),
              dict(threshold_bias=40)]:
        assert not np.array_equal(engine.render(src, st("dither.floyd_steinberg", **p)), base), p
    a = engine.render(src, st("dither.floyd_steinberg", error_jitter=50, jitter_seed=1))
    b = engine.render(src, st("dither.floyd_steinberg", error_jitter=50, jitter_seed=2))
    assert not np.array_equal(a, b)
    o1 = engine.render(src, st("dither.ostromoukhov"))
    o2 = engine.render(src, st("dither.ostromoukhov", coefficients="published"))
    assert not np.array_equal(o1, o2)


@pytest.mark.parametrize("effect", ["dither.white_noise", "dither.blue_noise",
                                    "dither.interleaved_gradient"])
def test_noise_follows_seed(effect):
    src = sample_image()
    a = engine.render(src, st(effect, seed=1))
    assert np.array_equal(a, engine.render(src, st(effect, seed=1)))
    assert not np.array_equal(a, engine.render(src, st(effect, seed=2)))


@pytest.mark.parametrize("curve,h,w", [("hilbert", 32, 32), ("spiral", 37, 50),
                                       ("peano", 243, 243)])
def test_curves_visit_every_pixel_once_in_steps_of_one(curve, h, w):
    ys, xs = curve_path(curve, h, w)
    assert len(ys) == h * w and len(set(zip(ys.tolist(), xs.tolist()))) == h * w
    steps = np.abs(np.diff(ys)) + np.abs(np.diff(xs))
    assert np.all(steps == 1)


def test_p3_palette4_settings_file():
    settings = json.loads((DATA / "p3_palette4.json").read_text())
    pal = settings["stack"][1]["params"]["colors"]
    out = engine.render(sample_image(), settings)
    assert colors_of(out) <= {rgb(h) for h in pal} and len(pal) == 4


@pytest.mark.parametrize("effect", GRAIN)
def test_renders_test_jpg_fast(effect):
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    s = st(effect)
    engine.render(sample_image(), s)  # JIT warm-up
    best = min(_timed(img, s) for _ in range(2))
    assert best < 1.5, f"{effect} took {best:.2f} s"


def _timed(img, s):
    t = time.perf_counter()
    engine.render(img, s)
    return time.perf_counter() - t
