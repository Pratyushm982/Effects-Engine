"""Gradients (stops + midpoints), palette resizing and the user library."""
import numpy as np
import pytest

import engine
from engine.color import gradients as G
from engine.color.palettes import get_palette, palette_ids, resample_palette
from engine.color.space import srgb_to_oklab
from engine.core.contract import sample_image
from engine.core.params import Gradient


def rgb(h):
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def test_libraries_are_ours_and_valid():
    assert len(G.gradient_ids()) >= 28 and len(palette_ids()) >= 28
    for g in G.list_gradients():
        assert len(g["stops"]) >= 2 and g["name"]
    assert G.get_gradient("neon_bloom") and get_palette("ember5")


def test_gradient_param_keeps_midpoint_only_when_moved():
    p = Gradient("stops", [[0, "#000000"], [1, "#ffffff"]])
    assert p.validate([[1, "#ffffff"], [0, "#000000", 0.5]]) == [[0.0, "#000000"],
                                                                [1.0, "#ffffff"]]
    assert p.validate([[0, "#000000", 0.01], [1, "#ffffff"]])[0][2] == 0.05
    assert p.validate([[0, "#000000", 0.3], [1, "#ffffff"]])[0] == [0.0, "#000000", 0.3]


def test_midpoint_moves_the_half_way_color():
    even = [[0, "#000000"], [1, "#ffffff"]]
    early = [[0, "#000000", 0.25], [1, "#ffffff"]]
    half = G.sample(even, np.array([0.5]))[0]
    assert np.allclose(G.sample(early, np.array([0.25]))[0], half, atol=1e-3)
    assert G.sample(early, np.array([0.5]))[0].mean() > half.mean()   # more room for white


def test_gradient_samples_in_oklab_and_hits_the_ends():
    stops = [[0, "#ff0000"], [1, "#0000ff"]]
    cols = G.sample_n(stops, 5)
    assert cols[0] == "#ff0000" and cols[-1] == "#0000ff" and len(cols) == 5
    lab = srgb_to_oklab(np.array([rgb(c) for c in cols], np.float32))
    assert np.all(np.diff(lab[:, 2]) < 0)                 # b axis moves steadily to blue
    assert G.lut(stops, 7).shape == (7, 3)


def test_reverse_mirrors_positions_and_midpoints():
    stops = [[0, "#000000", 0.3], [0.4, "#ff0000"], [1, "#ffffff", 0.5]]
    r = G.reverse(stops)
    assert [s[1] for s in r] == ["#ffffff", "#ff0000", "#000000"]
    assert r[1][0] == pytest.approx(0.6) and r[1][2] == pytest.approx(0.7)
    assert G.normalize(G.reverse(r)) == G.normalize(stops)


def test_resample_palette():
    pal = ["#000000", "#ff0000", "#00ff00", "#0000ff", "#ffffff"]
    fewer = resample_palette(pal, 3)
    assert len(fewer) == 3 and set(fewer) <= set(pal)
    more = resample_palette(pal, 9)
    assert len(more) == 9 and set(pal) <= set(more)
    assert resample_palette(pal, 5) == pal


def test_user_library_round_trip():
    pid = engine.save_palette("My Test Palette", ["#102030", "#a0b0c0", "#ffeedd"])
    gid = engine.save_gradient("My Test Gradient", [[0, "#000000"], [1, "#00ff88", 0.3]])
    assert pid == "user.my_test_palette" and gid == "user.my_test_gradient"
    assert pid in palette_ids() and gid in G.gradient_ids()
    schema = engine.get_effect("dither.floyd_steinberg").schema()
    opts = {p["name"]: [o["value"] for o in p.get("options", [])] for p in schema["params"]}
    assert pid in opts["palette"] and gid in opts["gradient"]
    s = {"schema": 1, "seed": 1, "stack": [{"effect": "dither.bayer", "params": {
        "color_mode": "color", "palette": pid}}]}
    out = engine.render(sample_image(), s)
    assert {tuple(c) for c in np.unique(out.reshape(-1, 3), axis=0)} <= {
        (0x10, 0x20, 0x30), (0xa0, 0xb0, 0xc0), (0xff, 0xee, 0xdd)}


def test_presets_fill_and_custom_links_in_schema():
    params = {p["name"]: p for p in engine.get_effect("dither.atkinson").schema()["params"]}
    assert params["palette"]["fills"]["ember5"] == {"colors": get_palette("ember5")}
    assert params["colors"]["custom_of"] == "palette"
    assert params["stops"]["custom_of"] == "gradient"
    assert params["count"]["widget"] == "stepper"


def test_preview_colors():
    p = engine.get_effect("dither.floyd_steinberg").defaults()
    assert engine.preview_colors(p) == [p["dark"], p["light"]]
    p.update(color_mode="color", source="gradient", count=4)
    assert engine.preview_colors(p) == G.sample_n(p["stops"], 4)
    p.update(source="image")
    assert engine.preview_colors(p) == []
    assert len(engine.preview_colors(p, sample_image().astype(np.float32) / 255)) == 4
