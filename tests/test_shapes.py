"""Shape Dither (dither.shapes): built-in and custom shapes, tone bands, layout."""
import numpy as np
import pytest
from PIL import Image, ImageDraw

import engine
from engine.core.registry import get_effect
from engine.core.params import ParamError, Splits
from engine.dither.shapes import BAND_SHAPES, MAX_BANDS, SHAPES, base_mask, shape_key


def settings(**p):
    return {"version": 1, "stack": [{"effect": "dither.shapes", "params": p}]}


def ramp(h=96, w=192):
    g = np.tile(np.linspace(0, 255, w, dtype=np.float32), (h, 1)).astype(np.uint8)
    return np.repeat(g[..., None], 3, axis=2)


def ink_share(out):
    return (out[..., 0] < 128).mean()


def test_emoji_mosaic_is_gone_and_old_stacks_open_as_shape_dither():
    import engine.dither.text as text
    assert not hasattr(text, "EmojiMosaic")
    assert get_effect("dither.emoji").id == "dither.shapes"
    out = engine.render(ramp(), {"version": 1, "stack": [
        {"effect": "dither.emoji", "params": {"emoji_set": "faces", "size": 2}}]})
    assert out.shape == (96, 192, 3)


@pytest.mark.parametrize("name", [s for s in SHAPES if not s.startswith("custom_")])
def test_every_builtin_shape_has_a_mask(name):
    m = base_mask(("builtin", name))
    assert m.shape == (256, 256)
    assert 0.08 < m.mean() <= 1.0, name


@pytest.mark.parametrize("name", list(SHAPES))
def test_every_shape_renders_and_follows_tone(name):
    out = engine.render(ramp(), settings(shape=name, cell=8))
    left, right = out[:, :64], out[:, -64:]
    assert ink_share(left) > 2 * ink_share(right) + 0.08, name


def test_shapes_differ_from_each_other():
    a = engine.render(ramp(), settings(shape="heart", cell=12))
    b = engine.render(ramp(), settings(shape="star", cell=12))
    assert not np.array_equal(a, b)


def test_crisp_edges_use_only_ink_and_paper_and_smooth_do_not():
    crisp = engine.render(ramp(), settings(shape="circle", cell=10, dark="#102030",
                                           light="#f0e0d0"))
    assert {tuple(c) for c in crisp.reshape(-1, 3)} <= {(0x10, 0x20, 0x30), (0xf0, 0xe0, 0xd0)}
    smooth = engine.render(ramp(), settings(shape="circle", cell=10, edges="smooth"))
    assert len(np.unique(smooth[..., 0])) > 2


def test_tone_bands_draw_their_shapes_in_the_color_groups_ink():
    s = settings(mode="bands", bands=2, band_1="none", band_2="square", band_2_size=100,
                 dark="#ff0000", cell=8)
    out = engine.render(ramp(), s)
    # light half: band 1 is "none", so only paper
    assert (out[:, -40:] == 255).all()
    # dark half: squares in the Color group's ink (Color per band is off)
    assert (out[:, :40] == [255, 0, 0]).all(-1).mean() > 0.8


def test_dark_background_swaps_ink_and_paper():
    light = engine.render(ramp(), settings(shape="circle", cell=8))
    dark = engine.render(ramp(), settings(shape="circle", cell=8, background="dark"))
    assert light[:, -30:].mean() > 200 and dark[:, -30:].mean() > 100
    assert dark[:, :30].mean() < 40


def test_custom_character_shapes():
    a = engine.render(ramp(), settings(shape="custom_1", custom_1="A", cell=14))
    b = engine.render(ramp(), settings(shape="custom_1", custom_1="♥", cell=14))
    assert not np.array_equal(a, b)
    assert shape_key("custom_1", {"custom_1": "  "}) == ("builtin", "circle")
    assert shape_key("custom_2", {"custom_2": "★✿"}) == ("character", "★✿")


def tri_files(tmp_path):
    tri = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    ImageDraw.Draw(tri).polygon([(32, 0), (64, 64), (0, 64)], fill=(200, 30, 30, 255))
    tri.save(tmp_path / "tri.png")
    plain = Image.new("RGB", (64, 64), "white")
    ImageDraw.Draw(plain).polygon([(32, 0), (64, 64), (0, 64)], fill="black")
    plain.save(tmp_path / "tri.jpg", quality=95)
    return tmp_path / "tri.png", tmp_path / "tri.jpg"


def test_custom_image_shape_transparent_and_plain(tmp_path):
    png, jpg = tri_files(tmp_path)
    m1 = base_mask(shape_key("custom_1", {"custom_1": str(png)}))
    m2 = base_mask(shape_key("custom_3", {"custom_3": f'"{jpg}"'}))   # quoted paths work too
    assert abs(m1.mean() - 0.5) < 0.08 and abs(m2.mean() - 0.5) < 0.08
    assert m1[10, 128] > 0.9 and m1[10, 10] < 0.1      # point up
    out = engine.render(ramp(), settings(shape="custom_2", custom_2=str(png), cell=12))
    assert ink_share(out[:, :64]) > ink_share(out[:, -64:])


def test_missing_custom_image_falls_back_to_a_circle(tmp_path):
    assert shape_key("custom_1", {"custom_1": str(tmp_path / "nope.png")}) == ("builtin", "circle")
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"not an image")
    assert shape_key("custom_1", {"custom_1": str(bad)}) == ("builtin", "circle")
    engine.render(ramp(), settings(shape="custom_1", custom_1=str(bad)))


def test_each_band_can_use_its_own_custom_shape(tmp_path):
    png, _ = tri_files(tmp_path)
    s = settings(mode="bands", bands=3, band_1="custom_1", band_2="custom_2", band_3="custom_3",
                 custom_1="A", custom_2=str(png), custom_3="♥", cell=12)
    out = engine.render(ramp(), s)
    same = engine.render(ramp(), {**s, "stack": [{**s["stack"][0], "params": {
        **s["stack"][0]["params"], "custom_2": "A", "custom_3": "A"}}]})
    assert not np.array_equal(out, same)


def band_settings(**p):
    base = dict(mode="bands", bands=2, band_1="none", band_2="square", band_2_size=100, cell=6)
    return settings(**{**base, **p})


def test_band_ranges_move_where_each_band_starts():
    wide = engine.render(ramp(), band_settings(band_ranges=[20]))    # band 2 = darkest 80%
    narrow = engine.render(ramp(), band_settings(band_ranges=[80]))  # band 2 = darkest 20%
    assert ink_share(wide) > ink_share(narrow) + 0.4
    # a list of the wrong length means "split evenly"
    even = engine.render(ramp(), band_settings(band_ranges=[50]))
    assert np.array_equal(even, engine.render(ramp(), band_settings(band_ranges=[10, 20, 30])))
    assert np.array_equal(even, engine.render(ramp(), band_settings()))


def test_splits_param_sorts_clamps_and_rejects_junk():
    sp = Splits("r", [50.0], count_param="n")
    assert sp.validate([90, -5, 30]) == [0.0, 30.0, 90.0]
    assert sp.validate([150]) == [100.0]
    with pytest.raises(ParamError):
        sp.validate("25,50")
    with pytest.raises(ParamError):
        sp.validate(["a"])
    assert Splits.cuts_for([10.0, 20.0], 3) == [10.0, 20.0]
    assert Splits.cuts_for([10.0], 4) == [25.0, 50.0, 75.0]
    assert engine.split_cuts([], 5) == [20.0, 40.0, 60.0, 80.0]
    assert sp.schema()["count_param"] == "n"


def test_band_turn_rotates_only_that_band():
    a = engine.render(ramp(), band_settings(band_2="line"))
    b = engine.render(ramp(), band_settings(band_2="line", band_2_angle=90))
    assert not np.array_equal(a, b)
    assert np.array_equal(a[:, -60:], b[:, -60:])        # band 1 (none) untouched


def test_one_mix_in_scatters_a_second_shape_through_every_band():
    plain = engine.render(ramp(), band_settings(band_2="square"))
    off = engine.render(ramp(), band_settings(band_2="square", mix="none", mix_share=80))
    assert np.array_equal(plain, off)
    half = engine.render(ramp(), band_settings(band_2="square", mix="ring"))
    all_mix = engine.render(ramp(), band_settings(band_2="square", mix="ring", mix_share=100))
    rings = engine.render(ramp(), band_settings(band_2="ring"))
    assert np.array_equal(all_mix, rings)
    assert ink_share(rings) < ink_share(half) < ink_share(plain)
    # empty cells (a "none" band) stay empty: the mix only swaps drawn shapes
    empty = engine.render(ramp(), band_settings(band_2="none", mix="square", mix_share=100))
    assert ink_share(empty) == 0
    s = band_settings(band_2="square", mix="ring")
    assert np.array_equal(engine.render(ramp(), s), engine.render(ramp(), s))   # repeatable
    # the same Mix in works with one shape sized by tone
    one = engine.render(ramp(), settings(shape="square", cell=8))
    mixed = engine.render(ramp(), settings(shape="square", cell=8, mix="ring", mix_share=100))
    assert ink_share(mixed) < ink_share(one)


def test_colors_come_from_the_color_group_in_every_band():
    p = dict(mode="bands", bands=MAX_BANDS, cell=6, color_mode="color", source="palette",
             palette="custom", colors=["#ff0000", "#00ff00", "#0000ff", "#ffffff"],
             **{f"band_{k}": "square" for k in range(1, 7)},
             **{f"band_{k}_size": 100 for k in range(1, 7)})
    out = engine.render(ramp(96, 384), settings(**p))
    seen = {tuple(c) for c in out.reshape(-1, 3)}
    assert seen <= {(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 255)}


def test_v2_per_band_mix_and_colors_migrate_to_v3():
    w = []
    s = engine.validate_settings({"stack": [{"effect": "dither.shapes", "version": 2, "params": {
        "mode": "bands", "band_colors": True, "band_2_color": "#ff0000",
        "band_3_mix": "star", "band_3_mix_share": 40}}]}, w)
    p = s["stack"][0]["params"]
    assert (p["mix"], p["mix_share"]) == ("star", 40)
    assert p["band_colors"] is True and p["band_2_color"] == "#ff0000"
    assert "band_3_mix" not in p
    assert not w


def test_color_per_band_paints_each_band_its_own_color():
    s = settings(mode="bands", bands=2, band_1="square", band_2="square", band_1_size=100,
                 band_2_size=100, band_colors=True, band_1_color="#00ff00",
                 band_2_color="#0000ff", cell=8)
    out = engine.render(ramp(), s)
    assert (out[:, -40:] == [0, 255, 0]).all(-1).mean() > 0.6
    assert (out[:, :40] == [0, 0, 255]).all(-1).mean() > 0.6


def test_v1_character_and_image_shapes_migrate_to_custom_slots():
    w = []
    s = engine.validate_settings({"stack": [{"effect": "dither.shapes", "version": 1, "params": {
        "shape": "character", "custom_char": "A", "band_3": "image",
        "custom_image": "C:/x/heart.png"}}]}, w)
    p = s["stack"][0]["params"]
    assert (p["shape"], p["custom_1"], p["band_3"], p["custom_2"]) ==         ("custom_1", "A", "custom_2", "C:/x/heart.png")
    assert not w


def test_layout_orientation_and_jitter_change_the_picture():
    base = engine.render(ramp(), settings(shape="line", cell=10))
    for extra in (dict(layout="offset"), dict(angle=45), dict(orientation="random"),
                  dict(orientation="edges"), dict(position_jitter=80), dict(size_jitter=80)):
        assert not np.array_equal(base, engine.render(ramp(), settings(shape="line", cell=10,
                                                                       **extra))), extra


def test_random_layout_is_repeatable():
    s = settings(shape="star", orientation="random", position_jitter=50, cell=10)
    assert np.array_equal(engine.render(ramp(), s), engine.render(ramp(), s))


def test_band_shape_choices_include_none():
    assert "none" in BAND_SHAPES and "none" not in SHAPES
