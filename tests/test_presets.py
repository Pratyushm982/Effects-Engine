"""Phase 12: presets, palette files, randomize / variations and their UI."""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import engine  # noqa: E402
from engine.core.contract import sample_image  # noqa: E402
from engine.core.params import Bool, Choice, Float  # noqa: E402
from engine.core.registry import all_effects, get_effect  # noqa: E402
from engine.presets import BUILTIN, make_preset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILTIN_IDS = sorted(p.stem for p in BUILTIN.glob("*.json"))


@pytest.fixture(scope="module")
def test_small():
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    import cv2
    h, w = img.shape[:2]
    f = 400 / max(h, w)
    return cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA), f


# -- presets ------------------------------------------------------------------------
def test_builtins_listed():
    ids = {p["id"] for p in engine.list_presets() if p["builtin"]}
    assert ids == set(BUILTIN_IDS) and len(ids) >= 12
    for p in engine.list_presets():
        assert "settings" not in p and p["name"] and p["category"]


@pytest.mark.parametrize("pid", BUILTIN_IDS)
def test_builtin_validates_and_renders(pid, test_small):
    raw = json.loads((BUILTIN / f"{pid}.json").read_text(encoding="utf-8"))
    assert raw["schema"] == 1 and raw["name"] and isinstance(raw["tags"], list)
    s = engine.preset_settings(pid)
    assert s == engine.validate_settings(raw["settings"])
    assert engine.validate_settings(s) == s
    small, f = test_small
    out = engine.render(small, s, scale=f)
    assert out.shape == small.shape and out.dtype == np.uint8
    assert out.std() > 3                      # not a flat image


def test_user_preset_round_trip(tmp_path):
    s = engine.preset_settings("example-neon-ridgeline")
    pid = engine.save_preset("My Neon  Look", s, tags=["neon"], description="test")
    assert pid.startswith("user.")
    assert engine.preset_settings(pid) == engine.validate_settings(s)
    p = engine.get_preset(pid)
    assert p["name"] == "My Neon  Look" and p["tags"] == ["neon"] and not p["builtin"]
    assert any(x["id"] == pid for x in engine.list_presets())
    # export -> delete -> import gives the same settings back
    f = engine.export_preset(pid, tmp_path / "neon.json")
    engine.delete_preset(pid)
    assert all(x["id"] != pid for x in engine.list_presets())
    assert engine.import_preset(f) == pid
    assert engine.preset_settings(pid) == engine.validate_settings(s)
    engine.delete_preset(pid)


def test_save_overwrites_same_name():
    a = engine.save_preset("Twice", engine.preset_settings("print-newspaper"))
    b = engine.save_preset("Twice", engine.preset_settings("pixel-retro16"))
    assert a == b
    assert engine.preset_settings(a) == engine.preset_settings("pixel-retro16")
    engine.delete_preset(a)


def test_preset_errors(tmp_path):
    with pytest.raises(engine.PresetError):
        engine.get_preset("nope")
    with pytest.raises(engine.PresetError):
        engine.delete_preset(BUILTIN_IDS[0])
    with pytest.raises(engine.PresetError):
        make_preset("  ", {"stack": []})
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(engine.PresetError):
        engine.import_preset(bad)
    bad.write_text(json.dumps({"settings": {}}), encoding="utf-8")
    with pytest.raises(engine.PresetError):
        engine.import_preset(bad)
    bad.write_text(json.dumps({"name": "x", "settings": {"stack": [{"effect": "no.such"}]}}),
                   encoding="utf-8")
    with pytest.raises(engine.PresetError):
        engine.import_preset(bad)
    with pytest.raises(engine.PresetError):
        engine.import_preset(tmp_path / "missing.json")


def test_cli_preset(tmp_path, capsys):
    from engine.cli import main
    out = tmp_path / "p.png"
    assert main(["render", str(ROOT / "tests" / "data" / "sample.jpg"), "--preset", "print-newspaper",
                 "--out", str(out), "--scale", "0.25"]) == 0
    assert out.exists()
    assert main(["presets"]) == 0
    assert "print-newspaper" in capsys.readouterr().out
    assert main(["render", str(ROOT / "tests" / "data" / "sample.jpg"), "--preset", "nope",
                 "--out", str(out)]) == 2


# -- palette files ------------------------------------------------------------------------
COLORS = ["#000000", "#ff0044", "#12ab9c", "#ffffff", "#808080"]


@pytest.mark.parametrize("ext", [".gpl", ".hex", ".png"])
def test_palette_file_round_trip(tmp_path, ext):
    p = engine.write_palette(tmp_path / f"pal{ext}", COLORS, name="Test Pal")
    name, cols = engine.read_palette(p)
    assert cols == COLORS
    # import -> export -> import is identical
    p2 = engine.write_palette(tmp_path / f"again{ext}", cols, name=name)
    assert engine.read_palette(p2)[1] == COLORS
    if ext == ".gpl":
        assert name == "Test Pal"


def test_gpl_and_txt_variants(tmp_path):
    g = tmp_path / "x.gpl"
    g.write_text("GIMP Palette\nName: Sea\nColumns: 4\n# comment\n\n"
                 "  0   0   0\tBlack\n255 128 0 Orange\n", encoding="utf-8")
    assert engine.read_palette(g) == ("Sea", ["#000000", "#ff8000"])
    t = tmp_path / "pdn.txt"
    t.write_text("; Paint.NET palette\nFFFF0000\nff00ff00 ; green\n#0000ff\n", encoding="utf-8")
    assert engine.read_palette(t) == ("pdn", ["#ff0000", "#00ff00", "#0000ff"])
    h = tmp_path / "plain.hex"
    h.write_text("﻿ABCDEF\n\n#123456\n", encoding="utf-8")
    assert engine.read_palette(h)[1] == ["#abcdef", "#123456"]


def test_png_strip_grid_order(tmp_path):
    grid = np.zeros((2, 3, 3), np.uint8)
    grid[0, 0], grid[0, 1], grid[0, 2] = (255, 0, 0), (0, 255, 0), (255, 0, 0)
    grid[1, :] = (0, 0, 255)
    engine.save_image(np.repeat(np.repeat(grid, 8, 0), 8, 1), tmp_path / "g.png")
    assert engine.read_palette(tmp_path / "g.png")[1] == ["#ff0000", "#00ff00", "#0000ff"]


def test_palette_file_errors(tmp_path):
    for name, text in [("a.gpl", "not gimp\n1 2 3\n"), ("b.hex", "zzzzzz\n"),
                       ("c.hex", "\n; nothing\n"), ("d.gpl", "GIMP Palette\nx y z\n")]:
        (tmp_path / name).write_text(text, encoding="utf-8")
        with pytest.raises(engine.PaletteFileError):
            engine.read_palette(tmp_path / name)
    with pytest.raises(engine.PaletteFileError):
        engine.read_palette(tmp_path / "x.aco")
    with pytest.raises(engine.PaletteFileError):
        engine.read_palette(tmp_path / "missing.hex")
    with pytest.raises(engine.PaletteFileError):
        engine.write_palette(tmp_path / "x.txt", COLORS)
    with pytest.raises(engine.PaletteFileError):
        engine.write_palette(tmp_path / "x.hex", [])
    noisy = (np.random.default_rng(0).random((40, 40, 3)) * 255).astype(np.uint8)
    engine.save_image(noisy, tmp_path / "photo.png")
    with pytest.raises(engine.PaletteFileError):
        engine.read_palette(tmp_path / "photo.png")


# -- randomize ------------------------------------------------------------------------
def _defaults(eid):
    return get_effect(eid).defaults()


@pytest.mark.parametrize("eid", ["dither.floyd_steinberg", "dither.bayer", "light.glow",
                                 "glitch.pixel_sort", "color.gradient_map", "texture.grain"])
def test_shuffle_seeded_and_in_range(eid):
    spec = get_effect(eid)
    d = spec.defaults()
    a = engine.shuffle_params(eid, d, 42)
    assert a == engine.shuffle_params(eid, d, 42)
    assert any(engine.shuffle_params(eid, d, s) != d for s in range(5))
    for p in spec.params:
        v = a[p.name]
        assert p.validate(v) == v                   # already valid
        if isinstance(p, Float) and not isinstance(p, Bool):
            assert p.min <= v <= p.max
        if isinstance(p, Choice):
            assert v in p.options
        if p.group == "Color" or p.name in ("invert", "glow_only"):
            assert v == d[p.name]                   # left to random_palette


def test_random_palette_dither_switches_to_color():
    eid = "dither.floyd_steinberg"
    seen = set()
    for seed in range(12):
        p = engine.random_palette(eid, _defaults(eid), seed)
        assert p == engine.random_palette(eid, _defaults(eid), seed)
        assert p["color_mode"] == "color" and p["color_limit"] == "palette"
        assert p["source"] in ("palette", "gradient")
        seen.add(p["source"])
        if p["source"] == "palette":
            assert p["colors"] and p["match"] == "brightness"   # colors show on any picture
            seen.add(p["palette"] == "custom")
        engine.validate_settings({"stack": [engine.make_node(eid, params=p)]})
    assert {"palette", "gradient", True, False} <= seen      # library and generated palettes


def test_random_colors_always_change_the_colors():
    eid = "dither.floyd_steinberg"
    d = dict(_defaults(eid), color_mode="color")
    for seed in range(20):
        assert engine.random_palette(eid, d, seed) != d


def test_random_palette_unchanged_without_picker():
    d = _defaults("texture.blur")
    assert engine.random_palette("texture.blur", d, 3) == d


def test_random_method():
    ids = {s.id for s in all_effects() if s.stage == "dither"}
    picks = {engine.random_method(s) for s in range(40)}
    assert picks <= ids and len(picks) > 5
    assert engine.random_method(7) == engine.random_method(7)
    assert all(engine.random_method(s, exclude="dither.bayer") != "dither.bayer"
               for s in range(40))


def test_variations():
    s = engine.preset_settings("example-neon-ridgeline")
    nid = s["stack"][1]["id"]
    v = engine.variations(s, nid, 6, seed=3)
    assert len(v) == 6 and v == engine.variations(s, nid, 6, seed=3)
    assert v != engine.variations(s, nid, 6, seed=4)
    nodes = [next(n for n in x["stack"] if n["id"] == nid)["params"] for x in v]
    base = next(n for n in s["stack"] if n["id"] == nid)["params"]
    assert all(p != base for p in nodes)                       # all differ from the original
    assert all(a != b for i, a in enumerate(nodes) for b in nodes[i + 1:])   # and each other
    for x in v:                                  # only the chosen layer changes
        assert [n for n in x["stack"] if n["id"] != nid] == \
            [n for n in s["stack"] if n["id"] != nid]
        engine.validate_settings(x)
    pal = engine.variations(s, nid, 4, seed=3, mode="palette")
    node = next(n for n in s["stack"] if n["id"] == nid)
    for x in pal:
        n = next(n for n in x["stack"] if n["id"] == nid)
        spec = get_effect(n["effect"])
        for p in spec.params:                    # settings outside the color picker stay
            if p.group != "Color" and not getattr(p, "library", None) and not (
                    isinstance(p, Choice) and p.fills) and p.name not in ("colors", "stops"):
                if p.name in node["params"] and p.name not in ("count",):
                    assert n["params"][p.name] == node["params"][p.name], p.name
    with pytest.raises(KeyError):
        engine.variations(s, "missing")


def test_every_effect_survives_shuffle():
    img = sample_image(48, 64)
    for spec in all_effects():
        if spec.stage not in ("dither", "effect"):
            continue
        p = engine.random_palette(spec.id, engine.shuffle_params(spec.id, spec.defaults(), 5), 5)
        out = engine.render(img, {"stack": [engine.make_node(spec.id, params=p)]})
        assert out.shape == img.shape, spec.id


# -- UI ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from ui.app import create_app
    return create_app()


@pytest.fixture
def window(app):
    from ui.main_window import MainWindow
    w = MainWindow(headless=True)
    w.show()
    w.set_source(sample_image(96, 128), "small")
    yield w
    w.close()
    app.processEvents()


def test_with_source_normalises(app):
    from ui.stack_model import SOURCE_ID, StackModel
    a = StackModel.with_source({"stack": [engine.make_node("dither.bayer")]})
    assert [n["id"] for n in a["stack"]][0] == SOURCE_ID and not a["stack"][0]["enabled"]
    b = StackModel.with_source({"stack": [engine.make_node("tone.adjust", id="adj"),
                                          engine.make_node("dither.bayer")]})
    assert b["stack"][0]["id"] == SOURCE_ID and len(b["stack"]) == 2
    c = StackModel.with_source({"stack": [engine.make_node("dither.bayer"),
                                          engine.make_node("tone.adjust", id=SOURCE_ID)]})
    assert c["stack"][0]["id"] == SOURCE_ID and c["stack"][1]["effect"] == "dither.bayer"


def test_presets_tab_apply_and_undo(window):
    tab = window.presets_tab
    m = window.model
    before = m.snapshot()
    assert len(tab.items()) == len(engine.list_presets())
    assert tab.apply("pixel-retro16")
    want = engine.preset_settings("pixel-retro16")["stack"]
    assert [n["effect"] for n in m.snapshot()["stack"]] == [n["effect"] for n in want]
    assert m.active_node() is not None
    m.undo()
    assert m.snapshot() == before
    tab.finish_thumbnails()
    assert all(it.data(256) in tab.rendered for it in tab.items())


def test_presets_tab_save_import_delete(window, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    tab = window.presets_tab
    tab.apply("print-newspaper")
    pid = tab.save_current("Tab Saved")
    assert pid == "user.tab-saved" or pid.startswith("user.")
    assert tab.selected_id() == pid and tab.delete_button.isEnabled()
    assert engine.preset_settings(pid) == window.model.snapshot()
    f = engine.export_preset(pid, tmp_path / "t.json")
    tab.delete_selected()
    assert all(x["id"] != pid for x in engine.list_presets())
    assert tab.import_file(f) == pid
    tab.list.setCurrentItem(next(it for it in tab.items() if it.data(256) == pid))
    tab.delete_selected()
    assert all(x["id"] != pid for x in engine.list_presets())


def test_shuffle_actions_are_undoable(window):
    m = window.model
    tab = window.layers_panel
    m.add_layer("dither.floyd_steinberg")
    base = m.snapshot()
    tab.shuffle()
    tab.shuffle()
    assert m.snapshot() != base
    m.undo()
    m.undo()
    assert m.snapshot() == base
    tab.random_colors()
    assert m.active_node()["params"]["color_mode"] == "color"
    m.undo()
    assert m.snapshot() == base
    tab.random_method()
    assert m.active_effect() != "dither.floyd_steinberg"
    assert m.active_effect().startswith("dither.")
    m.undo()
    assert m.snapshot() == base


def test_variations_dialog_adopt(window):
    m = window.model
    assert window.show_variations(show=False) is None      # no layer yet
    m.add_layer("dither.bayer")
    base = m.snapshot()
    dlg = window.show_variations(seed=2, show=False)
    assert len(dlg.options) == 4 and all(b.isEnabled() for b in dlg.buttons)
    first = dlg.options
    dlg.roll(3)
    assert dlg.options != first
    dlg.mode.setCurrentIndex(2)                             # colors only
    assert all(next(n for n in o["stack"] if n["id"] == m.active)["params"]["color_mode"]
               == "color" for o in dlg.options)
    dlg.adopt(1)
    assert m.snapshot() == StackModelLike(dlg.options[1])
    m.undo()
    assert m.snapshot() == base


def StackModelLike(settings):
    from ui.stack_model import StackModel
    return StackModel.with_source(settings)


def test_palette_widget_file_menu(app, tmp_path):
    from ui.param_panel import ParamPanel
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color"))
    w = panel.widgets["colors"]
    got = []
    panel.edited.connect(got.append)
    f = engine.write_palette(tmp_path / "p.gpl", COLORS)
    w._import(str(f))
    assert w.value() == COLORS and got[-1]["colors"] == COLORS
    w._export(str(tmp_path / "out.hex"))
    assert engine.read_palette(tmp_path / "out.hex")[1] == COLORS
    one = engine.write_palette(tmp_path / "one.hex", ["#ff0000"])
    w._import(str(one))
    assert len(w.value()) >= w.min_colors and w.value()[0] == "#ff0000"


def test_thumbnails_render_off_the_ui_thread_only_when_shown(window, app):
    import time
    tab = window.presets_tab
    assert tab.thumbnails_pending() == len(tab.items())     # hidden: nothing rendered yet
    window.show_presets(show=False).show()
    deadline = time.perf_counter() + 60
    slowest = 0.0
    while (tab.thumbnails_pending() or tab._worker.is_alive()) and time.perf_counter() < deadline:
        t = time.perf_counter()
        app.processEvents()
        slowest = max(slowest, time.perf_counter() - t)
        time.sleep(0.005)
    app.processEvents()
    assert tab.thumbnails_pending() == 0
    assert all(it.data(256) in tab.rendered for it in tab.items())
    assert slowest < 0.1, f"UI thread blocked for {slowest:.3f} s"


def test_variations_of_a_simple_dither_all_differ():
    eid = "dither.floyd_steinberg"
    s = {"stack": [dict(engine.make_node(eid), id="n1")]}
    nid = s["stack"][0]["id"]
    for seed in range(1, 6):
        v = [x["stack"][0]["params"] for x in engine.variations(s, nid, 4, seed=seed)]
        assert all(p != s["stack"][0]["params"] for p in v)
        assert len({repr(sorted(p.items())) for p in v}) == 4
