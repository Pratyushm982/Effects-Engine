"""Desktop UI (offscreen): panels, tabs (Effects / Source / Stack), layers,
the color widgets, preview and export."""
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

pytest.importorskip("PySide6")

import engine  # noqa: E402
from engine.core.contract import sample_image  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402
from ui.app import create_app, smoke_test  # noqa: E402
from ui.canvas import from_qimage, to_qimage  # noqa: E402
from ui.main_window import MainWindow  # noqa: E402
from ui.param_panel import ParamPanel  # noqa: E402
from ui.render_worker import draft_scale, preview_scale  # noqa: E402
from ui.stack_model import SOURCE_ID, StackModel  # noqa: E402
from ui.widgets import create, registered_types  # noqa: E402
from ui.widgets.params import (GradientWidget, JumpSlider, PaletteWidget,  # noqa: E402
                               StepperWidget)
from ui.widgets.registry import _Unsupported  # noqa: E402
from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QMouseEvent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def app():
    return create_app()


@pytest.fixture
def window(app, tmp_path):
    w = MainWindow(headless=True)
    w.show()
    yield w
    w.close()
    app.processEvents()


@pytest.fixture
def small_image(tmp_path):
    p = tmp_path / "small.png"
    engine.save_image(sample_image(96, 128), p)
    return p


def all_param_specs():
    return [p for e in engine.list_effects() for p in e["params"]]


def test_every_param_type_has_a_widget(app):
    types = {p["type"] for p in all_param_specs()}
    assert types <= set(registered_types())
    for spec in all_param_specs():
        w = create(spec)
        assert not isinstance(w, _Unsupported), spec["type"]
        assert w.value() == spec["default"], spec["name"]


@pytest.mark.parametrize("eid", [e["id"] for e in engine.list_effects()])
def test_panel_is_generated_for_every_effect(app, eid):
    schema = engine.get_effect(eid).schema()
    spec = engine.get_effect(eid)
    panel = ParamPanel(schema, spec.defaults())
    assert set(panel.widgets) == {p["name"] for p in schema["params"]}
    assert panel.values() == spec.defaults()
    got = []
    panel.edited.connect(got.append)
    for p in spec.params:
        for v in p.extremes()[:2]:
            panel.set_param(p.name, v)
    assert got and all(len(d) >= 1 for d in got)
    engine.validate_settings({"schema": 1, "seed": 1,
                              "stack": [{"effect": eid, "params": panel.values()}]})


def test_show_if_follows_the_color_group(app):
    spec = engine.get_effect("dither.bayer")
    panel = ParamPanel(spec.schema(), spec.defaults())
    vis = lambda n: not panel.widgets[n].isHidden()  # noqa: E731
    assert vis("dark") and not vis("source") and not vis("palette") and not vis("bit_depth")
    panel.set_param("color_mode", "color")
    assert not vis("dark") and vis("source") and vis("palette") and vis("colors")
    assert not vis("count") and not vis("stops")
    panel.set_param("source", "gradient")
    assert vis("gradient") and vis("stops") and vis("count") and not vis("palette")
    panel.set_param("color_limit", "bit_depth")
    assert vis("bit_depth") and not vis("red_bits") and not vis("stops")
    panel.set_param("bit_depth", "custom")
    assert vis("red_bits") and isinstance(panel.widgets["red_bits"], StepperWidget)


def test_preset_fills_and_custom_switch(app):
    from engine.color.palettes import get_palette
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color"))
    got = []
    panel.edited.connect(got.append)
    panel.set_param("palette", "neon6")
    assert got[-1] == {"palette": "neon6", "colors": get_palette("neon6")}
    assert panel.widgets["colors"].value() == get_palette("neon6")
    panel.set_param("colors", ["#000000", "#ff0000", "#ffffff"])
    assert got[-1] == {"colors": ["#000000", "#ff0000", "#ffffff"], "palette": "custom"}
    assert panel.widgets["palette"].value() == "custom"


def test_palette_stepper_resizes_and_restores(app):
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color", palette="neon6",
                                           colors=__import__("engine.color.palettes", fromlist=[
                                               "get_palette"]).get_palette("neon6")))
    w = panel.widgets["colors"]
    assert isinstance(w, PaletteWidget) and w.stepper.value() == 6
    original = w.value()
    w.stepper.spin.setValue(3)
    assert len(panel.values()["colors"]) == 3 and panel.values()["palette"] == "custom"
    w.stepper.spin.setValue(6)
    assert panel.values()["colors"] == original      # resized from the last hand-made palette


def _mouse(t, x, y):
    btn = Qt.LeftButton
    return QMouseEvent(t, QPointF(x, y), QPointF(x, y), btn,
                       Qt.NoButton if t == QEvent.MouseButtonRelease else btn, Qt.NoModifier)


def test_gradient_editor_midpoints_stops_and_save(app, monkeypatch):
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color",
                                           source="gradient"))
    panel.resize(320, 900)
    panel.show()
    got = []
    panel.edited.connect(got.append)
    w = panel.widgets["stops"]
    assert isinstance(w, GradientWidget)
    ed = w.editor
    n0 = len(w.value())
    x = ed._mid_x(0)                                  # drag the first midpoint right
    ed.mousePressEvent(_mouse(QEvent.MouseButtonPress, x, 4))
    ed.mouseMoveEvent(_mouse(QEvent.MouseMove, x + 15, 4))
    ed.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, x + 15, 4))
    assert got[-1]["gradient"] == "custom" and len(got[-1]["stops"][0]) == 3
    assert got[-1]["stops"][0][2] > 0.5
    y = ed.MID_H + ed.BAR_H + 6                       # click below the bar: new stop
    ed.mousePressEvent(_mouse(QEvent.MouseButtonPress, ed._x(0.93), y))
    ed.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, ed._x(0.93), y))
    assert len(panel.values()["stops"]) == n0 + 1
    ed.remove_selected()
    assert len(panel.values()["stops"]) == n0
    before = panel.values()["stops"]
    w._reverse()
    assert panel.values()["stops"][0][1] == before[-1][1]
    panel.set_param("count", 6)
    assert ed.samples == 6
    monkeypatch.setattr("ui.widgets.params.QInputDialog.getText",
                        lambda *a, **k: ("UI Saved Gradient", True))
    w._save()
    assert got[-1] == {"gradient": "user.ui_saved_gradient"}
    assert "user.ui_saved_gradient" in panel.widgets["gradient"].options
    engine.validate_settings({"schema": 1, "seed": 1, "stack": [
        {"effect": "dither.floyd_steinberg", "params": panel.values()}]})


def test_jump_slider_moves_to_the_click(app):
    s = JumpSlider(Qt.Horizontal)
    s.setRange(0, 100)
    s.resize(200, 20)
    s.show()
    s.mousePressEvent(_mouse(QEvent.MouseButtonPress, 150, 10))
    s.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, 150, 10))
    assert 65 <= s.value() <= 85


def test_draft_scale():
    assert draft_scale((2000, 3000), 0.5) == pytest.approx(0.25)
    assert draft_scale((400, 600), 1.0) == pytest.approx(0.8)    # never below 480 px
    assert draft_scale((200, 300), 1.0) == pytest.approx(1.0)


def test_section_counter_and_reset(app):
    spec = engine.get_effect("tone.adjust")
    panel = ParamPanel(spec.schema(), spec.defaults())
    panel.set_param("gamma", 2.0)
    panel.set_param("black_point", 0.1)
    assert panel.changed_count("Levels") == 2
    assert panel.sections["Levels"].counter.text() == "2 changed"
    got = []
    panel.edited.connect(got.append)
    panel.reset_group("Levels")
    assert got == [{"gamma": 1.0, "black_point": 0.0}]
    assert panel.changed_count("Levels") == 0


def test_stack_model_layers(app):
    m = StackModel()
    ids = lambda: [n["id"] for n in m.settings["stack"]]  # noqa: E731
    assert ids() == [SOURCE_ID] and m.layers() == [] and m.active is None   # no effect by default
    assert m.node(SOURCE_ID)["enabled"] is False
    m.update_params(SOURCE_ID, contrast=0.3)
    assert m.node(SOURCE_ID)["enabled"] is True
    m.update_params(SOURCE_ID, contrast=0.0)
    a = m.set_layer_effect("dither.bayer")
    m.update_params(a, color_mode="color", palette="neon6")
    assert m.set_layer_effect("dither.atkinson") == a                      # same layer
    assert m.node(a)["effect"] == "dither.atkinson"
    assert m.node(a)["params"]["palette"] == "neon6"                       # color group kept
    b = m.add_layer("tone.adjust")
    assert [n["id"] for n in m.layers()] == [a, b] and m.active == b
    m.move_layer(b, 0)
    assert [n["id"] for n in m.layers()] == [b, a]
    m.set_blend(a, blend="multiply", opacity=0.5)
    assert m.node(a)["blend"] == "multiply" and m.node(a)["opacity"] == 0.5
    c = m.duplicate(a)
    assert m.node(c)["params"] == m.node(a)["params"] and len(m.layers()) == 3
    m.remove_node(c)
    m.set_active(a)
    m.set_layer_effect(None)
    assert [n["id"] for n in m.layers()] == [b]


def test_tabs_edit_one_stack(window):
    sb = window.sidebar
    assert [sb.tabs.tabText(i) for i in range(sb.tabs.count())] == ["Effects", "Source", "Stack",
                                                                     "Presets"]
    assert sb.effects_tab.panel is None                                    # original picture
    sb.source_tab.panel.set_param("contrast", 0.25)
    sb.effects_tab.select_method("dither.white_noise")
    sb.effects_tab.panel.set_param("grain", 40)
    sb.effects_tab.blend.mode.set_value("screen")
    sb.effects_tab.blend.mode.changed.emit("screen")
    nid = window.model.add_layer("tone.adjust")
    assert sb.stack_tab.rows() == [n["id"] for n in window.model.layers()]
    window.model.update_params(nid, invert=1.0)
    window.model.set_enabled(nid, False)
    s = window.model.settings
    assert [n["effect"] for n in s["stack"]] == ["tone.adjust", "dither.white_noise", "tone.adjust"]
    assert s["stack"][0]["params"]["contrast"] == 0.25 and s["stack"][0]["enabled"]
    assert s["stack"][1]["params"]["grain"] == 40 and s["stack"][1]["blend"] == "screen"
    assert s["stack"][2]["params"]["invert"] == 1.0 and not s["stack"][2]["enabled"]


def test_method_picker_and_stack_menu(window):
    tab = window.sidebar.effects_tab
    tab.select_method("dither.floyd_steinberg")
    assert window.model.active_effect() == "dither.floyd_steinberg"
    tab.step(1)
    assert window.model.active_effect() != "dither.floyd_steinberg"
    assert len(window.model.layers()) == 1                       # stepping swaps the method
    menu = window.sidebar.stack_tab.add_button.menu()
    sections = [a.text() for a in menu.actions() if a.isSeparator() and a.text()]
    assert sections[:3] == ["Grain", "Retro pixels", "Print & dots"]
    next(a for a in menu.actions() if not a.isSeparator()).trigger()
    assert len(window.model.layers()) == 2


def test_open_preview_and_error(window, small_image, tmp_path):
    assert window.open_image(small_image)
    assert window.wait_for_preview(60) and window.preview is not None
    assert window.preview.shape == (96, 128, 3)
    assert "128" in window.bottom_bar.file_label.text()
    bad = tmp_path / "broken.png"
    bad.write_bytes(b"not an image")
    assert not window.open_image(bad)
    assert window.last_error and "Could not open image" in window.last_error
    assert window.source.shape == (96, 128, 3)          # old image kept
    window.remove_image()
    assert window.source is None and not window.canvas.has_image()


def test_paste_image(window):
    img = sample_image(40, 60)
    QApplication.clipboard().setImage(to_qimage(img))
    window.paste()
    assert window.source is not None and window.source.shape[:2] == (40, 60)
    assert np.array_equal(from_qimage(to_qimage(img)), img)


def test_preview_is_capped_and_scaled(window):
    window.set_source(np.zeros((2000, 3200, 3), np.uint8), "big")
    assert preview_scale(window.source.shape) == pytest.approx(0.5)
    assert window.wait_for_preview(120)
    assert max(window.preview.shape[:2]) <= 1600


def test_slider_drag_never_blocks_ui_thread(window):
    window.open_image(ROOT / "assets" / "test.jpg")
    window.wait_for_preview(120)
    window.sidebar.effects_tab.select_method("dither.floyd_steinberg")
    panel = window.sidebar.effects_tab.panel
    slowest = 0.0
    for i in range(40):  # a fast drag: many edits while renders run in the worker
        t = time.perf_counter()
        panel.set_param("amount", 20 + i * 2)
        QApplication.processEvents()
        slowest = max(slowest, time.perf_counter() - t)
    assert slowest < 0.1, f"UI thread blocked for {slowest:.3f} s"
    assert window.wait_for_preview(120)
    # the shown preview is the render of the final settings (stale renders skipped)
    pipe = engine.Pipeline().set_source(window.source)
    expected = pipe.render(window.model.snapshot(), window.preview_scale())
    assert np.array_equal(window.preview, expected)


def test_export_matches_engine_render(window, small_image, tmp_path):
    window.open_image(small_image)
    window.sidebar.effects_tab.select_method("dither.bayer")
    window.sidebar.effects_tab.panel.set_param("color_mode", "color")
    out = tmp_path / "export.png"
    assert window.export(out, "png", wait=True)
    assert window.last_export == str(out)
    saved = engine.load_image(out)
    assert np.array_equal(saved, engine.render(window.source, window.model.snapshot(), 1.0))
    assert window.export(tmp_path / "export.jpg", "jpg", wait=True)
    assert engine.load_image(tmp_path / "export.jpg").shape == window.source.shape


def test_canvas_zoom(window, small_image):
    window.open_image(small_image)
    window.wait_for_preview(60)
    c = window.canvas
    c.actual_size()
    assert c.zoom == 1.0 and window.toolbar.percent.text() == "100%"
    c.zoom_in()
    assert c.zoom > 1.0
    c.fit()
    assert c.fit_mode


def test_smoke_test_in_process(app, tmp_path):
    out = tmp_path / "smoke.png"
    assert smoke_test(str(ROOT / "assets" / "test.jpg"), out) == 0
    assert engine.load_image(out).shape[:2] == (2245, 1587)


# -- Phase 6: compare, inspector, undo, stack files, full screen, palette tools ----
def test_compare_modes_and_hold_backslash(window, small_image):
    from PySide6.QtCore import QEvent as E
    from PySide6.QtGui import QKeyEvent
    window.open_image(small_image)
    window.sidebar.effects_tab.select_method("dither.floyd_steinberg")
    assert window.wait_for_preview(60)
    c, tb = window.canvas, window.toolbar
    assert c.compare == "off" and not c.showing_original()
    tb.original.setChecked(True)
    assert c.compare == "original" and c.showing_original()
    tb.split.setChecked(True)
    assert c.compare == "split" and not tb.original.isChecked() and not c.showing_original()
    c.split = 0.5
    assert c._shows_original_at(10) and not c._shows_original_at(120)
    x = c._divider_x()                                    # drag the divider
    y = c.height() / 2
    c.mousePressEvent(_mouse(QEvent.MouseButtonPress, x, y))
    c.mouseMoveEvent(_mouse(QEvent.MouseMove, x + 30, y))
    c.mouseReleaseEvent(_mouse(QEvent.MouseButtonRelease, x + 30, y))
    assert c.split > 0.5
    tb.split.setChecked(False)
    assert c.compare == "off"
    window.eventFilter(c, QKeyEvent(E.KeyPress, Qt.Key_Backslash, Qt.NoModifier, "\\"))
    assert c.showing_original()
    window.eventFilter(c, QKeyEvent(E.KeyRelease, Qt.Key_Backslash, Qt.NoModifier, "\\"))
    assert not c.showing_original()
    c.grab()                                               # paints every mode without error


def test_pixel_inspector(window, small_image):
    window.open_image(small_image)
    assert window.wait_for_preview(60)
    c = window.canvas
    window.toolbar.inspect.setChecked(True)
    got = []
    c.pixel_hovered.connect(got.append)
    pos = c.offset + QPointF(5.5 * c.zoom, 7.5 * c.zoom)
    c.mouseMoveEvent(_mouse(QEvent.MouseMove, pos.x(), pos.y()))
    x, y, rgb = got[-1]
    assert (x, y) == (5, 7)
    assert rgb == tuple(int(v) for v in window.preview[7, 5, :3])
    c.grab()
    c.mouseMoveEvent(_mouse(QEvent.MouseMove, 1, 1))     # outside the image
    assert got[-1] is None


def test_undo_redo_actions(window):
    m = window.model
    assert not window.undo_action.isEnabled()
    window.sidebar.effects_tab.select_method("dither.bayer")
    assert window.undo_action.isEnabled()
    window.undo_action.trigger()
    assert m.layers() == [] and window.redo_action.isEnabled()
    window.redo_action.trigger()
    assert m.active_effect() == "dither.bayer"
    assert window.sidebar.effects_tab.panel is not None


def test_stack_file_round_trip_renders_identically(window, small_image, tmp_path):
    window.open_image(small_image)
    m = window.model
    a = m.set_layer_effect("dither.atkinson")
    m.update_params(a, color_mode="color", palette="neon6")
    b = m.add_layer("dither.line_screen")
    m.set_blend(b, blend="multiply", opacity=0.5)
    path = tmp_path / "look.json"
    assert window.save_stack(path)
    expected = engine.render(window.source, m.snapshot())
    m.set_layer_effect(None)
    m.set_layer_effect(None)
    assert window.open_stack(path)
    assert np.array_equal(engine.render(window.source, m.snapshot()), expected)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    assert not window.open_stack(bad) and "Could not open stack" in window.last_error


def test_full_screen_preview(window, small_image):
    assert window.sidebar.isVisible()
    window.toggle_full_screen()
    assert window.sidebar.isVisible()                      # no picture: nothing to show
    window.open_image(small_image)
    window.toggle_full_screen()
    assert window.is_full_screen_preview() and not window.sidebar.isVisible()
    assert not window.bottom_bar.isVisible() and window.leave_full_screen_action.isEnabled()
    window.leave_full_screen_action.trigger()
    assert not window.is_full_screen_preview() and window.sidebar.isVisible()


def test_stack_tab_source_row(window):
    sb = window.sidebar
    assert "untouched" in sb.stack_tab.source_row.text()
    sb.source_tab.panel.set_param("contrast", 0.2)
    assert "1 changed" in sb.stack_tab.source_row.text()
    sb.stack_tab.source_row.click()
    assert sb.tabs.currentWidget() is sb.source_tab


def test_image_colors_preview_and_pinning(window, small_image):
    window.open_image(small_image)
    tab = window.sidebar.effects_tab
    tab.select_method("dither.floyd_steinberg")
    tab.panel.set_param("color_mode", "color")
    tab.panel.set_param("source", "image")
    tab.panel.set_param("count", 5)
    pv = tab.color_preview
    assert pv is not None and not pv.isHidden() and len(pv.colors) == 5
    c = pv.colors[2]
    pv.toggle_pin(c)
    node = window.model.active_node()
    assert node["params"]["locked"] == [c]
    assert c in tab.color_preview.colors
    tab.color_preview.toggle_pin(c)
    assert window.model.active_node()["params"]["locked"] == []
    shown = list(tab.color_preview.colors)
    tab.color_preview.use_as_custom()
    p = window.model.active_node()["params"]
    assert p["source"] == "palette" and p["palette"] == "custom" and p["colors"] == shown
    tab.panel.set_param("source", "gradient")
    assert tab.color_preview.colors == engine.sample_gradient(
        window.model.active_node()["params"]["stops"], 5)
    tab.panel.set_param("source", "palette")
    assert tab.color_preview.isHidden()


def test_palette_from_another_image(app, tmp_path):
    img = np.zeros((40, 40, 3), np.uint8)
    img[:20] = (255, 0, 0)
    img[20:] = (0, 0, 255)
    p = tmp_path / "two.png"
    engine.save_image(img, p)
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color",
                                           palette="custom", colors=["#000000", "#ffffff"]))
    panel.widgets["colors"]._from_image(str(p))
    assert sorted(panel.values()["colors"]) == ["#0000ff", "#ff0000"]
    assert panel.values()["palette"] == "custom"


def test_shape_dither_band_range_bar_follows_band_count_and_drags(app):
    from ui.widgets.params import FileTextWidget, SplitsWidget
    spec = engine.get_effect("dither.shapes")
    panel = ParamPanel(spec.schema(), spec.defaults())
    panel.resize(320, 900)
    panel.show()
    bar = panel.widgets["band_ranges"]
    assert isinstance(bar, SplitsWidget) and isinstance(panel.widgets["custom_1"], FileTextWidget)
    vis = lambda n: not panel.widgets[n].isHidden()  # noqa: E731
    # size mode: no band controls, and the Band N sections are hidden too
    assert not vis("band_ranges") and panel.sections["Band 1"].isHidden()
    panel.set_param("mode", "bands")
    assert vis("band_ranges") and not panel.sections["Band 4"].isHidden()
    assert panel.sections["Band 5"].isHidden()
    assert bar.value() == [25.0, 50.0, 75.0]
    panel.set_param("bands", 6)
    assert not panel.sections["Band 6"].isHidden()
    assert bar.value() == engine.split_cuts([], 6) and len(bar.bar.cuts) == 5
    # mix share only shows once a mix shape is picked
    assert not vis("band_2_mix_share")
    panel.set_param("band_2_mix", "star")
    assert vis("band_2_mix_share")

    got = []
    panel.edited.connect(got.append)
    b = bar.bar
    b.resize(300, 30)
    x0 = b._x(b.cuts[0])

    def mouse(kind, x, button=Qt.LeftButton):
        return QMouseEvent(kind, QPointF(x, 10), QPointF(x, 10), button, button, Qt.NoModifier)

    b.mousePressEvent(mouse(QEvent.MouseButtonPress, x0))
    b.mouseMoveEvent(mouse(QEvent.MouseMove, x0 + 30, Qt.NoButton))
    b.mouseReleaseEvent(mouse(QEvent.MouseButtonRelease, x0 + 30))
    cuts = got[-1]["band_ranges"]
    assert len(cuts) == 5 and cuts[0] > engine.split_cuts([], 6)[0] and cuts == sorted(cuts)
    # a handle can't pass its neighbour
    x1 = b._x(b.cuts[1])
    b.mousePressEvent(mouse(QEvent.MouseButtonPress, x1))
    b.mouseMoveEvent(mouse(QEvent.MouseMove, 0, Qt.NoButton))
    assert b.cuts[1] >= b.cuts[0] + 2.0
    b.mouseReleaseEvent(mouse(QEvent.MouseButtonRelease, 0))
    b.mouseDoubleClickEvent(mouse(QEvent.MouseButtonDblClick, 50))
    assert got[-1]["band_ranges"] == engine.split_cuts([], 6)
    # the panel's values still render
    engine.render(sample_image(48, 64), {"stack": [{"effect": "dither.shapes",
                                                    "params": panel.values()}]})
    panel.close()
