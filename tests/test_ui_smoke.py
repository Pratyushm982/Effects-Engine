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


def test_click_never_renders_a_draft(window, small_image, monkeypatch):
    """Jumping a slider by clicking its bar (button held, no movement) renders
    the full preview at once; a draft is only for a real drag of a slow look."""
    from PySide6.QtWidgets import QApplication as QA
    assert window.open_image(small_image)
    scales = []
    monkeypatch.setattr(window.renderer, "request",
                        lambda src, st, scale, immediate=False: scales.append(scale))
    monkeypatch.setattr(QA, "mouseButtons", staticmethod(lambda: Qt.LeftButton))
    full = window.preview_scale()
    window._dragged, window._full_seconds = False, 5.0        # a click on a slow look
    window.schedule_render()
    window._dragged, window._full_seconds = True, 0.05        # a drag on a fast look
    window.schedule_render()
    window._dragged, window._full_seconds = True, 5.0         # a drag on a slow look
    window.schedule_render()
    assert scales[0] == scales[1] == full
    assert scales[2] == pytest.approx(draft_scale(window.source.shape, full))
    window._refine.stop()


def test_press_and_move_marks_a_drag(window, app):
    from PySide6.QtGui import QMouseEvent as ME
    from PySide6.QtCore import QPointF as P

    def ev(kind, x, buttons):
        return ME(kind, P(x, 5), P(x, 5), Qt.LeftButton, buttons, Qt.NoModifier)

    window.eventFilter(window, ev(QEvent.MouseButtonPress, 10, Qt.LeftButton))
    assert window._dragged is False
    window.eventFilter(window, ev(QEvent.MouseMove, 11, Qt.LeftButton))
    assert window._dragged is False                     # a 1 px wobble is still a click
    window.eventFilter(window, ev(QEvent.MouseMove, 20, Qt.LeftButton))
    assert window._dragged is True
    window.eventFilter(window, ev(QEvent.MouseButtonPress, 30, Qt.LeftButton))
    assert window._dragged is False                     # a new press starts over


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


def test_layer_cards_edit_one_stack(window):
    lp = window.layers_panel
    assert lp.rows() == [] and not lp.empty.isHidden()                 # original picture
    lp.source_card.set_open(True)
    lp.source_card.panel.set_param("contrast", 0.25)
    nid = window.add_effect("dither.white_noise")
    card = lp.card(nid)
    assert card.is_open() and card.panel is not None
    card.panel.set_param("grain", 40)
    card.blend.mode.set_value("screen")
    card.blend.mode.changed.emit("screen")
    assert "Screen" in card.summary.text()
    nid2 = window.model.add_layer("tone.adjust")
    assert lp.rows() == [n["id"] for n in window.model.layers()]
    assert lp.card(nid).is_open() and lp.card(nid2).is_open()           # several open at once
    window.model.update_params(nid2, invert=1.0)
    window.model.set_enabled(nid2, False)
    s = window.model.settings
    assert [n["effect"] for n in s["stack"]] == ["tone.adjust", "dither.white_noise", "tone.adjust"]
    assert s["stack"][0]["params"]["contrast"] == 0.25 and s["stack"][0]["enabled"]
    assert s["stack"][1]["params"]["grain"] == 40 and s["stack"][1]["blend"] == "screen"
    assert s["stack"][2]["params"]["invert"] == 1.0 and not s["stack"][2]["enabled"]
    lp.card(nid).set_open(False)
    lp.rebuild()
    assert not next(c for c in lp.cards if c.node_id == nid).is_open()   # kept closed

def test_effect_picker_steps_within_the_family(window):
    nid = window.add_effect("dither.floyd_steinberg")
    card = window.layers_panel.card(nid)
    fam = engine.get_effect("dither.floyd_steinberg").category
    card.picker.step(1)
    eff = window.model.active_effect()
    assert eff != "dither.floyd_steinberg" and engine.get_effect(eff).category == fam
    assert len(window.model.layers()) == 1                       # stepping swaps the effect
    window.layers_panel.card(nid).select_method("dither.bayer")
    assert window.model.node(nid)["effect"] == "dither.bayer"


def test_add_effect_browser_lists_every_family(window):
    dlg = window.show_add_effect(show=False)
    want = list(dict.fromkeys(e["category"] for e in window.model.pickable()))
    assert dlg.family_names == want
    assert dlg.family_names[:3] == ["Error diffusion", "Noise & space-filling",
                                    "Ordered & threshold"]
    assert len(dlg.visible_ids()) == len([e for e in window.model.pickable()
                                          if e["category"] == "Error diffusion"])
    dlg.search.setText("bayer")
    assert "dither.bayer" in dlg.visible_ids()
    dlg.choose("dither.bayer")
    assert window.model.active_effect() == "dither.bayer"
    dlg._stop = True


def test_drag_reorder_moves_the_layer(window):
    a = window.add_effect("dither.bayer")
    b = window.add_effect("tone.adjust")
    window.layers_panel.list.lay.activate()
    window.model.move_layer(b, 0)
    assert window.layers_panel.rows() == [b, a]

def test_open_preview_and_error(window, small_image, tmp_path):
    assert window.open_image(small_image)
    assert window.wait_for_preview(60) and window.preview is not None
    assert window.preview.shape == (96, 128, 3)
    assert "128" in window.top_bar.file_label.text()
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
    window.open_image(ROOT / "tests" / "data" / "sample.jpg")
    window.wait_for_preview(120)
    nid = window.add_effect("dither.floyd_steinberg")
    panel = window.layers_panel.card(nid).panel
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
    nid = window.add_effect("dither.bayer")
    window.layers_panel.card(nid).panel.set_param("color_mode", "color")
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
    assert smoke_test(str(ROOT / "tests" / "data" / "sample.jpg"), out) == 0
    assert engine.load_image(out).shape[:2] == (1442, 1920)


# -- Phase 6: compare, inspector, undo, stack files, full screen, palette tools ----
def test_compare_modes_and_hold_backslash(window, small_image):
    from PySide6.QtCore import QEvent as E
    from PySide6.QtGui import QKeyEvent
    window.open_image(small_image)
    window.add_effect("dither.floyd_steinberg")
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
    window.add_effect("dither.bayer")
    assert window.undo_action.isEnabled()
    window.undo_action.trigger()
    assert m.layers() == [] and window.redo_action.isEnabled()
    window.redo_action.trigger()
    assert m.active_effect() == "dither.bayer"
    assert window.layers_panel.card().panel is not None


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
    lp = window.layers_panel
    assert lp.isVisible()
    window.toggle_full_screen()
    assert lp.isVisible()                                  # no picture: nothing to show
    window.open_image(small_image)
    window.toggle_full_screen()
    assert window.is_full_screen_preview() and not lp.isVisible()
    assert not window.top_bar.isVisible() and window.leave_full_screen_action.isEnabled()
    window.leave_full_screen_action.trigger()
    assert not window.is_full_screen_preview() and lp.isVisible()

def test_source_card_counts_changes(window):
    card = window.layers_panel.source_card
    assert "untouched" in card.text()
    card.set_open(True)
    card.panel.set_param("contrast", 0.2)
    assert "1 changed" in window.layers_panel.source_card.text()

def test_image_colors_preview_and_pinning(window, small_image):
    window.open_image(small_image)
    nid = window.add_effect("dither.floyd_steinberg")
    tab = window.layers_panel.card(nid)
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


def test_palette_has_no_separate_from_image_button(app):
    # colors from a picture come from Source: Image (no duplicate button on the palette)
    from PySide6.QtWidgets import QToolButton
    spec = engine.get_effect("dither.floyd_steinberg")
    panel = ParamPanel(spec.schema(), dict(spec.defaults(), color_mode="color",
                                           palette="custom", colors=["#000000", "#ffffff"]))
    texts = {b.text() for b in panel.widgets["colors"].findChildren(QToolButton)}
    assert "From image…" not in texts and {"File", "Save to library…"} <= texts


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
    # one Mix in for the layer; its share only shows once a mix shape is picked
    assert vis("mix") and not vis("mix_share")
    panel.set_param("mix", "star")
    assert vis("mix_share")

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


def test_bundled_design_fonts_are_used(app):
    """The Figma fonts ship in ui/resources/fonts and the UI really uses them."""
    from PySide6.QtGui import QFontDatabase, QFontInfo
    from ui import theme
    theme.load_fonts()
    families = set(QFontDatabase.families())
    assert {"Inter", "Space Grotesk", "JetBrains Mono"} <= families
    assert QFontInfo(theme.ui_font()).family() == "Inter"
    assert QFontInfo(theme.title_font()).family() == "Space Grotesk"
    assert QFontInfo(theme.mono_font()).family() == "JetBrains Mono"
    assert QFontInfo(app.font()).family() == "Inter"


def test_mouse_wheel_never_changes_a_closed_dropdown(app):
    from PySide6.QtCore import QPoint, QPointF
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QComboBox, QVBoxLayout, QWidget
    host = QWidget()
    combo = QComboBox(host)
    combo.addItems(["a", "b", "c"])
    QVBoxLayout(host).addWidget(combo)
    host.show()
    combo.setFocus()
    ev = QWheelEvent(QPointF(5, 5), QPointF(5, 5), QPoint(0, 0), QPoint(0, -120),
                     Qt.NoButton, Qt.NoModifier, Qt.NoScrollPhase, False)
    QApplication.sendEvent(combo, ev)
    assert combo.currentIndex() == 0
    host.close()


def test_preview_keeps_updating_during_a_drag(app):
    """Throttle, not debounce: a stream of changes faster than the interval
    still fires renders while it lasts (the preview used to wait for the drag
    to stop)."""
    from ui.render_worker import DEBOUNCE_MS, PreviewRenderer
    r = PreviewRenderer()
    fired = []
    r._fire = lambda: fired.append(time.perf_counter())   # noqa: E731
    img = np.zeros((8, 8, 3), np.uint8)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < DEBOUNCE_MS * 6 / 1000:
        r.request(img, {}, 1.0)
        app.processEvents()
        time.sleep(0.005)
    assert len(fired) >= 3
    r.shutdown()


def test_add_effect_previews_dithers_in_black_and_white():
    from ui.add_effect import preview_settings
    spec = engine.get_effect("dither.floyd_steinberg")
    p = preview_settings({"id": spec.id, "stage": "dither"}, 3)["stack"][0]["params"]
    assert p == {"color_mode": "grayscale"}
    assert preview_settings({"id": "light.glow", "stage": "post"}, 0)["stack"][0]["params"] == {}


def test_presets_window_has_done_and_closes(window):
    pw = window.show_presets(show=False)
    pw.show()
    assert pw.done_button.text() == "Done"
    pw.done_button.click()
    assert not pw.isVisible()


def test_colour_preview_never_shows_as_its_own_window(window, small_image):
    from PySide6.QtWidgets import QApplication as QA
    window.open_image(small_image)
    nid = window.add_effect("dither.bayer")
    window.model.update_params(nid, color_mode="color", color_limit="palette", source="image")
    before = {id(w) for w in QA.topLevelWidgets() if w.isVisible()}
    window.layers_panel.card(nid).select_method("dither.floyd_steinberg")
    for _ in range(5):
        QA.processEvents()
    popped = [w for w in QA.topLevelWidgets() if w.isVisible() and id(w) not in before]
    assert not popped, [type(w).__name__ for w in popped]


def test_theme_editor_fits_the_screen_and_resizes(app):
    from ui import theme
    from ui.appearance import ThemeEditor
    ed = ThemeEditor(theme.current())
    ed.show()
    app.processEvents()
    avail = ed.screen().availableGeometry()
    assert avail.contains(ed.frameGeometry())
    assert ed.isSizeGripEnabled() and ed.body_scroll.widget() is not None
    ed.close()


def test_dialogs_taller_than_the_screen_are_shrunk_onto_it(app):
    from PySide6.QtWidgets import QDialog
    d = QDialog()
    d.resize(600, 5000)
    d.move(-300, 2000)
    d.show()
    app.processEvents()
    assert d.screen().availableGeometry().contains(d.frameGeometry())
    d.close()


def test_drag_shows_no_picture_under_the_mouse(app):
    from ui.layers_panel import blank_drag_pixmap
    img = blank_drag_pixmap().toImage()
    assert (img.width(), img.height()) == (1, 1)
    assert img.pixelColor(0, 0).alpha() == 0


def _layer_drag(router, widget, pos, node_id, kind):
    """Hand `router` a layer drag event of `kind` as Qt would during a real drag:
    on `widget` or its nearest parent that takes drops (`pos` in `widget`'s
    coordinates). Qt drops events sent by hand when no drag is running, so the
    router is called directly. Returns whether the drag was accepted."""
    from PySide6.QtCore import QEvent, QMimeData, QPointF, Qt
    from PySide6.QtGui import QDragMoveEvent, QDropEvent
    from ui.layers_panel import MIME
    while not widget.acceptDrops():
        pos = widget.mapToParent(pos)
        widget = widget.parentWidget()
    md = QMimeData()
    md.setData(MIME, node_id.encode("utf-8"))
    if kind == QEvent.Drop:
        e = QDropEvent(QPointF(pos), Qt.MoveAction, md, Qt.LeftButton, Qt.NoModifier)
    else:
        e = QDragMoveEvent(pos, Qt.MoveAction, md, Qt.LeftButton, Qt.NoModifier, kind)
    e.ignore()
    assert router.eventFilter(widget, e) is True
    return e.isAccepted()


def test_drag_second_layer_to_the_top_anywhere_above(window, app):
    """Dropping the 2nd card over the Source card, the gap above the 1st card or
    a text box inside the open 1st card moves it to the top (these showed the
    "not allowed" cursor before)."""
    from PySide6.QtCore import QEvent, QPoint
    from PySide6.QtWidgets import QLineEdit
    from ui.layers_panel import _DropRouter
    lp = window.layers_panel
    window.resize(1400, 900)
    window.show()
    m = window.model
    a = m.add_layer("dither.ascii")
    b = m.add_layer("tone.adjust")
    lp.card(a)                                                   # first card open
    app.processEvents()
    router = _DropRouter(lp.list)
    text_box = lp.card(a).findChild(QLineEdit)
    assert text_box is not None and text_box.acceptDrops()      # what used to block it
    for target, pos in ((lp.source_card, QPoint(20, 10)),
                        (lp.list, QPoint(20, 2)),
                        (text_box, QPoint(3, 3))):
        assert _layer_drag(router, target, pos, b, QEvent.DragMove), type(target).__name__
        assert not lp.list.marker.isHidden() and lp.list.marker.y() == 0
    far = window.canvas if hasattr(window, "canvas") else None   # outside the column
    if far is not None:
        assert not _layer_drag(router, far, QPoint(5, 5), b, QEvent.DragMove)
    assert _layer_drag(router, text_box, QPoint(3, 3), b, QEvent.Drop)
    app.processEvents()
    assert lp.rows() == [b, a]
    m.undo()
    assert lp.rows() == [a, b]


def test_layer_up_down_buttons(window, app):
    lp = window.layers_panel
    m = window.model
    a = m.add_layer("tone.adjust")
    assert lp.card(a).up_button.isHidden()                       # one layer: nothing to move
    b = m.add_layer("dither.bayer")
    c = m.add_layer("dither.atkinson")
    first, mid, last = (lp.card(n) for n in (a, b, c))
    assert not first.up_button.isEnabled() and first.down_button.isEnabled()
    assert mid.up_button.isEnabled() and mid.down_button.isEnabled()
    assert last.up_button.isEnabled() and not last.down_button.isEnabled()
    lp.card(c).up_button.click()
    assert lp.rows() == [a, c, b] and m.active == c
    lp.card(c).up_button.click()
    assert lp.rows() == [c, a, b]
    lp.card(c).down_button.click()
    assert lp.rows() == [a, c, b]
    m.undo()
    assert lp.rows() == [c, a, b]
