"""Application start-up (logging, crash dialog, JIT warm-up), our dark style,
and the offscreen smoke test."""
from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtGui import QColor, QIcon, QPalette
from PySide6.QtWidgets import QApplication

import engine

from .main_window import APP_NAME, MEMORY_HINT, MainWindow
from .winperf import disable_power_throttling

ROOT = Path(__file__).resolve().parents[1]
FROZEN = bool(getattr(sys, "frozen", False))
# Where the smoke test writes: the repo when running from source, the current
# folder for the frozen exe (its own folder may be read-only).
WORK = Path.cwd() if FROZEN else ROOT

ACCENT = "#ff7a45"
STYLE = """
QWidget { color: #e6e7eb; font-size: 12px; }
QMainWindow, #tabPage, QScrollArea, QScrollArea > QWidget > QWidget { background: #1a1b20; }
#sidebar { background: #1a1b20; border-left: 1px solid #2c2e36; }
#sidebarHeader { background: #1f2026; border-bottom: 1px solid #2c2e36; }
#appTitle { font-size: 14px; font-weight: 600; }
QTabWidget::pane { border: none; }
QTabBar::tab { background: transparent; color: #9a9da8; padding: 8px 14px; border: none;
               border-bottom: 2px solid transparent; }
QTabBar::tab:selected { color: #ffffff; border-bottom: 2px solid ACCENT; }
QTabBar::tab:hover { color: #ffffff; }
#section { background: #212228; border: 1px solid #2c2e36; border-radius: 8px; }
#subsection { background: transparent; border-top: 1px solid #2c2e36; }
#effectCard { background: #212228; border: 1px solid #34363f; border-radius: 8px; }
#sectionToggle { background: transparent; border: none; font-weight: 600; color: #e6e7eb; }
#changedCounter { color: ACCENT; font-size: 11px; }
#paramName { color: #c9cbd3; }
#paramInfo { color: #6f7280; }
#paramValue { color: #9a9da8; font-family: Consolas, monospace; }
#helpText { color: #8a8d98; }
QSlider::groove:horizontal { height: 4px; background: #3a3c46; border-radius: 2px; }
QSlider::sub-page:horizontal { background: ACCENT; border-radius: 2px; }
QSlider::handle:horizontal { background: #f2f2f5; width: 12px; margin: -5px 0; border-radius: 6px; }
QPushButton, QToolButton, QComboBox { background: #2a2c34; border: 1px solid #3a3c46;
               border-radius: 6px; padding: 4px 10px; }
QPushButton:hover, QToolButton:hover, QComboBox:hover { border-color: #565966; }
QPushButton:disabled { color: #5d606b; }
QPushButton#segment { border-radius: 0; padding: 4px 6px; }
QPushButton#segment:checked { background: ACCENT; border-color: ACCENT; color: #16171b; }
QPushButton#primaryButton { background: ACCENT; border-color: ACCENT; color: #16171b;
               font-weight: 600; }
QPushButton#primaryButton:disabled { background: #2a2c34; border-color: #3a3c46;
               color: #5d606b; }
QToolButton#swatch { border: 1px solid #555866; border-radius: 4px; padding: 0; }
QToolButton#swatchPinned { border: 2px solid ACCENT; border-radius: 4px; padding: 0;
               color: #ffffff; font-weight: 700; }
QPushButton#sourceRow { background: #212228; border: 1px solid #2c2e36; border-radius: 6px;
               padding: 10px 8px; text-align: left; }
#canvasToolbar QToolButton:checked { background: ACCENT; color: #16171b; border-radius: 4px; }
QToolButton#removeButton, QToolButton#resetButton { background: transparent; border: none;
               color: #8a8d98; padding: 2px 4px; }
QToolButton#removeButton:hover, QToolButton#resetButton:hover { color: #ffffff; }
QToolButton#stepButton { padding: 1px 7px; min-width: 12px; }
QToolButton#smallButton { padding: 2px 8px; font-size: 11px; }
QSpinBox, QLineEdit { background: #2a2c34; border: 1px solid #3a3c46; border-radius: 6px;
               padding: 3px 4px; }
#layerList { background: transparent; border: none; }
#layerList::item { border: 1px solid #2c2e36; border-radius: 6px; margin: 2px 0; }
#layerList::item:selected { border-color: ACCENT; background: #24252c; }
QToolButton#addEffect { background: transparent; border: 1px dashed #4a4d58; padding: 8px; }
#canvasToolbar { background: rgba(31, 32, 38, 220); border: 1px solid #34363f;
               border-radius: 8px; }
#canvasToolbar QToolButton { background: transparent; border: none; padding: 3px 7px; }
#bottomBar { background: #1f2026; border-top: 1px solid #2c2e36; }
#playbackBar { background: #1c1d22; border-top: 1px solid #2c2e36; }
QPushButton#animateButton:checked, QToolButton#playButton:checked { background: ACCENT;
               border-color: ACCENT; color: #16171b; }
#fileLabel { color: #b5b8c2; }
QStatusBar { background: #16171b; color: #8a8d98; }
QMenu { background: #24252c; border: 1px solid #3a3c46; }
QMenu::item:selected { background: #34363f; }
QMenu::section { color: #8a8d98; padding: 4px 8px; font-weight: 600; }
QCheckBox::indicator { width: 14px; height: 14px; }
QScrollBar:vertical { background: transparent; width: 8px; }
QScrollBar::handle:vertical { background: #3a3c46; border-radius: 4px; min-height: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { height: 0; }
""".replace("ACCENT", ACCENT)


def create_app(argv=None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        disable_power_throttling()     # full speed even when the window is in the background
        app = QApplication(list(argv or sys.argv[:1]))
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(engine.__version__)
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "resources" / "e2.ico")))
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in [(QPalette.Window, "#1a1b20"), (QPalette.Base, "#16171b"),
                        (QPalette.AlternateBase, "#212228"), (QPalette.Button, "#2a2c34"),
                        (QPalette.Text, "#e6e7eb"), (QPalette.WindowText, "#e6e7eb"),
                        (QPalette.ButtonText, "#e6e7eb"), (QPalette.Highlight, ACCENT),
                        (QPalette.HighlightedText, "#16171b"), (QPalette.ToolTipBase, "#24252c"),
                        (QPalette.ToolTipText, "#e6e7eb")]:
        pal.setColor(role, QColor(color))
    app.setPalette(pal)
    app.setStyleSheet(STYLE)
    return app


# -- logging and crashes ------------------------------------------------------------------------
LOG_NAME = "effects_engine.log"
log = logging.getLogger("effects_engine")


def log_dir() -> Path:
    from engine.core.userdata import user_dir
    return user_dir("logs")


def setup_logging() -> Path | None:
    """Log to effects_engine.log in the user's logs folder (APPDATA, EffectsEngine,
    logs; rotated at 1 MB, 3 old files kept). Returns the log file, or None if the
    folder can't be made."""
    try:
        d = log_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / LOG_NAME
        if not any(isinstance(h, logging.handlers.RotatingFileHandler)
                   for h in log.handlers):
            h = logging.handlers.RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3,
                                                     encoding="utf-8")
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(threadName)s: "
                                             "%(message)s"))
            log.addHandler(h)
        log.setLevel(logging.INFO)
        return path
    except OSError:
        return None


def log_path() -> Path:
    return log_dir() / LOG_NAME





def crash_message(exc_type, exc, tb) -> str:
    """Log an unexpected error and return the text for the crash dialog."""
    text = "".join(traceback.format_exception(exc_type, exc, tb))
    log.error("unexpected error\n%s", text)
    if issubclass(exc_type, MemoryError):
        what = MEMORY_HINT
    else:
        what = f"{exc_type.__name__}: {exc}"
    return (f"Something went wrong.\n\n{what}\n\nThe details are in the log file:\n"
            f"{log_path()}\n\nYour work is still open; save your stack if you can.")


def install_crash_handler() -> None:
    """Unexpected errors (UI thread or worker threads) are logged and shown in
    a dialog with the log path instead of closing the app."""
    def hook(exc_type, exc, tb):
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        msg = crash_message(exc_type, exc, tb)
        app = QApplication.instance()
        if app is not None and threading.current_thread() is threading.main_thread()                 and app.platformName() != "offscreen":
            from PySide6.QtWidgets import QMessageBox
            QMessageBox.critical(None, "Effects Engine: unexpected error", msg)
        else:
            print(msg, file=sys.stderr)

    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)


def start_warm_up() -> threading.Thread:
    """Compile (or load from the cache) every Numba kernel on a background
    thread, so the first use of a method is not slow."""
    def work():
        try:
            log.info("JIT warm-up done in %.2f s", engine.warm_up())
        except Exception:                    # never fatal
            log.exception("JIT warm-up failed")

    t = threading.Thread(target=work, name="jit-warm-up", daemon=True)
    t.start()
    return t


def run(image: str | None = None) -> int:
    path = setup_logging()
    install_crash_handler()
    log.info("start %s %s (Python %s), log %s", APP_NAME, engine.__version__,
             sys.version.split()[0], path)
    app = create_app()
    win = MainWindow()
    win.show()
    start_warm_up()
    if image:
        win.open_image(image)
    code = app.exec()
    log.info("exit %s", code)
    return code


def _stack_checks(win: MainWindow, out_path: Path) -> bool:
    from .stack_model import SOURCE_ID
    m = win.model
    m.update_params(SOURCE_ID, contrast=0.2)
    a = m.set_layer_effect("dither.floyd_steinberg")
    b = m.add_layer("dither.bayer")
    m.set_blend(b, blend="multiply", opacity=0.6)
    before = m.snapshot()
    ok = [n["effect"] for n in before["stack"]] == ["tone.adjust", "dither.floyd_steinberg",
                                                    "dither.bayer"]
    m.move_layer(b, 0)
    ok &= [n["id"] for n in m.layers()] == [b, a]
    m.set_enabled(a, False)
    ok &= not m.node(a)["enabled"]
    m.undo()
    m.undo()
    ok &= m.snapshot() == before
    stack_file = Path(out_path).with_name("smoke_stack.json")
    win.save_stack(stack_file)
    m.set_layer_effect(None)
    ok &= win.open_stack(stack_file) and m.snapshot() == before
    print(f"smoke: 3-node stack, reorder, toggle, undo x2, stack file round trip: "
          f"{'ok' if ok else 'FAILED'}")
    return bool(ok)


def _preset_checks(win: MainWindow) -> bool:
    """Apply a built-in preset, then adopt a variation of its last layer and undo it."""
    m = win.model
    tab = win.sidebar.presets_tab
    pid = "example-neon-ridgeline"
    ok = tab.apply(pid)
    want = [n["effect"] for n in engine.preset_settings(pid)["stack"]]
    ok &= [n["effect"] for n in m.snapshot()["stack"]] == want
    applied = m.snapshot()
    dlg = win.show_variations(seed=1, show=False)
    ok &= dlg is not None and len(dlg.options) == 6
    if ok:
        dlg.adopt(2)
        node = m.active_node()
        chosen = next(n for n in dlg.options[2]["stack"] if n["id"] == node["id"])
        ok &= node["params"] == engine.validate_settings(dlg.options[2])["stack"][-1]["params"]             and node["params"] == chosen["params"] and m.snapshot() != applied
        m.undo()
        ok &= m.snapshot() == applied
    tab.finish_thumbnails()
    print(f"smoke: preset {pid} applied, variation adopted and undone: {'ok' if ok else 'FAILED'}")
    return bool(ok)


def _clipboard_check(win: MainWindow, expected) -> bool:
    """Copy result (the bottom bar's Copy / Ctrl+Shift+C), then read the clipboard."""
    from .canvas import from_qimage
    QApplication.clipboard().clear()
    copied = win.copy_result(wait=True)
    got = from_qimage(QApplication.clipboard().image())
    ok = bool(copied) and got.shape == expected.shape and np.array_equal(got, expected)
    print(f"smoke: copied result to the clipboard, matches engine.render: {ok}")
    return ok


def _animation_check(win: MainWindow, out_path: Path) -> bool:
    """Animate the still (4 frames, hue moving), export a small GIF, check that
    it has 4 frames and that its first frame matches the engine, then turn
    Animate off again."""
    pb = win.playback
    win.bottom_bar.animate_button.setChecked(True)
    pb.bar.frames.setValue(4)
    pb.set_tracks([{"node": win.model.snapshot()["stack"][0]["id"], "param": "hue",
                    "mode": "ramp", "from": -180, "to": 180}])
    gif = out_path.with_name(out_path.stem + "_anim.gif")
    pb.export(gif, "gif", wait=True, scale=0.1)
    ok = pb.last_export is not None
    if ok:
        from engine.io.gif_io import read_gif
        frames = read_gif(gif)[0]
        src = pb.frame_source()
        first = engine.render_frame(src, pb.settings(win.model.snapshot()), 0, 0.1)
        ok = len(frames) == 4 and frames[0].shape[:2] == first.shape[:2]
        print(f"smoke: animated GIF {gif.name}: {len(frames)} frames, "
              f"{frames[0].shape[1]}x{frames[0].shape[0]}")
    else:
        print(f"smoke: animation export failed ({win.last_error})", file=sys.stderr)
    pb.set_tracks([])
    win.bottom_bar.animate_button.setChecked(False)
    return ok and not pb.active


def _video_check(win: MainWindow, out_path: Path) -> bool:
    """Write a 6-frame clip through ffmpeg, open it, set In/Out to frames 3-5
    and export an MP4: proves the bundled ffmpeg can encode and decode."""
    from engine.io.video_io import VideoWriter, video_info
    clip = out_path.with_name(out_path.stem + "_clip.mp4")
    w = VideoWriter(clip, (96, 64), 12)
    for i in range(6):
        img = np.full((64, 96, 3), 30, np.uint8)
        img[:, i * 12: i * 12 + 12] = 230
        w.write(img)
    w.close()
    if not win.open_image(clip):
        print(f"smoke: video open failed ({win.last_error})", file=sys.stderr)
        return False
    pb = win.playback
    pb.set_frame(2)
    pb.set_in()
    pb.set_frame(4)
    pb.set_out()
    out = out_path.with_name(out_path.stem + "_video.mp4")
    pb.export(out, "video", wait=True)
    if pb.last_export is None:
        print(f"smoke: video export failed ({win.last_error})", file=sys.stderr)
        return False
    info = video_info(out)
    print(f"smoke: video {out.name}: {info.frames} frames, {info.size[0]}x{info.size[1]}, "
          f"{info.fps:g} fps")
    return info.frames == 3


def smoke_test(image: str | None, out_path: Path | None = None) -> int:
    """Offscreen check: load the image, build a 3-node stack (Source + Floyd-
    Steinberg + Bayer in multiply), reorder, toggle and undo, save and re-open
    the stack file, apply a preset and adopt (then undo) a variation, render
    the preview, animate the still and export a small GIF (4 frames), export
    at full resolution and compare with engine.render,
    copy the result to the clipboard and compare it too, then write, open,
    trim and export a tiny video (ffmpeg). Exit code 0 = ok."""
    t0 = time.perf_counter()
    out_path = Path(out_path) if out_path is not None else WORK / "out" / "smoke.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    app = create_app()
    win = MainWindow(headless=True)
    win.show()
    image = image or str(WORK / "assets" / "test.jpg")
    if not win.open_image(image):
        return 1
    if not _stack_checks(win, out_path):
        return 1
    if not _preset_checks(win):
        return 1
    if not win.wait_for_preview(120) or win.preview is None:
        print(f"smoke: preview failed ({win.last_error})", file=sys.stderr)
        return 1
    print(f"smoke: preview {win.preview.shape[1]}x{win.preview.shape[0]}")
    about = win.about()
    lgpl = about.text.toPlainText().count("LGPL")
    about.close()
    print(f"smoke: version {engine.__version__} ({'frozen' if FROZEN else 'source'}), "
          f"about dialog lists {lgpl} LGPL entries")
    if lgpl < 2:
        return 1
    if not _animation_check(win, out_path):
        return 1
    win.export(out_path, "png", wait=True)
    if win.last_export is None:
        print(f"smoke: export failed ({win.last_error})", file=sys.stderr)
        return 1
    saved = engine.load_image(out_path)
    expected = engine.render(win.source, win.model.snapshot(), scale=1.0)
    ok = saved.shape == win.source.shape[:2] + saved.shape[2:] and np.array_equal(saved, expected)
    ok &= _clipboard_check(win, expected)
    ok &= _video_check(win, out_path)
    win.close()
    app.processEvents()
    h, w = saved.shape[:2]
    print(f"smoke: exported {out_path} ({w}x{h}), matches engine.render: {ok}, "
          f"total {time.perf_counter() - t0:.1f} s")
    return 0 if ok else 1
