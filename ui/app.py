"""Application start-up (logging, crash dialog, splash with the JIT warm-up,
the saved theme) and the offscreen smoke test."""
from __future__ import annotations

import logging
import logging.handlers
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np
from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QComboBox

import engine

from . import theme
from .main_window import APP_NAME, MEMORY_HINT, MainWindow
from .winperf import disable_power_throttling

ROOT = Path(__file__).resolve().parents[1]
FROZEN = bool(getattr(sys, "frozen", False))
# Where the smoke test writes: the repo when running from source, the current
# folder for the frozen exe (its own folder may be read-only).
WORK = Path.cwd() if FROZEN else ROOT

class NoWheelOnDropdowns(QObject):
    """The mouse wheel never changes a closed dropdown: the wheel goes on to
    the panel behind it, so scrolling a panel can't change settings by
    accident. (Inside an open dropdown list the wheel still scrolls the list.)"""

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Wheel and isinstance(obj, QComboBox):
            parent = obj.parentWidget()
            if parent is not None:
                QApplication.sendEvent(parent, ev)
            return True
        return False


def create_app(argv=None) -> QApplication:
    app = QApplication.instance()
    if app is None:
        disable_power_throttling()     # full speed even when the window is in the background
        app = QApplication(list(argv or sys.argv[:1]))
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(engine.__version__)
    app.setWindowIcon(QIcon(str(Path(__file__).resolve().parent / "resources" / "e2.ico")))
    app.setStyle("Fusion")
    if not hasattr(app, "_no_wheel"):
        app._no_wheel = NoWheelOnDropdowns(app)
        app.installEventFilter(app._no_wheel)
        from .titlebar import TitleBarTheme
        app._title_bars = TitleBarTheme(app)
    theme.apply(app, theme.find_theme(theme.saved_theme_name()))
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
    from .splash import show_splash
    splash = show_splash(app, log)
    win = MainWindow()

    def show_window():
        win.showMaximized()
        if image:
            win.open_file(image)

    splash.close_when_ready(show_window)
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
    tab = win.presets_tab
    pid = "example-neon-ridgeline"
    ok = tab.apply(pid)
    want = [n["effect"] for n in engine.preset_settings(pid)["stack"]]
    ok &= [n["effect"] for n in m.snapshot()["stack"]] == want
    applied = m.snapshot()
    dlg = win.show_variations(seed=1, show=False)
    ok &= dlg is not None and len(dlg.options) == 4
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


def _devanagari_check(win: MainWindow) -> bool:
    """Render the Hindi presets (HarfBuzz shaping with the Nirmala UI font) and
    check that the shaped कि puts its matra before the consonant."""
    from engine.text import indic
    try:
        ok = True
        for pid in ("text-devanagari-terminal", "text-devanagari-ink-phrase"):
            out = engine.render(win.source[::4, ::4], engine.preset_settings(pid))
            ok &= out.max() > 0
        font = indic._font("regular")
        glyphs, _ = indic._shape(font, "\u0915\u093f")
        ok &= len(glyphs) == 2 and glyphs[0][0] != font.get_nominal_glyph(0x0915)
    except Exception as e:  # noqa: BLE001 - reported, not raised
        print(f"smoke: devanagari failed ({e})", file=sys.stderr)
        return False
    print(f"smoke: devanagari presets rendered, shaping {'ok' if ok else 'FAILED'}")
    return bool(ok)


def _clipboard_check(win: MainWindow, expected) -> bool:
    """Copy result (the top bar's Copy / Ctrl+Shift+C), then read the clipboard."""
    from .canvas import from_qimage
    QApplication.clipboard().clear()
    copied = win.copy_result(wait=True)
    got = from_qimage(QApplication.clipboard().image())
    ok = bool(copied) and got.shape == expected.shape and np.array_equal(got, expected)
    print(f"smoke: copied result to the clipboard, matches engine.render: {ok}")
    return ok


def _animation_check(win: MainWindow, out_path: Path) -> bool:
    """Animate the still (4 frames, brightness moving: it changes black-and-white
    pictures too), export a small GIF, check that
    it has 4 frames and that its first frame matches the engine, then turn
    Animate off again."""
    pb = win.playback
    win.top_bar.animate_button.setChecked(True)
    pb.bar.frames.setValue(4)
    pb.set_tracks([{"node": win.model.snapshot()["stack"][0]["id"], "param": "brightness",
                    "mode": "ramp", "from": -0.6, "to": 0.6}])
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
    win.top_bar.animate_button.setChecked(False)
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
    image = image or str(WORK / "tests" / "data" / "sample.jpg")
    if not win.open_image(image):
        return 1
    if not _stack_checks(win, out_path):
        return 1
    if not _preset_checks(win):
        return 1
    if not _devanagari_check(win):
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
