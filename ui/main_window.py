"""Main window (Phase 16, D50): a top bar across the window, the picture on the
left in a rounded neutral-grey panel with a floating toolbar, the effect layer
column on the right, the playback bar below them while animating, and the
status bar."""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (QAbstractSpinBox, QApplication, QDialog, QFileDialog,
                               QHBoxLayout, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QTextEdit, QVBoxLayout, QWidget)

import engine

from .canvas import Canvas, from_qimage, to_qimage
from .canvas_toolbar import CanvasToolbar, LoadingBar
from .export_dialog import (ExportDialog, ExportOptionsDialog, ExportWorker,
                            choose_export_path)
from .layers_panel import LayersPanel
from .playback import Playback
from .render_worker import (DRAFT_IF_SLOWER_S, DRAG_PIXELS, PreviewRenderer, draft_scale,
                            preview_scale)
from .stack_model import StackModel
from .top_bar import TopBar

_log = logging.getLogger("effects_engine")
APP_NAME = "Effects Engine (E²)"
LARGE_PIXELS = 50_000_000      # above this, offer to downscale a new image
MEMORY_HINT = ("The computer ran out of memory. Try a smaller image (or downscale it when "
               "asked), a smaller upscale, or close other programs.")
OPEN_FILTER = ("Images, GIFs and videos (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.gif "
               "*.mp4 *.mov *.m4v *.webm *.mkv *.avi);;"
               "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff *.gif);;"
               "Videos (*.mp4 *.mov *.m4v *.webm *.mkv *.avi);;All files (*)")
STACK_FILTER = "Effects Engine stack (*.json);;All files (*)"
THUMB_EDGE = 160          # long edge of the thumbnail used for color previews
_TEXT_INPUTS = (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)


class _Loader(QThread):
    """Reads a picture, GIF, video or folder on a background thread, so the
    window stays responsive (and shows its loading bar) while a big file opens."""

    loaded = Signal(object, object)      # (image or None, frames source or None)
    failed = Signal(str)

    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path

    def run(self):
        try:
            if engine.is_multi_frame(self.path):
                src = engine.open_frames(self.path)
                self.loaded.emit(src.frame(0), src)
            else:
                self.loaded.emit(engine.load_image(self.path), None)
        except engine.ImageLoadError as e:
            self.failed.emit(str(e))
        except MemoryError:
            self.failed.emit(MEMORY_HINT)


class MainWindow(QMainWindow):
    def __init__(self, headless: bool = False):
        super().__init__()
        self.headless = headless          # errors go to stderr instead of dialogs
        self.large_image_choice = "keep"  # headless answer to the large-image question
        self.setWindowTitle(APP_NAME)
        # Never bigger than the screen (a 1536 × 816 laptop screen cut the
        # bottom off); the app itself opens maximized (ui.app.run).
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen is not None else None
        if avail is not None:
            self.resize(min(1360, int(avail.width() * 0.92)), min(860, int(avail.height() * 0.92)))
        else:
            self.resize(1360, 860)
        self._was_maximized = True
        self.setAcceptDrops(True)

        self.source = None                # full-res uint8 RGB(A)
        self.source_name = None
        self.source_path: Path | None = None
        self.preview = None
        self.last_error = None
        self.last_export = None
        self._export_worker = None

        self.model = StackModel()
        self.renderer = PreviewRenderer(self)
        self._refine = QTimer(self)          # full preview once a drag ends
        self._refine.setInterval(60)
        self._refine.timeout.connect(self._check_refine)
        self._press_pos = None               # where the left button went down
        self._dragged = False                # it has moved since (a real drag)
        self._full_seconds = 0.0             # how long the last full preview took
        self.renderer.ready.connect(self._on_preview)
        self.renderer.error.connect(lambda m: (self.toolbar.set_busy(False),
                                               self.show_error("Render failed", m)))
        self.model.changed.connect(lambda _structural: self.schedule_render())
        self._loader: _Loader | None = None

        central = QWidget()
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.top_bar = TopBar()
        self.top_bar.open_clicked.connect(self.open_dialog)
        self.top_bar.remove_clicked.connect(self.remove_image)
        self.top_bar.save_clicked.connect(lambda: self.export())
        self.top_bar.copy_clicked.connect(lambda: self.copy_result())
        self.top_bar.options_clicked.connect(lambda: self.show_export_options())
        self.top_bar.undo_clicked.connect(self.model.undo)
        self.top_bar.redo_clicked.connect(self.model.redo)
        self.top_bar.appearance_clicked.connect(lambda: self.show_appearance())
        outer.addWidget(self.top_bar)
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        left = QVBoxLayout()
        left.setContentsMargins(12, 12, 12, 12)
        self.canvas = Canvas()
        self.canvas.open_requested.connect(lambda: self.open_dialog())
        self.toolbar = CanvasToolbar(self.canvas, lambda: self.toggle_full_screen())
        self.loading = LoadingBar(self.canvas)
        left.addWidget(self.canvas, 1)
        body.addLayout(left, 1)
        self.layers_panel = LayersPanel(self.model)
        self.layers_panel.add_requested.connect(lambda: self.show_add_effect())
        self.layers_panel.presets_requested.connect(lambda: self.show_presets())
        self.layers_panel.variations_requested.connect(lambda: self.show_variations())
        self.layers_panel.library_changed.connect(self.model.refresh_schemas)
        body.addWidget(self.layers_panel)
        outer.addLayout(body, 1)
        self.export_options = engine.ExportOptions()
        self.top_bar.format.currentIndexChanged.connect(
            lambda _i: setattr(self.export_options, "format", self.top_bar.export_format()))
        self.last_copy = None
        self.playback = Playback(self)
        self.top_bar.animate_toggled.connect(self.playback.set_enabled)
        self.layers_panel.moving_provider = lambda: {
            t["node"] for t in self.playback.animate.get("tracks", [])} \
            if self.playback.active else set()
        outer.addWidget(self.playback.bar)
        self.setCentralWidget(central)
        self.state_label = QLabel("")
        self.statusBar().addPermanentWidget(self.state_label)
        self.statusBar().showMessage("Open an image to start.")
        self.stack_path: Path | None = None
        self._full_screen = False
        self._presets_window = None
        from .tabs.presets_tab import PresetsTab
        from .presets_window import PresetsWindow
        self._presets_window = PresetsWindow(self.model, self)
        self.presets_tab: PresetsTab = self._presets_window.tab
        self.presets_tab.applied.connect(
            lambda pid: self.statusBar().showMessage(
                f"Applied preset {engine.get_preset(pid)['name']}", 6000))
        self._actions()
        self.model.changed.connect(lambda _s: self._update_undo())
        self._update_undo()
        self._saved_stack = self._stack_state()     # to ask before quitting with changes
        QApplication.instance().installEventFilter(self)

    # -- actions and shortcuts ------------------------------------------------
    def _actions(self):
        def act(text, shortcut, slot, menu=True):
            a = QAction(text, self)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            a.triggered.connect(slot)
            self.addAction(a)
            if menu:
                self.top_bar.menu.addAction(a)
            return a

        act("Open image or video…", "Ctrl+O", self.open_dialog)
        act("Open image sequence…", None, self.open_sequence_dialog)
        act("Paste image", "Ctrl+V", self.paste)
        act("Export image…", "Ctrl+S", lambda: self.export())
        act("Copy result", "Ctrl+Shift+C", lambda: self.copy_result())
        act("Export options…", None, lambda: self.show_export_options())
        act("Batch export…", "Ctrl+B", lambda: self.show_batch())
        act("Add effect…", "Ctrl+E", lambda: self.show_add_effect())
        act("Presets…", "Ctrl+P", lambda: self.show_presets())
        act("Export animated GIF…", None, lambda: self.playback.export(kind="gif"))
        act("Export video (MP4)…", None, lambda: self.playback.export(kind="video"))
        self.top_bar.menu.addSeparator()
        self.undo_action = act("Undo", "Ctrl+Z", self.model.undo)
        self.redo_action = act("Redo", "Ctrl+Y", self.model.redo)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.top_bar.menu.addSeparator()
        act("Open stack…", "Ctrl+Shift+O", self.open_stack_dialog)
        act("Save stack…", "Ctrl+Shift+S", self.save_stack_dialog)
        self.top_bar.menu.addSeparator()
        self.full_screen_action = act("Full-screen preview", "F11", self.toggle_full_screen)
        act("Appearance…", None, lambda: self.show_appearance())
        act("Keyboard shortcuts…", None, lambda: self.show_shortcuts())
        act("About Effects Engine", None, lambda: self.about())
        self.top_bar.menu.addSeparator()
        act("Quit", "Ctrl+Q", self.close)
        self.play_action = act("Play / pause", "Space", self._space, menu=False)
        act("Fit", "Ctrl+0", self.canvas.fit, menu=False)
        act("Actual size", "Ctrl+1", self.canvas.actual_size, menu=False)
        act("Zoom in", "Ctrl+=", self.canvas.zoom_in, menu=False)
        act("Zoom out", "Ctrl+-", self.canvas.zoom_out, menu=False)
        self.leave_full_screen_action = act("Leave full screen", "Esc",
                                            lambda: self.toggle_full_screen(False), menu=False)
        self.leave_full_screen_action.setEnabled(False)
        from .shortcuts import open_guide
        help_menu = self.top_bar.help_menu
        help_menu.addAction("Keyboard shortcuts…", lambda: self.show_shortcuts())
        help_menu.addAction("User guide", open_guide)
        help_menu.addSeparator()
        help_menu.addAction("About Effects Engine", lambda: self.about())

    def _space(self):
        if not isinstance(QApplication.focusWidget(), _TEXT_INPUTS):
            self.playback.toggle_play()

    def _update_undo(self):
        self.undo_action.setEnabled(self.model.can_undo())
        self.redo_action.setEnabled(self.model.can_redo())
        self.top_bar.undo_button.setEnabled(self.model.can_undo())
        self.top_bar.redo_button.setEnabled(self.model.can_redo())


    # -- full screen and "hold \ to compare" (the backslash key) ---------------------
    def is_full_screen_preview(self) -> bool:
        return self._full_screen

    def toggle_full_screen(self, on: bool | None = None) -> None:
        """F11: only the picture, full screen (top bar and layer column hidden)."""
        on = (not self.is_full_screen_preview()) if on is None else on
        if on == self.is_full_screen_preview() or (on and self.source is None):
            return
        self._full_screen = on
        for w in (self.layers_panel, self.top_bar, self.statusBar()):
            w.setVisible(not on)
        self.playback.bar.setVisible(not on and self.playback.active)
        self.leave_full_screen_action.setEnabled(on)
        if not self.headless:
            if on:
                self._was_maximized = self.isMaximized()
                self.showFullScreen()
            elif self._was_maximized:
                self.showMaximized()
            else:
                self.showNormal()
        self.canvas.fit()

    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            self._press_pos, self._dragged = ev.globalPosition(), False
        elif t == QEvent.MouseMove and self._press_pos is not None and not self._dragged \
                and ev.buttons() & Qt.LeftButton:
            d = ev.globalPosition() - self._press_pos
            self._dragged = abs(d.x()) + abs(d.y()) > DRAG_PIXELS
        if t in (QEvent.KeyPress, QEvent.KeyRelease) and ev.key() == Qt.Key_Backslash \
                and not ev.isAutoRepeat() and self.isActiveWindow() \
                and not isinstance(QApplication.focusWidget(), _TEXT_INPUTS):
            self.canvas.set_holding_original(t == QEvent.KeyPress)
            return True
        return False

    # -- stack files --------------------------------------------------------------
    def open_stack_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open stack", "", STACK_FILTER)
        if path:
            self.open_stack(path)

    def open_stack(self, path) -> bool:
        try:
            settings = engine.load_settings(path)
        except engine.SettingsError as e:
            self.show_error("Could not open stack", str(e))
            return False
        self.model.set_settings(settings)
        anim = StackModel.with_source(settings).get("animate")   # node ids as in the model
        if anim or self.playback.src is None:
            self.playback.set_animate(anim)
        self.stack_path = Path(path)
        self._saved_stack = self._stack_state()
        self.statusBar().showMessage(f"Opened stack {Path(path).name}", 6000)
        return True

    def save_stack_dialog(self) -> bool:
        start = str(self.stack_path or Path.home() / "stack.json")
        path, _ = QFileDialog.getSaveFileName(self, "Save stack", start, STACK_FILTER)
        return bool(path) and self.save_stack(path)

    def _stack_state(self) -> dict:
        """The stack as a stack file would save it."""
        return self.playback.settings(self.model.snapshot())

    def stack_changed(self) -> bool:
        """True when the stack differs from the last one opened or saved."""
        return self._stack_state() != self._saved_stack

    def _confirm_quit(self) -> bool:
        """Ask to save a changed stack before quitting; False cancels the quit."""
        if self.headless or not self.stack_changed():
            return True
        box = QMessageBox(QMessageBox.Question, "Save your effect stack?",
                          "Your effect layers have changed since they were last saved. "
                          "Save them as a stack file before quitting?", parent=self)
        save = box.addButton("Save stack…", QMessageBox.AcceptRole)
        box.addButton("Quit without saving", QMessageBox.DestructiveRole)
        cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(save)
        box.setEscapeButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked is cancel:
            return False
        if clicked is save:
            return self.save_stack_dialog()
        return True

    def save_stack(self, path) -> bool:
        try:
            engine.save_settings(self.playback.settings(self.model.snapshot()), path)
        except (OSError, engine.SettingsError) as e:
            self.show_error("Could not save stack", str(e))
            return False
        self.stack_path = Path(path)
        self._saved_stack = self._stack_state()
        self.statusBar().showMessage(f"Saved stack {Path(path).name}", 6000)
        return True

    # -- variations (E2) ------------------------------------------------------------
    def show_variations(self, seed: int | None = None, show: bool = True):
        """Open the variations grid for the active layer; returns the dialog."""
        from .variations import VariationsDialog
        node = self.model.active_node()
        if self.source is None or node is None:
            self.statusBar().showMessage("Open an image and pick a method first.", 5000)
            return None
        if seed is None:                    # a fresh roll every time the window opens
            import random
            seed = random.randrange(1, 1 << 30)
        dlg = VariationsDialog(self.source, self.model.snapshot(), node["id"], seed, self)
        dlg.adopted.connect(lambda s, nid=node["id"]: self.model.set_settings(s, active=nid))
        if show and not self.headless:
            dlg.exec()
        return dlg

    def show_add_effect(self, show: bool = True):
        """The Add effect browser; returns the dialog."""
        from .add_effect import AddEffectDialog
        dlg = AddEffectDialog(self.model.pickable(), self)
        dlg.chosen.connect(self.add_effect)
        if show and not self.headless:
            dlg.exec()
        return dlg

    def add_effect(self, effect_id: str) -> str:
        """Add `effect_id` as the last layer (applied after the others) and open its card."""
        nid = self.model.add_layer(effect_id)
        self.layers_panel.open_card(nid)
        self.statusBar().showMessage(
            f"Added {self.model.schema(effect_id)['label']}", 4000)
        return nid

    def show_presets(self, show: bool = True):
        win = self._presets_window
        if show and not self.headless:
            win.show()
            win.raise_()
            win.activateWindow()
        return win

    def show_appearance(self, show: bool = True):
        """Themes; returns the dialog."""
        from .appearance import AppearanceDialog
        dlg = AppearanceDialog(self)
        if show and not self.headless:
            dlg.exec()
        return dlg

    def about(self):
        """Version, build details and the third-party licences; returns the dialog."""
        from .about import AboutDialog
        dlg = AboutDialog(APP_NAME, self)
        if not self.headless:
            dlg.exec()
        return dlg

    def show_shortcuts(self, show: bool = True):
        """Every keyboard shortcut; returns the dialog."""
        from .shortcuts import ShortcutsDialog
        dlg = ShortcutsDialog(self.actions(), self)
        if show and not self.headless:
            dlg.exec()
        return dlg

    def show_error(self, title: str, message: str) -> None:
        if message.startswith("MemoryError"):
            message = MEMORY_HINT
        self.last_error = f"{title}: {message}"
        _log.warning("%s: %s", title, message)
        if self.headless:
            print(f"error: {self.last_error}", file=sys.stderr)
        else:
            QMessageBox.critical(self, title, message)

    # -- source image -----------------------------------------------------------
    def open_dialog(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image or video", "", OPEN_FILTER)
        if path:
            self.open_file(path)

    def open_sequence_dialog(self):
        folder = QFileDialog.getExistingDirectory(self, "Open a folder of numbered images")
        if folder:
            self.open_file(folder)

    def open_file(self, path) -> None:
        """Open from the UI: read on a background thread with the loading bar
        (the window keeps responding), then show it. Headless: at once."""
        if self.headless:
            self.open_image(path)
            return
        if self._loader is not None and self._loader.isRunning():
            self.statusBar().showMessage("Still opening the last file…", 3000)
            return
        self._loader = _Loader(str(path), self)
        self._loader.loaded.connect(lambda img, src, p=path: self._opened(p, img, src))
        self._loader.failed.connect(lambda m: (self.loading.stop(),
                                               self.show_error("Could not open image", m)))
        self._loader.finished.connect(self.loading.stop)
        self.loading.start(f"Opening {Path(path).name}…")
        self.statusBar().showMessage(f"Opening {Path(path).name}…")
        self._loader.start()

    def open_image(self, path) -> bool:
        """Open a still, an animated GIF, a video or a folder of images (a
        sequence), on this thread (tests, the command line)."""
        try:
            if engine.is_multi_frame(path):
                src = engine.open_frames(path)
                img = src.frame(0)
            else:
                src, img = None, engine.load_image(path)
        except engine.ImageLoadError as e:
            self.show_error("Could not open image", str(e))
            return False
        except MemoryError:
            self.show_error("Could not open image", MEMORY_HINT)
            return False
        return self._opened(path, img, src)

    def _opened(self, path, img, src) -> bool:
        self.loading.stop()
        if src is not None and src.is_animated:
            if not self.set_source(img, Path(path).name, Path(path)):
                return False
            w, h = src.size
            extra = ""
            if src.kind == "video":
                extra = f" · {src.count / src.fps:.1f} s" + (" · sound" if src.info.audio else "")
            self.top_bar.set_file(Path(path).name, (w, h), extra)
            self.playback.set_frames(src)
            self.statusBar().showMessage(
                f"{src.count} frames, {w} × {h}, {src.fps:.1f} fps", 6000)
            return True
        return self.set_source(img, Path(path).name, Path(path))

    def limit_size(self, img):
        """Above LARGE_PIXELS, offer to downscale (every edit renders the whole
        picture at export). Returns the image to use, or None to cancel. Headless:
        `large_image_choice` decides ("keep" or "downscale")."""
        h, w = img.shape[:2]
        if h * w <= LARGE_PIXELS:
            return img
        f = (LARGE_PIXELS / (h * w)) ** 0.5
        size = (max(1, int(w * f)), max(1, int(h * f)))
        if self.headless:
            choice = self.large_image_choice
        else:
            box = QMessageBox(QMessageBox.Question, "Very large image",
                              f"This image is {w:,} × {h:,} ({h * w / 1e6:.0f} MP). Effects and "
                              f"export will be slow and need a lot of memory.\n\nDownscale it "
                              f"to {size[0]:,} × {size[1]:,} ({LARGE_PIXELS // 1_000_000} MP)?",
                              parent=self)
            down = box.addButton("Downscale", QMessageBox.AcceptRole)
            keep = box.addButton("Keep full size", QMessageBox.DestructiveRole)
            box.addButton(QMessageBox.Cancel)
            box.setDefaultButton(down)
            box.exec()
            clicked = box.clickedButton()
            choice = "downscale" if clicked is down else "keep" if clicked is keep else "cancel"
        if choice == "cancel":
            return None
        if choice == "downscale":
            import cv2
            try:
                return cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            except (MemoryError, cv2.error):
                self.show_error("Could not downscale", MEMORY_HINT)
                return None
        return img

    def paste(self):
        cb = QApplication.clipboard()
        md = cb.mimeData()
        if md is not None and md.hasUrls():
            files = [u.toLocalFile() for u in md.urls() if u.isLocalFile()]
            if files:
                self.open_file(files[0])
                return
        img = cb.image()
        if img.isNull():
            self.statusBar().showMessage("The clipboard has no image.", 4000)
            return
        self.set_source(from_qimage(img), "Pasted image", None)

    def set_source(self, img, name: str, path: Path | None = None) -> bool:
        img = self.limit_size(img)
        if img is None:
            return False
        self.source, self.source_name, self.source_path = img, name, path
        self.preview = None
        self.playback.reset()
        h, w = img.shape[:2]
        self.top_bar.set_file(name, (w, h))
        self.canvas.fit_mode = True
        self.canvas.set_original(img)
        thumb = _thumbnail(img)
        self.layers_panel.set_thumbnail(thumb, thumb.shape[1] / img.shape[1])
        self.schedule_render(immediate=True)
        self.statusBar().showMessage(f"Opened {name}", 5000)
        return True

    def show_frame(self, img) -> None:
        """Another frame of the open GIF, video or sequence (playing or scrubbing)."""
        self.source = img
        self.canvas.set_original(img)
        self.schedule_render(immediate=True)

    def remove_image(self):
        self.source = self.source_name = self.source_path = self.preview = None
        self.playback.reset()
        self.canvas.clear()
        self.toolbar.set_busy(False)
        self.layers_panel.set_thumbnail(None)
        self.toggle_full_screen(False)
        self.top_bar.set_file(None)
        self.state_label.setText("")
        self.statusBar().showMessage("Open an image to start.")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.isLocalFile() for u in e.mimeData().urls()):
            e.acceptProposedAction()

    def dropEvent(self, e):
        files = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if files:
            self.open_file(files[0])

    # -- preview ----------------------------------------------------------------
    def preview_scale(self) -> float:
        return preview_scale(self.source.shape) if self.source is not None else 1.0

    def schedule_render(self, immediate: bool = False) -> None:
        """Ask for a preview. During a real drag (the button held and the mouse
        moved) of a slow look, a quicker half-size draft is rendered; the full
        preview follows as soon as the button is released. A click (such as
        jumping a slider) and fast looks always get the full preview, so the
        picture never flashes a different draft first."""
        if self.source is None:
            return
        scale = self.preview_scale()
        if not immediate and QApplication.mouseButtons() & Qt.LeftButton \
                and self._dragged and self._full_seconds >= DRAFT_IF_SLOWER_S:
            scale = draft_scale(self.source.shape, scale)
            self._refine.start()
        self.state_label.setText("Rendering…")
        self.toolbar.set_busy(True)
        self.renderer.request(self.source, self.render_settings(), scale, immediate=immediate)

    def render_settings(self) -> dict:
        """The stack as rendered now: the current frame's settings when
        animating (moved parameters, frame seed, loop time), else the stack."""
        return self.playback.frame_settings(self.model.snapshot())

    def _check_refine(self):
        if not (QApplication.mouseButtons() & Qt.LeftButton):
            self._refine.stop()
            self.schedule_render()

    def _on_preview(self, img, scale, seconds):
        if self.source is None:
            return
        self.preview = img
        # SVG only for flat-color results (checked on a sparse sample: quick)
        self.top_bar.set_svg_enabled(engine.is_flat(img[::4, ::4]))
        h, w = self.source.shape[:2]
        self.canvas.set_image(img, (w, h))
        if self.renderer.pending() == 0:
            self.toolbar.set_busy(False)
        draft = scale < self.preview_scale() - 1e-9
        if not draft:
            self._full_seconds = seconds
        kind = "Quick preview" if draft else "Preview"
        self.state_label.setText(
            f"{kind} at {scale * 100:.0f}% size · {seconds:.2f} s"
            if self.renderer.pending() == 0 else "Rendering…")
        self.state_label.setToolTip(
            f"The preview is {img.shape[1]} × {img.shape[0]}, {scale * 100:.0f}% of the full "
            f"{w} × {h}" + (" (a quicker, smaller one while you drag)" if draft else "")
            + ". Export always renders at full size.")

    def wait_for_preview(self, timeout: float = 60.0) -> bool:
        """Process events until the latest preview has arrived (tests, smoke test)."""
        end = time.monotonic() + timeout
        while self.renderer.pending() and time.monotonic() < end:
            QCoreApplication.processEvents(QEventLoop.AllEvents, 50)
            time.sleep(0.005)
        return not self.renderer.pending()

    # -- export, clipboard and batch -------------------------------------------------------
    def _busy(self) -> bool:
        if self._export_worker is not None and self._export_worker.isRunning():
            self.statusBar().showMessage("An export is already running.", 4000)
            return True
        return False

    def _run_worker(self, worker: ExportWorker, wait: bool) -> None:
        self._export_worker = worker
        if not self.headless:
            ExportDialog(worker, self).show()
        worker.start()
        if wait:
            while worker.isRunning():
                QCoreApplication.processEvents(QEventLoop.AllEvents, 50)
                worker.wait(20)
            QCoreApplication.processEvents()

    def export(self, path=None, fmt: str | None = None, wait: bool = False,
               options: engine.ExportOptions | None = None, force: bool = False) -> bool:
        """Export at full resolution with the export options (`fmt` overrides
        the format)."""
        if self.source is None or self._busy():
            return False
        opts = engine.ExportOptions.from_dict(
            {**(options or self.export_options).to_dict(),
             "format": fmt or self.top_bar.export_format()})
        if path is None:
            base = self.source_path.stem if self.source_path else "image"
            folder = self.source_path.parent if self.source_path else Path.home()
            path = choose_export_path(self, folder / f"{base}_e2{opts.extension}", opts.format)
            if path is None:
                return False
        worker = ExportWorker(self.source, self.render_settings(), Path(path), opts, force, self)
        worker.done.connect(self._export_done)
        worker.failed.connect(lambda m: self.show_error("Export failed", m))
        worker.too_complex.connect(
            lambda n, lim, p=Path(path), o=opts: self._svg_too_complex(n, lim, p, o, wait))
        self.statusBar().showMessage(f"Exporting {Path(path).name}…")
        self._run_worker(worker, wait)
        return True

    def _svg_too_complex(self, count, limit, path, opts, wait):
        msg = (f"The SVG would have {count:,} elements (your limit is {limit:,}). Large SVGs "
               "are slow to open in other apps. Export it anyway?")
        if self.headless:
            self.show_error("SVG export", msg)
            return
        if QMessageBox.question(self, "Large SVG", msg) == QMessageBox.Yes:
            QTimer.singleShot(0, lambda: self.export(path, "svg", wait, opts, force=True))

    def _export_done(self, path, seconds):
        self.last_export = path
        self.statusBar().showMessage(f"Exported {Path(path).name} in {seconds:.2f} s", 8000)

    def copy_result(self, wait: bool = False) -> bool:
        """Render at full resolution and put the result on the clipboard."""
        if self.source is None or self._busy():
            return False
        worker = ExportWorker(self.source, self.render_settings(), None, None, parent=self)
        worker.rendered.connect(self._copy_done)
        worker.failed.connect(lambda m: self.show_error("Copy failed", m))
        self.statusBar().showMessage("Copying the result…")
        self._run_worker(worker, wait)
        return True

    def _copy_done(self, img, seconds):
        QApplication.clipboard().setImage(to_qimage(img))
        self.last_copy = img
        self.statusBar().showMessage(
            f"Copied {img.shape[1]} × {img.shape[0]} result to the clipboard ({seconds:.2f} s)",
            8000)

    def show_export_options(self, show: bool = True):
        dlg = ExportOptionsDialog(self.export_options, self)
        dlg.format.setCurrentIndex(dlg.format.findData(self.top_bar.export_format()))
        if show and not self.headless:
            if dlg.exec() == QDialog.Accepted:
                self.apply_export_options(dlg.options())
        return dlg

    def apply_export_options(self, options: engine.ExportOptions) -> None:
        self.export_options = engine.ExportOptions.from_dict(options.to_dict())
        self.top_bar.set_export_format(self.export_options.format)

    def show_batch(self, show: bool = True):
        from .batch_dialog import BatchDialog
        opts = engine.ExportOptions.from_dict({**self.export_options.to_dict(),
                                               "format": self.top_bar.export_format()})
        start = self.source_path.parent if self.source_path else None
        dlg = BatchDialog(self.model.snapshot(), opts, start, self)
        if self.source_path is not None:
            dlg.add_paths([self.source_path])
        if show and not self.headless:
            dlg.exec()
        return dlg

    def closeEvent(self, e):
        if not self._confirm_quit():
            e.ignore()
            return
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self._export_worker is not None:
            self._export_worker.wait()
        self.playback.shutdown()
        self.renderer.shutdown()
        super().closeEvent(e)


def _thumbnail(img):
    """Small RGB uint8 copy of the source for color previews."""
    import cv2
    h, w = img.shape[:2]
    f = min(1.0, THUMB_EDGE / max(h, w))
    small = cv2.resize(img[..., :3], (max(1, round(w * f)), max(1, round(h * f))),
                       interpolation=cv2.INTER_AREA)
    return small
