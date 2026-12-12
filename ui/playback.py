"""Animation and video in the window (Phases 17–18): the playback bar under
the canvas, the Motion dialog (which parameters move) and the export worker
(GIF, MP4 video, PNG sequence) with progress, time left and Cancel.

A still image animates once the top bar's Animate button is on (the
settings get an `animate` block). An animated GIF, a video or an image
sequence always plays. A video can be trimmed with In / Out (the export uses
that range). Only the frame on screen is rendered (render on demand); playing
advances to the next frame once the current one is shown, at most at the fps.
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QMenu,
                               QProgressDialog, QPushButton, QSlider, QSpinBox, QToolButton,
                               QVBoxLayout, QWidget)

import engine

SEEDS = {"stable": "Stable noise", "animated": "Moving noise"}
SEED_TIPS = ("Stable: grain, noise and glitches stay put from frame to frame. "
             "Moving: they change every frame.")
MODES = {"wave": "Wave (there and back)", "ramp": "Ramp (start to end)"}
QUALITY = {"best": ("Best quality (larger file)", 14), "good": ("Good quality", 18),
           "small": ("Smaller file", 26)}


def _eta(done: int, total: int, elapsed: float) -> str:
    if done <= 0 or elapsed < 1.0:
        return ""
    left = elapsed / done * (total - done)
    if left >= 90:
        return f" · about {left / 60:.0f} min left"
    return f" · about {max(1, round(left))} s left"


class PlaybackBar(QFrame):
    play_toggled = Signal(bool)
    frame_changed = Signal(int)
    frames_changed = Signal(int)
    fps_changed = Signal(float)
    seed_changed = Signal(str)
    motion_clicked = Signal()
    export_requested = Signal(str)        # "gif", "video" or "sequence"
    in_clicked = Signal()
    out_clicked = Signal()
    clear_range = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("playbackBar")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 8, 14, 8)
        outer.setSpacing(6)
        lay = QHBoxLayout()
        lay.setSpacing(10)
        outer.addLayout(lay)
        row2 = QHBoxLayout()
        row2.setSpacing(8)
        outer.addLayout(row2)
        self.play_button = QToolButton()
        self.play_button.setObjectName("playButton")
        self.play_button.setCheckable(True)
        self._play_icon(False)
        self.play_button.setToolTip("Play / pause (Space)")
        self.play_button.toggled.connect(self._on_play)
        lay.addWidget(self.play_button)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setObjectName("frameScrubber")
        self.slider.setToolTip("Frame")
        self.slider.valueChanged.connect(self._on_slider)
        lay.addWidget(self.slider, 1)
        self.frame_label = QLabel()
        self.frame_label.setObjectName("paramValue")
        self.frame_label.setMinimumWidth(70)
        lay.addWidget(self.frame_label)
        lay = row2
        self.range_label = QLabel()
        self.range_label.setObjectName("paramValue")
        self.in_button = QToolButton()
        self.in_button.setText("In")
        self.in_button.setToolTip("Start the export at this frame")
        self.in_button.clicked.connect(self.in_clicked)
        lay.addWidget(self.in_button)
        self.out_button = QToolButton()
        self.out_button.setText("Out")
        self.out_button.setToolTip("End the export at this frame")
        self.out_button.clicked.connect(self.out_clicked)
        lay.addWidget(self.out_button)
        lay.addWidget(self.range_label)
        lay.addSpacing(8)
        self.frames_label = QLabel("Frames")
        lay.addWidget(self.frames_label)
        self.frames = QSpinBox()
        self.frames.setRange(2, 1000)
        self.frames.setValue(24)
        self.frames.setToolTip("Frames in one loop")
        self.frames.valueChanged.connect(self.frames_changed)
        lay.addWidget(self.frames)
        self.fps = QDoubleSpinBox()
        self.fps.setRange(1, 60)
        self.fps.setDecimals(1)
        self.fps.setSuffix(" fps")
        self.fps.setValue(12)
        self.fps.setToolTip("Frames per second")
        self.fps.valueChanged.connect(self.fps_changed)
        lay.addWidget(self.fps)
        self.seed = QComboBox()
        for k, label in SEEDS.items():
            self.seed.addItem(label, k)
        self.seed.setToolTip(SEED_TIPS)
        self.seed.currentIndexChanged.connect(lambda _i: self.seed_changed.emit(
            self.seed.currentData()))
        lay.addWidget(self.seed)
        lay.addStretch(1)
        self.motion_button = QPushButton("Motion…")
        self.motion_button.setToolTip("Choose settings that move during the loop")
        self.motion_button.clicked.connect(self.motion_clicked)
        lay.addWidget(self.motion_button)
        self.export_button = QToolButton()
        self.export_button.setObjectName("primaryTool")
        self.export_button.setText("Export animation  ▾")
        self.export_button.setPopupMode(QToolButton.InstantPopup)
        menu = QMenu(self)
        self.video_action = menu.addAction("Video (MP4)…",
                                           lambda: self.export_requested.emit("video"))
        self.gif_action = menu.addAction("Animated GIF…",
                                         lambda: self.export_requested.emit("gif"))
        self.sequence_action = menu.addAction("PNG sequence…",
                                              lambda: self.export_requested.emit("sequence"))
        menu.addSeparator()
        self.per_frame_palette = QAction("GIF: a palette per frame", menu, checkable=True)
        self.per_frame_palette.setToolTip("Better colors for changing pictures; larger file")
        menu.addAction(self.per_frame_palette)
        self.half_size = QAction("Half size", menu, checkable=True)
        menu.addAction(self.half_size)
        qmenu = menu.addMenu("MP4 quality")
        self.quality_actions = {}
        for key, (label, _crf) in QUALITY.items():
            a = QAction(label, qmenu, checkable=True)
            a.setChecked(key == "good")
            a.triggered.connect(lambda _c=False, k=key: self.set_quality(k))
            qmenu.addAction(a)
            self.quality_actions[key] = a
        self.keep_audio = QAction("MP4: keep the video's sound", menu, checkable=True)
        self.keep_audio.setChecked(True)
        menu.addAction(self.keep_audio)
        self.clear_range_action = menu.addAction("Use the whole clip (clear In / Out)",
                                                 self.clear_range)
        self.export_button.setMenu(menu)
        lay.addWidget(self.export_button)
        self.set_count(24)
        self.set_video(False)

    def set_quality(self, key: str):
        for k, a in self.quality_actions.items():
            a.setChecked(k == key)

    def crf(self) -> int:
        for k, a in self.quality_actions.items():
            if a.isChecked():
                return QUALITY[k][1]
        return QUALITY["good"][1]

    def set_range(self, rng, count: int):
        """Show the in/out range (frame numbers, end exclusive; None: all)."""
        if rng is None or (rng[0] == 0 and rng[1] >= count):
            self.range_label.setText("")
        else:
            self.range_label.setText(f"In {rng[0] + 1} – Out {rng[1]}")

    def set_video(self, video: bool):
        for w in (self.in_button, self.out_button, self.range_label):
            w.setVisible(video)
        self.clear_range_action.setVisible(video)
        self.keep_audio.setVisible(video)

    def _play_icon(self, on: bool):
        from PySide6.QtCore import QSize

        from . import icons, theme
        self.play_button.setIcon(icons.icon("pause" if on else "play", theme.color("onAccent"),
                                            14))
        self.play_button.setIconSize(QSize(14, 14))

    def _on_play(self, on: bool):
        self._play_icon(on)
        self.play_toggled.emit(on)

    def _on_slider(self, v: int):
        self._label(v)
        self.frame_changed.emit(v)

    def _label(self, v: int):
        self.frame_label.setText(f"{v + 1} / {self.slider.maximum() + 1}")

    def set_count(self, n: int):
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, n - 1))
        self.slider.blockSignals(False)
        self._label(self.slider.value())

    def set_frame(self, i: int, signal: bool = False):
        self.slider.blockSignals(not signal)
        self.slider.setValue(i)
        self.slider.blockSignals(False)
        self._label(i)

    def set_still(self, still: bool):
        """Frame count and fps are editable for a still; a GIF or sequence has its own."""
        self.frames_label.setVisible(still)
        self.frames.setVisible(still)
        self.fps.setEnabled(still)

    def set_values(self, frames: int, fps: float, seed: str):
        for w, v in ((self.frames, frames), (self.fps, fps)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.seed.blockSignals(True)
        self.seed.setCurrentIndex(max(0, self.seed.findData(seed)))
        self.seed.blockSignals(False)


class MotionDialog(QDialog):
    """Rows of (parameter, how it moves, start, end)."""

    def __init__(self, settings: dict, tracks: list[dict], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Motion")
        self.rows_data = engine.animatable(settings)
        lay = QVBoxLayout(self)
        help_ = QLabel("Each row moves one setting through the loop. Line effects with Flow "
                       "set also move by themselves, one line per loop.")
        help_.setObjectName("helpText")
        help_.setWordWrap(True)
        lay.addWidget(help_)
        self.grid_host = QWidget()
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(0, 0, 0, 0)
        for c, h in enumerate(("Setting", "Movement", "Start", "End", "")):
            self.grid.addWidget(QLabel(h), 0, c)
        lay.addWidget(self.grid_host)
        self.rows: list[tuple] = []
        add = QPushButton("Add a moving setting")
        add.clicked.connect(lambda: self.add_row())
        add.setEnabled(bool(self.rows_data))
        lay.addWidget(add)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        for tr in tracks:
            self.add_row(tr)

    def _key(self, d):
        return f"{d['node']}.{d['param']}"

    def add_row(self, track: dict | None = None):
        if not self.rows_data:
            return
        param = QComboBox()
        for d in self.rows_data:
            param.addItem(f"{d['layer']}. {d['effect']} · {d['label']}", self._key(d))
        mode = QComboBox()
        for k, label in MODES.items():
            mode.addItem(label, k)
        start, end = QDoubleSpinBox(), QDoubleSpinBox()
        remove = QToolButton()
        remove.setText("✕")
        remove.setObjectName("removeButton")
        row = (param, mode, start, end, remove)
        r = len(self.rows) + 1
        for c, w in enumerate(row):
            self.grid.addWidget(w, r, c)
        self.rows.append(row)

        def on_param(_i, row=row, keep=None):
            d = next(x for x in self.rows_data if self._key(x) == row[0].currentData())
            for sb in (row[2], row[3]):
                sb.setRange(d["min"], d["max"])
                sb.setDecimals(0 if float(d["max"]) - float(d["min"]) > 20 else 2)
            if keep is None:
                row[2].setValue(d["value"])
                row[3].setValue(d["max"] if d["value"] < d["max"] else d["min"])
        param.currentIndexChanged.connect(on_param)
        remove.clicked.connect(lambda _c=False, row=row: self._remove(row))
        if track is not None:
            i = param.findData(self._key(track))
            param.blockSignals(True)
            param.setCurrentIndex(max(0, i))
            param.blockSignals(False)
            on_param(0, row, keep=True)
            mode.setCurrentIndex(max(0, mode.findData(track.get("mode", "wave"))))
            start.setValue(track["from"])
            end.setValue(track["to"])
        else:
            on_param(0, row)

    def _remove(self, row):
        self.rows.remove(row)
        for w in row:
            w.setParent(None)
            w.deleteLater()

    def tracks(self) -> list[dict]:
        out = []
        for param, mode, start, end, _rm in self.rows:
            node, name = param.currentData().split(".", 1)
            out.append({"node": node, "param": name, "mode": mode.currentData(),
                        "from": start.value(), "to": end.value()})
        return out


class AnimationExportWorker(QThread):
    progress = Signal(int, int)
    done = Signal(str, float)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, src, settings: dict, path: Path, kind: str, gif_palette: str = "global",
                 scale: float = 1.0, crf: int | None = None, keep_audio: bool = True,
                 parent=None):
        super().__init__(parent)
        self.src, self.settings, self.path, self.kind = src, settings, Path(path), kind
        self.gif_palette, self.scale = gif_palette, scale
        self.crf, self.keep_audio = crf, keep_audio
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        t = time.perf_counter()
        try:
            p = engine.export_animation(self.src, self.settings, self.path, self.kind,
                                        gif_palette=self.gif_palette, scale=self.scale,
                                        crf=self.crf, keep_audio=self.keep_audio,
                                        progress=lambda d, n: self.progress.emit(d, n),
                                        cancelled=lambda: self._cancel)
        except engine.Cancelled:
            self.cancelled.emit()
            return
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.done.emit(str(p), time.perf_counter() - t)


class Playback(QObject):
    """Animation state of the main window: the frame source (a GIF or a
    sequence; None for a still), the animate block, the current frame and
    the play timer."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.bar = PlaybackBar()
        self.bar.hide()
        self.src = None                     # multi-frame FrameSource, or None
        self.enabled = False                # a still animates
        self.animate = engine.default_animate()
        self.index = 0
        self.range = None                   # video in/out (start, end exclusive), or None
        self.last_export = None
        self._worker = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._tick)
        self.bar.play_toggled.connect(self._on_play)
        self.bar.frame_changed.connect(self.set_frame)
        self.bar.frames_changed.connect(lambda n: self._set("frames", n))
        self.bar.fps_changed.connect(lambda f: self._set("fps", f))
        self.bar.seed_changed.connect(lambda s: self._set("seed", s))
        self.bar.motion_clicked.connect(lambda: self.edit_motion())
        self.bar.export_requested.connect(lambda k: self.export(kind=k))
        self.bar.in_clicked.connect(self.set_in)
        self.bar.out_clicked.connect(self.set_out)
        self.bar.clear_range.connect(self.clear_range)

    # -- state ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        return self.src is not None or (self.enabled and self.win.source is not None)

    @property
    def count(self) -> int:
        return self.src.count if self.src is not None else int(self.animate["frames"])

    @property
    def is_video(self) -> bool:
        return self.src is not None and self.src.kind == "video"

    def _sync_bar(self):
        self.bar.setVisible(self.active)
        self.bar.set_still(self.src is None)
        self.bar.set_video(self.is_video)
        self.bar.set_range(self.range, self.count)
        fps = self.src.fps if self.src is not None else self.animate["fps"]
        self.bar.set_values(self.animate["frames"], fps, self.animate["seed"])
        self.bar.set_count(self.count)
        self.bar.set_frame(min(self.index, self.count - 1))
        bb = self.win.top_bar
        bb.animate_button.blockSignals(True)
        bb.animate_button.setChecked(self.active)
        bb.animate_button.blockSignals(False)
        bb.animate_button.setEnabled(self.src is None and self.win.source is not None)
        lp = getattr(self.win, "layers_panel", None)
        if lp is not None:
            lp.refresh_moving()

    def _set(self, key, value):
        self.animate[key] = value
        if key == "frames":
            self.index = min(self.index, self.count - 1)
            self.bar.set_count(self.count)
        self.win.schedule_render()

    def _close_src(self):
        close = getattr(self.src, "close", None)
        if close is not None:
            close()

    def set_frames(self, src) -> None:
        """A GIF, video or sequence was opened (frame 0 is already the window's source)."""
        self.stop()
        self._close_src()
        self.src = src
        self.index = 0
        self.range = None
        self._sync_bar()

    def reset(self) -> None:
        """A new still (or no image): drop any multi-frame source; a still keeps
        animating if Animate was on."""
        self.stop()
        self._close_src()
        self.src = None
        self.index = 0
        self.range = None
        self._sync_bar()

    def set_enabled(self, on: bool) -> None:
        if self.src is not None:
            return
        self.enabled = bool(on)
        if not on:
            self.stop()
            self.index = 0
        self._sync_bar()
        self.win.schedule_render(immediate=True)

    def set_animate(self, block: dict | None) -> None:
        """From a stack file: its animate block (None turns Animate off)."""
        if block:
            self.animate = {**engine.default_animate(), **block}
        self.set_enabled(bool(block))

    def animate_block(self) -> dict | None:
        """The block saved with the stack (None when nothing animates)."""
        if not self.active:
            return None
        block = dict(self.animate)
        if self.src is not None:
            block["frames"] = min(self.src.count, 1000)
            block["fps"] = round(min(60.0, self.src.fps), 3)
        return block

    def settings(self, snapshot: dict) -> dict:
        """Snapshot plus the animate block (for export and stack files)."""
        block = self.animate_block()
        return {**snapshot, "animate": block} if block else snapshot

    def frame_settings(self, snapshot: dict) -> dict:
        """What the preview and Save render: the current frame's settings."""
        if not self.active:
            return snapshot
        return engine.frame_settings({**snapshot, "animate": self.animate}, self.index,
                                     self.count)

    # -- frames and playing --------------------------------------------------------
    def set_frame(self, i: int) -> None:
        i = int(i) % max(1, self.count)
        if i == self.index and self.bar.slider.value() == i:
            return
        self.index = i
        self.bar.set_frame(i)
        if self.src is not None:
            self.win.show_frame(self.src.frame(i))
        else:
            self.win.schedule_render(immediate=True)

    def _frame_ms(self) -> int:
        if self.src is not None:
            return max(10, int(self.src.durations[self.index % self.src.count]))
        return max(10, int(round(1000.0 / float(self.animate["fps"]))))

    def _on_play(self, on: bool):
        if on and self.active:
            self._timer.start(self._frame_ms())
        else:
            self._timer.stop()

    def playing(self) -> bool:
        return self.bar.play_button.isChecked()

    def toggle_play(self):
        if self.active:
            self.bar.play_button.toggle()

    def stop(self):
        if self.bar.play_button.isChecked():
            self.bar.play_button.setChecked(False)
        self._timer.stop()

    def _tick(self):
        if not self.playing():
            return
        if self.win.renderer.pending():        # wait until the shown frame is rendered
            self._timer.start(10)
            return
        self.set_frame(self.index + 1)
        self._timer.start(self._frame_ms())

    # -- dialogs --------------------------------------------------------------------
    def edit_motion(self, show: bool = True):
        dlg = MotionDialog(self.win.model.snapshot(), self.animate.get("tracks", []), self.win)
        if show and not self.win.headless:
            if dlg.exec() == QDialog.Accepted:
                self.set_tracks(dlg.tracks())
        return dlg

    def set_tracks(self, tracks: list[dict]) -> None:
        block = engine.validate_settings({**self.win.model.snapshot(),
                                          "animate": {**self.animate, "tracks": tracks}})
        self.animate["tracks"] = block["animate"]["tracks"]
        self.win.schedule_render()
        self.win.layers_panel.refresh_moving()

    # -- video in / out ------------------------------------------------------------------
    def set_in(self):
        if not self.is_video:
            return
        end = self.range[1] if self.range else self.count
        if end <= self.index:
            end = self.count
        self.range = (self.index, end)
        self.bar.set_range(self.range, self.count)

    def set_out(self):
        if not self.is_video:
            return
        start = self.range[0] if self.range else 0
        if start > self.index:
            start = 0
        self.range = (start, self.index + 1)
        self.bar.set_range(self.range, self.count)

    def clear_range(self):
        self.range = None
        self.bar.set_range(None, self.count)

    def frame_source(self):
        if self.src is not None:
            if self.is_video and self.range is not None:
                return self.src.with_range(*self.range)
            return self.src
        return engine.StillFrames(self.win.source, self.animate["frames"], self.animate["fps"],
                                  self.win.source_name or "")

    def export(self, path=None, kind: str = "gif", wait: bool = False,
               gif_palette: str | None = None, scale: float | None = None) -> bool:
        """Render every frame and write a GIF, an MP4 video or a PNG sequence
        (background thread, progress with time left and Cancel)."""
        win = self.win
        if not self.active or win._busy() or (self._worker and self._worker.isRunning()):
            return False
        self.stop()
        base = win.source_path.stem if win.source_path else "animation"
        folder = win.source_path.parent if win.source_path else Path.home()
        if path is None:
            if kind == "gif":
                path, _ = QFileDialog.getSaveFileName(win, "Export animated GIF",
                                                      str(folder / f"{base}_e2.gif"),
                                                      "Animated GIF (*.gif)")
                path = Path(path).with_suffix(".gif") if path else None
            elif kind == "video":
                path, _ = QFileDialog.getSaveFileName(win, "Export video",
                                                      str(folder / f"{base}_e2.mp4"),
                                                      "MP4 video (*.mp4)")
                path = Path(path).with_suffix(".mp4") if path else None
            else:
                parent = QFileDialog.getExistingDirectory(win, "Folder for the PNG frames",
                                                          str(folder))
                path = Path(parent) / f"{base}_e2_frames" if parent else None
            if not path:
                return False
        if gif_palette is None:
            gif_palette = "per_frame" if self.bar.per_frame_palette.isChecked() else "global"
        if scale is None:
            scale = 0.5 if self.bar.half_size.isChecked() else 1.0
        settings = {**win.model.snapshot(), "animate": self.animate_block()}
        src = self.frame_source()
        w = AnimationExportWorker(src, settings, Path(path), kind, gif_palette, scale,
                                  self.bar.crf(), self.bar.keep_audio.isChecked(), self)
        self._worker = w
        self._export_count = src.count
        w.done.connect(self._done)
        w.failed.connect(lambda m: win.show_error("Animation export failed", m))
        w.cancelled.connect(lambda: win.statusBar().showMessage("Export cancelled.", 6000))
        if not win.headless:
            name = Path(path).name
            dlg = QProgressDialog(f"Rendering {name}…", "Cancel", 0, src.count, win)
            dlg.setWindowTitle("Export animation")
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(300)
            dlg.setAutoClose(True)
            dlg.canceled.connect(w.cancel)
            t0 = time.perf_counter()

            def step(d, n):
                dlg.setMaximum(n)
                dlg.setValue(d)
                dlg.setLabelText(f"Rendering {name}… frame {d} / {n}"
                                 f"{_eta(d, n, time.perf_counter() - t0)}")
            w.progress.connect(step)
            w.finished.connect(dlg.close)
        win.statusBar().showMessage(f"Exporting {Path(path).name}…")
        w.start()
        if wait:
            from PySide6.QtCore import QCoreApplication, QEventLoop
            while w.isRunning():
                QCoreApplication.processEvents(QEventLoop.AllEvents, 50)
                w.wait(20)
            QCoreApplication.processEvents()
        return True

    def _done(self, path, seconds):
        self.last_export = path
        self.win.statusBar().showMessage(
            f"Exported {Path(path).name} ({self._export_count} frames) in {seconds:.1f} s", 8000)

    def shutdown(self):
        self.stop()
        self._close_src()
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait()
