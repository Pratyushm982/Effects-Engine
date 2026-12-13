"""Batch export dialog: many images through the current stack.

Inputs (files and folders) → an output folder, with the current export
options, the source size kept or overridden, a file name pattern, progress,
Stop and a log of files that failed. Runs in a worker thread.
"""
from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QPlainTextEdit, QProgressBar,
                               QPushButton, QSpinBox, QToolButton, QVBoxLayout)

import engine
from engine.batch import DEFAULT_PATTERN, collect_inputs, output_name
from engine.io.image_io import EXPORT_FORMATS, LOAD_FORMATS

from .export_dialog import align_labels, dialog_header, footer_buttons, form_layout

SIZES = [("keep", "Keep source size"), ("long_edge", "Long edge (px)"),
         ("scale", "Scale (%)")]


class BatchWorker(QThread):
    progress = Signal(int, int, str)        # done, total, current file name ("" at the end)
    finished_with = Signal(object)          # engine.BatchResult
    failed = Signal(str)

    def __init__(self, inputs, settings, out_dir, options, pattern, long_edge, scale,
                 parent=None):
        super().__init__(parent)
        self.args = (inputs, settings, out_dir, options, pattern, long_edge, scale)
        self.cancel_event = threading.Event()

    def cancel(self):
        self.cancel_event.set()

    def run(self):
        inputs, settings, out_dir, options, pattern, long_edge, scale = self.args
        try:
            res = engine.batch(inputs, settings, out_dir, options, pattern=pattern,
                               long_edge=long_edge, scale=scale,
                               progress=lambda d, t, f: self.progress.emit(
                                   d, t, f.name if f is not None else ""),
                               cancelled=self.cancel_event.is_set)
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}")
            return
        self.finished_with.emit(res)


class BatchDialog(QDialog):
    def __init__(self, settings: dict, options: engine.ExportOptions, start_dir: Path | None = None,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Batch export")
        self.resize(580, 600)
        self.settings = settings
        self.options = engine.ExportOptions.from_dict(options.to_dict())
        self.start_dir = Path(start_dir) if start_dir else Path.home()
        self.worker: BatchWorker | None = None
        self.result: engine.BatchResult | None = None
        lay = QVBoxLayout(self)
        dialog_header(lay, "Batch export",
                      "Every image goes through the current stack and export options.")
        self.inputs = QListWidget()
        lay.addWidget(self.inputs, 1)
        row = QHBoxLayout()
        for text, slot in [("Add files…", self.add_files_dialog),
                           ("Add folder…", self.add_folder_dialog), ("Clear", self.clear)]:
            b = QToolButton()
            b.setObjectName("smallButton")
            b.setText(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        self.count = QLabel()
        row.addWidget(self.count)
        lay.addLayout(row)
        form = form_layout()
        out_row = QHBoxLayout()
        self.out_dir = QLineEdit(str(self.start_dir / "e2_batch"))
        out_row.addWidget(self.out_dir, 1)
        pick = QToolButton()
        pick.setText("…")
        pick.clicked.connect(self.choose_out_dir)
        out_row.addWidget(pick)
        form.addRow("Output folder", out_row)
        self.format = QComboBox()
        for key, (label, _e, _a) in EXPORT_FORMATS.items():
            self.format.addItem(label, key)
        self.format.setCurrentIndex(self.format.findData(self.options.format))
        form.addRow("Format", self.format)
        size_row = QHBoxLayout()
        self.size_mode = QComboBox()
        for key, label in SIZES:
            self.size_mode.addItem(label, key)
        self.size_value = QSpinBox()
        self.size_value.setRange(1, 20000)
        self.size_value.setValue(1600)
        self.size_mode.currentIndexChanged.connect(lambda _i: self._size_changed())
        size_row.addWidget(self.size_mode)
        size_row.addWidget(self.size_value)
        form.addRow("Size", size_row)
        self.pattern = QLineEdit(DEFAULT_PATTERN)
        self.pattern.setToolTip("{name} = file name, {n} = number (e.g. {n:03}), "
                                "{format} = format")
        self.pattern.textChanged.connect(lambda _t: self._update())
        form.addRow("File names", self.pattern)
        self.example = QLabel()
        self.example.setObjectName("helpText")
        form.addRow("", self.example)
        align_labels(form)
        lay.addLayout(form)
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        lay.addWidget(self.bar)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(110)
        self.log.setPlaceholderText("Files that fail are listed here (and in batch_log.txt).")
        lay.addWidget(self.log)
        self.start_button = QPushButton("Start")
        self.start_button.setObjectName("primaryButton")
        self.start_button.clicked.connect(self.start)
        self.cancel_button = QPushButton("Stop")
        self.cancel_button.setToolTip("Stop after the current image")
        self.cancel_button.clicked.connect(self.cancel)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.reject)
        footer_buttons(lay, [self.close_button, self.start_button], left=[self.cancel_button])
        self._size_changed()
        self._update()

    # -- inputs ---------------------------------------------------------------------
    def add_paths(self, paths) -> None:
        have = {self.inputs.item(i).text() for i in range(self.inputs.count())}
        for p in paths:
            if str(p) not in have:
                self.inputs.addItem(str(p))
                have.add(str(p))
        self._update()

    def add_files_dialog(self):
        exts = " ".join(f"*{e}" for e in sorted(LOAD_FORMATS))
        files, _ = QFileDialog.getOpenFileNames(self, "Add images", str(self.start_dir),
                                                f"Images ({exts});;All files (*)")
        self.add_paths(files)

    def add_folder_dialog(self):
        d = QFileDialog.getExistingDirectory(self, "Add folder", str(self.start_dir))
        if d:
            self.add_paths([d])

    def choose_out_dir(self):
        d = QFileDialog.getExistingDirectory(self, "Output folder", self.out_dir.text())
        if d:
            self.out_dir.setText(d)

    def clear(self):
        self.inputs.clear()
        self._update()

    def input_paths(self) -> list[str]:
        return [self.inputs.item(i).text() for i in range(self.inputs.count())]

    def _size_changed(self):
        mode = self.size_mode.currentData()
        self.size_value.setVisible(mode != "keep")
        if mode == "scale":
            self.size_value.setRange(1, 800)
            self.size_value.setSuffix(" %")
            self.size_value.setValue(50)
        elif mode == "long_edge":
            self.size_value.setRange(1, 20000)
            self.size_value.setSuffix(" px")
            self.size_value.setValue(1600)

    def _update(self):
        files = collect_inputs(self.input_paths()) if self.inputs.count() else []
        self.count.setText(f"{len(files)} image{'s' if len(files) != 1 else ''}")
        try:
            ex = output_name(self.pattern.text(), Path(files[0] if files else "photo.jpg"), 1,
                             self.format.currentData())
            self.example.setText(f"e.g. {ex}{EXPORT_FORMATS[self.format.currentData()][1]}")
            ok_pattern = True
        except engine.SettingsError as e:
            self.example.setText(str(e))
            ok_pattern = False
        running = self.worker is not None and self.worker.isRunning()
        self.start_button.setEnabled(bool(files) and ok_pattern and not running)
        self.cancel_button.setEnabled(running)
        self.close_button.setEnabled(not running)

    # -- run ------------------------------------------------------------------------------
    def start(self) -> bool:
        if self.worker is not None and self.worker.isRunning():
            return False
        opts = engine.ExportOptions.from_dict({**self.options.to_dict(),
                                               "format": self.format.currentData()})
        mode, v = self.size_mode.currentData(), self.size_value.value()
        long_edge = v if mode == "long_edge" else None
        scale = v / 100 if mode == "scale" else None
        self.log.clear()
        self.result = None
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.worker = BatchWorker(self.input_paths(), self.settings, self.out_dir.text(), opts,
                                  self.pattern.text(), long_edge, scale, self)
        self.worker.progress.connect(self._progress)
        self.worker.finished_with.connect(self._done)
        self.worker.failed.connect(lambda m: self.log.appendPlainText(f"Batch stopped: {m}"))
        self.worker.finished.connect(self._update)
        self.worker.start()
        self._update()
        return True

    def cancel(self):
        if self.worker is not None:
            self.worker.cancel()

    def wait(self, ms: int = 120_000) -> None:
        """Block until the batch is done and its signals are delivered (tests)."""
        from PySide6.QtCore import QCoreApplication
        if self.worker is not None:
            self.worker.wait(ms)
        QCoreApplication.processEvents()

    def _progress(self, done, total, name):
        self.bar.setRange(0, max(1, total))
        self.bar.setValue(done)
        self.bar.setFormat(f"{done} / {total}" + (f"  {name}" if name else ""))

    def _done(self, res):
        self.result = res
        for src, msg in res.errors:
            self.log.appendPlainText(f"{Path(src).name}: {msg}")
        what = "Stopped: " if res.cancelled else ""
        self.bar.setFormat(f"{what}{len(res.outputs)} written, {len(res.errors)} failed "
                           f"in {res.seconds:.1f} s")
        self._update()

    def reject(self):
        if self.worker is not None and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait()
        super().reject()
