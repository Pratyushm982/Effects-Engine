"""Full-resolution export in a worker thread, with a progress dialog, and the
export options dialog.

The exported pixels are exactly `engine.render(source, settings, scale=1.0)`
(then the export options: upscale, transparent background, file format).
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog,
                               QFormLayout, QLabel, QProgressDialog, QSpinBox, QVBoxLayout,
                               QWidget)

import engine
from engine.io.image_io import EXPORT_FORMATS

FILTERS = {"png": "PNG image (*.png)", "jpg": "JPEG image (*.jpg *.jpeg)",
           "webp": "WebP image (*.webp)", "bmp": "BMP image (*.bmp)",
           "tiff": "TIFF image (*.tif *.tiff)", "svg": "SVG drawing (*.svg)"}
SUFFIXES = {"jpg": {"jpg", "jpeg"}, "tiff": {"tif", "tiff"}}


def choose_export_path(parent: QWidget, default_path: Path, fmt: str) -> Path | None:
    path, _ = QFileDialog.getSaveFileName(parent, "Export image", str(default_path),
                                          FILTERS.get(fmt, ""))
    if not path:
        return None
    p = Path(path)
    if p.suffix.lower().lstrip(".") not in SUFFIXES.get(fmt, {fmt}):
        p = p.with_suffix(EXPORT_FORMATS[fmt][1])
    return p


class ExportWorker(QThread):
    """Renders at full resolution, then writes `path` (or, with path None,
    hands the image to the UI thread for the clipboard)."""

    done = Signal(str, float)            # path, seconds
    rendered = Signal(object, float)     # image (clipboard jobs), seconds
    failed = Signal(str)
    too_complex = Signal(int, int)       # SVG element count, limit

    def __init__(self, source, settings: dict, path: Path | None,
                 options: engine.ExportOptions | str | None = None, force: bool = False,
                 parent=None):
        super().__init__(parent)
        if isinstance(options, str) or options is None:     # a bare format
            options = engine.ExportOptions.from_dict({"format": options or "png"})
        self.source, self.settings, self.options = source, settings, options
        self.path = Path(path) if path is not None else None
        self.force = force

    @property
    def fmt(self) -> str:
        return self.options.format

    def run(self):
        t = time.perf_counter()
        try:
            out = engine.render(self.source, self.settings, scale=1.0)
            if self.path is None:
                self.rendered.emit(out, time.perf_counter() - t)
                return
            p = engine.export_image(out, self.path, self.options, self.settings,
                                    force=self.force)
        except engine.SvgTooComplex as e:
            self.too_complex.emit(e.count, e.limit)
            return
        except Exception as e:
            self.failed.emit(f"{type(e).__name__}: {e}" if not isinstance(e, engine.SvgError)
                             else str(e))
            return
        self.done.emit(str(p), time.perf_counter() - t)


class ExportDialog(QProgressDialog):
    """Busy indicator shown while an ExportWorker runs (closes itself)."""

    def __init__(self, worker: ExportWorker, parent=None):
        what = worker.path.name if worker.path is not None else "the result"
        super().__init__(f"Rendering {what} at full resolution…", None, 0, 0, parent)
        self.setWindowTitle("Export")
        self.setWindowModality(Qt.WindowModal)
        self.setMinimumDuration(300)
        self.setAutoClose(True)
        worker.finished.connect(self.close)


class ExportOptionsDialog(QDialog):
    """Options for the chosen export format (only the ones that apply show)."""

    def __init__(self, options: engine.ExportOptions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export options")
        o = engine.ExportOptions.from_dict(options.to_dict())
        lay = QVBoxLayout(self)
        form = QFormLayout()
        lay.addLayout(form)
        self.form = form
        self.format = QComboBox()
        for key, (label, _ext, _alpha) in EXPORT_FORMATS.items():
            self.format.addItem(label, key)
        self.format.setCurrentIndex(self.format.findData(o.format))
        form.addRow("Format", self.format)
        self.quality = QSpinBox()
        self.quality.setRange(1, 100)
        self.quality.setValue(o.quality)
        form.addRow("Quality", self.quality)
        self.subsampling = QComboBox()
        for k, label in [("4:4:4", "4:4:4 (sharpest color)"), ("4:2:2", "4:2:2"),
                         ("4:2:0", "4:2:0 (smallest)")]:
            self.subsampling.addItem(label, k)
        self.subsampling.setCurrentIndex(self.subsampling.findData(o.subsampling))
        form.addRow("Chroma", self.subsampling)
        self.lossless = QCheckBox("Lossless")
        self.lossless.setChecked(o.lossless)
        form.addRow("", self.lossless)
        self.png_depth = QComboBox()
        for k, label in [("auto", "Auto (indexed when ≤ 256 colors)"), ("8", "8-bit"),
                         ("16", "16-bit")]:
            self.png_depth.addItem(label, k)
        self.png_depth.setCurrentIndex(self.png_depth.findData(o.png_depth))
        form.addRow("Bit depth", self.png_depth)
        self.compress = QSpinBox()
        self.compress.setRange(0, 9)
        self.compress.setValue(o.compress_level)
        self.compress.setToolTip("0 = fastest, 9 = smallest file (the pixels are the same)")
        form.addRow("Compression", self.compress)
        self.dpi = QSpinBox()
        self.dpi.setRange(0, 10000)
        self.dpi.setSpecialValueText("None")
        self.dpi.setValue(o.dpi)
        self.dpi.setToolTip("Print resolution stored in the file (pixels are not changed)")
        form.addRow("DPI", self.dpi)
        self.upscale = QSpinBox()
        self.upscale.setRange(1, 8)
        self.upscale.setPrefix("×")
        self.upscale.setValue(o.upscale)
        self.upscale.setToolTip("Enlarge with hard pixel edges (nearest neighbour)")
        form.addRow("Upscale", self.upscale)
        self.transparent = QCheckBox("Transparent background")
        self.transparent.setChecked(o.transparent)
        self.transparent.setToolTip("The background color (a mono dither's Paper, or the most "
                                    "common color) becomes transparent")
        form.addRow("", self.transparent)
        self.max_elements = QSpinBox()
        self.max_elements.setRange(1000, 10_000_000)
        self.max_elements.setSingleStep(50_000)
        self.max_elements.setGroupSeparatorShown(True)
        self.max_elements.setValue(o.max_elements)
        self.max_elements.setToolTip("Ask before writing an SVG with more elements than this")
        form.addRow("Warn above", self.max_elements)
        note = QLabel("SVG needs a flat-color result (a dither with a palette, Posterize …).")
        note.setObjectName("helpText")
        note.setWordWrap(True)
        self.svg_note = note
        lay.addWidget(note)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self.format.currentIndexChanged.connect(lambda _i: self._update())
        self.lossless.toggled.connect(lambda _c: self._update())
        self._update()

    def _show(self, widget, visible: bool):
        self.form.setRowVisible(widget, visible)

    def _update(self):
        f = self.format.currentData()
        self._show(self.quality, f in ("jpg", "webp"))
        self._show(self.subsampling, f == "jpg")
        self._show(self.lossless, f == "webp")
        self._show(self.png_depth, f == "png")
        self._show(self.compress, f == "png")
        self._show(self.dpi, f in ("png", "jpg", "bmp", "tiff"))
        self._show(self.transparent, EXPORT_FORMATS[f][2])
        self._show(self.max_elements, f == "svg")
        self.svg_note.setVisible(f == "svg")
        self.quality.setEnabled(not (f == "webp" and self.lossless.isChecked()))

    def options(self) -> engine.ExportOptions:
        return engine.ExportOptions.from_dict({
            "format": self.format.currentData(), "quality": self.quality.value(),
            "subsampling": self.subsampling.currentData(), "lossless": self.lossless.isChecked(),
            "png_depth": self.png_depth.currentData(), "compress_level": self.compress.value(),
            "dpi": self.dpi.value(), "upscale": self.upscale.value(),
            "transparent": self.transparent.isChecked(),
            "max_elements": self.max_elements.value()})
