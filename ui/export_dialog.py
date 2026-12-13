"""Full-resolution export in a worker thread, with a progress dialog, and the
export options dialog.

The exported pixels are exactly `engine.render(source, settings, scale=1.0)`
(then the export options: upscale, transparent background, file format).
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout,
                               QHBoxLayout, QLabel, QProgressDialog, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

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


class IntChoice(QComboBox):
    """A dropdown of whole numbers with value()/setValue(), for settings with a few
    sensible values (a value not in the list is added, so nothing is lost)."""

    def __init__(self, choices: list[tuple[int, str]], parent=None):
        super().__init__(parent)
        for v, label in choices:
            self.addItem(label, v)

    def value(self) -> int:
        return int(self.currentData())

    def setValue(self, v: int) -> None:
        i = self.findData(int(v))
        if i < 0:
            self.addItem(str(int(v)), int(v))
            i = self.count() - 1
        self.setCurrentIndex(i)


def dialog_header(lay: QVBoxLayout, title: str, note: str) -> None:
    """The title and one-line explanation every E² dialog opens with."""
    lay.setContentsMargins(24, 20, 24, 20)
    lay.setSpacing(12)
    t = QLabel(title)
    t.setObjectName("dialogTitle")
    lay.addWidget(t)
    n = QLabel(note)
    n.setObjectName("helpText")
    n.setWordWrap(True)
    lay.addWidget(n)


def form_layout() -> QFormLayout:
    """A form whose labels line up with the middle of their fields."""
    form = QFormLayout()
    form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
    form.setHorizontalSpacing(16)
    form.setVerticalSpacing(10)
    return form


def align_labels(form: QFormLayout) -> None:
    """Centre each label on its field (QFormLayout puts labels at the top of a
    row, which looks a few pixels high next to 34 px fields)."""
    for i in range(form.rowCount()):
        label = form.itemAt(i, QFormLayout.LabelRole)
        field = form.itemAt(i, QFormLayout.FieldRole)
        if label is None or field is None or label.widget() is None:
            continue
        w = label.widget()
        h = field.widget().sizeHint().height() if field.widget() else field.sizeHint().height()
        w.setMinimumHeight(h)
        w.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)


def footer_buttons(lay: QVBoxLayout, buttons: list[QPushButton], left=()) -> QHBoxLayout:
    """Buttons at the bottom right in the app's order: secondary ones first, the
    main action last (styled primaryButton by the caller); `left` go bottom left."""
    row = QHBoxLayout()
    for b in left:
        row.addWidget(b)
    row.addStretch(1)
    for b in buttons:
        row.addWidget(b)
    lay.addLayout(row)
    return row


class ExportOptionsDialog(QDialog):
    """Options for the chosen export format (only the ones that apply show)."""

    def __init__(self, options: engine.ExportOptions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export options")
        o = engine.ExportOptions.from_dict(options.to_dict())
        lay = QVBoxLayout(self)
        dialog_header(lay, "Export options",
                      "Used by Export, Copy and Batch export. Only the options for the "
                      "chosen format are shown.")
        form = form_layout()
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
        self.dpi = IntChoice([(0, "Not set"), (72, "72"), (96, "96"), (150, "150"),
                              (300, "300 (print)"), (600, "600")])
        self.dpi.setValue(o.dpi)
        self.dpi.setToolTip("Print resolution stored in the file (pixels are not changed)")
        form.addRow("DPI", self.dpi)
        self.upscale = IntChoice([(1, "×1 (original size)")]
                                 + [(n, f"×{n}") for n in range(2, 9)])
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
        align_labels(form)
        lay.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        done = QPushButton("Done")
        done.setObjectName("primaryButton")
        done.setDefault(True)
        done.clicked.connect(self.accept)
        footer_buttons(lay, [cancel, done])
        self.setMinimumWidth(440)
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
