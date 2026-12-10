"""Bar under the canvas: Open · file name · W × H · remove · Animate · Copy ·
format · options · Save."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QFrame, QHBoxLayout, QLabel, QPushButton, QToolButton

from engine.io.image_io import EXPORT_FORMATS as _FORMATS

EXPORT_FORMATS = {k: v[0] for k, v in _FORMATS.items()}
SVG_OFF_TIP = "SVG needs a flat-color result (a dither with a palette, Posterize …)"


class BottomBar(QFrame):
    open_clicked = Signal()
    remove_clicked = Signal()
    save_clicked = Signal()
    copy_clicked = Signal()
    options_clicked = Signal()
    animate_toggled = Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("bottomBar")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(8)
        self.open_button = QPushButton("Open")
        self.open_button.setToolTip("Open an image (Ctrl+O). You can also drop or paste one.")
        self.open_button.clicked.connect(self.open_clicked)
        lay.addWidget(self.open_button)
        self.file_label = QLabel()
        self.file_label.setObjectName("fileLabel")
        lay.addWidget(self.file_label)
        self.remove_button = QToolButton()
        self.remove_button.setObjectName("removeButton")
        self.remove_button.setText("✕")
        self.remove_button.setToolTip("Close this image")
        self.remove_button.clicked.connect(self.remove_clicked)
        lay.addWidget(self.remove_button)
        lay.addStretch(1)
        self.animate_button = QPushButton("Animate")
        self.animate_button.setObjectName("animateButton")
        self.animate_button.setCheckable(True)
        self.animate_button.setToolTip("Make the picture move: a loop of frames you can play "
                                       "and export as a GIF or PNG frames")
        self.animate_button.toggled.connect(self.animate_toggled)
        lay.addWidget(self.animate_button)
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("Copy the full-resolution result to the clipboard "
                                    "(Ctrl+Shift+C)")
        self.copy_button.clicked.connect(self.copy_clicked)
        lay.addWidget(self.copy_button)
        self.format = QComboBox()
        self.format.setObjectName("formatPicker")
        for key, label in EXPORT_FORMATS.items():
            self.format.addItem(label, key)
        self.format.setToolTip("Export format")
        lay.addWidget(self.format)
        self.options_button = QToolButton()
        self.options_button.setText("⚙")
        self.options_button.setToolTip("Export options (quality, bit depth, DPI, upscale, "
                                       "transparent background …)")
        self.options_button.clicked.connect(self.options_clicked)
        lay.addWidget(self.options_button)
        self.save_button = QPushButton("Save")
        self.save_button.setObjectName("primaryButton")
        self.save_button.setToolTip("Export at full resolution (Ctrl+S)")
        self.save_button.clicked.connect(self.save_clicked)
        lay.addWidget(self.save_button)
        self.set_file(None)

    def export_format(self) -> str:
        return self.format.currentData()

    def set_export_format(self, fmt: str) -> None:
        i = self.format.findData(fmt)
        if i >= 0:
            self.format.setCurrentIndex(i)

    def set_svg_enabled(self, on: bool) -> None:
        """SVG can be picked only for flat-color results (a picked SVG stays;
        exporting a continuous-tone result as SVG explains why it can't)."""
        item = self.format.model().item(self.format.findData("svg"))
        item.setEnabled(on)
        item.setToolTip("" if on else SVG_OFF_TIP)

    def set_file(self, name: str | None, size: tuple[int, int] | None = None) -> None:
        has = name is not None
        self.file_label.setText(f"{name} · {size[0]} × {size[1]}" if has
                                else "No image open")
        self.remove_button.setVisible(has)
        self.save_button.setEnabled(has)
        self.copy_button.setEnabled(has)
        self.animate_button.setEnabled(has)
