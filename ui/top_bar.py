"""The bar across the top of the window (Phase 16, D50):

☰ menu · logo · Effects Engine · Open · file chip (name, size, ✕) · undo · redo
… Animate · Copy · format · export options · Export · Appearance · Help (?)
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QComboBox, QFrame, QHBoxLayout, QLabel, QMenu, QPushButton,
                               QToolButton)

from engine.io.image_io import EXPORT_FORMATS as _FORMATS

from . import icons, theme

EXPORT_FORMATS = {k: v[0] for k, v in _FORMATS.items()}
SVG_OFF_TIP = "SVG needs a flat-color result (a dither with a palette, Posterize …)"
LOGO = Path(__file__).resolve().parent / "resources" / "e2.png"


class TopBar(QFrame):
    open_clicked = Signal()
    remove_clicked = Signal()
    save_clicked = Signal()
    copy_clicked = Signal()
    options_clicked = Signal()
    animate_toggled = Signal(bool)
    undo_clicked = Signal()
    redo_clicked = Signal()
    appearance_clicked = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("topBar")
        self.setFixedHeight(56)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)
        self.menu_button = self._icon("menu", "Menu")
        self.menu_button.setPopupMode(QToolButton.InstantPopup)
        self.menu = QMenu(self)
        self.menu_button.setMenu(self.menu)
        lay.addWidget(self.menu_button)
        self.logo = QLabel()
        pm = QPixmap(str(LOGO))
        if not pm.isNull():
            pm = pm.scaled(56, 56, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            pm.setDevicePixelRatio(2.0)
            self.logo.setPixmap(pm)
        lay.addWidget(self.logo)
        title = QLabel("Effects Engine")
        title.setObjectName("appTitle")
        lay.addWidget(title)
        lay.addSpacing(10)
        self.open_button = QPushButton("Open")
        self.open_button.setToolTip("Open an image, GIF or video (Ctrl+O). You can also drop "
                                    "or paste one.")
        self.open_button.clicked.connect(self.open_clicked)
        lay.addWidget(self.open_button)
        self.chip = QFrame()
        self.chip.setObjectName("fileChip")
        cl = QHBoxLayout(self.chip)
        cl.setContentsMargins(14, 0, 6, 0)
        cl.setSpacing(8)
        self.file_name = QLabel()
        self.file_name.setObjectName("fileName")
        cl.addWidget(self.file_name)
        self.file_size = QLabel()
        self.file_size.setObjectName("fileSize")
        cl.addWidget(self.file_size)
        self.remove_button = self._icon("close", "Close this file", 14)
        self.remove_button.clicked.connect(self.remove_clicked)
        cl.addWidget(self.remove_button)
        self.chip.setFixedHeight(36)
        lay.addWidget(self.chip)
        self.file_label = QLabel()         # the whole text in one place (tests, accessibility)
        self.file_label.hide()
        self.undo_button = self._icon("undo", "Undo (Ctrl+Z)")
        self.undo_button.clicked.connect(self.undo_clicked)
        lay.addWidget(self.undo_button)
        self.redo_button = self._icon("redo", "Redo (Ctrl+Y)")
        self.redo_button.clicked.connect(self.redo_clicked)
        lay.addWidget(self.redo_button)
        lay.addStretch(1)
        self.animate_button = QPushButton("Animate")
        self.animate_button.setObjectName("animateButton")
        self.animate_button.setCheckable(True)
        self.animate_button.setToolTip("Make the picture move: a loop of frames you can play "
                                       "and export as a video, GIF or PNG frames")
        self.animate_button.toggled.connect(self.animate_toggled)
        lay.addWidget(self.animate_button)
        self.copy_button = QPushButton("Copy")       # same outlined button as Open, Animate
        self.copy_button.setToolTip("Copy the full-resolution result to the clipboard "
                                    "(Ctrl+Shift+C)")
        self.copy_button.clicked.connect(self.copy_clicked)
        lay.addWidget(self.copy_button)
        lay.addSpacing(10)
        self.format_label = QLabel("Format")
        self.format_label.setObjectName("barLabel")
        lay.addWidget(self.format_label)
        self.format = QComboBox()
        self.format.setObjectName("formatPicker")
        for key, label in EXPORT_FORMATS.items():
            self.format.addItem(label, key)
        self.format.setToolTip("File format for Export and Batch export")
        self.format.setMinimumWidth(96)
        lay.addWidget(self.format)
        self.options_button = self._icon("sliders", "Export options (quality, bit depth, DPI, "
                                         "upscale, transparent background …)")
        self.options_button.clicked.connect(self.options_clicked)
        lay.addWidget(self.options_button)
        self.save_button = QPushButton("Export")
        self.save_button.setObjectName("primaryButton")
        self.save_button.setToolTip("Export at full resolution (Ctrl+S)")
        self.save_button.clicked.connect(self.save_clicked)
        lay.addWidget(self.save_button)
        lay.addSpacing(4)
        self.appearance_button = self._icon("palette", "Appearance: themes and colors")
        self.appearance_button.clicked.connect(self.appearance_clicked)
        lay.addWidget(self.appearance_button)
        self.help_button = self._icon("help", "Help: keyboard shortcuts, user guide, About")
        self.help_button.setPopupMode(QToolButton.InstantPopup)
        self.help_menu = QMenu(self)               # filled by the main window
        self.help_button.setMenu(self.help_menu)
        lay.addWidget(self.help_button)
        theme.manager.changed.connect(lambda _t: self.refresh_icons())
        self.set_file(None)

    def _icon(self, name, tip, size=18):
        b = QToolButton()
        b.setObjectName("iconButton")
        b.icon_name = name
        b.icon_px = size
        b.setIcon(icons.icon(name, None, size))
        b.setIconSize(QSize(size, size))
        b.setToolTip(tip)
        b.setCursor(Qt.PointingHandCursor)
        return b

    def refresh_icons(self) -> None:
        for b in self.findChildren(QToolButton):
            if hasattr(b, "icon_name"):
                b.setIcon(icons.icon(b.icon_name, None, b.icon_px))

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

    def set_file(self, name: str | None, size: tuple[int, int] | None = None,
                 extra: str = "") -> None:
        has = name is not None
        self.file_name.setText(name or "")
        self.file_size.setText(f"{size[0]} × {size[1]}{extra}" if has and size else "")
        self.file_label.setText(f"{name} · {size[0]} × {size[1]}" if has and size
                                else "No image open")
        self.chip.setVisible(has)
        self.remove_button.setVisible(has)
        self.save_button.setEnabled(has)
        self.copy_button.setEnabled(has)
        self.animate_button.setEnabled(has)
