"""Variations grid (E2): four seeded re-rolls of the active layer in a 2 × 2
grid, shown as previews of the current picture. Click one to use it (one
undo step); "More" rolls four new ones. Nothing changes until a variation is picked."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QSize, Signal
from PySide6.QtGui import QIcon, QImage, QPixmap
from PySide6.QtWidgets import (QComboBox, QDialog, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QToolButton, QVBoxLayout)

import engine

COUNT = 4
THUMB_EDGE = 280
MODES = [("both", "Settings and colors"), ("settings", "Settings only"),
         ("palette", "Colors only")]


def small_copy(img: np.ndarray, edge: int = THUMB_EDGE) -> tuple[np.ndarray, float]:
    h, w = img.shape[:2]
    f = min(1.0, edge / max(h, w))
    small = cv2.resize(img, (max(1, round(w * f)), max(1, round(h * f))),
                       interpolation=cv2.INTER_AREA)
    return small, f


def to_pixmap(img: np.ndarray) -> QPixmap:
    rgb = np.ascontiguousarray(img[..., :3])
    h, w = rgb.shape[:2]
    q = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888)
    return QPixmap.fromImage(q.copy())


class VariationsDialog(QDialog):
    adopted = Signal(dict)

    def __init__(self, source: np.ndarray, settings: dict, node_id: str, seed: int = 1,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Variations")
        self.settings, self.node_id, self.seed = settings, node_id, seed
        self.small, self.scale = small_copy(source)
        self.options: list[dict] = []
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        title = QLabel("Variations")
        title.setObjectName("dialogTitle")
        lay.addWidget(title)
        note = QLabel("Four random takes on the current layer. Click one to use it; "
                      "Ctrl+Z goes back.")
        note.setObjectName("helpText")
        lay.addWidget(note)
        self.grid = QGridLayout()
        self.grid.setSpacing(10)
        self.buttons = []
        for i in range(COUNT):
            b = QToolButton()
            b.setObjectName("variationTile")
            b.setIconSize(QSize(THUMB_EDGE, THUMB_EDGE))
            b.setFixedSize(THUMB_EDGE + 12, THUMB_EDGE + 12)
            b.clicked.connect(lambda _=False, i=i: self.adopt(i))
            self.grid.addWidget(b, i // 2, i % 2)
            self.buttons.append(b)
        lay.addLayout(self.grid)
        row = QHBoxLayout()
        self.mode = QComboBox()
        for key, label in MODES:
            self.mode.addItem(label, key)
        self.mode.currentIndexChanged.connect(lambda _i: self.roll())
        row.addWidget(QLabel("Vary"))
        row.addWidget(self.mode)
        row.addStretch(1)
        more = QPushButton("More")
        more.setToolTip("Roll four new variations")
        more.clicked.connect(lambda: self.roll(self.seed + 7919))
        row.addWidget(more)
        close = QPushButton("Close")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)
        self.roll(seed)

    def roll(self, seed: int | None = None) -> None:
        if seed is not None:
            self.seed = seed
        self.options = engine.variations(self.settings, self.node_id, COUNT, self.seed,
                                         self.mode.currentData())
        for b, s in zip(self.buttons, self.options):
            try:
                img = engine.render(self.small, s, scale=self.scale)
                b.setIcon(QIcon(to_pixmap(img)))
                b.setEnabled(True)
                b.setToolTip("Use this variation")
            except Exception as e:   # one bad roll should not break the grid
                b.setIcon(QIcon())
                b.setEnabled(False)
                b.setToolTip(f"Could not render: {e}")
            QCoreApplication.processEvents()

    def adopt(self, i: int) -> None:
        if 0 <= i < len(self.options):
            self.adopted.emit(self.options[i])
            self.accept()


__all__ = ["VariationsDialog", "small_copy", "to_pixmap"]
