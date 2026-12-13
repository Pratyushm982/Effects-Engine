"""Variations grid (E2): four seeded re-rolls of the active layer in a 2 × 2
grid, shown as previews of the current picture. Click one to use it (one
undo step); "More" rolls four new ones. Nothing changes until a variation is picked."""
from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QSize, Qt, Signal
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


def _fmt(p: dict, v) -> str:
    """A parameter value as the card shows it (choice labels, units)."""
    if p.get("type") == "choice":
        return next((o["label"] for o in p.get("options", []) if o["value"] == v), str(v))
    if p.get("type") == "bool":
        return "on" if v else "off"
    if isinstance(v, float):
        v = round(v, 2)
        v = int(v) if v == int(v) else v
    return f"{v}{p.get('unit', '') if p.get('unit') == '%' else ''}"


def describe_change(schema: dict | None, before: dict, after: dict, limit: int = 3) -> str:
    """One short line naming what a variation changed, e.g.
    "Grain size 1.4 · Density 22% · new colors"."""
    if schema is None:
        return ""
    parts, colors = [], False
    for p in schema.get("params", []):
        name = p["name"]
        if before.get(name, p.get("default")) == after.get(name, p.get("default")):
            continue
        if p.get("group") == "Color" or name in ("colors", "stops", "palette", "gradient"):
            colors = True
            continue
        parts.append(f"{p['label']} {_fmt(p, after.get(name))}")
    extra = len(parts) - limit
    line = parts[:limit] + ([f"+{extra} more"] if extra > 0 else [])
    if colors:
        line.append("new colors")
    return " · ".join(line) or "small changes"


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
        base = next((n for n in settings["stack"] if n["id"] == node_id), {})
        self.base_params = base.get("params", {})
        self.schema = next((e for e in engine.list_effects() if e["id"] == base.get("effect")),
                           None)
        what = f"{self.schema['label']} ({self.schema['category']})" if self.schema else \
            "the current layer"
        note = QLabel(f"Four random takes on {what}, the active layer. Click one to use it; "
                      "Ctrl+Z goes back.")
        note.setObjectName("helpText")
        note.setWordWrap(True)
        lay.addWidget(note)
        self.grid = QGridLayout()
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(14)
        h, w = self.small.shape[:2]            # cards take the picture's shape
        self.buttons, self.captions = [], []
        for i in range(COUNT):
            cell = QVBoxLayout()
            cell.setSpacing(6)
            b = QToolButton()
            b.setObjectName("variationTile")
            b.setIconSize(QSize(w, h))
            b.setFixedSize(w + 12, h + 12)
            b.clicked.connect(lambda _=False, i=i: self.adopt(i))
            cell.addWidget(b)
            cap = QLabel()
            cap.setObjectName("helpText")
            cap.setWordWrap(True)
            cap.setFixedWidth(w + 12)
            cap.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            cap.setMinimumHeight(cap.fontMetrics().lineSpacing() * 2)
            cell.addWidget(cap)
            self.grid.addLayout(cell, i // 2, i % 2)
            self.buttons.append(b)
            self.captions.append(cap)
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
        for b, cap, s in zip(self.buttons, self.captions, self.options):
            node = next((n for n in s["stack"] if n["id"] == self.node_id), {})
            cap.setText(describe_change(self.schema, self.base_params, node.get("params", {})))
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


__all__ = ["VariationsDialog", "describe_change", "small_copy", "to_pixmap"]
