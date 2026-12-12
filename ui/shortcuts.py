"""Help: the keyboard shortcuts window and the user guide (the ? button)."""
from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QKeySequence
from PySide6.QtWidgets import (QDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QVBoxLayout, QWidget)

GUIDE_URL = "https://github.com/Pratyushm982/photo-edit/blob/main/docs/USER_GUIDE.md"

# keys that are not menu commands
EXTRA = [
    ("\\ (hold)", "Show the original"),
    ("← →", "Move the focused slider one step (Shift: ten)"),
    ("Shift + drag", "Fine slider moves"),
    ("Click a value", "Type an exact number (Enter keeps it, Esc cancels)"),
    ("Double-click a value", "Reset that setting"),
]


def guide_path() -> Path | None:
    """USER_GUIDE.md next to the frozen exe, or in docs/ when running from source."""
    if getattr(sys, "frozen", False):
        p = Path(sys.executable).resolve().parent / "USER_GUIDE.md"
    else:
        p = Path(__file__).resolve().parent.parent / "docs" / "USER_GUIDE.md"
    return p if p.is_file() else None


def open_guide() -> None:
    p = guide_path()
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)) if p else QUrl(GUIDE_URL))


def shortcut_rows(actions) -> list[tuple[str, str]]:
    """(keys, what) for every action with a shortcut, then the extra keys."""
    rows = []
    for a in actions:
        keys = [k.toString(QKeySequence.NativeText) for k in a.shortcuts() if not k.isEmpty()]
        if keys:
            rows.append((" / ".join(keys), a.text().rstrip("…")))
    return rows + EXTRA


class ShortcutsDialog(QDialog):
    def __init__(self, actions, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Keyboard shortcuts")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setMinimumSize(540, 600)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(28, 24, 28, 20)
        lay.setSpacing(14)
        title = QLabel("Keyboard shortcuts")
        title.setObjectName("dialogTitle")
        lay.addWidget(title)
        page = QWidget()
        grid = QGridLayout(page)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(8)
        self.rows = shortcut_rows(actions)
        for i, (keys, what) in enumerate(self.rows):
            k = QLabel(keys)
            k.setObjectName("paramValue")
            grid.addWidget(k, i, 0, Qt.AlignLeft | Qt.AlignTop)
            grid.addWidget(QLabel(what), i, 1, Qt.AlignLeft | Qt.AlignTop)
        grid.setColumnStretch(1, 1)
        grid.setRowStretch(len(self.rows), 1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setWidget(page)
        lay.addWidget(scroll, 1)
        row = QHBoxLayout()
        guide = QPushButton("Open the user guide")
        guide.setObjectName("flatButton")
        guide.clicked.connect(open_guide)
        row.addWidget(guide)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setObjectName("primaryButton")
        close.clicked.connect(self.reject)
        row.addWidget(close)
        lay.addLayout(row)
