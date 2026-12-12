"""The Presets window (opened from the Presets tile or Ctrl+P). It stays open
beside the main window, so looks can be tried one after another."""
from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPushButton, QVBoxLayout

from .stack_model import StackModel
from .tabs.presets_tab import PresetsTab


class PresetsWindow(QDialog):
    def __init__(self, model: StackModel, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Presets")
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)
        self.setModal(False)
        self.resize(1040, 640)
        self.model = model
        self._before = None              # the stack when the window opened
        self._tried = False              # a look was applied since then
        lay = QVBoxLayout(self)
        lay.setContentsMargins(24, 20, 24, 20)
        lay.setSpacing(12)
        head = QHBoxLayout()
        title = QLabel("Presets")
        title.setObjectName("dialogTitle")
        head.addWidget(title)
        head.addStretch(1)
        lay.addLayout(head)
        sub = QLabel("Ready-made looks and your saved ones, shown on the same sample picture.")
        sub.setObjectName("helpText")
        lay.addWidget(sub)
        self.tab = PresetsTab(model)
        lay.addWidget(self.tab, 1)
        # Clicking a look already applies it; Done (or a double-click) keeps it
        # and closes the window; Cancel (Esc, or closing the window) puts back
        # the stack it had when the window opened.
        self.tab.applied.connect(lambda _pid: setattr(self, "_tried", True))
        foot = QHBoxLayout()
        note = QLabel("Click a look to try it on your picture. Done (or a double-click) keeps "
                      "it; Cancel goes back.")
        note.setObjectName("helpText")
        foot.addWidget(note, 1)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setToolTip("Put back the layers you had when this window opened")
        self.cancel_button.clicked.connect(self.reject)
        foot.addWidget(self.cancel_button)
        self.done_button = QPushButton("Done")
        self.done_button.setObjectName("primaryButton")
        self.done_button.setDefault(True)
        self.done_button.clicked.connect(self.accept)
        foot.addWidget(self.done_button)
        lay.addLayout(foot)
        self.tab.list.itemDoubleClicked.connect(lambda _it: self.accept())

    def showEvent(self, e):
        if not e.spontaneous():
            self._before = self.model.snapshot()
            self._tried = False
        super().showEvent(e)

    def reject(self):
        """Cancel: put back the stack from when the window opened (one undo step)."""
        if self._tried and self._before is not None and self.model.snapshot() != self._before:
            self.model.set_settings(self._before)
        self._before, self._tried = None, False
        super().reject()

    def accept(self):
        self._before, self._tried = None, False
        super().accept()
