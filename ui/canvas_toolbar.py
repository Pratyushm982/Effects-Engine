"""Small floating toolbar in the canvas's top-right corner: pixel inspector,
show original, split view, then zoom −, zoom % (click for 1:1), zoom +, fit."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject
from PySide6.QtWidgets import QFrame, QHBoxLayout, QToolButton

from .canvas import Canvas


class CanvasToolbar(QFrame):
    MARGIN = 10

    def __init__(self, canvas: Canvas):
        super().__init__(canvas)
        self.setObjectName("canvasToolbar")
        self.canvas = canvas
        lay = QHBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 2)
        lay.setSpacing(2)

        def button(text, tip, slot, name="toolButton", checkable=False):
            b = QToolButton()
            b.setObjectName(name)
            b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            (b.toggled if checkable else b.clicked).connect(slot)
            lay.addWidget(b)
            return b

        self.inspect = button("⌖", "Pixel inspector: shows the color under the cursor",
                              canvas.set_inspector, checkable=True)
        self.original = button("◐", "Show the original (or hold \\)",
                               lambda on: canvas.set_compare("original" if on else "off"),
                               checkable=True)
        self.split = button("◫", "Split view: original on the left, drag the divider",
                            lambda on: canvas.set_compare("split" if on else "off"),
                            checkable=True)
        canvas.compare_changed.connect(self._show_compare)

        self.zoom_out = button("−", "Zoom out", canvas.zoom_out)
        self.percent = button("100%", "Actual size (1:1)", canvas.actual_size, "zoomPercent")
        self.zoom_in = button("+", "Zoom in", canvas.zoom_in)
        self.fit = button("Fit", "Fit to window", canvas.fit)
        canvas.zoom_changed.connect(self._show_zoom)
        canvas.installEventFilter(self)
        self._place()

    def _show_compare(self, mode: str):
        for b, m in ((self.original, "original"), (self.split, "split")):
            b.blockSignals(True)
            b.setChecked(mode == m)
            b.blockSignals(False)

    def _show_zoom(self, z: float):
        self.percent.setText(f"{z * 100:.0f}%")

    def _place(self):
        self.adjustSize()
        self.move(self.canvas.width() - self.width() - self.MARGIN, self.MARGIN)
        self.raise_()

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self.canvas and ev.type() == QEvent.Resize:
            self._place()
        return False
