"""Floating toolbar at the bottom centre of the picture: pixel inspector, show
original, split view | zoom −, zoom % (click for 1:1), zoom +, Fit | full
screen | a small moving bar while a preview renders (shown only when a render takes
more than a moment). Also the slim "Opening…" bar shown while a file loads."""
from __future__ import annotations

from PySide6.QtCore import QEvent, QObject, QSize, Qt, QTimer
from PySide6.QtWidgets import (QFrame, QHBoxLayout, QLabel, QProgressBar, QSizePolicy,
                               QToolButton, QVBoxLayout)

from . import icons, theme
from .canvas import Canvas


class CanvasToolbar(QFrame):
    MARGIN = 14

    def __init__(self, canvas: Canvas, full_screen=None):
        super().__init__(canvas)
        self.setObjectName("canvasToolbar")
        self.canvas = canvas
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(2)
        self._icons = []

        def button(text, tip, slot, name="toolButton", checkable=False, icon=None):
            b = QToolButton()
            b.setObjectName(name)
            if icon:
                b.setIcon(icons.icon(icon, None, 17))
                b.setIconSize(QSize(17, 17))
                self._icons.append((b, icon))
            else:
                b.setText(text)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setCursor(Qt.PointingHandCursor)
            (b.toggled if checkable else b.clicked).connect(slot)
            lay.addWidget(b)
            return b

        def divider():
            d = QFrame()
            d.setFixedSize(1, 18)
            d.setStyleSheet(f"background: {theme.current()['line2']};")
            lay.addWidget(d)

        self.inspect = button("", "Pixel inspector: shows the color under the cursor",
                              canvas.set_inspector, checkable=True, icon="target")
        self.original = button("", "Show the original (or hold \\)",
                               lambda on: canvas.set_compare("original" if on else "off"),
                               checkable=True, icon="contrast")
        self.split = button("", "Split view: original on the left, drag the divider",
                            lambda on: canvas.set_compare("split" if on else "off"),
                            checkable=True, icon="split")
        canvas.compare_changed.connect(self._show_compare)
        divider()
        self.zoom_out = button("−", "Zoom out (Ctrl+−)", canvas.zoom_out)
        self.percent = button("100%", "Actual size, 1:1 (Ctrl+1)", canvas.actual_size,
                              "zoomPercent")
        self.zoom_in = button("+", "Zoom in (Ctrl+=)", canvas.zoom_in)
        self.fit = button("Fit", "Fit to window (Ctrl+0)", canvas.fit)
        divider()
        self.full = button("", "Full-screen preview (F11)", full_screen or (lambda: None),
                           icon="fullscreen")
        self.busy = QProgressBar()           # "rendering": its space is kept when hidden
        self.busy.setObjectName("renderBusy")
        self.busy.setRange(0, 0)
        self.busy.setFixedSize(28, 4)
        self.busy.setToolTip("Rendering the preview…")
        pol = self.busy.sizePolicy()
        pol.setRetainSizeWhenHidden(True)
        self.busy.setSizePolicy(pol)
        self.busy.hide()
        lay.addSpacing(4)
        lay.addWidget(self.busy, 0, Qt.AlignVCenter)
        lay.addSpacing(4)
        self._busy_timer = QTimer(self)
        self._busy_timer.setSingleShot(True)
        self._busy_timer.setInterval(250)    # quick renders never flash it
        self._busy_timer.timeout.connect(self.busy.show)
        canvas.zoom_changed.connect(self._show_zoom)
        canvas.installEventFilter(self)
        theme.manager.changed.connect(lambda _t: self._recolor())
        self._place()

    def set_busy(self, on: bool) -> None:
        """Show the moving bar while a preview renders (after a short delay)."""
        if on:
            if not self.busy.isVisible() and not self._busy_timer.isActive():
                self._busy_timer.start()
        else:
            self._busy_timer.stop()
            self.busy.hide()

    def _recolor(self):
        for b, name in self._icons:
            b.setIcon(icons.icon(name, None, 17))

    def _show_compare(self, mode: str):
        for b, m in ((self.original, "original"), (self.split, "split")):
            b.blockSignals(True)
            b.setChecked(mode == m)
            b.blockSignals(False)

    def _show_zoom(self, z: float):
        self.percent.setText(f"{z * 100:.0f}%")

    def _place(self):
        self.adjustSize()
        self.move((self.canvas.width() - self.width()) // 2,
                  self.canvas.height() - self.height() - self.MARGIN)
        self.setVisible(self.canvas.has_image())
        self.raise_()

    def eventFilter(self, obj: QObject, ev: QEvent) -> bool:
        if obj is self.canvas and ev.type() in (QEvent.Resize, QEvent.Paint):
            if ev.type() == QEvent.Resize or self.isVisible() != self.canvas.has_image():
                self._place()
        return False


class LoadingBar(QFrame):
    """"Opening clip.mp4…" with a slim moving bar, over the picture area."""

    def __init__(self, canvas: Canvas):
        super().__init__(canvas)
        self.setObjectName("loadingBar")
        self.canvas = canvas
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 14)
        lay.setSpacing(8)
        self.label = QLabel()
        lay.addWidget(self.label)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)            # moving: the time isn't known
        self.bar.setFixedHeight(6)
        lay.addWidget(self.bar)
        self.setFixedWidth(320)
        self.hide()
        canvas.installEventFilter(self)

    def start(self, text: str) -> None:
        self.label.setText(text)
        self._place()
        self.show()
        self.raise_()

    def stop(self) -> None:
        self.hide()

    def _place(self):
        self.adjustSize()
        self.move((self.canvas.width() - self.width()) // 2,
                  (self.canvas.height() - self.height()) // 2)

    def eventFilter(self, obj, ev):
        if obj is self.canvas and ev.type() == QEvent.Resize and self.isVisible():
            self._place()
        return False
