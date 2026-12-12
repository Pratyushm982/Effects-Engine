"""Windows 11: paint each window's title bar and edge in the theme's colours
instead of the system accent colour (which can be bright orange, blue …).
Also keeps every dialog inside the screen's free area (above the taskbar).

Uses DwmSetWindowAttribute; on older Windows, or anywhere else, the calls
fail quietly and the system title bar stays as it is.
"""
from __future__ import annotations

import sys

from PySide6.QtCore import QEvent, QObject
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QDialog, QWidget

from . import theme

DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_BORDER_COLOR = 34
DWMWA_CAPTION_COLOR = 35
DWMWA_TEXT_COLOR = 36


def _colorref(c: str) -> int:
    q = QColor(c)
    return q.red() | (q.green() << 8) | (q.blue() << 16)


def style_window(w: QWidget) -> None:
    """Theme one top-level window's title bar (no-op off Windows)."""
    if sys.platform != "win32" or not w.isWindow() or QApplication.platformName() != "windows":
        return
    try:
        import ctypes
        hwnd = int(w.winId())
        t = theme.current()
        dark = QColor(t["bg"]).lightness() < 128

        def setattr_(attr, value):
            v = ctypes.c_int(value)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, attr, ctypes.byref(v),
                                                       ctypes.sizeof(v))
        setattr_(DWMWA_USE_IMMERSIVE_DARK_MODE, 1 if dark else 0)
        setattr_(DWMWA_CAPTION_COLOR, _colorref(t["bg"]))
        setattr_(DWMWA_TEXT_COLOR, _colorref(t["text"]))
        setattr_(DWMWA_BORDER_COLOR, _colorref(t["line"]))
    except Exception:   # older Windows or no DWM: keep the system look
        pass


def restyle_all() -> None:
    for w in QApplication.topLevelWidgets():
        if w.isVisible():
            style_window(w)


def fit_to_screen(w: QWidget) -> None:
    """Shrink a dialog that is taller or wider than the screen's free area
    (the screen minus the taskbar) and move it fully onto it."""
    screen = w.screen() or QApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    frame = w.frameGeometry()
    extra_w, extra_h = frame.width() - w.width(), frame.height() - w.height()
    max_w, max_h = avail.width() - extra_w - 16, avail.height() - extra_h - 16
    if w.width() > max_w or w.height() > max_h:
        w.setMinimumSize(min(w.minimumWidth(), max_w), min(w.minimumHeight(), max_h))
        w.resize(min(w.width(), max_w), min(w.height(), max_h))
    frame = w.frameGeometry()
    x = min(max(frame.x(), avail.x()), avail.right() - frame.width() + 1)
    y = min(max(frame.y(), avail.y()), avail.bottom() - frame.height() + 1)
    if (x, y) != (frame.x(), frame.y()):
        w.move(x, y)


class TitleBarTheme(QObject):
    """Styles every window as it is first shown, and all of them when the theme changes."""

    def __init__(self, app: QApplication):
        super().__init__(app)
        app.installEventFilter(self)
        theme.manager.changed.connect(lambda _t: restyle_all())

    def eventFilter(self, obj, ev):
        if ev.type() == QEvent.Show and isinstance(obj, QWidget) and obj.isWindow():
            style_window(obj)
            if isinstance(obj, QDialog):
                fit_to_screen(obj)
        return False
