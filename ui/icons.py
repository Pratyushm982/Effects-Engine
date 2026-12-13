"""Line icons drawn with QPainter in the theme's colours (no image files, so
they follow every theme). `icon(name)` returns a QIcon; `stylesheet_images`
writes the few small images the stylesheet needs (switches, check boxes, the
dropdown arrow) for the current theme and returns their paths."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap

_CACHE: dict = {}


def clear_cache() -> None:
    _CACHE.clear()


def _pen(p: QPainter, color: QColor, w: float = 1.8) -> None:
    pen = QPen(color, w)
    pen.setCapStyle(Qt.RoundCap)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)


def _draw(name: str, p: QPainter, c: QColor) -> None:
    """Draw icon `name` on a 24 x 24 grid."""
    _pen(p, c)
    P = QPointF
    if name == "menu":
        for y in (7, 12, 17):
            p.drawLine(P(4.5, y), P(19.5, y))
    elif name in ("undo", "redo"):
        path = QPainterPath(P(8, 9))
        path.lineTo(P(15, 9))
        path.cubicTo(P(19.5, 9), P(19.5, 18), P(15, 18))
        path.lineTo(P(9, 18))
        if name == "redo":
            p.translate(24, 0)
            p.scale(-1, 1)
        p.drawPath(path)
        p.drawPolyline([P(11, 5.5), P(7.5, 9), P(11, 12.5)])
    elif name == "sun":
        p.drawEllipse(QRectF(8.5, 8.5, 7, 7))
        for i in range(8):
            a = i * math.pi / 4
            p.drawLine(P(12 + 6 * math.cos(a), 12 + 6 * math.sin(a)),
                       P(12 + 8.5 * math.cos(a), 12 + 8.5 * math.sin(a)))
    elif name == "sliders":
        for y, x in ((7, 15), (12, 9), (17, 13)):
            p.drawLine(P(4.5, y), P(x - 2.2, y))
            p.drawLine(P(x + 2.2, y), P(19.5, y))
            p.drawEllipse(P(x, y), 2.2, 2.2)
    elif name == "palette":
        path = QPainterPath()
        path.moveTo(P(12, 3.5))
        path.cubicTo(P(5, 3.5), P(3.5, 9), P(3.5, 12))
        path.cubicTo(P(3.5, 17), P(7.5, 20.5), P(12, 20.5))
        path.cubicTo(P(14, 20.5), P(14, 18.5), P(13.2, 17.4))
        path.cubicTo(P(12.4, 16.2), P(13, 14.5), P(15, 14.5))
        path.lineTo(P(17, 14.5))
        path.cubicTo(P(19.5, 14.5), P(20.5, 12.5), P(20.5, 11))
        path.cubicTo(P(20.5, 6.5), P(16.5, 3.5), P(12, 3.5))
        p.drawPath(path)
        p.setBrush(c)
        for x, y in ((8, 11), (10.5, 7.5), (15, 7.8)):
            p.drawEllipse(P(x, y), 1.1, 1.1)
    elif name == "help":
        p.drawEllipse(QRectF(3.5, 3.5, 17, 17))
        path = QPainterPath(P(9.6, 9.6))
        path.cubicTo(P(9.6, 6.6), P(14.6, 6.6), P(14.6, 9.6))
        path.cubicTo(P(14.6, 11.6), P(12, 11.6), P(12, 13.8))
        p.drawPath(path)
        p.setBrush(c)
        p.drawEllipse(P(12, 16.8), 0.6, 0.6)
    elif name == "plus":
        p.drawLine(P(12, 5), P(12, 19))
        p.drawLine(P(5, 12), P(19, 12))
    elif name == "grid":
        for x, y in ((4.5, 4.5), (13, 4.5), (4.5, 13), (13, 13)):
            p.drawRoundedRect(QRectF(x, y, 6.5, 6.5), 2, 2)
    elif name == "dice":
        p.drawRoundedRect(QRectF(4, 4, 16, 16), 3.5, 3.5)
        p.setBrush(c)
        for x, y in ((8.5, 8.5), (15.5, 15.5), (12, 12)):
            p.drawEllipse(P(x, y), 0.9, 0.9)
    elif name == "sparkle":
        for i in range(8):
            a = i * math.pi / 4
            r0, r1 = (2.5, 8.5) if i % 2 == 0 else (3.5, 6.5)
            p.drawLine(P(12 + r0 * math.cos(a), 12 + r0 * math.sin(a)),
                       P(12 + r1 * math.cos(a), 12 + r1 * math.sin(a)))
    elif name in ("eye", "eye_off"):
        path = QPainterPath(P(3, 12))
        path.cubicTo(P(7, 5.5), P(17, 5.5), P(21, 12))
        path.cubicTo(P(17, 18.5), P(7, 18.5), P(3, 12))
        p.drawPath(path)
        p.drawEllipse(P(12, 12), 2.6, 2.6)
        if name == "eye_off":
            p.drawLine(P(5, 19), P(19, 5))
    elif name == "duplicate":
        p.drawRoundedRect(QRectF(8.5, 8.5, 11, 11), 2.5, 2.5)
        p.drawPolyline([P(15.5, 5.5), P(15.5, 5), P(6, 5), P(5, 6), P(5, 15.5)])
    elif name == "trash":
        p.drawLine(P(4.5, 7), P(19.5, 7))
        p.drawPolyline([P(9.5, 7), P(9.5, 4.5), P(14.5, 4.5), P(14.5, 7)])
        p.drawPolyline([P(6.5, 7), P(7.5, 19.5), P(16.5, 19.5), P(17.5, 7)])
        p.drawLine(P(10.5, 10.5), P(10.5, 16.5))
        p.drawLine(P(13.5, 10.5), P(13.5, 16.5))
    elif name == "close":
        p.drawLine(P(6.5, 6.5), P(17.5, 17.5))
        p.drawLine(P(17.5, 6.5), P(6.5, 17.5))
    elif name == "chevron_down":
        p.drawPolyline([P(7, 10), P(12, 15), P(17, 10)])
    elif name == "chevron_up":
        p.drawPolyline([P(7, 14), P(12, 9), P(17, 14)])
    elif name == "arrow_up":
        p.drawLine(P(12, 19), P(12, 5.5))
        p.drawPolyline([P(6.5, 11), P(12, 5.5), P(17.5, 11)])
    elif name == "arrow_down":
        p.drawLine(P(12, 5), P(12, 18.5))
        p.drawPolyline([P(6.5, 13), P(12, 18.5), P(17.5, 13)])
    elif name == "chevron_left":
        p.drawPolyline([P(14, 7), P(9, 12), P(14, 17)])
    elif name == "chevron_right":
        p.drawPolyline([P(10, 7), P(15, 12), P(10, 17)])
    elif name == "grip":
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        for x in (9.5, 14.5):
            for y in (7, 12, 17):
                p.drawEllipse(P(x, y), 1.5, 1.5)
    elif name == "lock":
        p.drawRoundedRect(QRectF(5.5, 10.5, 13, 9.5), 2, 2)
        path = QPainterPath(P(8.5, 10.5))
        path.lineTo(P(8.5, 8))
        path.cubicTo(P(8.5, 3.5), P(15.5, 3.5), P(15.5, 8))
        path.lineTo(P(15.5, 10.5))
        p.drawPath(path)
    elif name == "target":
        p.drawEllipse(QRectF(6, 6, 12, 12))
        for a, b in ((P(12, 2.5), P(12, 6)), (P(12, 18), P(12, 21.5)),
                     (P(2.5, 12), P(6, 12)), (P(18, 12), P(21.5, 12))):
            p.drawLine(a, b)
    elif name == "contrast":
        p.drawEllipse(QRectF(4, 4, 16, 16))
        path = QPainterPath(P(12, 4))
        path.arcTo(QRectF(4, 4, 16, 16), 90, -180)
        path.closeSubpath()
        p.setBrush(c)
        p.drawPath(path)
    elif name == "split":
        p.drawRoundedRect(QRectF(3.5, 5, 17, 14), 2.5, 2.5)
        p.drawLine(P(12, 5), P(12, 19))
    elif name == "fullscreen":
        for pts in (((4, 9), (4, 4), (9, 4)), ((15, 4), (20, 4), (20, 9)),
                    ((20, 15), (20, 20), (15, 20)), ((9, 20), (4, 20), (4, 15))):
            p.drawPolyline([P(*q) for q in pts])
    elif name == "play":
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        path = QPainterPath(P(8, 5.5))
        path.lineTo(P(19, 12))
        path.lineTo(P(8, 18.5))
        path.closeSubpath()
        p.drawPath(path)
    elif name == "pause":
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        p.drawRoundedRect(QRectF(7, 5.5, 3.5, 13), 1, 1)
        p.drawRoundedRect(QRectF(13.5, 5.5, 3.5, 13), 1, 1)
    elif name == "search":
        p.drawEllipse(QRectF(5, 5, 11, 11))
        p.drawLine(P(14.2, 14.2), P(19, 19))
    elif name == "reset":
        path = QPainterPath()
        path.arcMoveTo(QRectF(5, 5, 14, 14), 120)
        path.arcTo(QRectF(5, 5, 14, 14), 120, 300)
        p.drawPath(path)
        p.drawPolyline([P(6.2, 4.5), P(8.5, 6.9), P(5.6, 8.6)])
    elif name == "check":
        p.drawPolyline([P(6, 12.5), P(10, 16.5), P(18, 7.5)])
    elif name == "wave":
        path = QPainterPath(P(3, 12))
        path.cubicTo(P(6, 5), P(9, 5), P(12, 12))
        path.cubicTo(P(15, 19), P(18, 19), P(21, 12))
        p.drawPath(path)


def pixmap(name: str, color: str | QColor | None = None, size: int = 18,
           dpr: float = 2.0) -> QPixmap:
    from . import theme
    c = QColor(color) if color is not None else theme.color("text")
    key = (name, c.name(QColor.HexArgb), size, dpr)
    pm = _CACHE.get(key)
    if pm is None:
        pm = QPixmap(int(size * dpr), int(size * dpr))
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(size * dpr / 24.0, size * dpr / 24.0)
        _draw(name, p, c)
        p.end()
        pm.setDevicePixelRatio(dpr)
        _CACHE[key] = pm
    return pm


def icon(name: str, color: str | QColor | None = None, size: int = 18,
         disabled: str | QColor | None = None) -> QIcon:
    from . import theme
    ic = QIcon(pixmap(name, color, size))
    ic.addPixmap(pixmap(name, disabled or theme.color("muted"), size), QIcon.Disabled)
    return ic


# -- images for the stylesheet ----------------------------------------------------------------
def _image_dir() -> Path:
    d = Path(tempfile.gettempdir()) / "EffectsEngine_ui"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _save(pm: QPixmap, name: str) -> str:
    path = _image_dir() / name
    pm.save(str(path), "PNG")
    return path.as_posix()


def stylesheet_images(t) -> dict:
    """Switch, check box and dropdown-arrow images in the colours of theme `t`."""
    out = {}
    tag = "".join(t[k].lstrip("#") for k in ("accent", "onAccent", "line2", "muted", "text"))[:42]

    def canvas(w, h):
        pm = QPixmap(w * 2, h * 2)
        pm.fill(Qt.transparent)
        p = QPainter(pm)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(2, 2)
        return pm, p

    for on in (False, True):
        pm, p = canvas(30, 18)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(t["accent"] if on else t["line2"]))
        p.drawRoundedRect(QRectF(0, 1, 30, 16), 8, 8)
        p.setBrush(QColor(t["onAccent"] if on else t["text"]))
        p.drawEllipse(QPointF(22 if on else 8, 9), 5.5, 5.5)
        p.end()
        out["switch_on" if on else "switch_off"] = _save(pm, f"switch_{int(on)}_{tag}.png")
        pm, p = canvas(16, 16)
        if on:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(t["accent"]))
            p.drawRoundedRect(QRectF(1, 1, 14, 14), 4, 4)
            _pen(p, QColor(t["onAccent"]), 2)
            p.drawPolyline([QPointF(4.5, 8.5), QPointF(7, 11), QPointF(11.8, 5.5)])
        else:
            _pen(p, QColor(t["muted"]), 1.2)
            p.drawRoundedRect(QRectF(1.5, 1.5, 13, 13), 4, 4)
        p.end()
        out["check_on" if on else "check_off"] = _save(pm, f"check_{int(on)}_{tag}.png")
    pm, p = canvas(12, 12)
    p.scale(0.5, 0.5)
    _pen(p, QColor(t["text2"]), 2.2)
    p.drawPolyline([QPointF(6, 9), QPointF(12, 15), QPointF(18, 9)])
    p.end()
    out["chevron"] = _save(pm, f"chevron_{tag}.png")
    return out
