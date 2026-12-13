"""Image canvas: zoom (wheel, toolbar), pan (drag), fit and 1:1, plus
before/after compare (show the original, or a split view with a draggable
divider: original on the left) and a pixel inspector (color under the cursor).

Zoom is measured against the full-resolution image, so 100% means one source
pixel per screen pixel even while the preview is rendered smaller. At 100% and
above the image is drawn with nearest-neighbour sampling so dither dots stay
crisp; below 100% it is smoothed.
"""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QPushButton, QWidget

ZOOM_MIN, ZOOM_MAX, ZOOM_STEP = 0.02, 32.0, 1.25


def to_qimage(arr: np.ndarray) -> QImage:
    """uint8 HxWx3/4 RGB(A) -> QImage (deep copy, safe to keep)."""
    arr = np.ascontiguousarray(arr)
    h, w, c = arr.shape
    fmt = QImage.Format_RGBA8888 if c == 4 else QImage.Format_RGB888
    return QImage(arr.data, w, h, w * c, fmt).copy()


def from_qimage(img: QImage) -> np.ndarray:
    """QImage -> uint8 HxWx4 RGBA array."""
    img = img.convertToFormat(QImage.Format_RGBA8888)
    w, h = img.width(), img.height()
    buf = np.frombuffer(img.constBits(), np.uint8, count=img.sizeInBytes())
    arr = buf.reshape(h, img.bytesPerLine())[:, : w * 4].reshape(h, w, 4).copy()
    if (arr[..., 3] == 255).all():
        arr = np.ascontiguousarray(arr[..., :3])
    return arr


class Canvas(QWidget):
    zoom_changed = Signal(float)
    compare_changed = Signal(str)          # "off" | "original" | "split"
    pixel_hovered = Signal(object)         # (x, y, (r, g, b)) in full-res pixels, or None
    open_requested = Signal()              # the "Open image…" button of the empty canvas

    SPLIT_GRAB = 7                         # px either side of the divider that grab it

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("canvas")
        self.setMinimumSize(320, 240)
        self.setMouseTracking(True)
        self._pixmap: QPixmap | None = None
        self._full = (0, 0)          # full-resolution (w, h)
        self.zoom = 1.0
        self.offset = QPointF(0, 0)  # top-left of the image in widget coords
        self.fit_mode = True
        self._drag = None
        self.placeholder = "Drop an image, GIF or video here"
        self.placeholder_hint = "Paste works too (Ctrl+V)"
        self.open_button = QPushButton("Open image…", self)
        self.open_button.setObjectName("primaryButton")
        self.open_button.setToolTip("Open an image, GIF or video (Ctrl+O)")
        self.open_button.setCursor(Qt.PointingHandCursor)
        self.open_button.clicked.connect(self.open_requested)
        self.open_button.adjustSize()
        self._arr: np.ndarray | None = None        # the shown result (for the inspector)
        self._original: QPixmap | None = None
        self._orig_arr: np.ndarray | None = None
        self.compare = "off"
        self.split = 0.5                            # divider position, 0-1 of the image width
        self.holding_original = False               # "\\" held down
        self.inspector = False
        self.probe = None                           # (widget pos, x, y, rgb) under the cursor

    # -- image ----------------------------------------------------------------
    def has_image(self) -> bool:
        return self._pixmap is not None

    def set_image(self, arr: np.ndarray, full_size: tuple[int, int]) -> None:
        """Show `arr` (possibly a smaller preview) at the size of `full_size` (w, h)."""
        new_size = tuple(full_size) != self._full
        self._arr = arr
        self._pixmap = QPixmap.fromImage(to_qimage(arr))
        self._full = tuple(full_size)
        self.open_button.hide()
        if new_size or self.fit_mode:
            self.fit()
        self.update()

    def set_original(self, arr: np.ndarray | None) -> None:
        """The untouched source, shown by the compare modes."""
        self._orig_arr = arr
        self._original = QPixmap.fromImage(to_qimage(arr)) if arr is not None else None
        self.update()

    def clear(self) -> None:
        self._pixmap = None
        self._arr = None
        self._full = (0, 0)
        self.set_original(None)
        self.probe = None
        self.open_button.show()
        self._place_open_button()
        self.update()

    # -- compare / inspector ----------------------------------------------------
    def set_compare(self, mode: str) -> None:
        if mode not in ("off", "original", "split"):
            raise ValueError(mode)
        if mode != self.compare:
            self.compare = mode
            self.compare_changed.emit(mode)
            self.update()

    def set_holding_original(self, on: bool) -> None:
        self.holding_original = bool(on)
        self.update()

    def showing_original(self) -> bool:
        """The whole canvas shows the original right now."""
        return self._original is not None and (self.holding_original or self.compare == "original")

    def set_inspector(self, on: bool) -> None:
        self.inspector = bool(on)
        self.probe = None
        self.setCursor(Qt.CrossCursor) if on else self.unsetCursor()
        self.update()

    def image_point(self, pos: QPointF) -> tuple[int, int] | None:
        """Full-resolution pixel under a widget position (None outside the image)."""
        if not self.has_image():
            return None
        x = int((pos.x() - self.offset.x()) / self.zoom)
        y = int((pos.y() - self.offset.y()) / self.zoom)
        w, h = self._full
        return (x, y) if 0 <= x < w and 0 <= y < h else None

    def color_at(self, x: int, y: int, original: bool = False):
        """(r, g, b) shown at full-res pixel (x, y): sampled from the preview."""
        arr = self._orig_arr if original and self._orig_arr is not None else self._arr
        if arr is None:
            return None
        w, h = self._full
        px = min(arr.shape[1] - 1, int(x * arr.shape[1] / w))
        py = min(arr.shape[0] - 1, int(y * arr.shape[0] / h))
        return tuple(int(v) for v in arr[py, px, :3])

    def _divider_x(self) -> float:
        return self.offset.x() + self.split * self._full[0] * self.zoom

    def _on_divider(self, pos: QPointF) -> bool:
        return (self.compare == "split" and self._original is not None
                and abs(pos.x() - self._divider_x()) <= self.SPLIT_GRAB)

    def _shows_original_at(self, x: int) -> bool:
        if self.showing_original():
            return True
        return self.compare == "split" and self._original is not None \
            and x < self.split * self._full[0]

    # -- zoom / pan -------------------------------------------------------------
    def fit(self) -> None:
        self.fit_mode = True
        if not self._full[0]:
            return
        w, h = self._full
        z = min((self.width() - 24) / w, (self.height() - 24) / h)
        self._set_zoom(max(ZOOM_MIN, min(ZOOM_MAX, z)), None, keep_fit=True)
        self._center()

    def actual_size(self) -> None:
        self.set_zoom(1.0)

    def zoom_in(self) -> None:
        self.set_zoom(self.zoom * ZOOM_STEP)

    def zoom_out(self) -> None:
        self.set_zoom(self.zoom / ZOOM_STEP)

    def set_zoom(self, z: float, anchor: QPointF | None = None) -> None:
        self._set_zoom(z, anchor)

    def _set_zoom(self, z, anchor, keep_fit=False):
        z = max(ZOOM_MIN, min(ZOOM_MAX, z))
        if not keep_fit:
            self.fit_mode = False
        if anchor is None:
            anchor = QPointF(self.width() / 2, self.height() / 2)
        # keep the image point under `anchor` fixed
        img_pt = (anchor - self.offset) / self.zoom
        self.zoom = z
        self.offset = anchor - img_pt * z
        if not keep_fit and self._image_fits():
            self._center()
        self.zoom_changed.emit(self.zoom)
        self.update()

    def _image_fits(self) -> bool:
        return (self._full[0] * self.zoom <= self.width()
                and self._full[1] * self.zoom <= self.height())

    def _center(self):
        w, h = self._full
        self.offset = QPointF((self.width() - w * self.zoom) / 2,
                              (self.height() - h * self.zoom) / 2)
        self.update()

    # -- events -------------------------------------------------------------------
    def _place_open_button(self) -> None:
        b = self.open_button
        b.move((self.width() - b.width()) // 2, self.height() // 2 + 48)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._place_open_button()
        if self.fit_mode:
            self.fit()
        elif self._image_fits():
            self._center()

    def wheelEvent(self, e):
        if not self.has_image():
            return
        step = ZOOM_STEP if e.angleDelta().y() > 0 else 1 / ZOOM_STEP
        self.set_zoom(self.zoom * step, e.position())

    def mousePressEvent(self, e):
        if not self.has_image():
            return
        if e.button() == Qt.LeftButton and self._on_divider(e.position()):
            self._drag = "split"
            return
        if e.button() in (Qt.LeftButton, Qt.MiddleButton):
            self._drag = (e.position(), QPointF(self.offset))
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag == "split":
            span = max(1.0, self._full[0] * self.zoom)
            self.split = min(1.0, max(0.0, (pos.x() - self.offset.x()) / span))
            self.update()
        elif self._drag is not None:
            start, off = self._drag
            self.offset = off + (pos - start)
            self.fit_mode = False
            self.update()
        elif self._on_divider(pos):
            self.setCursor(Qt.SplitHCursor)
        elif not self.inspector:
            self.unsetCursor()
        if self.inspector:
            pt = self.image_point(pos)
            if pt is None:
                self.probe = None
                self.pixel_hovered.emit(None)
            else:
                rgb = self.color_at(*pt, original=self._shows_original_at(pt[0]))
                self.probe = (QPointF(pos), pt[0], pt[1], rgb)
                self.pixel_hovered.emit((pt[0], pt[1], rgb))
            self.update()

    def leaveEvent(self, e):
        if self.probe is not None:
            self.probe = None
            self.pixel_hovered.emit(None)
            self.update()
        super().leaveEvent(e)

    def mouseReleaseEvent(self, e):
        self._drag = None
        if self.inspector:
            self.setCursor(Qt.CrossCursor)
        else:
            self.unsetCursor()

    def mouseDoubleClickEvent(self, e):
        if self.has_image():
            self.fit()

    def paintEvent(self, _e):
        from . import theme
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 12, 12)
        p.setClipPath(clip)
        p.fillRect(self.rect(), theme.color("canvas"))
        p.setRenderHint(QPainter.Antialiasing, False)
        if self._pixmap is None:
            f = QFont(self.font())
            f.setPointSizeF(f.pointSizeF() * 1.25)
            f.setWeight(QFont.DemiBold)
            p.setFont(f)
            p.setPen(QColor("#d0d0d4"))
            r = self.rect()
            p.drawText(r.adjusted(0, -40, 0, -40), Qt.AlignCenter, self.placeholder)
            p.setFont(self.font())
            p.setPen(QColor("#8c8c92"))
            p.drawText(r.adjusted(0, 0, 0, 0), Qt.AlignCenter, self.placeholder_hint)
            return
        w, h = self._full
        target = QRectF(self.offset.x(), self.offset.y(), w * self.zoom, h * self.zoom)
        p.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 1.0)
        if self.showing_original():
            p.drawPixmap(target, self._original, QRectF(self._original.rect()))
            self._tag(p, "Original", max(target.left(), 0) + 8,
                      min(target.bottom(), self.height()) - 28)
        else:
            p.drawPixmap(target, self._pixmap, QRectF(self._pixmap.rect()))
            if self.compare == "split" and self._original is not None:
                dx = self._divider_x()
                p.save()
                p.setClipRect(QRectF(target.left(), target.top(), dx - target.left(),
                                     target.height()))
                p.drawPixmap(target, self._original, QRectF(self._original.rect()))
                p.restore()
                p.setPen(QPen(QColor("#ffffff"), 2))
                top = max(0.0, target.top())
                bottom = min(float(self.height()), target.bottom())
                p.drawLine(QPointF(dx, top), QPointF(dx, bottom))
                p.setBrush(QColor("#ffffff"))
                mid = (top + bottom) / 2
                p.drawEllipse(QPointF(dx, mid), 6, 6)
                self._tag(p, "Original", max(target.left(), 0) + 8, bottom - 28)
                self._tag(p, "Result", min(target.right(), self.width()) - 60, bottom - 28)
        if self.inspector and self.probe is not None and self.probe[3] is not None:
            self._draw_probe(p)

    def _tag(self, p: QPainter, text: str, x: float, y: float) -> None:
        p.save()
        f = QFont(p.font())
        f.setPointSizeF(max(7.0, f.pointSizeF() * 0.9))
        p.setFont(f)
        r = QRectF(x, y, p.fontMetrics().horizontalAdvance(text) + 12, 20)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(0, 0, 0, 150))
        p.drawRoundedRect(r, 4, 4)
        p.setPen(QColor("#ffffff"))
        p.drawText(r, Qt.AlignCenter, text)
        p.restore()

    def _draw_probe(self, p: QPainter) -> None:
        pos, x, y, (r, g, b) = self.probe
        text = f"{x}, {y}   #{r:02x}{g:02x}{b:02x}   {r} {g} {b}"
        p.save()
        fm = p.fontMetrics()
        box = QRectF(pos.x() + 16, pos.y() + 16, fm.horizontalAdvance(text) + 40, 24)
        if box.right() > self.width():
            box.moveRight(pos.x() - 16)
        if box.bottom() > self.height():
            box.moveBottom(pos.y() - 16)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(20, 21, 26, 230))
        p.drawRoundedRect(box, 5, 5)
        p.setBrush(QColor(r, g, b))
        p.setPen(QPen(QColor("#ffffff"), 1))
        p.drawRect(QRectF(box.left() + 6, box.top() + 5, 14, 14))
        p.drawText(box.adjusted(26, 0, -6, 0), Qt.AlignVCenter | Qt.AlignLeft, text)
        p.restore()
