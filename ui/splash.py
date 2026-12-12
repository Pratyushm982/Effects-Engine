"""Start-up splash (Phase 16): the logo, the name and a glowing segmented bar
in the theme's accent colour while the effects get ready (Numba kernels are
compiled the first time, then loaded from the cache).

The window opens when the effects are ready, or after MAX_WAIT seconds at the
latest (the rest then finishes in the background, as before)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPixmap
from PySide6.QtWidgets import QApplication, QWidget

import engine

from . import theme

LOGO = Path(__file__).resolve().parent / "resources" / "e2.png"
SEGMENTS = 28
MAX_WAIT = 25.0


class Splash(QWidget):
    progressed = Signal(int, int)
    finished = Signal()

    def __init__(self):
        super().__init__(None, Qt.SplashScreen | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setFixedSize(600, 340)
        self.done = 0
        self.total = 1
        self._shown = 0.0           # eased fraction for a smooth bar
        self._dots = 0
        self._stop = False
        self.finished_at: float | None = None
        self.logo = QPixmap(str(LOGO))
        self.progressed.connect(self._progress)
        self._tick = QTimer(self)
        self._tick.timeout.connect(self._animate)
        self._tick.start(40)

    # -- progress ---------------------------------------------------------------------
    def fraction(self) -> float:
        return min(1.0, self.done / max(1, self.total))

    def _progress(self, done: int, total: int) -> None:
        self.done, self.total = done, total

    def _animate(self) -> None:
        self._shown += (self.fraction() - self._shown) * 0.25
        self._dots = (self._dots + 1) % 100
        self.update()

    def run_warm_up(self, log=None) -> threading.Thread:
        """Warm up on a thread; `finished` fires when it's done."""
        def work():
            t0 = time.perf_counter()
            try:
                engine.warm_up(progress=lambda d, t: self._emit(d, t),
                               stop=lambda: self._stop)
                if log is not None:
                    log.info("JIT warm-up done in %.2f s", time.perf_counter() - t0)
            except Exception:
                if log is not None:
                    log.exception("JIT warm-up failed")
            self.finished_at = time.perf_counter()
            try:
                self.finished.emit()
            except RuntimeError:
                pass

        t = threading.Thread(target=work, name="jit-warm-up", daemon=True)
        t.start()
        return t

    def _emit(self, d, t):
        try:
            self.progressed.emit(d, t)
        except RuntimeError:
            pass

    # -- drawing ----------------------------------------------------------------------
    def paintEvent(self, _e):
        t = theme.current()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        p.setPen(QColor(t["line2"]))
        p.setBrush(QColor(t["panel"]))
        p.drawRoundedRect(r, 18, 18)
        if not self.logo.isNull():
            p.drawPixmap(QRectF(40, 40, 64, 64), self.logo, QRectF(self.logo.rect()))
        title = theme.title_font(16.5)
        p.setFont(title)
        p.setPen(QColor(t["text"]))
        p.drawText(QRectF(40, 120, 520, 40), Qt.AlignLeft | Qt.AlignVCenter, "Effects Engine")
        p.setFont(theme.ui_font(10))
        p.setPen(QColor(t["text2"]))
        p.drawText(QRectF(40, 158, 520, 24), Qt.AlignLeft | Qt.AlignVCenter,
                   "Dither, colour and glitch effects for images and video")
        p.setFont(theme.ui_font(10, QFont.Medium))
        p.setPen(QColor(t["text"]))
        dots = "." * (1 + (self._dots // 8) % 4)
        p.drawText(QRectF(40, 210, 300, 22), Qt.AlignLeft | Qt.AlignVCenter, "Loading" + dots)
        p.setFont(theme.mono_font(9))
        p.setPen(QColor(t["accent"]))
        p.drawText(QRectF(300, 210, 260, 22), Qt.AlignRight | Qt.AlignVCenter,
                   f"{round(self._shown * 100)}%")
        self._bar(p, QRectF(40, 242, 520, 16), t)
        p.setFont(theme.ui_font(8.5))
        p.setPen(QColor(t["muted"]))
        p.drawText(QRectF(40, 286, 400, 20), Qt.AlignLeft | Qt.AlignVCenter,
                   "Preparing effects · first start takes a few seconds")
        p.drawText(QRectF(360, 286, 200, 20), Qt.AlignRight | Qt.AlignVCenter,
                   f"v{engine.__version__}")

    def _bar(self, p: QPainter, r: QRectF, t) -> None:
        gap = 4.0
        w = (r.width() - gap * (SEGMENTS - 1)) / SEGMENTS
        lit = self._shown * SEGMENTS
        acc = QColor(t["accent"])
        off = QColor(t["inset"])
        for i in range(SEGMENTS):
            seg = QRectF(r.left() + i * (w + gap), r.top(), w, r.height())
            p.setPen(Qt.NoPen)
            amount = max(0.0, min(1.0, lit - i))
            if amount <= 0:
                p.setBrush(off)
                p.drawRoundedRect(seg, 3, 3)
                continue
            glow = QColor(acc)
            glow.setAlphaF(0.18 * amount)
            p.setBrush(glow)
            p.drawRoundedRect(seg.adjusted(-3, -5, 3, 5), 6, 6)
            g = QLinearGradient(QPointF(seg.left(), seg.top()), QPointF(seg.left(), seg.bottom()))
            top = QColor(acc).lighter(125)
            top.setAlphaF(0.35 + 0.65 * amount)
            bottom = QColor(acc)
            bottom.setAlphaF(0.35 + 0.65 * amount)
            g.setColorAt(0, top)
            g.setColorAt(1, bottom)
            p.setBrush(g)
            p.drawRoundedRect(seg, 3, 3)

    def close_when_ready(self, show_window) -> None:
        """Show the window once warm-up finished (or MAX_WAIT passed)."""
        start = time.perf_counter()
        opened = [False]

        def check():
            if opened[0]:
                return
            if self.finished_at is not None or time.perf_counter() - start > MAX_WAIT:
                opened[0] = True
                self.done = self.total
                self._shown = 1.0
                self.repaint()
                show_window()
                self.close()
                timer.stop()

        timer = QTimer(self)
        timer.timeout.connect(check)
        timer.start(60)


def show_splash(app: QApplication, log=None) -> Splash:
    s = Splash()
    screen = app.primaryScreen()
    if screen is not None:
        g = screen.availableGeometry()
        s.move(g.center().x() - s.width() // 2, g.center().y() - s.height() // 2)
    s.show()
    app.processEvents()
    s.run_warm_up(log)
    return s
