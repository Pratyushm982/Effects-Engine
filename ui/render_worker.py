"""Preview rendering off the UI thread.

`PreviewRenderer` throttles requests (at most one every ~40 ms, so a slider
drag keeps updating) and hands only the latest one to a `RenderWorker` thread. While the worker is busy, newer requests
replace the pending one, so stale renders are skipped (latest wins) and the UI
thread never waits for the engine. Each result carries a generation number;
results older than the newest shown one are dropped.
"""
from __future__ import annotations

import threading
import time

import numpy as np
from PySide6.QtCore import QObject, QThread, QTimer, Signal

import engine

DEBOUNCE_MS = 40     # throttle interval: the first change starts it, later ones join it
PREVIEW_LONG_EDGE = 1600


def preview_scale(shape, long_edge: int = PREVIEW_LONG_EDGE) -> float:
    """Working fraction of the source so its long edge is at most `long_edge`."""
    return min(1.0, long_edge / max(shape[0], shape[1]))


DRAFT_FACTOR = 0.5
DRAFT_MIN_LONG_EDGE = 480
DRAFT_IF_SLOWER_S = 0.3    # drafts only when a full preview takes at least this long
DRAG_PIXELS = 3            # the mouse must move this far with the button held to be a drag


def draft_scale(shape, scale: float) -> float:
    """Smaller working scale used while a control is being dragged."""
    floor = min(scale, DRAFT_MIN_LONG_EDGE / max(shape[0], shape[1]))
    return max(floor, scale * DRAFT_FACTOR)


class RenderWorker(QThread):
    """Owns an `engine.Pipeline` (used only from this thread)."""

    rendered = Signal(int, object, float, float)  # generation, uint8 image, scale, seconds
    failed = Signal(int, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._cond = threading.Condition()
        self._job = None          # (generation, source, settings, scale)
        self._stop = False
        self._source = None
        self.pipeline = engine.Pipeline()
        self.pipeline.frame_state = {}   # time effects remember the frames played before
        self.busy = False

    def submit(self, generation: int, source: np.ndarray, settings: dict, scale: float) -> None:
        with self._cond:
            self._job = (generation, source, settings, scale)  # replaces any pending job
            self._cond.notify()

    def stop(self) -> None:
        with self._cond:
            self._stop = True
            self._cond.notify()
        self.wait(10_000)

    def run(self):
        while True:
            with self._cond:
                while self._job is None and not self._stop:
                    self._cond.wait()
                if self._stop:
                    return
                gen, source, settings, scale = self._job
                self._job = None
                self.busy = True
            try:
                if source is not self._source:
                    self.pipeline.set_source(source)
                    self._source = source
                t = time.perf_counter()
                out = self.pipeline.render(settings, scale)
                self.rendered.emit(gen, out, scale, time.perf_counter() - t)
            except Exception as e:  # report, keep the thread alive
                self.failed.emit(gen, f"{type(e).__name__}: {e}")
            finally:
                self.busy = False


class PreviewRenderer(QObject):
    """UI-thread side: debounce, generation numbers and the worker thread."""

    ready = Signal(object, float, float)   # uint8 preview, scale, seconds
    error = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.worker = RenderWorker()
        self.worker.rendered.connect(self._on_rendered)
        self.worker.failed.connect(self._on_failed)
        self.worker.start()
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DEBOUNCE_MS)
        self._timer.timeout.connect(self._fire)
        self._request = None
        self.generation = 0
        self.shown_generation = 0

    def request(self, source: np.ndarray, settings: dict, scale: float, immediate=False) -> None:
        self._request = (source, settings, scale)
        if immediate:
            self._timer.stop()
            self._fire()
        elif not self._timer.isActive():
            # Throttle, not debounce: a continuous drag must not keep pushing
            # the render back, or the preview only updates when the drag stops.
            self._timer.start()

    def _fire(self):
        if self._request is None:
            return
        self.generation += 1
        source, settings, scale = self._request
        self._request = None
        self.worker.submit(self.generation, source, settings, scale)

    def pending(self) -> bool:
        return (self._timer.isActive() or self._request is not None
                or self.shown_generation < self.generation)

    def _on_rendered(self, gen, img, scale, seconds):
        if gen < self.shown_generation:
            return
        self.shown_generation = gen
        self.ready.emit(img, scale, seconds)

    def _on_failed(self, gen, message):
        if gen >= self.shown_generation:
            self.shown_generation = gen
            self.error.emit(message)

    def shutdown(self):
        self._timer.stop()
        self.worker.stop()
