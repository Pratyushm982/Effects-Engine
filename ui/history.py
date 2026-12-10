"""Undo / redo as snapshots of the settings (plus which layer was active).

Every edit pushes the state from *before* the edit. Edits that share a merge
key (the same params of the same layer, e.g. one slider being dragged) and
come within `merge_seconds` of each other count as one step, so a whole drag
undoes at once. Structural edits (add, remove, reorder, load) have no key and
are always their own step. Pure Python: no Qt, so it is easy to test.
"""
from __future__ import annotations

import copy
import time
from typing import Callable

MAX_STEPS = 200


class History:
    def __init__(self, merge_seconds: float = 0.8, clock: Callable[[], float] = time.monotonic,
                 max_steps: int = MAX_STEPS):
        self.merge_seconds = merge_seconds
        self.clock = clock
        self.max_steps = max_steps
        self._undo: list = []
        self._redo: list = []
        self._last_key = None
        self._last_time = -1e9

    def record(self, before, key=None) -> None:
        """Call before applying an edit, with the state it replaces."""
        now = self.clock()
        if key is not None and key == self._last_key and now - self._last_time <= self.merge_seconds:
            self._last_time = now           # same drag: keep the earlier "before"
            return
        self._undo.append(copy.deepcopy(before))
        del self._undo[:-self.max_steps]
        self._redo.clear()
        self._last_key, self._last_time = key, now

    def break_merge(self) -> None:
        """The next edit starts a new step even if it has the same key."""
        self._last_key = None

    def undo(self, current):
        """State to go back to (None if there is nothing to undo)."""
        if not self._undo:
            return None
        self._redo.append(copy.deepcopy(current))
        self.break_merge()
        return self._undo.pop()

    def redo(self, current):
        if not self._redo:
            return None
        self._undo.append(copy.deepcopy(current))
        self.break_merge()
        return self._redo.pop()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def clear(self) -> None:
        self._undo.clear()
        self._redo.clear()
        self.break_merge()
