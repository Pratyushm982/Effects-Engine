"""Undo / redo: the History class and the StackModel built on it."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

pytest.importorskip("PySide6")

from ui.history import History  # noqa: E402
from ui.stack_model import SOURCE_ID, StackModel  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_history_merges_same_key_within_window():
    clock = Clock()
    h = History(merge_seconds=0.5, clock=clock)
    state = 0
    for v in range(1, 6):                # a drag: 5 quick edits of one slider
        h.record(state, key=("params", "n1", ("amount",)))
        state = v
        clock.t += 0.1
    clock.t += 2.0
    h.record(state, key=("params", "n1", ("amount",)))   # later: a new step
    state = 99
    assert h.undo(state) == 5
    assert h.undo(5) == 0
    assert h.undo(0) is None
    assert h.redo(0) == 5 and h.redo(5) == 99 and h.redo(99) is None


def test_history_new_edit_clears_redo_and_is_capped():
    h = History(max_steps=3)
    for v in range(5):
        h.record(v)
    assert h.undo(5) == 4
    h.record(4)
    assert not h.can_redo()
    n = 0
    while h.undo(0) is not None:
        n += 1
    assert n == 3


@pytest.fixture
def model():
    m = StackModel()
    m.history.merge_seconds = 0.0          # every edit is its own step in these tests
    return m


def test_undo_after_three_edits_restores_exact_settings(model):
    start = model.snapshot()
    a = model.set_layer_effect("dither.floyd_steinberg")
    model.update_params(a, amount=40)
    model.update_params(SOURCE_ID, contrast=0.3)
    assert model.snapshot() != start
    for _ in range(3):
        assert model.undo()
    assert model.snapshot() == start and model.active is None
    assert not model.undo()
    for _ in range(3):
        assert model.redo()
    assert model.node(a)["params"]["amount"] == 40
    assert model.node(SOURCE_ID)["params"]["contrast"] == 0.3


def test_slider_drag_is_one_step():
    m = StackModel()                        # default merge window
    a = m.set_layer_effect("dither.bayer")
    after_add = m.snapshot()
    for v in range(10, 60, 5):
        m.update_params(a, pattern_size=1 + v // 10)
    m.undo()
    assert m.snapshot() == after_add


def test_structural_edits_undo(model):
    a = model.add_layer("dither.atkinson")
    b = model.add_layer("dither.bayer")
    two = model.snapshot()
    model.move_layer(b, 0)
    model.set_enabled(a, False)
    model.set_blend(b, blend="screen", opacity=0.4)
    model.duplicate(a)
    model.remove_node(b)
    for _ in range(5):
        model.undo()
    assert model.snapshot() == two
    model.set_settings({"schema": 1, "seed": 3, "stack": []})
    assert model.layers() == []
    model.undo()
    assert model.snapshot() == two


def test_no_op_edits_add_no_steps(model):
    a = model.add_layer("dither.atkinson")
    model.update_params(a, amount=model.node(a)["params"]["amount"])
    model.set_enabled(a, True)
    assert model.undo() and model.layers() == [] and not model.can_undo()
