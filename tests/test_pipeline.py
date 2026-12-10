import numpy as np
import pytest

import engine
from engine import stack as ops
from engine.core.contract import sample_image


def three_nodes():
    s = ops.empty_settings(seed=3)
    s, a = ops.add_node(s, "tone.adjust", params={"brightness": 0.1})
    s, b = ops.add_node(s, "tone.adjust", params={"contrast": 0.3})
    s, c = ops.add_node(s, "tone.adjust", params={"hue": 40})
    return s, a, b, c


def test_stack_ops():
    s, a, b, c = three_nodes()
    assert [n["id"] for n in s["stack"]] == [a, b, c]
    s2 = ops.move_node(s, c, 0)
    assert [n["id"] for n in s2["stack"]] == [c, a, b]
    s3 = ops.toggle_node(s2, a)
    assert s3["stack"][1]["enabled"] is False
    s4, d = ops.duplicate_node(s3, b)
    assert [n["id"] for n in s4["stack"]] == [c, a, b, d]
    assert s4["stack"][3]["params"] == s4["stack"][2]["params"]
    s5 = ops.remove_node(s4, a)
    assert a not in [n["id"] for n in s5["stack"]]
    s6 = ops.update_params(s5, b, contrast=9)
    assert s6["stack"][1]["params"]["contrast"] == 1.0  # clamped
    assert s["stack"][0]["id"] == a  # originals untouched


def test_cache_reuses_unchanged_nodes():
    s, a, b, c = three_nodes()
    pipe = engine.Pipeline().set_source(sample_image())
    pipe.render(s)
    assert pipe.apply_count == {a: 1, b: 1, c: 1}
    pipe.render(s)
    assert pipe.apply_count == {a: 1, b: 1, c: 1}  # fully cached
    s2 = ops.update_params(s, b, contrast=0.6)
    pipe.render(s2)
    assert pipe.apply_count == {a: 1, b: 2, c: 2}  # only b and downstream


def test_move_invalidates_only_from_move_point():
    s = ops.empty_settings()
    ids = []
    for i in range(4):
        s, nid = ops.add_node(s, "tone.adjust", params={"brightness": 0.05 * (i + 1)})
        ids.append(nid)
    pipe = engine.Pipeline().set_source(sample_image())
    pipe.render(s)
    s2 = ops.move_node(s, ids[3], 2)  # order: 0, 1, 3, 2
    pipe.render(s2)
    assert pipe.apply_count[ids[0]] == 1 and pipe.apply_count[ids[1]] == 1
    assert pipe.apply_count[ids[3]] == 2 and pipe.apply_count[ids[2]] == 2


def test_disabled_node_is_skipped():
    s, a, b, c = three_nodes()
    src = sample_image()
    all_off = s
    for nid in (a, b, c):
        all_off = ops.toggle_node(all_off, nid, False)
    assert np.array_equal(engine.render(src, all_off), src)


def test_opacity_mixes_with_input():
    src = sample_image()
    s = {"stack": [{"effect": "tone.adjust", "opacity": 0.5, "params": {"invert": 1.0}}]}
    out = engine.render(src, s).astype(int)
    assert np.abs(out - 128).max() <= 1  # halfway between x and 1-x


def test_pipeline_matches_stateless_render_and_scale():
    s, *_ = three_nodes()
    src = sample_image()
    pipe = engine.Pipeline().set_source(src)
    assert np.array_equal(pipe.render(s), engine.render(src, s))
    half = pipe.render(s, scale=0.5)
    assert half.shape[:2] == (src.shape[0] // 2, src.shape[1] // 2)


def test_pipeline_errors():
    with pytest.raises(RuntimeError):
        engine.Pipeline().render({"stack": []})
    with pytest.raises(ValueError):
        engine.Pipeline().set_source(np.zeros((4, 4), np.uint8))
