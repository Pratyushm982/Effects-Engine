"""Layer blend modes (E1): formulas, range, opacity and use in a render."""
import numpy as np
import pytest

import engine
from engine.core.blend import BLEND_MODES, blend
from engine.core.contract import sample_image

def test_blend_formulas():
    b = np.full((1, 1, 3), 0.5, np.float32)
    a = np.full((1, 1, 3), 0.25, np.float32)
    want = {"normal": 0.25, "multiply": 0.125, "screen": 0.625, "darken": 0.25,
            "lighten": 0.5, "difference": 0.25, "exclusion": 0.5, "linear_burn": 0.0,
            "add": 0.75, "hard_light": 0.25, "overlay": 0.25}
    for mode, v in want.items():
        assert blend(b, a, mode)[0, 0, 0] == pytest.approx(v, abs=1e-6), mode
    assert blend(b, a, "multiply", 0.5)[0, 0, 0] == pytest.approx(0.3125)
    assert len(engine.blend_modes()) == 14


@pytest.mark.parametrize("mode", BLEND_MODES)
def test_every_blend_mode_stays_in_range(mode):
    rng = np.random.default_rng(0)
    b, a = rng.random((8, 8, 3), np.float32), rng.random((8, 8, 3), np.float32)
    out = blend(b, a, mode, 0.7)
    assert out.shape == b.shape and out.min() >= 0 and out.max() <= 1


def test_layer_blend_mode_in_render():
    src = sample_image()
    node = {"effect": "dither.floyd_steinberg", "params": {}}
    normal = engine.render(src, {"schema": 1, "seed": 1, "stack": [node]})
    mult = engine.render(src, {"schema": 1, "seed": 1, "stack": [dict(node, blend="multiply")]})
    assert not np.array_equal(normal, mult)
    assert np.all(mult.astype(int) <= src[..., :3].astype(int) + 1)


def _ref(b, a, mode):
    """Textbook formulas (W3C compositing spec), written independently."""
    if mode == "soft_light":
        d = np.where(b <= 0.25, ((16 * b - 12) * b + 4) * b, np.sqrt(b))
        return np.where(a <= 0.5, b - (1 - 2 * a) * b * (1 - b), b + (2 * a - 1) * (d - b))
    if mode == "color_dodge":
        return np.where(b == 0, 0, np.where(a >= 1, 1, np.minimum(1, b / np.maximum(1 - a, 1e-9))))
    if mode == "color_burn":
        return np.where(b >= 1, 1, np.where(a <= 0, 0, 1 - np.minimum(1, (1 - b) / np.maximum(a, 1e-9))))
    hard = lambda x, y: np.where(y <= 0.5, 2 * x * y, 1 - 2 * (1 - x) * (1 - y))  # noqa: E731
    return {"normal": a, "multiply": a * b, "screen": a + b - a * b,
            "overlay": hard(a, b), "hard_light": hard(b, a),
            "darken": np.minimum(a, b), "lighten": np.maximum(a, b), "difference": abs(a - b),
            "exclusion": a + b - 2 * a * b, "linear_burn": np.maximum(0, a + b - 1),
            "add": np.minimum(1, a + b)}[mode]


@pytest.mark.parametrize("mode", BLEND_MODES)
def test_blend_matches_reference_within_1_255(mode):
    g = np.linspace(0, 1, 18, dtype=np.float32)
    b, a = np.meshgrid(g, g)
    b3, a3 = np.repeat(b[..., None], 3, 2), np.repeat(a[..., None], 3, 2)
    out = blend(b3, a3, mode)
    assert np.abs(out[..., 0] - _ref(b, a, mode)).max() <= 1 / 255, mode
