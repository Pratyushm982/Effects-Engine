"""Contract checks every registered effect must pass (PLAN.md §5.8).

tests/test_effect_contract.py runs each check for each effect automatically, so
a new effect is tested as soon as its file exists. Effect authors can also call
`check_effect("my.effect")` directly.
"""
from __future__ import annotations

import time

import numpy as np

from .context import RenderContext
from .image import resize, split_alpha
from .pipeline import render, scaled_params
from .registry import get_effect
from .settings import validate_settings


def sample_image(h: int = 128, w: int = 192, alpha: bool = False, seed: int = 7) -> np.ndarray:
    """Deterministic test picture: gradients, a disc, edges and a little noise."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r = xx / (w - 1)
    g = yy / (h - 1)
    b = 0.5 + 0.5 * np.sin(xx / 9.0) * np.cos(yy / 7.0)
    disc = ((xx - w * 0.6) ** 2 + (yy - h * 0.45) ** 2) < (min(h, w) * 0.25) ** 2
    img = np.stack([r, g, b], -1)
    img[disc] = [0.95, 0.85, 0.2]
    img[:, : w // 8] = 0.0
    img[: h // 10, :] = 1.0
    img += np.random.default_rng(seed).normal(0, 0.02, img.shape).astype(np.float32)
    out = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    if alpha:
        a = (np.clip(r, 0, 1) * 255).astype(np.uint8)
        out = np.dstack([out, a])
    return out


def _settings(effect_id, params=None, seed=1):
    spec = get_effect(effect_id)
    p = spec.defaults()
    p.update(params or {})
    return {"schema": 1, "seed": seed,
            "stack": [{"id": "n1", "effect": effect_id, "params": p}]}


def check_defaults(effect_id):
    spec = get_effect(effect_id)
    s = validate_settings(_settings(effect_id))
    assert s["stack"][0]["params"] == spec.defaults(), "defaults do not validate to themselves"
    for p in spec.params:
        assert p.schema()["name"] == p.name


def check_output(effect_id):
    spec = get_effect(effect_id)
    rgb, _ = split_alpha(sample_image())
    before = rgb.copy()
    ctx = RenderContext(scale=1.0, seed=1, node_id="n1", full_size=rgb.shape[:2])
    out = spec.instance().apply(rgb, spec.defaults(), ctx)
    out = np.asarray(out)
    assert out.shape == rgb.shape, f"shape {out.shape} != {rgb.shape}"
    assert out.dtype == np.float32, f"dtype {out.dtype} != float32"
    assert np.isfinite(out).all(), "NaN or infinite values"
    assert np.array_equal(rgb, before), "apply() modified its input in place"


def check_alpha(effect_id):
    src = sample_image(alpha=True)
    out = render(src, _settings(effect_id))
    assert out.shape == src.shape and out.dtype == np.uint8
    assert np.array_equal(out[..., 3], src[..., 3]), "alpha channel changed"


def check_deterministic(effect_id):
    src = sample_image()
    a = render(src, _settings(effect_id, seed=5))
    b = render(src, _settings(effect_id, seed=5))
    assert np.array_equal(a, b), "same seed gave different output"


def check_extremes(effect_id):
    spec = get_effect(effect_id)
    src = sample_image(64, 96)
    for p in spec.params:
        for v in p.extremes():
            out = render(src, _settings(effect_id, {p.name: v}))
            assert out.shape == src.shape, f"{p.name}={v!r}: wrong shape"


def check_scale(effect_id):
    """A 0.5x preview should have about the same average color as full res."""
    spec = get_effect(effect_id)
    full = sample_image(192, 288)
    a = render(full, _settings(effect_id), scale=1.0).astype(np.float32) / 255
    b = render(resize(full, 0.5), _settings(effect_id), scale=0.5).astype(np.float32) / 255
    diff = np.abs(a.reshape(-1, 3).mean(0) - b.reshape(-1, 3).mean(0)).max()
    assert diff <= spec.scale_tolerance, \
        f"preview/export mean color differs by {diff:.3f} (> {spec.scale_tolerance})"


def check_speed(effect_id):
    spec = get_effect(effect_id)
    src = sample_image(512, 512)
    s = _settings(effect_id)
    render(src, s)  # warm-up (JIT compile, lookup tables)
    t0 = time.perf_counter()
    render(src, s)
    dt = time.perf_counter() - t0
    assert dt <= spec.time_budget_s, f"512x512 render took {dt:.3f}s (> {spec.time_budget_s}s)"


CHECKS = {
    "defaults": check_defaults,
    "output": check_output,
    "alpha": check_alpha,
    "deterministic": check_deterministic,
    "extremes": check_extremes,
    "scale": check_scale,
    "speed": check_speed,
}


def check_effect(effect_id) -> None:
    for fn in CHECKS.values():
        fn(effect_id)


__all__ = ["CHECKS", "check_effect", "sample_image", "scaled_params"]
