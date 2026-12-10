r"""Numba JIT: an on-disk cache that works when the app is frozen, and a
warm-up that compiles (or loads from the cache) every kernel before the user
needs it.

Numba caches compiled kernels next to the source (`__pycache__`). A frozen app
(PyInstaller) has no writable source folder, so there the cache goes to
%LOCALAPPDATA%\EffectsEngine\numba_cache (`EFFECTS_ENGINE_JIT_CACHE`
overrides it). `configure_cache()` must run before numba is imported; the
engine package does it first thing.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path


def cache_dir() -> Path | None:
    """The folder Numba caches into, or None for the default (next to the code)."""
    if os.environ.get("EFFECTS_ENGINE_JIT_CACHE"):
        return Path(os.environ["EFFECTS_ENGINE_JIT_CACHE"])
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
        return Path(base) / "EffectsEngine" / "numba_cache"
    return None


def configure_cache() -> Path | None:
    d = cache_dir()
    if d is not None and "NUMBA_CACHE_DIR" not in os.environ:
        try:
            d.mkdir(parents=True, exist_ok=True)
            os.environ["NUMBA_CACHE_DIR"] = str(d)
        except OSError:
            return None
    return d


def warm_up(progress=None, stop=None) -> float:
    """Render every effect once on a tiny image so its kernels are compiled
    (or loaded from the cache). Dithers also run once with a palette. Returns
    the seconds taken. progress(done, total) after each effect; stop() ends it
    early. Safe to run on a background thread."""
    from .contract import sample_image
    from .pipeline import render
    from .registry import all_effects

    t0 = time.perf_counter()
    img = sample_image(40, 48)
    specs = all_effects()
    for i, spec in enumerate(specs):
        if stop is not None and stop():
            break
        variants = [{}]
        if spec.stage == "dither":
            variants.append({"color_mode": "color", "palette": "retro8_warm"})
        for params in variants:
            try:
                render(img, {"schema": 1, "seed": 1,
                             "stack": [{"effect": spec.id, "params": params}]})
            except Exception:       # warm-up must never break start-up
                pass
        if progress is not None:
            progress(i + 1, len(specs))
    return time.perf_counter() - t0


__all__ = ["cache_dir", "configure_cache", "warm_up"]
