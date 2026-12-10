"""Randomize and variations (seeded: the same seed gives the same result).

- `shuffle_params`: new values for an effect's settings, near the current
  ones (a window of about a third of each slider's range; sizes with a wide
  range move on a log scale). Choices sometimes change, switches sometimes
  flip. The Color group is left to `random_palette`.
- `random_palette`: a random library palette or gradient for an effect that
  has a palette or gradient picker (dithers switch to Color output).
- `random_method`: a random dither method.
- `variations`: n copies of a stack with the chosen layer shuffled (and its
  colors re-rolled for some), for the variations grid (E2).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from engine.core.params import Angle, Bool, Choice, Float
from engine.core.registry import all_effects, get_effect

COLOR_GROUP = "Color"
SKIP = {"by_columns", "columns", "glow_only", "invert"}   # never shuffled


def _rng(seed) -> np.random.Generator:
    return np.random.default_rng(abs(int(seed)) & 0xFFFFFFFF)


def _shufflable(p) -> bool:
    if p.name in SKIP or p.group == COLOR_GROUP or getattr(p, "library", None):
        return False
    if isinstance(p, Choice) and p.fills:
        return False
    return isinstance(p, (Float, Bool, Choice))   # Int and Angle are Floats


def shuffle_params(effect_id: str, params: dict, seed: int, amount: float = 0.35) -> dict:
    spec = get_effect(effect_id)
    rng = _rng(seed)
    out = dict(params)
    for p in spec.params:
        if not _shufflable(p):
            continue
        cur = out.get(p.name, p.default)
        if isinstance(p, Bool):
            out[p.name] = (not cur) if rng.random() < 0.3 else cur
        elif isinstance(p, Choice):
            if rng.random() < 0.5 and len(p.options) > 1:
                out[p.name] = str(rng.choice(p.options))
        elif isinstance(p, Angle):
            if rng.random() < 0.5:
                out[p.name] = p.validate(float(rng.uniform(0, 360)))
        else:
            lo, hi = p.min, p.max
            v = float(cur)
            if lo > 0 and hi / lo >= 20:          # wide size range: move on a log scale
                f = math.exp(float(rng.uniform(-1, 1)) * math.log(1 + amount * 6))
                nv = v * f
            else:
                nv = v + float(rng.uniform(-1, 1)) * amount * (hi - lo)
            if p.step > 0:                        # land on the slider's steps
                nv = round(round(nv / p.step) * p.step, 6)
            out[p.name] = p.validate(nv)
    return out


def _library_choices(spec):
    return [p for p in spec.params if getattr(p, "library", None)]


def random_palette(effect_id: str, params: dict, seed: int) -> dict:
    """Pick a random library palette or gradient (effects without a palette or
    gradient picker are returned unchanged)."""
    spec = get_effect(effect_id)
    pm = spec.param_map
    rng = _rng(seed)
    out = dict(params)
    choices = _library_choices(spec)
    if not choices:
        return out
    if "color_mode" in pm and "source" in pm:          # a dither's Color group
        out["color_mode"] = "color"
        out["color_limit"] = "palette"
        out["source"] = "gradient" if rng.random() < 0.3 else "palette"
        kind = out["source"]
        if "match" in pm:
            out["match"] = "brightness" if rng.random() < 0.6 else "nearest"
        if kind == "gradient" and "count" in pm:
            out["count"] = int(rng.integers(3, 9))
        choices = [p for p in choices if p.library[0] == kind]
    for p in choices:
        opts = [o for o in p.options if o != "custom"]
        if not opts:
            continue
        pick = str(rng.choice(opts))
        out[p.name] = pick
        out.update(copy.deepcopy(p.fills.get(pick, {})))
    return out


def random_method(seed: int, stage: str = "dither", exclude: str | None = None) -> str:
    ids = [s.id for s in all_effects() if s.stage == stage and s.id != exclude]
    return str(_rng(seed).choice(ids))


def variations(settings: dict, node_id: str, n: int = 6, seed: int = 1,
               mode: str = "both") -> list[dict]:
    """`n` copies of `settings` with node `node_id` re-rolled.

    mode: "settings" (shuffle its settings), "palette" (new colors) or "both"
    (settings always, new colors for every other variation)."""
    base = next((x for x in settings["stack"] if x["id"] == node_id), None)
    if base is None:
        raise KeyError(f"no node {node_id!r} in the stack")
    out = []
    for i in range(n):
        s = copy.deepcopy(settings)
        node = next(x for x in s["stack"] if x["id"] == node_id)
        k = seed * 1009 + i * 7919
        if mode in ("settings", "both"):
            node["params"] = shuffle_params(node["effect"], node["params"], k)
        if mode == "palette" or (mode == "both" and i % 2 == 1):
            node["params"] = random_palette(node["effect"], node["params"], k + 1)
        out.append(s)
    return out


__all__ = ["shuffle_params", "random_palette", "random_method", "variations"]
