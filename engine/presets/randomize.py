"""Randomize and variations (seeded: the same seed gives the same result).

- `shuffle_params`: new values for an effect's settings, near the current
  ones (a window of about a third of each slider's range; sizes with a wide
  range move on a log scale). Choices sometimes change, switches sometimes
  flip. The Color group is left to `random_palette`.
- `random_palette`: new colors for an effect that has a palette or gradient
  picker: a library palette or gradient (never the one already picked) or, for
  dithers, sometimes a freshly generated palette. Dithers switch to Color
  output and match by brightness, so the new colors show on any picture
  (nearest-color matching on a gray picture would pick only grays).
- `random_method`: a random dither method.
- `variations`: n copies of a stack with the chosen layer shuffled (and its
  colors re-rolled for some), for the variations grid (E2). Each copy differs
  from the original and from the others.
"""
from __future__ import annotations

import colorsys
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


SCHEMES = {"analogous": (0, 30, -30, 60), "complementary": (0, 180, 20, 200),
           "triad": (0, 120, 240, 60), "split": (0, 150, 210, 30)}


def generated_palette(rng: np.random.Generator) -> list[str]:
    """3-6 colors from a random color scheme, dark to light."""
    n = int(rng.integers(3, 7))
    base = float(rng.uniform(0, 360))
    offs = SCHEMES[str(rng.choice(list(SCHEMES)))]
    out = []
    for i in range(n):
        t = i / (n - 1)
        h = ((base + offs[i % len(offs)] + rng.uniform(-8, 8)) % 360) / 360
        lum = 0.08 + 0.86 * t
        sat = float(rng.uniform(0.45, 0.95)) * (1 - 0.5 * abs(t - 0.5))
        r, g, b = colorsys.hls_to_rgb(h, lum, sat)
        out.append("#%02x%02x%02x" % (round(r * 255), round(g * 255), round(b * 255)))
    return out


def _roll_palette(spec, params: dict, rng: np.random.Generator) -> dict:
    pm = spec.param_map
    out = dict(params)
    choices = _library_choices(spec)
    dither = "color_mode" in pm and "source" in pm
    if dither:                                         # a dither's Color group
        out["color_mode"] = "color"
        out["color_limit"] = "palette"
        out["source"] = "gradient" if rng.random() < 0.3 else "palette"
        kind = out["source"]
        if "match" in pm:
            out["match"] = "brightness"
        if "ranges" in pm:
            out["ranges"] = []
        if kind == "gradient" and "count" in pm:
            out["count"] = int(rng.integers(3, 9))
        choices = [p for p in choices if p.library[0] == kind]
        if kind == "palette" and "colors" in pm and rng.random() < 0.5:
            out["palette"] = "custom"
            out["colors"] = generated_palette(rng)
            return out
    for p in choices:
        opts = [o for o in p.options if o != "custom" and o != params.get(p.name)]
        if not opts:
            continue
        pick = str(rng.choice(opts))
        out[p.name] = pick
        out.update(copy.deepcopy(p.fills.get(pick, {})))
    return out


def random_palette(effect_id: str, params: dict, seed: int) -> dict:
    """New colors (see the module notes); effects without a palette or
    gradient picker are returned unchanged."""
    spec = get_effect(effect_id)
    if not _library_choices(spec):
        return dict(params)
    rng = _rng(seed)
    out = _roll_palette(spec, params, rng)
    for _ in range(4):                                 # never "new" colors equal to the old
        if out != params:
            break
        out = _roll_palette(spec, params, rng)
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
    has_colors = bool(_library_choices(get_effect(base["effect"])))
    out, seen = [], [base["params"]]
    for i in range(n):
        s = copy.deepcopy(settings)
        node = next(x for x in s["stack"] if x["id"] == node_id)
        k = seed * 1009 + i * 7919
        for attempt in range(8):                       # each copy must look different
            params = base["params"]
            if mode in ("settings", "both"):
                params = shuffle_params(base["effect"], params, k, amount=0.5)
            if has_colors and (mode == "palette" or (mode == "both" and (
                    i % 2 == 1 or attempt >= 2))):
                params = random_palette(base["effect"], params, k + 1)
            if params not in seen:
                break
            k += 104729
        node["params"] = params
        seen.append(params)
        out.append(s)
    return out


__all__ = ["shuffle_params", "random_palette", "random_method", "variations"]
