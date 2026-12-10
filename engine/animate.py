"""Animation settings: the optional `animate` block of a settings JSON, the seed
policy, and the per-frame settings that make pixels move.

    "animate": {"frames": 24, "fps": 12, "seed": "stable", "loop": 0,
                "tracks": [{"node": "n2", "param": "height", "mode": "wave",
                            "from": 20, "to": 60}]}

Frame i of n sits at loop position t = i / n (0 <= t < 1; frame n is frame 0
again, so every loop is seamless):
- seed "stable": every frame uses the settings' seed (noise, grain and glitch
  stay put; only the tracks and the source move). "animated": seed + i.
- a track moves one numeric parameter of one layer. "wave" eases from `from`
  to `to` and back once per loop; "ramp" goes from `from` to `to` (seamless
  when both ends look the same, such as hue -180 to 180 or angle 0 to 360).
- line effects with Flow set (Wave Scanlines, Wavy Lines, Rings, Spiral) also
  move one line period per loop through t.

Rendering a frame is plain `render(img, frame_settings(settings, i, n))`: the
frame settings carry the moved values, the frame seed and `time` (t).
"""
from __future__ import annotations

import copy
import math

SEED_POLICIES = ("stable", "animated")
TRACK_MODES = ("wave", "ramp")
NUMERIC = ("int", "float", "angle")
MAX_FRAMES = 1000
DEFAULTS = {"frames": 24, "fps": 12.0, "seed": "stable", "loop": 0, "tracks": []}


def _num(v, lo, hi, default, cast=float):
    try:
        v = cast(v)
    except (TypeError, ValueError):
        return default
    if isinstance(v, float) and not math.isfinite(v):
        return default
    return min(hi, max(lo, v))


def default_animate(**overrides) -> dict:
    return {**copy.deepcopy(DEFAULTS), **overrides}


def validate_animate(block, stack: list, warn=lambda _m: None) -> dict:
    """A clean `animate` block. Tracks that name a missing layer or a
    non-numeric parameter are dropped with a warning."""
    from .core.registry import get_effect
    if not isinstance(block, dict):
        from .core.settings import SettingsError
        raise SettingsError("animate must be an object")
    out = default_animate()
    out["frames"] = _num(block.get("frames", 24), 1, MAX_FRAMES, 24, int)
    out["fps"] = round(_num(block.get("fps", 12), 1, 60, 12.0), 3)
    seed = block.get("seed", "stable")
    out["seed"] = seed if seed in SEED_POLICIES else "stable"
    out["loop"] = _num(block.get("loop", 0), 0, 65535, 0, int)
    nodes = {n["id"]: n for n in stack}
    for i, tr in enumerate(block.get("tracks", []) or []):
        where = f"animate.tracks[{i}]"
        if not isinstance(tr, dict) or tr.get("node") not in nodes:
            warn(f"{where}: no such layer; dropped")
            continue
        spec = get_effect(nodes[tr["node"]]["effect"])
        p = spec.param_map.get(tr.get("param"))
        if p is None or p.type_name not in NUMERIC:
            warn(f"{where}: '{tr.get('param')}' is not a number parameter; dropped")
            continue
        lo, hi = getattr(p, "min", -1e9), getattr(p, "max", 1e9)
        cur = nodes[tr["node"]]["params"][p.name]
        out["tracks"].append({
            "node": tr["node"], "param": p.name,
            "mode": tr.get("mode") if tr.get("mode") in TRACK_MODES else "wave",
            "from": _num(tr.get("from", cur), lo, hi, cur),
            "to": _num(tr.get("to", cur), lo, hi, cur)})
    return out


def loop_position(i: int, n: int) -> float:
    n = max(1, int(n))
    return (int(i) % n) / n


def track_value(track: dict, t: float) -> float:
    a, b = float(track["from"]), float(track["to"])
    k = t if track["mode"] == "ramp" else 0.5 - 0.5 * math.cos(2.0 * math.pi * t)
    return a + (b - a) * k


def frame_settings(settings: dict, i: int, n: int | None = None) -> dict:
    """Settings for frame `i` of `n` (default: the animate block's frame count):
    tracks applied, the seed for the seed policy, and `time` = i / n. Settings
    without an animate block come back with the stable seed and t."""
    from .core.registry import get_effect
    anim = settings.get("animate") or DEFAULTS
    n = int(n or anim.get("frames", 1) or 1)
    idx = int(i) % max(1, n)
    t = loop_position(idx, n)
    out = copy.deepcopy(settings)
    out.pop("animate", None)
    if anim.get("seed") == "animated":
        out["seed"] = int(settings.get("seed", 0)) + idx
    nodes = {nd.get("id"): nd for nd in out.get("stack", [])}
    for tr in anim.get("tracks", []):
        nd = nodes.get(tr["node"])
        if nd is None:
            continue
        p = get_effect(nd["effect"]).param_map.get(tr["param"])
        if p is None:
            continue
        v = track_value(tr, t)
        nd.setdefault("params", {})[tr["param"]] = p.validate(
            round(v) if p.type_name == "int" else v)
    out["time"] = t
    out["frame"] = idx
    return out


def animatable(settings: dict) -> list[dict]:
    """Number parameters a track can move: node id, layer number, effect label,
    parameter name/label, min, max and the current value."""
    from .core.registry import get_effect
    rows = []
    for k, nd in enumerate(settings.get("stack", [])):
        spec = get_effect(nd["effect"])
        for p in spec.params:
            if p.type_name in NUMERIC:
                rows.append({"node": nd["id"], "layer": k + 1, "effect": spec.label,
                             "param": p.name, "label": p.label, "min": p.min, "max": p.max,
                             "value": nd["params"].get(p.name, p.default)})
    return rows
