"""Settings JSON v1: validation, defaults, clamping and migration.

    {"schema": 1, "seed": 1234,
     "stack": [{"id": "n1", "effect": "tone.adjust", "version": 1, "enabled": true,
                "opacity": 1.0, "blend": "normal", "params": {...}}],
     "animate": {...}}        # optional, see engine/animate.py
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .params import ParamError
from .registry import UnknownEffectError, get_effect

SCHEMA_VERSION = 1
from .blend import BLEND_MODES  # noqa: E402  (E1: 14 layer blend modes)


class SettingsError(ValueError):
    pass


def _new_id(used: set) -> str:
    i = 1
    while f"n{i}" in used:
        i += 1
    return f"n{i}"


def validate_settings(data, warnings: list | None = None) -> dict:
    """Return a clean copy: defaults filled, values clamped, ids unique.

    Raises SettingsError for anything that can't be repaired (unknown effect,
    wrong types, newer schema). Repairs (dropped unknown params, clamped
    values) are appended to `warnings` if a list is given.
    """
    warn = warnings.append if warnings is not None else (lambda _m: None)
    if not isinstance(data, dict):
        raise SettingsError("settings must be a JSON object")
    schema = data.get("schema", SCHEMA_VERSION)
    if not isinstance(schema, int) or schema > SCHEMA_VERSION or schema < 1:
        raise SettingsError(f"unsupported settings schema {schema!r} (this app reads {SCHEMA_VERSION})")
    try:
        seed = int(data.get("seed", 0))
    except (TypeError, ValueError):
        raise SettingsError("seed must be an integer")
    stack_in = data.get("stack", [])
    if not isinstance(stack_in, list):
        raise SettingsError("stack must be a list")

    used: set = set()
    stack = []
    for i, node in enumerate(stack_in):
        where = f"stack[{i}]"
        if not isinstance(node, dict):
            raise SettingsError(f"{where} must be an object")
        eid = node.get("effect")
        if not isinstance(eid, str):
            raise SettingsError(f"{where}: missing 'effect'")
        try:
            spec = get_effect(eid)
        except UnknownEffectError:
            raise SettingsError(f"{where}: unknown effect '{eid}'") from None

        nid = node.get("id")
        if not isinstance(nid, str) or not nid or nid in used:
            nid = _new_id(used)
        used.add(nid)

        params_in = node.get("params", {}) or {}
        if not isinstance(params_in, dict):
            raise SettingsError(f"{where}: params must be an object")
        version = node.get("version", spec.version)
        if not isinstance(version, int):
            version = spec.version
        if version > spec.version:
            raise SettingsError(f"{where}: '{eid}' settings are from a newer app version")
        params_in = spec.migrate(params_in, version)

        params = {}
        pmap = spec.param_map
        for name, p in pmap.items():
            if name in params_in:
                try:
                    v = p.validate(params_in[name])
                except ParamError as e:
                    raise SettingsError(f"{where} ({eid}): {e}") from None
                if v != params_in[name] and not isinstance(params_in[name], bool):
                    warn(f"{where}: {name} adjusted to {v!r}")
                params[name] = v
            else:
                params[name] = copy.deepcopy(p.default)
        for extra in set(params_in) - set(pmap):
            warn(f"{where}: unknown param '{extra}' ignored")

        try:
            opacity = min(1.0, max(0.0, float(node.get("opacity", 1.0))))
        except (TypeError, ValueError):
            raise SettingsError(f"{where}: opacity must be a number")
        blend = node.get("blend", "normal")
        if blend not in BLEND_MODES:
            raise SettingsError(f"{where}: unknown blend mode {blend!r}")

        stack.append({"id": nid, "effect": spec.id, "version": spec.version,
                      "enabled": bool(node.get("enabled", True)), "opacity": opacity,
                      "blend": blend, "params": params})
    out = {"schema": SCHEMA_VERSION, "seed": seed, "stack": stack}
    if data.get("animate") is not None:          # Phase 17: optional animation block
        from ..animate import validate_animate
        out["animate"] = validate_animate(data["animate"], stack, warn)
    if "time" in data:                           # loop position of one animation frame
        try:
            t = float(data["time"])
        except (TypeError, ValueError):
            raise SettingsError("time must be a number") from None
        out["time"] = t - int(t) if 0 <= t < 1e9 else 0.0
    if "frame" in data:                          # index of the frame in a clip (Phase 18)
        try:
            out["frame"] = max(0, int(data["frame"]))
        except (TypeError, ValueError):
            raise SettingsError("frame must be a whole number") from None
    return out


def make_node(effect_id: str, params: dict | None = None, **fields) -> dict:
    """A node with defaults for the given effect (not yet validated)."""
    spec = get_effect(effect_id)
    node = {"effect": spec.id, "version": spec.version, "enabled": True,
            "opacity": 1.0, "blend": "normal", "params": spec.defaults()}
    node["params"].update(params or {})
    node.update(fields)
    return node


def load_settings(path) -> dict:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise SettingsError(f"cannot read settings file {path}: {e}") from None
    except UnicodeDecodeError:
        raise SettingsError(f"{Path(path).name} is not a settings file (not UTF-8 text)") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise SettingsError(f"{path} is not valid JSON: {e}") from None
    return validate_settings(data)


def save_settings(settings: dict, path) -> None:
    Path(path).write_text(json.dumps(validate_settings(settings), indent=2), encoding="utf-8")
