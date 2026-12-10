"""Presets: a settings stack plus a name, a category and tags.

    {"schema": 1, "name": "Neon Ridgeline", "category": "Examples",
     "tags": ["neon", "lines"], "description": "...", "settings": {...}}

Built-in presets are read-only JSON files in `engine/presets/builtin/` (id =
file name without ".json"). The user's own presets live in
%APPDATA%\\EffectsEngine\\presets (ids "user.<name>"). Adding a preset needs
no code: drop a file in either folder.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from engine.core.settings import SettingsError, validate_settings
from engine.core.userdata import read_items, slug, user_dir, write_item

BUILTIN = Path(__file__).resolve().parent / "builtin"
SCHEMA = 1
USER_PREFIX = "user."


class PresetError(ValueError):
    pass


def make_preset(name: str, settings: dict, category: str = "Saved", tags=(),
                description: str = "") -> dict:
    """A validated preset dict."""
    name = str(name).strip()
    if not name:
        raise PresetError("a preset needs a name")
    try:
        settings = validate_settings(settings)
    except SettingsError as e:
        raise PresetError(f"preset {name!r}: {e}") from None
    return {"schema": SCHEMA, "name": name, "category": str(category or "Saved"),
            "tags": [str(t) for t in tags], "description": str(description),
            "settings": settings}


def _check(raw) -> dict:
    if not isinstance(raw, dict) or "settings" not in raw or "name" not in raw:
        raise PresetError("not a preset file (needs \"name\" and \"settings\")")
    return make_preset(raw["name"], raw["settings"], raw.get("category", "Saved"),
                       raw.get("tags", []), raw.get("description", ""))


@lru_cache(maxsize=1)
def _library() -> dict:
    out = {}
    for f in sorted(BUILTIN.glob("*.json")):
        try:
            p = _check(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
        out[f.stem] = {**p, "id": f.stem, "builtin": True}
    for raw in read_items("presets"):
        try:
            p = _check(raw)
        except ValueError:
            continue
        pid = USER_PREFIX + slug(p["name"])
        out[pid] = {**p, "id": pid, "builtin": False}
    return out


def reload() -> None:
    _library.cache_clear()


def list_presets() -> list[dict]:
    """Every preset (without its settings): id, name, category, tags,
    description, builtin. Built-ins first, in file-name order."""
    return [{k: v for k, v in p.items() if k != "settings"} for p in _library().values()]


def get_preset(preset_id: str) -> dict:
    try:
        return copy.deepcopy(_library()[preset_id])
    except KeyError:
        raise PresetError(f"unknown preset {preset_id!r}") from None


def preset_settings(preset_id: str) -> dict:
    return get_preset(preset_id)["settings"]


def save_user_preset(name: str, settings: dict, category: str = "Saved", tags=(),
                     description: str = "") -> str:
    """Save (or overwrite) a user preset; returns its id."""
    p = make_preset(name, settings, category, tags, description)
    write_item("presets", p["name"], p)
    reload()
    return USER_PREFIX + slug(p["name"])


def delete_user_preset(preset_id: str) -> None:
    if not preset_id.startswith(USER_PREFIX):
        raise PresetError("built-in presets cannot be deleted")
    name = get_preset(preset_id)["name"]
    path = user_dir("presets") / f"{slug(name)}.json"
    if path.exists():
        path.unlink()
    reload()


def export_preset(preset_id: str, path) -> Path:
    p = get_preset(preset_id)
    data = {k: p[k] for k in ("schema", "name", "category", "tags", "description", "settings")}
    path = Path(path)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def import_preset(path) -> str:
    """Copy a preset file into the user's presets; returns its id."""
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as e:
        raise PresetError(f"could not read {path}: {e}") from None
    except ValueError as e:
        raise PresetError(f"{Path(path).name} is not valid JSON: {e}") from None
    p = _check(raw)
    return save_user_preset(p["name"], p["settings"], p["category"], p["tags"], p["description"])


__all__ = ["PresetError", "make_preset", "list_presets", "get_preset", "preset_settings",
           "save_user_preset", "delete_user_preset", "export_preset", "import_preset", "reload"]
