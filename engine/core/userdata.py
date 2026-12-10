"""Where the user's own palettes, gradients and presets live:
%APPDATA%\\EffectsEngine\\<kind> (D16). `EFFECTS_ENGINE_HOME` overrides the
base folder (used by tests)."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path


def user_dir(kind: str, create: bool = False) -> Path:
    base = os.environ.get("EFFECTS_ENGINE_HOME") or os.path.join(
        os.environ.get("APPDATA") or str(Path.home()), "EffectsEngine")
    d = Path(base) / kind
    if create:
        d.mkdir(parents=True, exist_ok=True)
    return d


def slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "untitled"


def read_items(kind: str) -> list[dict]:
    """Every JSON file in the user folder of `kind` (bad files are skipped)."""
    d = user_dir(kind)
    items = []
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                items.append(json.loads(f.read_text(encoding="utf-8")))
            except (OSError, ValueError):
                continue
    return items


def write_item(kind: str, name: str, data: dict) -> Path:
    path = user_dir(kind, create=True) / f"{slug(name)}.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path
