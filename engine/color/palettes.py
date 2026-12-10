"""Palette library: our own built-in sets (D15) plus the user's saved palettes
(%APPDATA%\\EffectsEngine\\palettes, ids "user.<name>")."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.core.params import hex_to_rgb01, normalize_hex
from engine.core.userdata import read_items, slug, write_item

DATA = Path(__file__).resolve().parents[1] / "data" / "palettes.json"


@lru_cache(maxsize=1)
def _library() -> dict:
    raw = json.loads(DATA.read_text(encoding="utf-8"))["palettes"]
    for item in read_items("palettes"):
        if isinstance(item, dict) and "name" in item:
            raw.append({**item, "id": "user." + slug(item["name"]), "tags": ["saved"]})
    out = {}
    for item in raw:
        try:
            colors = [normalize_hex(c) for c in item["colors"]]
        except Exception:
            continue
        if len(colors) >= 2:
            out[item["id"]] = {"id": item["id"], "name": item["name"],
                               "tags": item.get("tags", []), "colors": colors}
    return out


def reload() -> None:
    _library.cache_clear()


def palette_ids() -> list[str]:
    return list(_library())


def palette_labels() -> dict[str, str]:
    return {k: v["name"] for k, v in _library().items()}


def get_palette(pid: str) -> list[str]:
    try:
        return list(_library()[pid]["colors"])
    except KeyError:
        raise KeyError(f"unknown palette {pid!r}") from None


def list_palettes() -> list[dict]:
    return [dict(v) for v in _library().values()]


def save_user_palette(name: str, colors: list[str]) -> str:
    """Save to the user's palette folder; returns the id it will have."""
    write_item("palettes", name, {"name": name, "colors": [normalize_hex(c) for c in colors]})
    reload()
    return "user." + slug(name)


def to_array(colors) -> np.ndarray:
    """List of hex -> (K, 3) float32 RGB 0-1."""
    return np.array([hex_to_rgb01(c) for c in colors], dtype=np.float32).reshape(-1, 3)


def to_hex(arr) -> list[str]:
    return [normalize_hex([float(v) * 255 for v in c]) for c in np.asarray(arr).reshape(-1, 3)]


def resample_palette(colors: list[str], n: int) -> list[str]:
    """A palette with `n` colors made from `colors`: fewer = the most distinct
    ones are kept (farthest-point picking in Oklab, darkest first); more = new
    colors are blended between neighbours in dark-to-light order."""
    from .space import oklab_to_srgb, srgb_to_oklab
    n = max(2, int(n))
    pal = to_array(colors)
    if n == len(pal):
        return list(colors)
    lab = srgb_to_oklab(pal)
    if n < len(pal):
        keep = [int(np.argmin(lab[:, 0]))]
        d = np.linalg.norm(lab - lab[keep[0]], axis=1)
        while len(keep) < n:
            i = int(np.argmax(d))
            keep.append(i)
            d = np.minimum(d, np.linalg.norm(lab - lab[i], axis=1))
        keep.sort()
        return [colors[i] for i in keep]
    order = np.argsort(lab[:, 0], kind="stable")
    lab = lab[order]
    t = np.linspace(0, len(lab) - 1, n)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, len(lab) - 1)
    f = (t - i0)[:, None]
    return to_hex(oklab_to_srgb(lab[i0] * (1 - f) + lab[i1] * f))
