"""Gradients: stops [position 0-1, "#rrggbb", midpoint] like an image editor's
gradient bar. The optional midpoint (0.05-0.95, default 0.5) says where between
this stop and the next the colors are mixed half and half, so it moves how much
room each color gets. Colors are mixed in Oklab by default (smooth, no muddy
middles); the Gradient Map can also mix in linear RGB or plain sRGB (SPACES).

Library: our own gradients (D15) plus the user's saved ones
(%APPDATA%\\EffectsEngine\\gradients, ids "user.<name>")."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from engine.core.params import Gradient
from engine.core.userdata import read_items, slug, write_item

from .palettes import to_array, to_hex
from .space import linear_to_srgb, oklab_to_srgb, srgb_to_linear, srgb_to_oklab

DATA = Path(__file__).resolve().parents[1] / "data" / "gradients.json"
_CHECK = Gradient("stops", [[0, "#000000"], [1, "#ffffff"]])

# Color spaces a gradient can be mixed in: space -> (encode sRGB, decode to sRGB)
SPACES = {
    "oklab": (srgb_to_oklab, oklab_to_srgb),
    "linear": (srgb_to_linear, linear_to_srgb),
    "srgb": (lambda c: np.asarray(c, np.float64), lambda c: np.clip(c, 0.0, 1.0)),
}


def normalize(stops) -> list[list]:
    """Validated stops: sorted, clamped, every stop as [pos, hex, mid]."""
    return [[p, c, m] for p, c, m in (_full(s) for s in _CHECK.validate(stops))]


def _full(s):
    return (s[0], s[1], s[2] if len(s) > 2 else 0.5)


@lru_cache(maxsize=1)
def _library() -> dict:
    raw = json.loads(DATA.read_text(encoding="utf-8"))["gradients"]
    for item in read_items("gradients"):
        if isinstance(item, dict) and "name" in item:
            raw.append({**item, "id": "user." + slug(item["name"]), "tags": ["saved"]})
    out = {}
    for item in raw:
        try:
            out[item["id"]] = {"id": item["id"], "name": item["name"],
                               "tags": item.get("tags", []), "stops": _CHECK.validate(item["stops"])}
        except Exception:
            continue
    return out


def reload() -> None:
    _library.cache_clear()


def gradient_ids() -> list[str]:
    return list(_library())


def gradient_labels() -> dict[str, str]:
    return {k: v["name"] for k, v in _library().items()}


def get_gradient(gid: str) -> list[list]:
    try:
        return [list(s) for s in _library()[gid]["stops"]]
    except KeyError:
        raise KeyError(f"unknown gradient {gid!r}") from None


def list_gradients() -> list[dict]:
    return [dict(v) for v in _library().values()]


def save_user_gradient(name: str, stops) -> str:
    write_item("gradients", name, {"name": name, "stops": _CHECK.validate(stops)})
    reload()
    return "user." + slug(name)


def sample(stops, t, space: str = "oklab") -> np.ndarray:
    """Colors (…, 3) float32 sRGB at positions t (0-1) along the gradient,
    mixed in `space` (see SPACES)."""
    encode, decode = SPACES[space]
    st = [_full(s) for s in _CHECK.validate(stops)]
    pos = np.array([s[0] for s in st], np.float64)
    lab = np.asarray(encode(to_array([s[1] for s in st])), np.float64)
    mids = np.array([min(0.95, max(0.05, float(s[2]))) for s in st], np.float64)
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    flat = t.ravel()
    out = np.empty((flat.size, 3), np.float64)
    i = np.clip(np.searchsorted(pos, flat, side="right") - 1, 0, len(pos) - 1)
    before = flat <= pos[0]
    after = flat >= pos[-1]
    j = np.minimum(i + 1, len(pos) - 1)
    span = np.maximum(pos[j] - pos[i], 1e-9)
    u = np.clip((flat - pos[i]) / span, 0.0, 1.0)
    # midpoint bias: u == mid maps to 0.5 (power curve, as in image editors)
    expo = np.log(0.5) / np.log(mids[i])
    u = u ** expo
    out[:] = lab[i] * (1 - u[:, None]) + lab[j] * u[:, None]
    out[before] = lab[0]
    out[after] = lab[-1]
    rgb = decode(out)
    return np.asarray(rgb).reshape(t.shape + (3,)).astype(np.float32)


def sample_n(stops, n: int) -> list[str]:
    """`n` evenly spaced colors from the start to the end of the gradient."""
    n = max(2, int(n))
    return to_hex(sample(stops, np.linspace(0.0, 1.0, n)))


def lut(stops, size: int = 256, space: str = "oklab") -> np.ndarray:
    return sample(stops, np.linspace(0.0, 1.0, size), space)


def reverse(stops) -> list[list]:
    st = [_full(s) for s in _CHECK.validate(stops)]
    out = []
    for k in range(len(st) - 1, -1, -1):
        mid = 1.0 - st[k - 1][2] if k > 0 else 0.5
        out.append([round(1.0 - st[k][0], 4), st[k][1], round(mid, 4)])
    return out


def from_colors(colors: list[str]) -> list[list]:
    n = len(colors) - 1
    return [[round(i / n, 4) if n else 0.0, c] for i, c in enumerate(colors)]


__all__ = ["gradient_ids", "gradient_labels", "get_gradient", "list_gradients", "sample",
           "sample_n", "lut", "reverse", "from_colors", "save_user_gradient", "normalize"]
