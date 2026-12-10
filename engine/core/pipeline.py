"""Cached stack renderer.

Each enabled node's output is cached under a key that chains the upstream key
with the node's effect, params, seed and scale. Changing or moving a node
therefore re-renders only that node and the nodes after it.
"""
from __future__ import annotations

import hashlib
import json
from itertools import count

import numba as nb
import numpy as np

from .blend import blend as _blend
from .context import RenderContext
from .image import resize, split_alpha, to_uint8
from .registry import get_effect
from .settings import validate_settings

_source_ids = count(1)


def _hash(*parts) -> str:
    h = hashlib.blake2b(digest_size=16)
    for p in parts:
        h.update(json.dumps(p, sort_keys=True, default=str).encode("utf-8"))
        h.update(b"|")
    return h.hexdigest()


def scaled_params(spec, params: dict, scale: float) -> dict:
    """Multiply pixel-unit params by the render scale."""
    if abs(scale - 1.0) < 1e-12:
        return dict(params)
    out = dict(params)
    for p in spec.params:
        if getattr(p, "pixel_unit", False):
            out[p.name] = params[p.name] * scale
    return out


@nb.njit(cache=True, nogil=True, parallel=True)
def _clip01(a):
    """Clip to 0-1 into a new array, in one pass; ok=False if anything is NaN
    or infinite (one bad value is enough to refuse the result)."""
    flat = a.reshape(-1)
    out = np.empty_like(flat)
    bad = 0
    for i in nb.prange(flat.size):
        v = flat[i]
        if not np.isfinite(v):
            bad += 1
            v = np.float32(0.0)
        out[i] = min(max(v, np.float32(0.0)), np.float32(1.0))
    return out.reshape(a.shape), bad == 0


def composite(below: np.ndarray, above: np.ndarray, opacity: float, blend: str) -> np.ndarray:
    """Blend a node's output over its input (E1 blend modes + opacity)."""
    return _blend(below, above, blend, opacity)


class Pipeline:
    """Holds a source image and renders settings against it with caching."""

    def __init__(self):
        self._source = None        # full-res uint8 RGB(A)
        self._source_key = None
        self._scaled: dict = {}    # scale -> (float rgb, alpha)
        self._cache: dict = {}     # node id -> (key, float rgb)
        self.apply_count: dict = {}  # node id -> number of times apply() ran
        self.frame_state: dict | None = None  # node id -> dict, while rendering a clip in order

    def _state(self, node_id: str):
        if self.frame_state is None:
            return None
        return self.frame_state.setdefault(node_id, {})

    # -- source -------------------------------------------------------------
    def set_source(self, img: np.ndarray) -> "Pipeline":
        split_alpha(img)  # validates shape
        self._source = img
        self._source_key = f"src{next(_source_ids)}"
        self._scaled.clear()
        self._cache.clear()
        return self

    @property
    def source(self):
        return self._source

    def _working(self, scale: float):
        if scale not in self._scaled:
            img = resize(self._source, scale)
            self._scaled = {scale: split_alpha(img)}  # keep one size at a time
            self._cache.clear()
        return self._scaled[scale]

    def clear_cache(self):
        self._cache.clear()

    # -- render -------------------------------------------------------------
    def render_float(self, settings: dict, scale: float = 1.0, validated: bool = False):
        """Render to (float32 RGB, alpha). `scale` is the working fraction of the source."""
        if self._source is None:
            raise RuntimeError("no source image set")
        if not (0 < scale <= 1.0):
            raise ValueError("scale must be in (0, 1]")
        s = settings if validated else validate_settings(settings)
        rgb, alpha = self._working(scale)
        full_size = self._source.shape[:2]
        t = s.get("time", 0.0)
        fi = s.get("frame", 0)
        key = _hash(self._source_key, scale, t, fi)
        img = rgb
        live = set()
        for node in s["stack"]:
            if not node["enabled"]:
                continue
            spec = get_effect(node["effect"])
            key = _hash(key, node["id"], spec.id, spec.version, node["params"],
                        node["opacity"], node["blend"], s["seed"])
            live.add(node["id"])
            cached = self._cache.get(node["id"])
            if cached and cached[0] == key:
                img = cached[1]
                continue
            ctx = RenderContext(scale=scale, seed=s["seed"], node_id=node["id"],
                                full_size=full_size, t=t, state=self._state(node["id"]),
                                frame_index=fi)
            p = scaled_params(spec, node["params"], scale)
            out = spec.instance().apply(img, p, ctx)
            self.apply_count[node["id"]] = self.apply_count.get(node["id"], 0) + 1
            out = np.ascontiguousarray(out, dtype=np.float32)
            if out.shape != img.shape:
                raise RuntimeError(f"{spec.id} returned shape {out.shape}, expected {img.shape}")
            out, ok = _clip01(out)
            if not ok:
                raise RuntimeError(f"{spec.id} produced NaN or infinite values")
            if node["blend"] != "normal" or node["opacity"] < 1.0:
                out, _ = _clip01(np.ascontiguousarray(
                    composite(img, out, node["opacity"], node["blend"]), dtype=np.float32))
            img = out
            self._cache[node["id"]] = (key, img)
        for stale in set(self._cache) - live:
            del self._cache[stale]
        return img, alpha

    def render(self, settings: dict, scale: float = 1.0) -> np.ndarray:
        rgb, alpha = self.render_float(settings, scale)
        return to_uint8(rgb, alpha)


def render(img: np.ndarray, settings: dict, scale: float = 1.0,
           state: dict | None = None) -> np.ndarray:
    """Render `img` as given. `scale` = this image's size / full-resolution size,
    so pixel-unit params match what a full-resolution render would look like.
    `state` (a dict kept between the frames of one clip) gives temporal
    effects their memory of earlier frames."""
    s = validate_settings(settings)
    rgb, alpha = split_alpha(img)
    full_size = (round(img.shape[0] / scale), round(img.shape[1] / scale))
    for node in s["stack"]:
        if not node["enabled"]:
            continue
        spec = get_effect(node["effect"])
        ctx = RenderContext(scale=scale, seed=s["seed"], node_id=node["id"], full_size=full_size,
                            t=s.get("time", 0.0), state=None if state is None
                            else state.setdefault(node["id"], {}),
                            frame_index=s.get("frame", 0))
        out = np.asarray(spec.instance().apply(rgb, scaled_params(spec, node["params"], scale), ctx),
                         dtype=np.float32)
        if out.shape != rgb.shape:
            raise RuntimeError(f"{spec.id} returned shape {out.shape}, expected {rgb.shape}")
        rgb = np.clip(composite(rgb, out, node["opacity"], node["blend"]), 0.0, 1.0)
    return to_uint8(rgb, alpha)
