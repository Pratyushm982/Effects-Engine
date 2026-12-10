"""SVG export for flat-color results (at most 256 colors).

Each color becomes one `<g fill="#rrggbb">` of `<rect>`s. Runs of equal color
along a row are merged into one rect, and a run that repeats with the same x
and width on the rows below grows taller instead of adding rects. The most
common color is drawn once as a full-size background rect (or left out with
`hide`, which makes it transparent). Fully transparent pixels are left out.

The SVG is pixel-exact: filling its rects in order gives back the image.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numba as nb
import numpy as np

MAX_COLORS = 256


class SvgError(ValueError):
    pass


@nb.njit(cache=True, nogil=True)
def _rects(idx, skip):
    """Rects (x, y, w, h, color index) covering every pixel whose index is not
    `skip` (and >= 0). Horizontal runs, merged down while identical."""
    hgt, wid = idx.shape
    cap = 1024
    out = np.empty((cap, 5), np.int32)
    n = 0
    # open runs from the previous row: start, end, color, rect number
    prev = np.empty((wid, 4), np.int32)
    n_prev = 0
    cur = np.empty((wid, 4), np.int32)
    for y in range(hgt):
        n_cur = 0
        j = 0                                   # pointer into prev (sorted by start)
        x = 0
        while x < wid:
            c = idx[y, x]
            x0 = x
            while x < wid and idx[y, x] == c:
                x += 1
            if c < 0 or c == skip:
                continue
            while j < n_prev and prev[j, 0] < x0:
                j += 1
            if j < n_prev and prev[j, 0] == x0 and prev[j, 1] == x and prev[j, 2] == c:
                r = prev[j, 3]
                out[r, 3] += 1                  # grow the rect from the row above
            else:
                if n == cap:
                    cap *= 2
                    bigger = np.empty((cap, 5), np.int32)
                    bigger[:n] = out[:n]
                    out = bigger
                r = n
                out[r, 0] = x0
                out[r, 1] = y
                out[r, 2] = x - x0
                out[r, 3] = 1
                out[r, 4] = c
                n += 1
            cur[n_cur, 0] = x0
            cur[n_cur, 1] = x
            cur[n_cur, 2] = c
            cur[n_cur, 3] = r
            n_cur += 1
        prev, cur = cur, prev
        n_prev = n_cur
    return out[:n]


def _indexed(img: np.ndarray):
    """(index map with -1 for transparent pixels, list of "#rrggbb")."""
    rgb = np.asarray(img)[..., :3]
    packed = (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) \
        | rgb[..., 2]
    flat = packed.ravel()
    if len(np.unique(flat[:: max(1, flat.size // 65536)])) > MAX_COLORS:
        raise SvgError("SVG export needs a flat-color result (at most 256 colors); "
                       "this one is continuous-tone. Use a dither with a palette, or Posterize.")
    colors, inv = np.unique(flat, return_inverse=True)
    if len(colors) > MAX_COLORS:
        raise SvgError(f"SVG export needs at most {MAX_COLORS} colors; this result has "
                       f"{len(colors)}.")
    idx = inv.reshape(rgb.shape[:2]).astype(np.int32)
    if img.shape[2] == 4:
        idx[img[..., 3] == 0] = -1
    return idx, [f"#{int(v):06x}" for v in colors]


class SvgPlan:
    """The rects an SVG of `img` would have; `count` is its element count."""

    def __init__(self, img: np.ndarray, hide: str | None = None):
        self.height, self.width = img.shape[:2]
        idx, self.colors = _indexed(img)
        opaque = idx[idx >= 0]
        counts = np.bincount(opaque, minlength=len(self.colors)) if opaque.size else \
            np.zeros(len(self.colors), np.int64)
        self.hidden = self.colors.index(hide.lower()) if hide and hide.lower() in self.colors \
            else -1
        # the most common color becomes one background rect (only without transparency)
        self.background = -1
        if self.hidden < 0 and opaque.size == idx.size and len(self.colors):
            self.background = int(np.argmax(counts))
        skip = self.hidden if self.hidden >= 0 else self.background
        self.rects = _rects(idx, skip)
        self.count = len(self.rects) + (1 if self.background >= 0 else 0)

    def svg(self, scale: int = 1) -> str:
        w, h = self.width, self.height
        parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w * scale}" '
                 f'height="{h * scale}" viewBox="0 0 {w} {h}" shape-rendering="crispEdges">\n']
        if self.background >= 0:
            parts.append(f'<rect width="{w}" height="{h}" fill="{self.colors[self.background]}"/>\n')
        r = self.rects
        if len(r):
            order = np.argsort(r[:, 4], kind="stable")
            r = r[order]
            cuts = np.flatnonzero(np.diff(r[:, 4])) + 1
            for group in np.split(r, cuts):
                parts.append(f'<g fill="{self.colors[group[0, 4]]}">\n')
                parts.append("".join(f'<rect x="{x}" y="{y}" width="{gw}" height="{gh}"/>\n'
                                     for x, y, gw, gh, _ in group.tolist()))
                parts.append("</g>\n")
        parts.append("</svg>\n")
        return "".join(parts)


def svg_element_count(img: np.ndarray, hide: str | None = None) -> int:
    return SvgPlan(img, hide).count


def to_svg(img: np.ndarray, hide: str | None = None, scale: int = 1) -> str:
    return SvgPlan(img, hide).svg(scale)


def write_svg(img: np.ndarray, path, hide: str | None = None, scale: int = 1,
              max_elements: int | None = None) -> Path:
    """Write `img` as an SVG. `hide`: a "#rrggbb" color left out (transparent).
    `scale`: the displayed size multiplier (the drawing stays in pixels).
    Raises SvgError above `max_elements` elements."""
    plan = SvgPlan(img, hide)
    if max_elements is not None and plan.count > max_elements:
        raise SvgTooComplex(plan.count, max_elements)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".svg", dir=p.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(plan.svg(scale))
        os.replace(tmp, p)
    except Exception:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise
    return p


class SvgTooComplex(SvgError):
    def __init__(self, count: int, limit: int):
        super().__init__(f"the SVG would have {count:,} elements (limit {limit:,}); "
                         "large files are slow to open in other apps")
        self.count, self.limit = count, limit


__all__ = ["SvgError", "SvgTooComplex", "SvgPlan", "svg_element_count", "to_svg", "write_svg"]
