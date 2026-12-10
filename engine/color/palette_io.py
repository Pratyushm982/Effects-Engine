"""Palette files: read and write .hex, .gpl (GIMP), .txt and PNG palette
strips.

  .hex  one color per line, "rrggbb" or "#rrggbb"
  .gpl  "GIMP Palette" header, optional "Name:" / "Columns:", then "R G B name"
  .txt  one color per line; "AARRGGBB" (Paint.NET) or "rrggbb"; ";" comments
  .png  a strip or grid of flat color cells: the distinct colors in reading
        order (left to right, top to bottom); at most 256
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from engine.core.params import normalize_hex

READ_FORMATS = (".hex", ".gpl", ".txt", ".png")
WRITE_FORMATS = (".hex", ".gpl", ".png")
MAX_COLORS = 256
_HEX6 = re.compile(r"^#?([0-9a-fA-F]{6})$")
_HEX8 = re.compile(r"^#?([0-9a-fA-F]{8})$")


class PaletteFileError(ValueError):
    pass


def _done(colors: list[str], path: Path) -> list[str]:
    if len(colors) < 1:
        raise PaletteFileError(f"{path.name}: no colors found")
    return colors[:MAX_COLORS]


def _read_hex_lines(text: str, path: Path) -> list[str]:
    out = []
    for line in text.splitlines():
        line = line.split(";", 1)[0].strip()
        if not line:
            continue
        m8, m6 = _HEX8.match(line), _HEX6.match(line)
        if m8:                                   # AARRGGBB (Paint.NET)
            out.append("#" + m8.group(1)[2:].lower())
        elif m6:
            out.append("#" + m6.group(1).lower())
        else:
            raise PaletteFileError(f"{path.name}: not a color: {line!r}")
    return _done(out, path)


def _read_gpl(text: str, path: Path) -> tuple[str, list[str]]:
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("GIMP Palette"):
        raise PaletteFileError(f"{path.name}: missing the 'GIMP Palette' header")
    name, out = path.stem, []
    for line in lines[1:]:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if s.lower().startswith("name:"):
            name = s.split(":", 1)[1].strip() or name
            continue
        if s.lower().startswith("columns:"):
            continue
        parts = s.split()
        try:
            r, g, b = (int(v) for v in parts[:3])
        except ValueError:
            raise PaletteFileError(f"{path.name}: bad color line {s!r}") from None
        out.append(normalize_hex((r, g, b)))
    return name, _done(out, path)


def _read_png(path: Path) -> list[str]:
    from engine.io.image_io import load_image
    img = load_image(path)[..., :3]
    flat = img.reshape(-1, 3)
    _, first = np.unique(flat, axis=0, return_index=True)
    if len(first) > MAX_COLORS:
        raise PaletteFileError(f"{path.name}: {len(first)} colors; a palette strip has "
                               f"at most {MAX_COLORS} flat colors")
    order = flat[np.sort(first)]
    return _done([normalize_hex(tuple(int(v) for v in c)) for c in order], path)


def read_palette(path) -> tuple[str, list[str]]:
    """(name, colors) from a palette file; the format comes from the extension."""
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in READ_FORMATS:
        raise PaletteFileError(f"{path.name}: unsupported palette format "
                               f"(use {', '.join(READ_FORMATS)})")
    if ext == ".png":
        return path.stem, _read_png(path)
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as e:
        raise PaletteFileError(f"could not read {path}: {e}") from None
    if ext == ".gpl":
        return _read_gpl(text, path)
    return path.stem, _read_hex_lines(text, path)


def write_palette(path, colors, name: str | None = None, cell: int = 32) -> Path:
    """Write `colors` as .hex, .gpl or a PNG strip (one `cell`-px square each)."""
    path = Path(path)
    ext = path.suffix.lower()
    cols = [normalize_hex(c) for c in colors]
    if not cols:
        raise PaletteFileError("nothing to write: the palette is empty")
    name = name or path.stem
    if ext == ".hex":
        path.write_text("\n".join(c[1:] for c in cols) + "\n", encoding="utf-8")
    elif ext == ".gpl":
        lines = ["GIMP Palette", f"Name: {name}", f"Columns: {min(len(cols), 16)}", "#"]
        for c in cols:
            r, g, b = (int(c[i:i + 2], 16) for i in (1, 3, 5))
            lines.append(f"{r:3d} {g:3d} {b:3d}\t{c}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif ext == ".png":
        from engine.io.image_io import save_image
        rgb = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in cols], np.uint8)
        strip = np.repeat(np.repeat(rgb[None, :, :], cell, 0), cell, 1)
        save_image(strip, path)
    else:
        raise PaletteFileError(f"{path.name}: unsupported palette format "
                               f"(use {', '.join(WRITE_FORMATS)})")
    return path


__all__ = ["read_palette", "write_palette", "PaletteFileError", "READ_FORMATS",
           "WRITE_FORMATS"]
