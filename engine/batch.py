"""Batch export: many images through one settings stack.

    result = batch(["photos/"], settings, "out/", ExportOptions(format="png"))
    result.outputs   # written files
    result.errors    # [(input path, message)]; also written to <out>/batch_log.txt

Inputs are files and/or folders (a folder adds its images, not its
subfolders). Each image is processed on its own, so one bad file only logs an
error. Size: "keep" (the source size), or `long_edge` pixels / `scale`
(the source is resized first, then rendered, so dither dots stay the same size
in output pixels). Output names come from `pattern` with {name} (file name
without extension), {n} (1-based number; {n:03} pads it) and {format}.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

from .core.pipeline import Pipeline
from .core.settings import SettingsError, validate_settings
from .io.image_io import (LOAD_FORMATS, ExportOptions, ImageLoadError, ImageSaveError,
                          export_image, load_image)
from .io.svg_export import SvgError

LOG_NAME = "batch_log.txt"
DEFAULT_PATTERN = "{name}_e2"


@dataclass
class BatchResult:
    outputs: list[Path] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)
    cancelled: bool = False
    seconds: float = 0.0
    log: Path | None = None

    @property
    def ok(self) -> bool:
        return not self.errors and not self.cancelled


def collect_inputs(inputs: Iterable) -> list[Path]:
    """Files in the order given; a folder adds its images sorted by name.
    Folder members are filtered by extension; files named directly are kept
    (a wrong one becomes a logged error)."""
    out: list[Path] = []
    seen = set()
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            members = sorted((f for f in p.iterdir()
                              if f.is_file() and f.suffix.lower() in LOAD_FORMATS),
                             key=lambda f: f.name.lower())
        else:
            members = [p]
        for f in members:
            key = str(f.resolve()).lower()
            if key not in seen:
                seen.add(key)
                out.append(f)
    return out


def output_name(pattern: str, src: Path, n: int, fmt: str) -> str:
    try:
        name = (pattern or DEFAULT_PATTERN).format(name=src.stem, n=n, format=fmt)
    except (KeyError, IndexError, ValueError) as e:
        raise SettingsError(f"bad file name pattern {pattern!r}: {e}") from None
    name = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in name).strip(" .")
    if not name:
        raise SettingsError(f"file name pattern {pattern!r} gives an empty name")
    return name


def resized(img: np.ndarray, long_edge: int | None = None, scale: float | None = None):
    h, w = img.shape[:2]
    if long_edge:
        f = long_edge / max(h, w)
    elif scale:
        f = float(scale)
    else:
        return img
    if abs(f - 1.0) < 1e-9:
        return img
    size = (max(1, round(w * f)), max(1, round(h * f)))
    interp = cv2.INTER_AREA if f < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, size, interpolation=interp)


def batch(inputs: Iterable, settings: dict, out_dir, options: ExportOptions | dict | None = None,
          *, pattern: str = DEFAULT_PATTERN, long_edge: int | None = None,
          scale: float | None = None, progress: Callable[[int, int, Path], None] | None = None,
          cancelled: Callable[[], bool] | None = None, force: bool = True) -> BatchResult:
    """Render every input with `settings` and export it into `out_dir`.

    progress(done, total, current file) is called before each file and once at
    the end; cancelled() is checked between files. SVG files are written even
    above the element limit unless force=False."""
    t0 = time.perf_counter()
    opts = options if isinstance(options, ExportOptions) else ExportOptions.from_dict(options)
    settings = validate_settings(settings)
    if long_edge is not None and long_edge < 1:
        raise SettingsError("long edge must be at least 1 pixel")
    if scale is not None and not (0 < scale <= 8):
        raise SettingsError("scale must be in (0, 8]")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = collect_inputs(inputs)
    res = BatchResult()
    used: set[str] = set()
    pipe = Pipeline()
    for i, src in enumerate(files):
        if cancelled is not None and cancelled():
            res.cancelled = True
            break
        if progress is not None:
            progress(i, len(files), src)
        try:
            name = output_name(pattern, src, i + 1, opts.format)
            stem, k = name, 2
            while stem.lower() in used:               # a.png and a.jpg both give "a_e2"
                stem, k = f"{name}_{k}", k + 1
            used.add(stem.lower())
            img = resized(load_image(src), long_edge, scale)
            out = pipe.set_source(img).render(settings, 1.0)
            res.outputs.append(export_image(out, out_dir / (stem + opts.extension), opts,
                                            settings, force=force))
        except (ImageLoadError, ImageSaveError, SvgError, SettingsError, OSError,
                MemoryError, ValueError) as e:
            res.errors.append((src, str(e) or type(e).__name__))
    if progress is not None:
        progress(len(files) if not res.cancelled else i, len(files), None)
    res.seconds = time.perf_counter() - t0
    if res.errors:
        lines = [f"Batch export {time.strftime('%Y-%m-%d %H:%M:%S')}: "
                 f"{len(res.outputs)} written, {len(res.errors)} failed"]
        lines += [f"{p}: {msg}" for p, msg in res.errors]
        res.log = out_dir / LOG_NAME
        res.log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return res


__all__ = ["batch", "BatchResult", "collect_inputs", "output_name", "resized", "LOG_NAME",
           "DEFAULT_PATTERN"]
