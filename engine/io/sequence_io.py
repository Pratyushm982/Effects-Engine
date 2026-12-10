"""Image sequences: a folder of numbered PNG/JPG/... files in, PNG files out.

Files are taken in natural order ("frame2" before "frame10"). Writing names
the files with a pattern such as "frame_{n:04}.png" (n counts from 0)."""
from __future__ import annotations

import re
from pathlib import Path

from .image_io import ImageLoadError, ImageSaveError, save_image

SEQUENCE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
DEFAULT_PATTERN = "frame_{n:04}.png"


def natural_key(name: str):
    """Sort key that compares the digit runs of a name as numbers."""
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def list_sequence(folder) -> list[Path]:
    """The image files of a folder in natural order (sub-folders ignored)."""
    d = Path(folder)
    if not d.is_dir():
        raise ImageLoadError(f"Not a folder: {d}")
    files = [f for f in d.iterdir() if f.is_file() and f.suffix.lower() in SEQUENCE_EXTS]
    if not files:
        raise ImageLoadError(f"No images in {d.name}")
    return sorted(files, key=lambda f: natural_key(f.name))


def frame_name(pattern: str, n: int) -> str:
    try:
        name = pattern.format(n=n)
    except (KeyError, IndexError, ValueError) as e:
        raise ImageSaveError(f"bad file name pattern {pattern!r}: {e}") from None
    if name == pattern.format(n=n + 1):
        raise ImageSaveError(f"the pattern {pattern!r} needs {{n}} for the frame number")
    return name if Path(name).suffix else name + ".png"


def write_frame(img, folder, pattern: str, n: int) -> Path:
    return save_image(img, Path(folder) / frame_name(pattern, n), png_depth="auto")
