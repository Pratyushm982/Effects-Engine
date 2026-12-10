"""Animated GIF in and out (Pillow).

Reading composites every frame onto the ones before it (Pillow applies each
frame's disposal), so each frame is a full picture: HxWx3|4 uint8. Durations
are in milliseconds; `loop` is the GIF loop count (0 = forever, None = play
once, the file had no loop block).

Writing builds one palette for the whole animation ("global") or one per frame
("per_frame"). A result with at most 256 colors (255 with transparency) keeps
its exact colors; otherwise Pillow's median cut picks them. Pixels with alpha
below 128 become the transparent color. GIF stores durations in hundredths of
a second, so they are rounded to 10 ms. Pillow merges a frame that is exactly
the same as the one before it into that frame (the durations add up), so a
still stretch plays the same with fewer frames in the file.
"""
from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence, UnidentifiedImageError

from .image_io import ImageLoadError, ImageSaveError

DEFAULT_DURATION = 100       # ms, for frames that don't say
GIF_PALETTES = ("global", "per_frame")
TRANSPARENT = 255            # palette index of transparent pixels


def gif_info(path) -> tuple[int, int, int]:
    """(frame count, width, height) without decoding every frame."""
    try:
        with Image.open(path) as im:
            return getattr(im, "n_frames", 1), im.width, im.height
    except (OSError, UnidentifiedImageError, ValueError) as e:
        raise ImageLoadError(f"Could not read {Path(path).name}: {e}") from None


def is_animated(path) -> bool:
    p = Path(path)
    if p.suffix.lower() not in (".gif", ".png", ".webp") or not p.is_file():
        return False
    try:
        with Image.open(p) as im:
            return getattr(im, "n_frames", 1) > 1
    except (OSError, UnidentifiedImageError, ValueError):
        return False


def read_gif(path) -> tuple[list[np.ndarray], list[int], int | None]:
    """All frames (composited), their durations in ms, and the loop count.
    Frames are RGB, or RGBA when any frame has transparent pixels."""
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"File not found: {p}")
    frames, durations, any_alpha = [], [], False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(p) as im:
                loop = im.info.get("loop")
                for fr in ImageSequence.Iterator(im):
                    rgba = np.asarray(fr.convert("RGBA"), dtype=np.uint8).copy()
                    any_alpha |= bool((rgba[..., 3] < 255).any())
                    frames.append(rgba)
                    d = fr.info.get("duration", DEFAULT_DURATION)
                    durations.append(int(d) if d else DEFAULT_DURATION)
    except UnidentifiedImageError:
        raise ImageLoadError(f"Not a supported image: {p.name}") from None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ImageLoadError(f"Could not read {p.name}: {e}") from None
    if not frames:
        raise ImageLoadError(f"{p.name} has no frames")
    if not any_alpha:
        frames = [np.ascontiguousarray(f[..., :3]) for f in frames]
    return frames, durations, (int(loop) if loop is not None else None)


# -- writing -------------------------------------------------------------------------
def _pack(rgb: np.ndarray) -> np.ndarray:
    return (rgb[..., 0].astype(np.uint32) << 16) | (rgb[..., 1].astype(np.uint32) << 8) \
        | rgb[..., 2]


def _colors(px: np.ndarray) -> np.ndarray:
    """Sorted distinct packed colors (a 24-bit table: quick at any size)."""
    seen = np.zeros(1 << 24, np.bool_)
    seen[px.ravel()] = True
    return np.flatnonzero(seen).astype(np.uint32)


def _opaque_packed(f: np.ndarray) -> np.ndarray:
    rgb = f[..., :3]
    return _pack(rgb if f.shape[2] == 3 else rgb[f[..., 3] >= 128])


def _exact_colors(frames, limit: int):
    """Sorted packed colors used by `frames`' opaque pixels, or None above limit."""
    seen = np.zeros(0, np.uint32)
    for f in frames:
        px = _opaque_packed(f)
        sample = px.ravel()[:: max(1, px.size // 65536)]
        if len(np.union1d(seen, np.unique(sample))) > limit:
            return None
        seen = np.union1d(seen, _colors(px))
        if len(seen) > limit:
            return None
    return seen


def _median_cut(frames, n: int) -> np.ndarray:
    """(k, 3) uint8 palette for a sample of every frame."""
    tiles = []
    for f in frames:
        rgb = f[..., :3] if f.shape[2] == 3 else f[..., :3][f[..., 3] >= 128]
        flat = rgb.reshape(-1, 3)
        tiles.append(flat[:: max(1, len(flat) // 20000)])
    sample = np.concatenate(tiles) if tiles else np.zeros((1, 3), np.uint8)
    side = int(np.ceil(np.sqrt(len(sample))))
    pad = np.zeros((side * side, 3), np.uint8)
    pad[:len(sample)] = sample
    pad[len(sample):] = sample[-1]
    q = Image.fromarray(pad.reshape(side, side, 3), "RGB").quantize(
        n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    pal = np.asarray(q.getpalette()[: 3 * n], np.uint8).reshape(-1, 3)
    used = np.unique(np.asarray(q))
    return pal[used]


def _nearest_index(rgb: np.ndarray, pal: np.ndarray, packed_pal=None) -> np.ndarray:
    """Index of each pixel's color in `pal`: a lookup table when the palette
    holds every color exactly, else Pillow's nearest-color mapping (no dither)."""
    if packed_pal is not None:
        lut = np.zeros(1 << 24, np.uint8)
        lut[packed_pal] = np.arange(len(packed_pal), dtype=np.uint8)
        px = _pack(rgb)
        idx = lut[px]
        hit = packed_pal[idx] == px
        if hit.all():
            return idx
    pim = Image.new("P", (1, 1))
    full = np.zeros((256, 3), np.uint8)
    full[:len(pal)] = pal
    full[len(pal):] = pal[0]           # unused slots repeat a real color
    pim.putpalette(full.ravel().tolist())
    q = Image.fromarray(rgb, "RGB").quantize(palette=pim, dither=Image.Dither.NONE)
    idx = np.asarray(q, dtype=np.uint8)
    return np.minimum(idx, len(pal) - 1) if len(pal) < 256 else idx


def _palette_for(frames, transparent: bool):
    n = 255 if transparent else 256
    exact = _exact_colors(frames, n)
    if exact is not None and len(exact):
        pal = np.stack([(exact >> 16) & 255, (exact >> 8) & 255, exact & 255], 1).astype(np.uint8)
        return pal, exact
    pal = _median_cut(frames, n)
    return pal, None


def _to_p(frame: np.ndarray, pal: np.ndarray, packed, transparent: bool) -> Image.Image:
    idx = _nearest_index(np.ascontiguousarray(frame[..., :3]), pal, packed)
    full = np.zeros((256, 3), np.uint8)
    full[:len(pal)] = pal
    if transparent:
        if frame.shape[2] == 4:      # index 255 is free: pal has at most 255 colors
            idx = np.where(frame[..., 3] < 128, np.uint8(TRANSPARENT), idx)
    im = Image.fromarray(idx, "P")
    im.putpalette(full.ravel().tolist())
    if transparent:
        im.info["transparency"] = TRANSPARENT
    return im


def write_gif(frames, path, durations, loop: int | None = 0, palette: str = "global",
              progress=None, cancelled=None) -> Path:
    """Write uint8 RGB(A) frames as an animated GIF, atomically (temp file,
    then rename; nothing is left behind on an error or a cancel).
    `durations`: ms per frame (one number for all). `progress(done, total)`
    is called as frames are encoded; `cancelled()` returning True stops."""
    from ..frames import Cancelled
    frames = list(frames)
    if not frames:
        raise ImageSaveError("no frames to write")
    if palette not in GIF_PALETTES:
        raise ImageSaveError(f"unknown GIF palette mode {palette!r}")
    n = len(frames)
    if isinstance(durations, (int, float)):
        durations = [durations] * n
    durations = [max(10, int(round(d / 10.0)) * 10) for d in list(durations)[:n]]
    durations += [durations[-1] if durations else DEFAULT_DURATION] * (n - len(durations))
    transparent = any(f.shape[2] == 4 and (f[..., 3] < 128).any() for f in frames)
    shared = _palette_for(frames, transparent) if palette == "global" else None
    images = []
    for i, f in enumerate(frames):
        if cancelled is not None and cancelled():
            raise Cancelled()
        pal, packed = shared if shared is not None else _palette_for([f], transparent)
        images.append(_to_p(f, pal, packed, transparent))
        if progress is not None:
            progress(i + 1, n)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=".gif", dir=p.parent)
    os.close(fd)
    opts = {"save_all": True, "append_images": images[1:], "duration": durations,
            "disposal": 2 if transparent else 1, "optimize": False}
    if loop is not None:
        opts["loop"] = int(loop)
    if transparent:
        opts["transparency"] = TRANSPARENT
    try:
        images[0].save(tmp, "GIF", **opts)
        os.replace(tmp, p)
    except Exception as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise ImageSaveError(f"Could not save {p.name}: {e}") from None
    return p
