"""Load and save still images (Pillow). Always returns/accepts uint8 RGB(A).

`export_image` writes a rendered result with export options (format, PNG bit
depth, JPG quality and chroma subsampling, WebP lossless, DPI, nearest-
neighbour upscale, transparent background, SVG); `save_image` is the plain
writer underneath."""
from __future__ import annotations

import os
import struct
import tempfile
import warnings
import zlib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

LOAD_FORMATS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
SAVE_FORMATS = {"png": "PNG", "jpg": "JPEG", "jpeg": "JPEG", "webp": "WEBP",
                "bmp": "BMP", "tif": "TIFF", "tiff": "TIFF"}
_NO_ALPHA = {"JPEG", "BMP"}
# export formats in menu order: key -> (label, file extension, keeps transparency)
EXPORT_FORMATS = {"png": ("PNG", ".png", True), "jpg": ("JPG", ".jpg", False),
                  "webp": ("WebP", ".webp", True), "bmp": ("BMP", ".bmp", False),
                  "tiff": ("TIFF", ".tif", True), "svg": ("SVG", ".svg", True)}
SUBSAMPLING = {"4:4:4": 0, "4:2:2": 1, "4:2:0": 2}
PNG_DEPTHS = ("auto", "8", "16")


class ImageLoadError(Exception):
    """The file is missing, unreadable, corrupt or not an image."""


class ImageSaveError(Exception):
    pass


def _to_array(im: Image.Image) -> np.ndarray:
    mode = im.mode
    if mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(im, dtype=np.float64)
        hi = 65535.0 if mode.startswith("I;16") or arr.max() > 255 else 255.0
        g = np.clip(arr / hi * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return np.dstack([g, g, g])
    if mode == "F":
        arr = np.asarray(im, dtype=np.float64)
        hi = 1.0 if arr.max() <= 1.0 else 255.0
        g = np.clip(arr / hi * 255.0 + 0.5, 0, 255).astype(np.uint8)
        return np.dstack([g, g, g])
    has_alpha = mode in ("RGBA", "LA", "PA") or (mode == "P" and "transparency" in im.info) \
        or (mode in ("RGB", "L") and "transparency" in im.info)
    im = im.convert("RGBA" if has_alpha else "RGB")
    arr = np.asarray(im, dtype=np.uint8)
    if has_alpha and arr[..., 3].min() == 255:
        arr = arr[..., :3]  # fully opaque: drop the useless alpha channel
    return np.ascontiguousarray(arr)


def load_image(path) -> np.ndarray:
    """Read an image file -> HxWx3 or HxWx4 uint8 RGB(A).

    Applies EXIF orientation, converts 16-bit/gray/palette/CMYK to RGB, keeps
    alpha. Animated files return their first frame. Raises ImageLoadError.
    """
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"File not found: {p}")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(p) as im:
                im.load()
                im = ImageOps.exif_transpose(im)
                return _to_array(im)
    except UnidentifiedImageError:
        raise ImageLoadError(f"Not a supported image: {p.name}") from None
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as e:
        raise ImageLoadError(f"Could not read {p.name}: {e}") from None


def _png_bytes_16(arr: np.ndarray, compress_level: int) -> bytes:
    import cv2
    a16 = arr.astype(np.uint16) * 257
    code = cv2.COLOR_RGBA2BGRA if arr.shape[2] == 4 else cv2.COLOR_RGB2BGR
    ok, buf = cv2.imencode(".png", cv2.cvtColor(a16, code),
                           [cv2.IMWRITE_PNG_COMPRESSION, int(compress_level)])
    if not ok:
        raise ImageSaveError("could not encode a 16-bit PNG")
    return buf.tobytes()


def _png_with_dpi(data: bytes, dpi: int) -> bytes:
    """Insert a pHYs chunk (pixels per metre) after IHDR."""
    ppm = int(round(dpi / 0.0254))
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    end_ihdr = 8 + 8 + 13 + 4
    return data[:end_ihdr] + chunk + data[end_ihdr:]


def _indexed(arr: np.ndarray):
    """A Pillow "P" image when `arr` has at most 256 colors, else None."""
    n = arr.shape[2]
    packed = np.zeros(arr.shape[:2], np.uint32)
    for c in range(n):
        packed = (packed << 8) | arr[..., c]
    flat = packed.ravel()
    sample = flat[:: max(1, flat.size // 65536)]
    if len(np.unique(sample)) > 256:
        return None
    colors, inv = np.unique(flat, return_inverse=True)
    if len(colors) > 256:
        return None
    chans = [(colors >> (8 * (n - 1 - c))) & 0xFF for c in range(n)]
    im = Image.fromarray(inv.reshape(arr.shape[:2]).astype(np.uint8), "P")
    pal = np.stack(chans[:3], 1).astype(np.uint8)
    im.putpalette(pal.ravel().tolist())
    if n == 4 and (chans[3] < 255).any():
        im.info["transparency"] = bytes(chans[3].astype(np.uint8).tolist())
    k = len(colors)
    bits = 1 if k <= 2 else 2 if k <= 4 else 4 if k <= 16 else 8
    return im, bits


def save_image(img: np.ndarray, path, format: str | None = None, *, quality: int = 95,
               lossless: bool = False, compress_level: int = 6, dpi: int | None = None,
               subsampling: str = "4:4:4", png_depth: str = "8") -> Path:
    """Write uint8 RGB(A) to disk atomically (temp file, then rename).

    png_depth: "8", "16" or "auto" (indexed color when there are at most 256
    colors, else 8-bit). subsampling (JPG): "4:4:4", "4:2:2" or "4:2:0"."""
    p = Path(path)
    fmt_key = (format or p.suffix.lstrip(".")).lower()
    if fmt_key not in SAVE_FORMATS:
        raise ImageSaveError(f"Unsupported output format: {fmt_key or '(none)'}")
    fmt = SAVE_FORMATS[fmt_key]
    arr = np.asarray(img)
    if arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ImageSaveError("save_image expects an HxWx3/4 uint8 array")
    if fmt in _NO_ALPHA and arr.shape[2] == 4:
        arr = arr[..., :3]
    arr = np.ascontiguousarray(arr)
    im = Image.fromarray(arr, "RGBA" if arr.shape[2] == 4 else "RGB")
    opts: dict = {}
    raw = None                      # encoded bytes written as they are (16-bit PNG)
    if fmt == "JPEG":
        opts.update(quality=int(max(1, min(100, quality))), optimize=True,
                    subsampling=SUBSAMPLING.get(subsampling, 0))
    elif fmt == "WEBP":
        opts.update(quality=int(max(1, min(100, quality))), lossless=lossless)
    elif fmt == "PNG":
        level = int(max(0, min(9, compress_level)))
        opts.update(compress_level=level)
        if png_depth == "16":
            raw = _png_bytes_16(arr, level)
            if dpi:
                raw = _png_with_dpi(raw, dpi)
        elif png_depth == "auto":
            got = _indexed(arr)
            if got is not None:
                im, bits = got
                opts["bits"] = bits
                if "transparency" in im.info:
                    opts["transparency"] = im.info["transparency"]
    elif fmt == "TIFF":
        opts.update(compression="tiff_deflate")
    if dpi:
        opts["dpi"] = (dpi, dpi)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp_", suffix=p.suffix or ".img", dir=p.parent)
    os.close(fd)
    try:
        if raw is not None:
            Path(tmp).write_bytes(raw)
        else:
            im.save(tmp, fmt, **opts)
        os.replace(tmp, p)
    except Exception as e:
        try:
            os.remove(tmp)
        except OSError:
            pass
        raise ImageSaveError(f"Could not save {p.name}: {e}") from None
    return p


# -- export with options ------------------------------------------------------------------
@dataclass
class ExportOptions:
    """How a result is written. Unused fields are ignored by other formats."""
    format: str = "png"            # a key of EXPORT_FORMATS
    quality: int = 95              # JPG, WebP
    subsampling: str = "4:4:4"     # JPG chroma subsampling
    lossless: bool = False         # WebP
    png_depth: str = "auto"        # PNG: auto (indexed if <= 256 colors), 8 or 16
    compress_level: int = 6        # PNG 0-9
    dpi: int = 0                   # 0 = none
    upscale: int = 1               # 1-8, nearest neighbour
    transparent: bool = False      # background color becomes transparent (PNG, WebP, TIFF, SVG)
    max_elements: int = 250_000    # SVG: refuse above this unless force

    @classmethod
    def from_dict(cls, d: dict | None) -> "ExportOptions":
        names = {f.name for f in fields(cls)}
        o = cls(**{k: v for k, v in (d or {}).items() if k in names})
        o.format = normalize_format(o.format)
        o.quality = int(max(1, min(100, o.quality)))
        o.subsampling = o.subsampling if o.subsampling in SUBSAMPLING else "4:4:4"
        o.png_depth = str(o.png_depth) if str(o.png_depth) in PNG_DEPTHS else "auto"
        o.compress_level = int(max(0, min(9, o.compress_level)))
        o.dpi = int(max(0, min(10000, o.dpi or 0)))
        o.upscale = int(max(1, min(8, o.upscale)))
        o.max_elements = int(max(1, o.max_elements))
        return o

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def extension(self) -> str:
        return EXPORT_FORMATS[self.format][1]


def normalize_format(fmt: str) -> str:
    f = str(fmt or "").lower().lstrip(".")
    f = {"jpeg": "jpg", "tif": "tiff"}.get(f, f)
    if f not in EXPORT_FORMATS:
        raise ImageSaveError(f"Unsupported output format: {fmt or '(none)'}")
    return f


def format_for_path(path) -> str:
    return normalize_format(Path(path).suffix)


def upscale(img: np.ndarray, k: int) -> np.ndarray:
    """Each pixel becomes a k x k block (nearest neighbour)."""
    k = int(k)
    if k <= 1:
        return img
    return np.ascontiguousarray(np.repeat(np.repeat(img, k, axis=0), k, axis=1))


def count_colors(img: np.ndarray, limit: int = 256) -> int:
    """Distinct colors in `img`, or limit + 1 when there are more than `limit`
    (a strided sample is checked first, so photos return quickly)."""
    arr = np.asarray(img)
    n = arr.shape[2]
    packed = np.zeros(arr.shape[:2], np.uint32)
    for c in range(n):
        packed = (packed << 8) | arr[..., c]
    flat = packed.ravel()
    sample = flat[:: max(1, flat.size // 65536)]
    if len(np.unique(sample)) > limit:
        return limit + 1
    return min(len(np.unique(flat)), limit + 1)


def is_flat(img: np.ndarray, limit: int = 256) -> bool:
    """True when the image has at most `limit` colors (dithers with a palette,
    posterize ...), the kind of result an SVG can describe."""
    return count_colors(img, limit) <= limit


def background_color(img: np.ndarray, settings: dict | None = None) -> str:
    """The color treated as background: the Paper color of the last enabled
    grayscale dither layer when the image contains it, else the most common
    opaque color. Returns "#rrggbb"."""
    rgb = np.asarray(img)[..., :3]
    opaque = rgb if img.shape[2] == 3 else rgb[img[..., 3] > 0]
    opaque = opaque.reshape(-1, 3)
    if settings:
        for node in reversed(settings.get("stack", [])):
            if not node.get("enabled", True):
                continue
            prm = node.get("params", {})
            if prm.get("color_mode") == "grayscale" and "light" in prm:
                h = str(prm["light"]).lstrip("#").lower()
                c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
                if len(opaque) and (opaque == c).all(1).any():
                    return "#" + h
            break
    if not len(opaque):
        return "#ffffff"
    packed = (opaque[:, 0].astype(np.uint32) << 16) | (opaque[:, 1].astype(np.uint32) << 8) \
        | opaque[:, 2]
    vals, counts = np.unique(packed, return_counts=True)
    v = int(vals[np.argmax(counts)])
    return f"#{v:06x}"


def make_transparent(img: np.ndarray, color: str) -> np.ndarray:
    """RGBA copy with every pixel of `color` fully transparent."""
    h = color.lstrip("#")
    c = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.uint8)
    out = np.empty(img.shape[:2] + (4,), np.uint8)
    out[..., :3] = img[..., :3]
    out[..., 3] = img[..., 3] if img.shape[2] == 4 else 255
    out[(img[..., :3] == c).all(-1), 3] = 0
    return out


def export_image(img: np.ndarray, path, options: ExportOptions | dict | None = None,
                 settings: dict | None = None, force: bool = False) -> Path:
    """Write a rendered result with export options. The format comes from
    `options.format` (the file gets that extension if it has another one).
    `settings` (the stack that made `img`) helps find the background color.
    SVG raises SvgError for continuous-tone images, and when it would have more
    than `options.max_elements` elements unless `force`."""
    o = options if isinstance(options, ExportOptions) else ExportOptions.from_dict(options)
    p = Path(path)
    if p.suffix.lower() not in ({".jpg", ".jpeg"} if o.format == "jpg" else
                                {".tif", ".tiff"} if o.format == "tiff" else {o.extension}):
        p = p.with_suffix(o.extension)
    keeps_alpha = EXPORT_FORMATS[o.format][2]
    bg = background_color(img, settings) if (o.transparent and keeps_alpha) else None
    if o.format == "svg":
        from .svg_export import write_svg
        return write_svg(img, p, hide=bg, scale=o.upscale, max_elements=None if force
                         else o.max_elements)
    if bg is not None:
        img = make_transparent(img, bg)
    img = upscale(img, o.upscale)
    return save_image(img, p, o.format, quality=o.quality, lossless=o.lossless,
                      compress_level=o.compress_level, dpi=o.dpi or None,
                      subsampling=o.subsampling, png_depth=o.png_depth)
