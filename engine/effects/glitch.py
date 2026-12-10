"""Digital glitches: JPEG / codec glitch and slice glitch.

JPEG glitch, "Corrupt data" mode: the picture is saved as a low-quality JPEG,
a few seeded bytes inside the compressed image data are changed, and it is
decoded again (with Pillow, which skips bad data quietly). Restart markers
every few block rows ("Damage spread") let the decoder recover, so each bad
byte wrecks a band; with 0 the damage runs on to the end. One bad byte throws the decoder off for the rest of the
picture: colors slide, blocks smear and the image shears. Bytes are only
changed inside the scan data (never markers), and if the decoder still
refuses the file the effect retries with fewer changes, then falls back to
the clean JPEG, so it never fails.

"Block codec" mode: the 8×8 (or 16×16) block look of a heavily compressed
video, made directly by quantising each block's DCT (no file round trip).

Both work on the full-resolution pixel grid (a preview is scaled up for the
codec and back down), so blocks land where they will in the export.
"""
from __future__ import annotations

import io
import math

import cv2
import numpy as np
from PIL import Image

from engine.core import Choice, Float, Int, effect
from engine.dither.common import pct

from ._filters import f32

SOS, EOI = b"\xff\xda", b"\xff\xd9"


def _to_full(img, ctx):
    fh, fw = ctx.full_size if ctx.full_size and ctx.full_size[0] else img.shape[:2]
    if (fh, fw) == img.shape[:2]:
        return img, None
    return f32(cv2.resize(img, (fw, fh), interpolation=cv2.INTER_LINEAR)), img.shape[:2]


def _back(img, size):
    if size is None:
        return f32(img)
    h, w = size
    return f32(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA))


def scan_range(data: bytes) -> tuple[int, int]:
    """(start, end) of the entropy-coded scan data of a baseline JPEG."""
    i = data.find(SOS)
    if i < 0:
        return 0, 0
    length = int.from_bytes(data[i + 2:i + 4], "big")
    start = i + 2 + length
    end = data.rfind(EOI)
    return start, (end if end > start else len(data))


def corrupt(data: bytes, rng: np.random.Generator, count: int) -> bytes:
    """Change `count` bytes of the scan data, never creating or breaking a
    marker (no 0xFF written, no byte after a 0xFF touched)."""
    start, end = scan_range(data)
    if end - start < 4 or count <= 0:
        return data
    buf = bytearray(data)
    # positions as fractions of the scan, so previews hit the same region
    for f in np.sort(rng.random(count)):
        pos = start + 1 + int(f * (end - start - 2))
        if buf[pos] == 0xFF or buf[pos - 1] == 0xFF:
            continue
        buf[pos] = int(rng.integers(0, 255))   # 0-254: never a marker byte
    return bytes(buf)


def _decode(data: bytes, shape) -> np.ndarray | None:
    """Decode with Pillow (it skips over bad data without printing warnings)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = np.asarray(im.convert("RGB"))
    except Exception:          # any decoder complaint: the caller retries
        return None
    return rgb if rgb.shape[:2] == shape else None


def jpeg_glitch(img: np.ndarray, quality: int, count: int, rng, damage_rows: int = 2) -> np.ndarray:
    """Encode, corrupt `count` scan bytes, decode. With `damage_rows` > 0 the
    file gets restart markers every that many rows of 16-px blocks, so each
    bad byte only wrecks a band until the decoder resyncs; 0 lets the damage
    run to the end of the picture."""
    h, w = img.shape[:2]
    u8 = (np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8)
    opts = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    if damage_rows > 0:
        opts += [cv2.IMWRITE_JPEG_RST_INTERVAL, min(65535, -(-w // 16) * int(damage_rows))]
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(u8, cv2.COLOR_RGB2BGR), opts)
    if not ok:
        return img
    clean = enc.tobytes()
    tries = []
    n = count
    while n > 0:
        tries.append(n)
        n //= 2
    for n in tries + [0]:
        dec = _decode(corrupt(clean, rng, n) if n else clean, (h, w))
        if dec is not None:
            return f32(dec.astype(np.float32) / 255.0)
    return img


def _dct_matrix(n: int) -> np.ndarray:
    k = np.arange(n)
    m = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n)) * math.sqrt(2.0 / n)
    m[0] /= math.sqrt(2.0)
    return m.astype(np.float32)


def block_codec(img: np.ndarray, block: int, quality: int, chroma: float) -> np.ndarray:
    """Quantise every block's DCT (luma and chroma), like a starved video codec."""
    h, w = img.shape[:2]
    H, W = -(-h // block) * block, -(-w // block) * block
    ycc = cv2.cvtColor(f32(np.clip(img, 0, 1)), cv2.COLOR_RGB2YCrCb)
    ycc = np.pad(ycc, ((0, H - h), (0, W - w), (0, 0)), mode="edge")
    D = _dct_matrix(block)
    u = np.arange(block, dtype=np.float32)
    ramp = 1.0 + (u[:, None] + u[None, :]) * 0.75 * 8.0 / block
    base = (0.002 + (1.0 - quality / 100.0) ** 2 * 0.5) * block / 8.0
    out = np.empty_like(ycc)
    for c in range(3):
        q = (base * ramp * (1.0 if c == 0 else chroma)).astype(np.float32)
        b = ycc[..., c].reshape(H // block, block, W // block, block).transpose(0, 2, 1, 3)
        coef = D @ b @ D.T
        coef = np.rint(coef / q) * q
        rec = D.T @ coef @ D
        out[..., c] = rec.transpose(0, 2, 1, 3).reshape(H, W)
    return f32(np.clip(cv2.cvtColor(f32(out[:h, :w]), cv2.COLOR_YCrCb2RGB), 0, 1))


@effect(id="glitch.jpeg", label="JPEG Glitch", category="Glitch", order=1,
        summary="Broken compression: smeared blocks and sliding colors", time_budget_s=1.5,
        scale_tolerance=0.15)
class JpegGlitch:
    """Corrupted JPEG data, or the blocky look of an overcompressed video."""

    params = [Choice("mode", ["corrupt", "blocks"], "corrupt", label="Mode",
                     labels={"corrupt": "Corrupt data", "blocks": "Block codec"}),
              Int("quality", 1, 95, 20, label="Quality",
                  help="JPEG quality: lower is blockier."),
              Int("corruptions", 0, 200, 24, label="Corrupted bytes",
                  show_if={"mode": ["corrupt"]},
                  help="How many bytes of the compressed data are changed."),
              Int("damage_rows", 0, 64, 2, label="Damage spread",
                  show_if={"mode": ["corrupt"]},
                  help="How many rows of 16-px blocks one bad byte wrecks before the "
                       "decoder recovers. 0: the damage runs to the end of the picture."),
              Choice("block", ["8", "16"], "8", label="Block size",
                     labels={"8": "8 × 8", "16": "16 × 16"}, show_if={"mode": ["blocks"]}),
              Float("chroma", 1, 8, 3, step=0.5, label="Color loss",
                    show_if={"mode": ["blocks"]},
                    help="How much harder color is compressed than brightness."),
              Int("variation", 0, 9999, 0, label="Variation",
                  help="Pick another random glitch with the same settings.")]

    def apply(self, img, p, ctx):
        full, size = _to_full(img, ctx)
        if p["mode"] == "blocks":
            out = block_codec(full, int(p["block"]), p["quality"], p["chroma"])
        else:
            rng = ctx.rng(f"jpeg|{p['variation']}")
            out = jpeg_glitch(full, p["quality"], p["corruptions"], rng, p["damage_rows"])
        return _back(out, size)


@effect(id="glitch.slice", label="Slice Glitch", category="Glitch", order=2,
        summary="Bands of the picture torn sideways, colors split", time_budget_s=1.0)
class SliceGlitch:
    """Random bands slide sideways (or up and down), wrapping around, with
    their red and blue pulled apart."""

    params = [Choice("direction", ["horizontal", "vertical"], "horizontal", label="Direction",
                     labels={"horizontal": "Horizontal bands", "vertical": "Vertical bands"}),
              Float("min_band", 1, 400, 6, step=1, pixel_unit=True, label="Thinnest band",
                    help="In image pixels."),
              Float("max_band", 1, 800, 60, step=1, pixel_unit=True, label="Thickest band"),
              pct("amount", 40, "Amount", help="Share of bands that are shifted."),
              pct("shift", 20, "Max shift", help="Largest shift, as a share of the width."),
              Float("split", 0, 60, 6, step=0.5, pixel_unit=True, label="Color split",
                    help="Red and blue are pulled this far apart in shifted bands."),
              Int("variation", 0, 9999, 0, label="Variation",
                  help="Pick another random layout with the same settings.")]

    def apply(self, img, p, ctx):
        vertical = p["direction"] == "vertical"
        src = img.transpose(1, 0, 2) if vertical else img
        h, w = src.shape[:2]
        s = ctx.scale if ctx.scale > 0 else 1.0
        full_len = h / s
        lo = max(1.0, min(p["min_band"], p["max_band"]) / s)
        hi = max(lo, max(p["min_band"], p["max_band"]) / s)
        rng = ctx.rng(f"slice|{p['variation']}")
        # band edges in full-resolution pixels, then mapped to working rows
        edges = [0.0]
        while edges[-1] < full_len:
            edges.append(edges[-1] + float(rng.uniform(lo, hi)))
        n = len(edges) - 1
        hit = rng.random(n) < p["amount"] / 100.0
        shifts = rng.uniform(-1, 1, n) * p["shift"] / 100.0
        out = src.copy()
        split = int(round(p["split"]))
        for i in np.flatnonzero(hit):
            a, b = int(round(edges[i] * s)), int(round(edges[i + 1] * s))
            if b <= a:
                continue
            d = int(round(shifts[i] * w))
            band = src[a:b]
            for c, extra in ((0, split), (1, 0), (2, -split)):
                out[a:b, :, c] = np.roll(band[..., c], d + extra, axis=1)
        if vertical:
            out = out.transpose(1, 0, 2)
        return f32(out)
