"""Draw the E² app mark and save it as ui/resources/e2.ico (16-256 px) and
ui/resources/e2.png (256 px).

The mark: the project owner's E (packaging/e2_letter.png, a white-on-black shape mask) in dark ink,
slightly see-through with soft edges, on a lime squircle tile with a smooth top-to-bottom
gradient, a brighter rim and a fine grain.

    .\\.venv\\Scripts\\python packaging\\make_icon.py
"""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[0] / "ui" / "resources"
LETTER = HERE / "e2_letter.png"

TOP, BOTTOM, RIM, INK = "#e8ff3c", "#c2f224", "#f4ff7a", "#0c0c10"


def _rgb(h: str) -> np.ndarray:
    return np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32)


def _mix(img: np.ndarray, col: str, w: np.ndarray) -> np.ndarray:
    return img * (1 - w[..., None]) + _rgb(col) * w[..., None]


def draw_mark(size: int = 1024) -> Image.Image:
    ts = round(size * 0.94)                       # the tile, with a small transparent margin
    y, x = np.mgrid[0:ts, 0:ts].astype(np.float32) / ts
    u, v = np.abs((x + .5 / ts) * 2 - 1), np.abs((y + .5 / ts) * 2 - 1)
    dist = (u ** 5 + v ** 5) ** (1 / 5)
    shape = np.clip((1 - dist) * ts / 2 + .5, 0, 1)

    img = _rgb(TOP) * (1 - y[..., None]) + _rgb(BOTTOM) * y[..., None]
    img = _mix(img, RIM, np.clip((dist - .62) / .38, 0, 1) ** 2.2 * .5)
    noise = np.random.default_rng(1).normal(0, 7, (ts, ts)).astype(np.float32)
    img = np.clip(img + (noise * .7 + cv2.GaussianBlur(noise, (0, 0), .7) * .9)[..., None], 0, 255)

    letter = cv2.imread(str(LETTER), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    lh = round(ts * 450 / 780)                    # letter height: 58% of the tile
    letter = cv2.resize(letter, (round(letter.shape[1] * lh / letter.shape[0]), lh),
                        interpolation=cv2.INTER_AREA)
    m = np.zeros((ts, ts), np.float32)
    oy, ox = (ts - lh) // 2, (ts - letter.shape[1]) // 2
    m[oy:oy + lh, ox:ox + letter.shape[1]] = letter
    soft = cv2.GaussianBlur(m, (0, 0), 6 * ts / 780)
    img = _mix(img, INK, np.clip(m * .6 + soft * .4, 0, 1) * .82)

    rgba = np.zeros((size, size, 4), np.uint8)
    o = (size - ts) // 2
    rgba[o:o + ts, o:o + ts, :3] = img.astype(np.uint8)
    rgba[o:o + ts, o:o + ts, 3] = (shape * 255).astype(np.uint8)
    return Image.fromarray(rgba, "RGBA")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw_mark()
    big.resize((256, 256), Image.LANCZOS).save(OUT / "e2.png")
    big.save(OUT / "e2.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                    (128, 128), (256, 256)])
    print(f"wrote {OUT / 'e2.ico'} and {OUT / 'e2.png'}")


if __name__ == "__main__":
    main()
