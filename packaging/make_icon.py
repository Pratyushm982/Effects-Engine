"""Draw our own E² app mark (no font: plain shapes) and save it as
ui/resources/e2.ico (16-256 px) and ui/resources/e2.png (256 px).

    .\\.venv\\Scripts\\python packaging\\make_icon.py
"""
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "ui" / "resources"
BG = (26, 27, 32, 255)          # the app's window color
ACCENT = (255, 122, 69, 255)    # the app's accent
INK = (242, 242, 245, 255)


def draw_mark(size: int = 1024) -> Image.Image:
    s = size / 256.0
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([8 * s, 8 * s, 248 * s, 248 * s], radius=52 * s, fill=BG,
                        outline=ACCENT, width=round(10 * s))
    # "E": a spine and three arms
    x0, y0, y1, t = 54 * s, 62 * s, 194 * s, 28 * s
    d.rectangle([x0, y0, x0 + t, y1], fill=INK)
    d.rectangle([x0, y0, x0 + 104 * s, y0 + t], fill=INK)
    d.rectangle([x0, (y0 + y1) / 2 - t / 2, x0 + 86 * s, (y0 + y1) / 2 + t / 2], fill=INK)
    d.rectangle([x0, y1 - t, x0 + 104 * s, y1], fill=INK)
    # superscript "2": an upper arc, a diagonal and a base bar
    w = round(16 * s)
    cx, cy, r = 186 * s, 82 * s, 24 * s
    d.arc([cx - r, cy - r, cx + r, cy + r], start=180, end=30, fill=ACCENT, width=w)
    m = r - w / 2                   # Pillow draws the arc's width inside its box
    jx, jy = cx + m * 0.866, cy + m * 0.5
    d.line([(jx, jy), (cx - r + w / 2, 136 * s)], fill=ACCENT, width=w)
    d.ellipse([jx - w / 2, jy - w / 2, jx + w / 2, jy + w / 2], fill=ACCENT)
    d.rectangle([cx - r - 6 * s, 132 * s, cx + r + 6 * s, 132 * s + w], fill=ACCENT)
    return img


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    big = draw_mark()
    big.resize((256, 256), Image.LANCZOS).save(OUT / "e2.png")
    big.save(OUT / "e2.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64),
                                    (128, 128), (256, 256)])
    print(f"wrote {OUT / 'e2.ico'} and {OUT / 'e2.png'}")


if __name__ == "__main__":
    main()
