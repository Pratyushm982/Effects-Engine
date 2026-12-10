import numpy as np
import pytest
from PIL import Image

import engine
from engine.core.contract import sample_image


@pytest.mark.parametrize("ext", ["png", "jpg", "webp", "bmp", "tif"])
def test_save_and_load_roundtrip(tmp_path, ext):
    src = sample_image()
    path = engine.save_image(src, tmp_path / f"a.{ext}", quality=100)
    back = engine.load_image(path)
    assert back.shape == src.shape and back.dtype == np.uint8
    diff = np.abs(back.astype(int) - src.astype(int))
    if ext in ("png", "bmp", "tif"):
        assert diff.max() == 0
    else:
        assert diff.mean() <= 6


def test_alpha_kept_in_png_dropped_in_jpg(tmp_path):
    src = sample_image(alpha=True)
    assert engine.load_image(engine.save_image(src, tmp_path / "a.png")).shape[2] == 4
    assert engine.load_image(engine.save_image(src, tmp_path / "a.jpg")).shape[2] == 3


def test_gray_16bit_palette_and_cmyk_become_rgb(tmp_path):
    Image.fromarray((np.arange(64 * 64).reshape(64, 64) % 256).astype(np.uint8), "L").save(tmp_path / "g.png")
    Image.fromarray((np.arange(64 * 64).reshape(64, 64) * 16).astype(np.uint16)).save(tmp_path / "g16.png")
    Image.new("P", (20, 10), 3).save(tmp_path / "p.png")
    Image.new("CMYK", (20, 10), (0, 255, 0, 0)).save(tmp_path / "c.jpg")
    for name in ("g.png", "g16.png", "p.png", "c.jpg"):
        arr = engine.load_image(tmp_path / name)
        assert arr.ndim == 3 and arr.shape[2] == 3 and arr.dtype == np.uint8, name
    g16 = engine.load_image(tmp_path / "g16.png")
    assert g16.max() > 200  # scaled down from 16 bit, not truncated


def test_exif_orientation_applied(tmp_path):
    im = Image.fromarray(np.zeros((10, 30, 3), np.uint8))
    exif = im.getexif()
    exif[0x0112] = 6  # rotate 90 CW
    im.save(tmp_path / "r.jpg", exif=exif)
    assert engine.load_image(tmp_path / "r.jpg").shape[:2] == (30, 10)


def test_corrupt_and_missing_files_raise_load_error(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"garbage" * 10)
    with pytest.raises(engine.ImageLoadError):
        engine.load_image(bad)
    txt = tmp_path / "notes.jpg"
    txt.write_text("hello")
    with pytest.raises(engine.ImageLoadError):
        engine.load_image(txt)
    with pytest.raises(engine.ImageLoadError):
        engine.load_image(tmp_path / "missing.png")
    good = engine.save_image(sample_image(), tmp_path / "t.png")
    data = good.read_bytes()
    (tmp_path / "trunc.png").write_bytes(data[: len(data) // 2])
    with pytest.raises(engine.ImageLoadError):
        engine.load_image(tmp_path / "trunc.png")


def test_unsupported_save_format(tmp_path):
    with pytest.raises(engine.ImageSaveError):
        engine.save_image(sample_image(), tmp_path / "a.xyz")
    assert not list(tmp_path.glob(".tmp_*"))
