"""Phase 13: export formats and options (engine), and the export UI."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from PIL import Image  # noqa: E402

import engine  # noqa: E402
from engine.core.contract import sample_image  # noqa: E402
from engine.io.image_io import (ExportOptions, ImageSaveError, format_for_path,  # noqa: E402
                                make_transparent, normalize_format)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def flat():
    """A 4-color dither of the sample image (flat colors)."""
    s = engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json")
    return engine.render(sample_image(120, 160), s), s


@pytest.fixture(scope="module")
def photo():
    return sample_image(90, 70)


@pytest.mark.parametrize("fmt", ["png", "bmp", "tiff"])
def test_lossless_formats_exact(tmp_path, photo, fmt):
    p = engine.export_image(photo, tmp_path / "x", {"format": fmt})
    assert p.suffix == ExportOptions(format=fmt).extension
    assert np.array_equal(engine.load_image(p), photo)


def test_webp_lossless_and_lossy(tmp_path, photo):
    p = engine.export_image(photo, tmp_path / "x.webp", {"format": "webp", "lossless": True})
    assert np.array_equal(engine.load_image(p), photo)
    q = engine.export_image(photo, tmp_path / "y.webp", {"format": "webp", "quality": 40})
    back = engine.load_image(q)
    assert back.shape == photo.shape and not np.array_equal(back, photo)
    assert np.abs(back.astype(int) - photo).mean() < 12


def test_jpg_quality_and_subsampling(tmp_path, photo):
    big = np.repeat(np.repeat(photo, 4, 0), 4, 1)
    sizes = {}
    for q in (30, 95):
        sizes[q] = engine.export_image(big, tmp_path / f"q{q}.jpg",
                                       {"format": "jpg", "quality": q}).stat().st_size
    assert sizes[30] < sizes[95]
    for sub, code in (("4:4:4", 0), ("4:2:0", 2)):
        p = engine.export_image(big, tmp_path / f"s{code}.jpg",
                                {"format": "jpg", "subsampling": sub})
        from PIL import JpegImagePlugin
        assert JpegImagePlugin.get_sampling(Image.open(p)) == code


def test_png_depths(tmp_path, flat, photo):
    img, _ = flat
    p = engine.export_image(img, tmp_path / "auto.png", {"png_depth": "auto"})
    with Image.open(p) as im:
        assert im.mode == "P"                       # 4 colors -> indexed, 2 bits
    assert np.array_equal(engine.load_image(p), img)
    p8 = engine.export_image(img, tmp_path / "rgb.png", {"png_depth": "8"})
    with Image.open(p8) as im:
        assert im.mode == "RGB"
    assert p.stat().st_size < p8.stat().st_size
    pa = engine.export_image(photo, tmp_path / "photo.png", {"png_depth": "auto"})
    with Image.open(pa) as im:
        assert im.mode == "RGB"                     # too many colors: stays 8-bit RGB
    p16 = engine.export_image(photo, tmp_path / "16.png", {"png_depth": "16"})
    import cv2
    raw = cv2.imread(str(p16), cv2.IMREAD_UNCHANGED)
    assert raw.dtype == np.uint16
    assert np.array_equal(engine.load_image(p16), photo)


def test_dpi_metadata(tmp_path, photo):
    for fmt in ("png", "jpg", "tiff", "bmp"):
        p = engine.export_image(photo, tmp_path / f"d.{fmt}", {"format": fmt, "dpi": 300})
        with Image.open(p) as im:
            assert round(im.info["dpi"][0]) == 300, fmt
    p = engine.export_image(photo, tmp_path / "d16.png", {"png_depth": "16", "dpi": 150})
    with Image.open(p) as im:
        assert round(im.info["dpi"][0]) == 150


@pytest.mark.parametrize("k", [1, 2, 3, 8])
def test_upscale_nearest(tmp_path, photo, k):
    p = engine.export_image(photo, tmp_path / "u.png", {"upscale": k})
    back = engine.load_image(p)
    assert back.shape == (photo.shape[0] * k, photo.shape[1] * k, 3)
    assert np.array_equal(back[::k, ::k], photo)
    assert np.array_equal(back[k - 1::k, k - 1::k], photo)


def test_transparent_background(tmp_path):
    s = {"stack": [engine.make_node("dither.floyd_steinberg",
                                    params={"dark": "#102030", "light": "#f0e0d0"})]}
    img = engine.render(sample_image(64, 64), s)
    assert engine.background_color(img, s) == "#f0e0d0"       # the mono dither's Paper
    p = engine.export_image(img, tmp_path / "t.png", {"transparent": True}, s)
    back = engine.load_image(p)
    assert back.shape[2] == 4
    paper = (img == [0xf0, 0xe0, 0xd0]).all(-1)
    assert (back[..., 3][paper] == 0).all() and (back[..., 3][~paper] == 255).all()
    assert np.array_equal(back[..., :3][~paper], img[~paper])
    # JPG has no alpha: the option is ignored
    j = engine.export_image(img, tmp_path / "t.jpg", {"format": "jpg", "transparent": True}, s)
    assert engine.load_image(j).shape[2] == 3
    # WebP and TIFF keep it
    for fmt in ("webp", "tiff"):
        q = engine.export_image(img, tmp_path / f"t.{fmt}",
                                {"format": fmt, "transparent": True, "lossless": True}, s)
        assert (engine.load_image(q)[..., 3][paper] == 0).all()


def test_background_without_settings_is_most_common(flat):
    img, _ = flat
    rgb = img.reshape(-1, 3)
    vals, counts = np.unique(rgb, axis=0, return_counts=True)
    want = "#%02x%02x%02x" % tuple(vals[np.argmax(counts)])
    assert engine.background_color(img) == want
    rgba = make_transparent(img, want)
    assert rgba.shape[2] == 4 and engine.background_color(rgba) != want


def test_count_colors_and_flat(flat, photo):
    img, _ = flat
    assert engine.count_colors(img) == 4 and engine.is_flat(img)
    assert engine.count_colors(photo, 256) == 257 and not engine.is_flat(photo)


def test_formats_and_options():
    assert list(engine.EXPORT_FORMATS) == ["png", "jpg", "webp", "bmp", "tiff", "svg"]
    assert normalize_format(".JPEG") == "jpg" and format_for_path("a/b.tif") == "tiff"
    with pytest.raises(ImageSaveError):
        normalize_format("gif")
    o = ExportOptions.from_dict({"quality": 500, "upscale": 20, "png_depth": "4",
                                 "subsampling": "x", "dpi": -5, "unknown": 1})
    assert (o.quality, o.upscale, o.png_depth, o.subsampling, o.dpi) == (100, 8, "auto",
                                                                          "4:4:4", 0)
    assert ExportOptions.from_dict(o.to_dict()) == o


def test_extension_fixed_to_format(tmp_path, photo):
    assert engine.export_image(photo, tmp_path / "a.png", {"format": "jpg"}).suffix == ".jpg"
    assert engine.export_image(photo, tmp_path / "b.jpeg", {"format": "jpg"}).suffix == ".jpeg"
    assert engine.export_image(photo, tmp_path / "c.tiff", {"format": "tiff"}).suffix == ".tiff"


def test_cli_render_options(tmp_path):
    from engine.cli import main
    out = tmp_path / "r.png"
    assert main(["render", str(ROOT / "tests" / "data" / "sample.jpg"), "--settings",
                 str(ROOT / "tests" / "data" / "p3_palette4.json"), "--out", str(out),
                 "--scale", "0.2", "--upscale", "2", "--dpi", "72", "--transparent"]) == 0
    back = engine.load_image(out)
    assert back.shape[2] == 4 and back.shape[0] % 2 == 0
    # a full-color result (more than 256 colors) can't be an SVG
    noisy = tmp_path / "noisy.png"
    engine.save_image(np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8), noisy)
    assert main(["render", str(noisy), "--preset", "light-dreamy-bloom",
                 "--out", str(tmp_path / "x.svg")]) == 2


# -- UI ------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from ui.app import create_app
    return create_app()


@pytest.fixture
def window(app):
    from ui.main_window import MainWindow
    w = MainWindow(headless=True)
    w.show()
    w.set_source(sample_image(96, 128), "small")
    yield w
    w.close()
    app.processEvents()


def test_top_bar_lists_every_format(window):
    bb = window.top_bar
    assert [bb.format.itemData(i) for i in range(bb.format.count())] == \
        list(engine.EXPORT_FORMATS)


def test_svg_only_for_flat_results(window):
    svg = window.top_bar.format.model().item(window.top_bar.format.findData("svg"))
    window.wait_for_preview(60)
    assert not svg.isEnabled()                       # a photo
    window.model.set_settings(engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json"))
    window.wait_for_preview(60)
    assert svg.isEnabled()


def test_export_every_format_from_ui(window, tmp_path):
    window.model.set_settings(engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json"))
    expected = engine.render(window.source, window.model.snapshot())
    for fmt in engine.EXPORT_FORMATS:
        assert window.export(tmp_path / f"e.{fmt}", fmt, wait=True)
        assert window.last_export == str(tmp_path / f"e.{fmt}")
        if fmt in ("png", "bmp", "tiff"):
            assert np.array_equal(engine.load_image(window.last_export), expected)


def test_export_options_dialog(window, tmp_path):
    dlg = window.show_export_options(show=False)
    dlg.format.setCurrentIndex(dlg.format.findData("jpg"))
    vis = {w: dlg.form.isRowVisible(w) for w in (dlg.quality, dlg.subsampling, dlg.png_depth,
                                                  dlg.transparent, dlg.max_elements)}
    assert vis == {dlg.quality: True, dlg.subsampling: True, dlg.png_depth: False,
                   dlg.transparent: False, dlg.max_elements: False}
    dlg.format.setCurrentIndex(dlg.format.findData("png"))
    dlg.upscale.setValue(3)
    dlg.png_depth.setCurrentIndex(dlg.png_depth.findData("16"))
    window.apply_export_options(dlg.options())
    assert window.top_bar.export_format() == "png"
    assert window.export(tmp_path / "o.png", wait=True)
    back = engine.load_image(tmp_path / "o.png")
    assert back.shape[:2] == (96 * 3, 128 * 3)


def test_svg_limit_reported(window, tmp_path):
    window.model.set_settings(engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json"))
    opts = engine.ExportOptions(format="svg", max_elements=10)
    window.last_error = None
    window.export(tmp_path / "big.svg", "svg", wait=True, options=opts)
    assert "elements" in (window.last_error or "") and not (tmp_path / "big.svg").exists()
    window.export(tmp_path / "big.svg", "svg", wait=True, options=opts, force=True)
    assert (tmp_path / "big.svg").exists()


def test_copy_result_to_clipboard(window, app):
    from PySide6.QtWidgets import QApplication
    from ui.canvas import from_qimage
    window.model.add_layer("dither.bayer")
    assert window.copy_result(wait=True)
    expected = engine.render(window.source, window.model.snapshot())
    assert np.array_equal(from_qimage(QApplication.clipboard().image()), expected)
    assert np.array_equal(window.last_copy, expected)
