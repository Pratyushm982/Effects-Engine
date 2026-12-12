"""Phase 13: SVG export is pixel-exact (checked with a small rect-fill rasteriser)."""
import re
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.core.contract import sample_image
from engine.io.svg_export import SvgError, SvgPlan, SvgTooComplex, to_svg, write_svg

ROOT = Path(__file__).resolve().parents[1]
_TAG = re.compile(r'<g fill="(#[0-9a-f]{6})">|<rect ([^>]*)/>|</g>')
_ATTR = re.compile(r'([\w-]+)="([^"]*)"')


def rasterise(svg: str) -> np.ndarray:
    """Paint every <rect> in document order (RGBA; unpainted = transparent)."""
    head = dict(_ATTR.findall(svg[: svg.index(">")]))
    w, h = (int(v) for v in head["viewBox"].split()[2:])
    canvas = np.zeros((h, w, 4), np.uint8)
    fill = None
    for m in _TAG.finditer(svg):
        if m.group(1):
            fill = m.group(1)
        elif m.group(2) is not None:
            a = dict(_ATTR.findall(m.group(2)))
            c = a.get("fill", fill)
            x, y = int(a.get("x", 0)), int(a.get("y", 0))
            rgb = [int(c[i:i + 2], 16) for i in (1, 3, 5)]
            canvas[y:y + int(a["height"]), x:x + int(a["width"])] = rgb + [255]
        else:
            fill = None
    return canvas


@pytest.fixture(scope="module")
def dither4():
    """A 4-color 200x200 dither."""
    s = engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json")
    s["stack"][1]["params"]["scale"] = 1
    img = engine.render(sample_image(200, 200), s)
    assert img.shape == (200, 200, 3) and engine.count_colors(img) == 4
    return img


def test_svg_matches_png_exactly(dither4, tmp_path):
    png = engine.export_image(dither4, tmp_path / "d.png", {"format": "png"})
    svg = engine.export_image(dither4, tmp_path / "d.svg", {"format": "svg"})
    text = svg.read_text(encoding="utf-8")
    back = rasterise(text)
    assert (back[..., 3] == 255).all()
    assert np.array_equal(back[..., :3], engine.load_image(png))
    assert text.count("<g fill=") == 3            # 3 groups + 1 background rect
    assert 'shape-rendering="crispEdges"' in text


def test_runs_merge_rows_and_columns():
    img = np.zeros((40, 50, 3), np.uint8)
    img[5:25, 10:30] = (255, 0, 0)                 # one block -> one rect
    img[30:32, :] = (0, 255, 0)                    # a full-width band -> one rect
    plan = SvgPlan(img)
    assert plan.count == 3                          # background + 2 rects
    assert np.array_equal(rasterise(plan.svg())[..., :3], img)


def test_hide_background_makes_it_transparent(dither4):
    plan = SvgPlan(dither4)
    bg = plan.colors[plan.background]
    back = rasterise(to_svg(dither4, hide=bg))
    is_bg = (dither4 == [int(bg[i:i + 2], 16) for i in (1, 3, 5)]).all(-1)
    assert (back[..., 3][is_bg] == 0).all() and (back[..., 3][~is_bg] == 255).all()
    assert np.array_equal(back[..., :3][~is_bg], dither4[~is_bg])
    assert engine.background_color(dither4) == bg


def test_transparent_pixels_left_out():
    img = np.zeros((10, 12, 4), np.uint8)
    img[..., :3] = (10, 20, 30)
    img[..., 3] = 255
    img[2:5, 3:9, 3] = 0
    img[6:, 6:, :3] = (200, 100, 0)
    back = rasterise(to_svg(img))
    assert np.array_equal(back[..., 3] == 0, img[..., 3] == 0)
    vis = img[..., 3] > 0
    assert np.array_equal(back[..., :3][vis], img[..., :3][vis])


def test_scale_sets_display_size(dither4):
    head = to_svg(dither4, scale=3).split(">", 1)[0]
    assert 'width="600"' in head and 'height="600"' in head and 'viewBox="0 0 200 200"' in head


def test_continuous_tone_refused(tmp_path):
    with pytest.raises(SvgError):
        write_svg(sample_image(80, 80), tmp_path / "p.svg")
    assert not (tmp_path / "p.svg").exists()


def test_element_limit(dither4, tmp_path):
    n = engine.svg_element_count(dither4)
    assert n > 100
    with pytest.raises(SvgTooComplex) as e:
        write_svg(dither4, tmp_path / "d.svg", max_elements=100)
    assert e.value.count == n and not (tmp_path / "d.svg").exists()
    assert write_svg(dither4, tmp_path / "d.svg", max_elements=n).exists()


def test_upscale_and_transparent_through_export(dither4, tmp_path):
    p = engine.export_image(dither4, tmp_path / "t.svg",
                            {"format": "svg", "transparent": True, "upscale": 2})
    text = p.read_text(encoding="utf-8")
    assert 'width="400"' in text
    assert (rasterise(text)[..., 3] == 0).any()


def test_full_size_speed(tmp_path):
    import time
    img = engine.render(engine.load_image(ROOT / "tests" / "data" / "sample.jpg"),
                        engine.load_settings(ROOT / "tests" / "data" / "p3_palette4.json"))
    SvgPlan(img[:50, :50])                          # compile
    t = time.perf_counter()
    p = write_svg(img, tmp_path / "big.svg")
    assert time.perf_counter() - t < 3.0
    assert p.stat().st_size > 0
