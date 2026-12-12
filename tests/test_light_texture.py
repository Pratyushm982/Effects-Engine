"""Phase 10: Glow, Blur, Sharpen, Grain, Pixelate, Bevel / Emboss, Edge
Detect and Vignette."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.core.contract import sample_image
from engine.core.registry import get_effect

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).parent / "data"


def settings(effect, seed=1, **params):
    return {"schema": 1, "seed": seed, "stack": [{"effect": effect, "params": params}]}


def render(img, effect, **params):
    return engine.render(img, settings(effect, **params))[..., :3].astype(np.int32)


def gray_img(v, h=96, w=96):
    return np.full((h, w, 3), v, np.uint8)


# -- zero strength is the identity --------------------------------------------------------
ZERO = [
    ("light.glow", {"intensity": 0}), ("light.glow", {"intensity": 0, "rays": 80}),
    ("light.glow", {"intensity": 0, "mode": "classic"}),
    ("light.vignette", {"amount": 0}),
    ("light.bevel", {"strength": 0}), ("light.bevel", {"strength": 0, "type": "emboss"}),
    ("texture.sharpen", {"amount": 0}),
    ("texture.pixelate", {"size": 1}), ("texture.pixelate", {"strength": 0}),
    ("texture.edge", {"strength": 0}),
] + [("texture.blur", {"radius": 0, "mode": m}) for m in
     ("gaussian", "box", "motion", "radial", "edge")] \
  + [("texture.grain", {"strength": 0, "mode": m}) for m in
     ("film", "gaussian", "color", "salt", "pepper", "salt_pepper", "lines")]


@pytest.mark.parametrize("effect,params", ZERO)
def test_zero_strength_is_the_identity(effect, params):
    img = sample_image()
    assert np.abs(render(img, effect, **params) - img).max() <= 1


def test_every_light_and_texture_effect_has_a_zero_case():
    ids = {e for e, _ in ZERO}
    assert ids == {"light.glow", "light.vignette", "light.bevel", "texture.blur",
                   "texture.sharpen", "texture.grain", "texture.pixelate", "texture.edge"}


# -- Glow ---------------------------------------------------------------------------------
@pytest.mark.parametrize("params", [{}, {"mode": "classic"}, {"mode": "edges"},
                                    {"rays": 100, "blend": "add", "intensity": 5},
                                    {"tint": "color", "threshold": 0}, {"glow_only": True}])
def test_glow_on_black_is_black(params):
    assert render(gray_img(0), "light.glow", **params).max() == 0


def _line():
    img = np.zeros((120, 120, 3), np.uint8)
    img[58:62, :] = 255
    return img


def test_glow_lights_up_the_dark_around_bright_lines():
    out = render(_line(), "light.glow", radius=20)
    assert out[50, 60].mean() > 20 and out[30, 60].mean() > 2
    assert out[50, 60].mean() > out[30, 60].mean()          # fades with distance
    assert (out >= _line()).all()                            # glow only adds light


def test_glow_spread_widens_the_halo():
    tight = render(_line(), "light.glow", radius=20, spread=0)
    wide = render(_line(), "light.glow", radius=20, spread=100)
    assert wide[20, 60].mean() > tight[20, 60].mean()


def test_glow_threshold_skips_dim_parts():
    img = np.zeros((96, 96, 3), np.uint8)
    img[:, :48] = 100                    # dim
    img[44:52, 60:70] = 255              # bright
    out = render(img, "light.glow", threshold=60, softness=5, radius=8)
    assert out[10, 10].mean() == pytest.approx(100, abs=1)
    assert out[48, 80].mean() > 0


def test_glow_one_color_tint():
    out = render(_line(), "light.glow", tint="color", color="#0040ff", radius=20)
    halo = out[45, 60]
    assert halo[2] > halo[1] > halo[0]


def test_glow_rays_streak_outward_from_the_point():
    img = np.zeros((200, 200, 3), np.uint8)
    img[95:105, 95:105] = 255
    plain = render(img, "light.glow", radius=4, spread=0)
    rays = render(img, "light.glow", radius=4, spread=0, rays=100, ray_length=60,
                  center_x=25, center_y=50)
    # rays run away from the point (to the right of the square), not toward it
    assert rays[100, 150].mean() > plain[100, 150].mean() + 5
    assert rays[100, 150].mean() > rays[100, 60].mean()


def test_glow_only_returns_just_the_light():
    out = render(_line(), "light.glow", glow_only=True, radius=10)
    full = render(_line(), "light.glow", radius=10)
    assert out[30, 60].mean() <= full[30, 60].mean()
    assert out[0, 0].mean() < 5


# -- Blur and Sharpen ---------------------------------------------------------------------
def test_gaussian_and_box_blur_smooth():
    img = sample_image()
    for mode in ("gaussian", "box"):
        out = render(img, "texture.blur", mode=mode, radius=6)
        assert np.abs(np.diff(out, axis=1)).mean() < 0.6 * np.abs(np.diff(img.astype(int), axis=1)).mean()


def test_motion_blur_follows_the_angle():
    img = np.zeros((101, 101, 3), np.uint8)
    img[50, 50] = 255
    h = render(img, "texture.blur", mode="motion", radius=10, angle=0)
    v = render(img, "texture.blur", mode="motion", radius=10, angle=90)
    assert h[50, 42:59, 0].min() > 0 and h[40, 50, 0] == 0
    assert v[42:59, 50, 0].min() > 0 and v[50, 40, 0] == 0


def test_radial_blur_is_sharp_at_the_centre():
    img = sample_image(200, 200)
    out = render(img, "texture.blur", mode="radial", radius=20)
    d = np.abs(out - img).mean(-1)
    assert d[95:105, 95:105].mean() < d[:20, :20].mean()


def test_edge_preserving_blur_keeps_edges_and_smooths_noise():
    rng = np.random.default_rng(0)
    img = np.zeros((96, 96, 3), np.float32)
    img[:, 48:] = 200
    img = np.clip(img + rng.normal(0, 8, img.shape), 0, 255).astype(np.uint8)
    out = render(img, "texture.blur", mode="edge", radius=4, edges=70)
    assert out[:, 52:90].std() < 0.5 * img[:, 52:90].std()        # noise smoothed
    assert out[:, 44].mean() < 40 and out[:, 52].mean() > 160       # edge kept


def test_sharpen_raises_edge_contrast():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = 80
    img[:, 32:] = 170
    out = render(img, "texture.sharpen", amount=150, radius=2)
    assert out[:, 31].mean() < 80 and out[:, 32].mean() > 170


def test_sharpen_threshold_leaves_small_differences():
    rng = np.random.default_rng(0)
    img = np.clip(128 + rng.normal(0, 2, (64, 64, 3)), 0, 255).astype(np.uint8)
    out = render(img, "texture.sharpen", amount=300, threshold=20)
    assert np.abs(out - img).max() <= 1


# -- Grain --------------------------------------------------------------------------------
def test_grain_is_seeded_and_variation_rerolls():
    img = gray_img(128)
    a = engine.render(img, settings("texture.grain", seed=2))
    b = engine.render(img, settings("texture.grain", seed=2))
    c = engine.render(img, settings("texture.grain", seed=2, variation=5))
    assert (a == b).all() and (a != c).any()


def test_gaussian_grain_keeps_the_mean():
    out = render(gray_img(128, 200, 200), "texture.grain", mode="gaussian", strength=60)
    assert abs(out.mean() - 128) < 2 and out.std() > 5


def test_film_grain_is_strongest_in_the_midtones():
    mid = render(gray_img(128), "texture.grain", strength=60).std()
    dark = render(gray_img(15), "texture.grain", strength=60).std()
    assert mid > 1.5 * dark


def test_color_grain_differs_per_channel():
    out = render(gray_img(128), "texture.grain", mode="color", strength=60)
    assert (out[..., 0] != out[..., 1]).mean() > 0.5


def test_grain_size_is_in_image_pixels():
    """Bigger grains: neighbouring pixels are more alike."""
    def corr(size):
        g = render(gray_img(128, 200, 200), "texture.grain", mode="gaussian",
                   strength=60, size=size)[..., 0].astype(float) - 128
        return (g[:, :-2] * g[:, 2:]).mean() / (g * g).mean()
    assert corr(6) > 0.6 > corr(1)


def test_salt_whitens_and_pepper_darkens():
    salt = render(gray_img(128), "texture.grain", mode="salt", strength=100, density=50)
    pep = render(gray_img(128), "texture.grain", mode="pepper", strength=100, density=50)
    assert salt.min() == 128 and salt.max() == 255
    assert pep.max() == 128 and pep.min() == 0


def test_scratches_are_streaks_along_the_angle():
    out = render(gray_img(128, 160, 160), "texture.grain", mode="lines", strength=100,
                 density=30, length=40, angle=0)[..., 0].astype(float) - 128
    along = np.abs(np.diff(out, axis=1)).mean()
    across = np.abs(np.diff(out, axis=0)).mean()
    assert across > 2 * along


# -- Pixelate -----------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["average", "median", "center"])
def test_pixelate_blocks_are_flat(mode):
    out = render(sample_image(128, 192), "texture.pixelate", mode=mode, size=16)
    blocks = out.reshape(8, 16, 12, 16, 3)
    assert (blocks == blocks[:, :1, :, :1]).all()


def test_adaptive_pixelate_uses_small_blocks_on_detail():
    img = np.full((128, 128, 3), 90, np.uint8)
    img[:, 64:] = np.random.default_rng(0).integers(0, 255, (128, 64, 3))
    out = render(img, "texture.pixelate", mode="adaptive", size=32, detail=60)
    flat, busy = out[:, :64], out[:, 64:]
    assert len(np.unique(flat.reshape(-1, 3), axis=0)) == 1
    assert len(np.unique(busy.reshape(-1, 3), axis=0)) > 8


def test_pixelate_strength_mixes():
    img = sample_image()
    full = render(img, "texture.pixelate", size=16)
    half = render(img, "texture.pixelate", size=16, strength=50)
    assert np.abs(half - (img + full) / 2).max() <= 1


# -- Bevel / Emboss -------------------------------------------------------------------------
def test_bevel_leaves_flat_areas_alone():
    assert np.abs(render(gray_img(120), "light.bevel", strength=200) - 120).max() <= 1


def test_emboss_of_a_flat_picture_is_mid_gray():
    out = render(gray_img(200), "light.bevel", type="emboss")
    assert np.abs(out - 128).max() <= 1


def test_bevel_lights_the_side_facing_the_light():
    img = np.zeros((96, 96, 3), np.uint8)
    img[32:64, 32:64] = 128
    left = render(img, "light.bevel", light_angle=180, softness=2)     # light from the left
    assert left[48, 32].mean() > 128 > left[48, 63].mean()
    right = render(img, "light.bevel", light_angle=0, softness=2)
    assert right[48, 63].mean() > 128 > right[48, 32].mean()


# -- Edge detect --------------------------------------------------------------------------
def test_edge_detect_finds_the_step():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = 255
    for op in ("sobel", "scharr", "laplacian"):
        out = render(img, "texture.edge", operator=op)
        assert out[:, 31:33].max() == 255 and out[:, :20].max() == 0, op
    dark = render(img, "texture.edge", style="dark")
    assert dark[:, :20].min() == 255 and dark[:, 31:33].min() == 0


def test_colored_edges_take_the_picture_color():
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, 32:] = (255, 40, 0)
    out = render(img, "texture.edge", style="color", cutoff=5)
    assert out[:, 32, 0].max() == 255 and out[:, 32, 2].max() == 0


# -- Vignette -----------------------------------------------------------------------------
def test_vignette_darkens_the_corners_only():
    out = render(gray_img(200, 120, 160), "light.vignette", amount=80)
    assert out[60, 80].mean() == 200 and out[0, 0].mean() < 120


def test_negative_vignette_lightens_and_color_vignette_tints():
    light = render(gray_img(100, 120, 160), "light.vignette", amount=-80)
    assert light[0, 0].mean() > 160
    red = render(gray_img(100, 120, 160), "light.vignette", amount=100, color="#ff0000")
    assert red[0, 0, 0] > 200 and red[0, 0, 1] < 30


# -- the looks ------------------------------------------------------------------------------
def _time_stack(name):
    s = json.loads((DATA / name).read_text())
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    engine.render(img, s)                          # warm-up (JIT, lookup tables)
    t0 = time.perf_counter()
    out = engine.render(img, s)
    return out[..., :3].astype(np.int32), time.perf_counter() - t0


def test_p10_neon_stack():
    """images (1).jpg: neon ridgelines in warm and cool colors, glowing on black."""
    out, dt = _time_stack("p10_neon.json")
    assert dt < 3.0, f"{dt:.2f} s"
    r, g, b = out[..., 0], out[..., 1], out[..., 2]
    bright = out.max(-1) > 150
    assert (r > b + 60)[bright].mean() > 0.2       # orange / red lines
    assert (b > r)[bright].mean() > 0.02           # blue highlights
    assert (out.max(-1) < 70).mean() > 0.4         # mostly dark ground


def test_p10_led_stack():
    """images (3).jpg: blue LED dots with bloom and light rays."""
    out, dt = _time_stack("p10_led.json")
    assert dt < 3.0, f"{dt:.2f} s"
    lit = out.max(-1) > 60
    assert (out[..., 2] >= out[..., 0])[lit].mean() > 0.95   # blue everywhere
    assert lit.mean() > 0.1


def test_categories():
    cats = {i: get_effect(i).category for i in
            ("light.glow", "light.bevel", "light.vignette", "texture.blur", "texture.sharpen",
             "texture.grain", "texture.pixelate", "texture.edge")}
    assert {c for i, c in cats.items() if i.startswith("light.")} == {"Light"}
    assert {c for i, c in cats.items() if i.startswith("texture.")} == {"Texture"}
