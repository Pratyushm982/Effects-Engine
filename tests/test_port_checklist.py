"""Phase 14 port checklist: every legacy effect (the old `app/` + `effects/`
registry) and every legacy Dither+ style maps to an engine effect (with the
setting that gives its look), or is dropped with a reason (PLAN.md §5.5, §5.6).

The legacy code is deleted in Phase 14; the two name lists below were read from
it (`app.stack.EFFECT_REGISTRY`, `effects.dither_registry.get_style_keys()`)
before the deletion, so this check still runs without it.
"""
import pytest

import engine
from engine.core.registry import get_effect

LEGACY_EFFECTS = ["ASCII+", "Bevel+", "Black Point+", "Blur+", "Dither+", "Edge+", "Gamma+",
                  "Glow+", "Gradient Map+", "Noise+", "Pixelate+", "Solid Palette Map+",
                  "Threshold+", "White Point+"]
LEGACY_STYLES = ["floyd", "atkinson", "stucki", "two_row_sierra", "stevenson_arce",
                 "ostromoukhov", "bayer_2", "bayer_4", "bayer_8", "random_ordered", "bayer_void",
                 "bit_tone", "checkers_s", "checkers_m", "checkers_l", "gridlock", "diamonds",
                 "stippling", "crosshatch", "diagonal", "wave_x", "wave_y", "glitch_block",
                 "threshold_noise", "artifact_modulation", "atkinson_vhs", "glitch",
                 "smooth_diffuse", "stucki_lines", "contrast_aware_x", "contrast_aware_y",
                 "radial_burst", "noise", "threshold", "sine_wave_mod", "displace_contour",
                 "topography", "ordered_modulation", "atkinson_line_modulation"]

# legacy name -> (effect id, params giving the look) or (None, reason it was dropped)
EFFECT_MAP = {
    "ASCII+": ("dither.ascii", {}),
    "Bevel+": ("light.bevel", {}),
    "Black Point+": ("tone.adjust", {"black_point": 0.1}),
    "Blur+": ("texture.blur", {}),
    "Dither+": ("dither.floyd_steinberg", {}),     # the styles are mapped one by one below
    "Edge+": ("texture.edge", {}),
    "Gamma+": ("tone.adjust", {"gamma": 1.4}),
    "Glow+": ("light.glow", {}),
    "Gradient Map+": ("color.gradient_map", {}),
    "Noise+": ("texture.grain", {"mode": "gaussian"}),
    "Pixelate+": ("texture.pixelate", {}),
    "Solid Palette Map+": ("color.palette_map", {"order": "brightness"}),
    "Threshold+": ("dither.threshold", {}),
    "White Point+": ("tone.adjust", {"white_point": 0.9}),
}
STYLE_MAP = {
    "floyd": ("dither.floyd_steinberg", {}),
    "atkinson": ("dither.atkinson", {}),
    "stucki": ("dither.stucki", {}),
    "two_row_sierra": ("dither.two_row_sierra", {}),
    "stevenson_arce": ("dither.stevenson_arce", {}),
    "ostromoukhov": ("dither.ostromoukhov", {}),
    "bayer_2": ("dither.bayer", {"matrix": "2"}),
    "bayer_4": ("dither.bayer", {"matrix": "4"}),
    "bayer_8": ("dither.bayer", {"matrix": "8"}),
    "ordered_modulation": ("dither.bayer", {"matrix": "8", "edge_modulation": 50}),
    "random_ordered": (None, "an unseeded random 4x4 matrix each render; White Noise does "
                             "this properly (dither.white_noise)"),
    "bayer_void": (None, "a rough 8x8 blue-noise imitation; replaced by dither.blue_noise"),
    "bit_tone": (None, "a 2x2 matrix nearly equal to Bayer 2x2"),
    "checkers_s": ("dither.pattern", {"pattern": "checkers", "size": 4}),
    "checkers_m": ("dither.pattern", {"pattern": "checkers", "size": 8}),
    "checkers_l": ("dither.pattern", {"pattern": "checkers", "size": 16}),
    "gridlock": ("dither.pattern", {"pattern": "grid"}),
    "diamonds": ("dither.pattern", {"pattern": "diamonds"}),
    "stippling": ("dither.pattern", {"pattern": "stipple"}),
    "crosshatch": ("dither.pattern", {"pattern": "crosshatch"}),
    "diagonal": (None, "it was the crosshatch pattern at size 12; a real Diagonal Lines "
                       "pattern exists (dither.pattern diagonal_lines)"),
    "wave_x": ("dither.wave_lines", {"direction": "horizontal"}),
    "wave_y": ("dither.wave_lines", {"direction": "vertical"}),
    "contrast_aware_x": (None, "called wave_x and never read its own settings: identical "
                               "to Wave Scanlines"),
    "contrast_aware_y": (None, "called wave_y and never read its own settings: identical "
                               "to Wave Scanlines"),
    "sine_wave_mod": (None, "called wave_x/wave_y and never read its own settings"),
    "glitch_block": ("dither.block_shift", {}),
    "artifact_modulation": ("dither.artifact_blocks", {}),
    "atkinson_vhs": ("dither.tape_wobble", {}),
    "radial_burst": ("dither.radial_threshold", {}),
    "threshold_noise": ("dither.threshold_noise", {"strength": 15}),
    "glitch": ("dither.threshold_noise", {"strength": 25}),
    "noise": ("dither.threshold_noise", {"strength": 10}),
    "threshold": ("dither.threshold_noise", {"strength": 50}),
    "smooth_diffuse": (None, "Atkinson with the cutoff x 0.9: the Threshold Bias slider"),
    "stucki_lines": ("dither.stucki", {"line_emphasis": 60}),
    "atkinson_line_modulation": ("dither.atkinson", {"line_emphasis": 60}),
    "displace_contour": ("dither.displaced_contour", {}),
    "topography": ("dither.contour_lines", {}),
}


def test_every_legacy_name_is_covered():
    assert set(EFFECT_MAP) == set(LEGACY_EFFECTS)
    assert set(STYLE_MAP) == set(LEGACY_STYLES) and len(LEGACY_STYLES) == 39
    kept = {k for k, v in STYLE_MAP.items() if v[0] is not None}
    assert len(kept) == 31 and len(LEGACY_STYLES) - len(kept) == 8


@pytest.mark.parametrize("name,target", list(EFFECT_MAP.items()) + list(STYLE_MAP.items()))
def test_mapping_is_valid(name, target):
    eid, how = target
    if eid is None:
        assert isinstance(how, str) and len(how) > 20      # a written reason
        return
    spec = get_effect(eid)
    pm = spec.param_map
    for k, v in how.items():
        assert k in pm, f"{name}: {eid} has no setting {k!r}"
        assert pm[k].validate(v) == v, f"{name}: {k}={v!r} is not a valid value"
    s = engine.validate_settings({"stack": [engine.make_node(eid, params=how)]})
    assert s["stack"][0]["params"] == {**spec.defaults(), **how}


def test_legacy_code_is_gone():
    import importlib.util
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    for path in ("app", "effects", "stack.json", "tools/legacy_audit.py", "tests/legacy_refs"):
        assert not (root / path).exists(), path
    for mod in ("app.stack", "effects.dither_registry"):
        assert importlib.util.find_spec(mod.split(".")[0]) is None or \
            not (root / mod.split(".")[0]).exists()
