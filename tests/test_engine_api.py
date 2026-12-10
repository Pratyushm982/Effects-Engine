import importlib.util
import json

import numpy as np
import pytest

import engine
from engine.core import registry
from engine.core.contract import check_effect, sample_image
from engine.core.params import (Angle, Bool, Choice, Color, Float, Gradient, Int, Palette,
                                ParamError)


def adjust(**params):
    return {"schema": 1, "seed": 0, "stack": [{"effect": "tone.adjust", "params": params}]}


# -- params -------------------------------------------------------------------
def test_param_validation_and_clamping():
    assert Float("a", 0, 1, 0.5).validate(3) == 1.0
    assert Int("n", 1, 8, 2).validate(3.6) == 4
    assert Angle("t").validate(370) == pytest.approx(10)
    assert Bool("b", False).validate("on") is True
    assert Choice("c", ["x", "y"]).validate("y") == "y"
    with pytest.raises(ParamError):
        Choice("c", ["x", "y"]).validate("z")
    assert Color("k", "#FFAA00").default == "#ffaa00"
    assert Color("k", (255, 0, 0)).default == "#ff0000"
    with pytest.raises(ParamError):
        Palette("p", ["#000000"])  # fewer than 2 colors
    g = Gradient("g", [[1, "#ffffff"], [0, "#000000"]]).default
    assert g == [[0.0, "#000000"], [1.0, "#ffffff"]]
    with pytest.raises(ParamError):
        Float("a", 0, 1).validate(float("nan"))


def test_schema_is_json_serialisable():
    effects = engine.list_effects()
    assert any(e["id"] == "tone.adjust" for e in effects)
    text = json.dumps(effects)
    adj = next(e for e in json.loads(text) if e["id"] == "tone.adjust")
    assert adj["stage"] == "source"
    assert {p["name"] for p in adj["params"]} >= {"brightness", "contrast", "hue", "invert"}


# -- settings -----------------------------------------------------------------
def test_validate_fills_defaults_and_clamps():
    warns = []
    s = engine.validate_settings(adjust(brightness=5, bogus=1), warnings=warns)
    node = s["stack"][0]
    assert node["params"]["brightness"] == 1.0
    assert node["params"]["contrast"] == 0.0
    assert node["id"] == "n1" and node["enabled"] and node["opacity"] == 1.0
    assert any("bogus" in w for w in warns) and any("brightness" in w for w in warns)


def test_unknown_effect_is_a_clear_error():
    with pytest.raises(engine.SettingsError, match="unknown effect 'nope'"):
        engine.validate_settings({"schema": 1, "stack": [{"effect": "nope"}]})


def test_newer_schema_rejected():
    with pytest.raises(engine.SettingsError):
        engine.validate_settings({"schema": 99, "stack": []})


def test_duplicate_ids_are_repaired():
    s = engine.validate_settings({"stack": [{"id": "a", "effect": "tone.adjust"},
                                            {"id": "a", "effect": "tone.adjust"}]})
    ids = [n["id"] for n in s["stack"]]
    assert len(set(ids)) == 2


# -- render -------------------------------------------------------------------
@pytest.mark.parametrize("alpha", [False, True])
def test_render_keeps_shape_and_dtype(alpha):
    src = sample_image(alpha=alpha)
    out = engine.render(src, adjust(contrast=0.5))
    assert out.shape == src.shape and out.dtype == np.uint8
    if alpha:
        assert np.array_equal(out[..., 3], src[..., 3])


def test_identity_adjust():
    src = sample_image()
    out = engine.render(src, adjust())
    assert np.abs(out.astype(int) - src.astype(int)).max() <= 1


def test_adjust_does_something():
    src = sample_image()
    for params in [dict(brightness=0.3), dict(contrast=0.5), dict(gamma=2.0), dict(hue=90),
                   dict(saturation=-1), dict(invert=1), dict(shadows=0.5), dict(midtones=0.5),
                   dict(highlights=-0.5), dict(black_point=0.2, white_point=0.8)]:
        out = engine.render(src, adjust(**params))
        assert np.abs(out.astype(int) - src.astype(int)).mean() > 2, params


def test_invert_and_desaturate():
    src = sample_image()
    inv = engine.render(src, adjust(invert=1.0)).astype(int)
    assert np.abs(inv - (255 - src.astype(int))).max() <= 1
    gray = engine.render(src, adjust(saturation=-1.0))
    assert np.abs(gray[..., 0].astype(int) - gray[..., 2].astype(int)).max() <= 1


# -- plug-in scaffold ---------------------------------------------------------
def test_scaffolded_effect_registers_and_passes_contract(tmp_path):
    from tools import new_effect
    assert new_effect.main(["zz_scaffold_probe", "--stage", "effect",
                            "--category", "Test", "--root", str(tmp_path)]) == 0
    mod_path = tmp_path / "engine" / "effects" / "zz_scaffold_probe.py"
    assert (tmp_path / "tests" / "test_zz_scaffold_probe.py").exists()
    assert (tmp_path / "tests" / "data" / "zz_scaffold_probe.json").exists()
    spec = importlib.util.spec_from_file_location("zz_scaffold_probe", mod_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    try:
        assert any(e["id"] == "effect.zz_scaffold_probe" for e in engine.list_effects())
        check_effect("effect.zz_scaffold_probe")
        settings = json.loads((tmp_path / "tests" / "data" / "zz_scaffold_probe.json").read_text())
        engine.render(sample_image(), settings)
    finally:
        registry.unregister("effect.zz_scaffold_probe")
    assert not any(e["id"] == "effect.zz_scaffold_probe" for e in engine.list_effects())


def test_migrate_hook_runs_for_old_versions():
    @registry.effect(id="test.versioned", label="Versioned", category="Test", version=2)
    class Versioned:
        params = [Float("strength", 0, 1, 0.5)]

        @staticmethod
        def migrate(params, from_version):
            if from_version < 2 and "amount" in params:
                params["strength"] = params.pop("amount")
            return params

        def apply(self, img, p, ctx):
            return img
    try:
        s = engine.validate_settings({"stack": [{"effect": "test.versioned", "version": 1,
                                                 "params": {"amount": 0.2}}]})
        assert s["stack"][0]["params"]["strength"] == 0.2
        assert s["stack"][0]["version"] == 2
    finally:
        registry.unregister("test.versioned")


def test_aliases_resolve_old_ids():
    registry.ALIASES["legacy.adjust_old"] = "tone.adjust"
    try:
        s = engine.validate_settings({"stack": [{"effect": "legacy.adjust_old"}]})
        assert s["stack"][0]["effect"] == "tone.adjust"
    finally:
        del registry.ALIASES["legacy.adjust_old"]


def test_effect_help_has_no_hard_line_breaks_inside_paragraphs():
    """The sidebar wraps the description itself; docstring line breaks would
    split sentences mid-line (blank-line paragraph breaks are fine)."""
    for e in engine.list_effects():
        text = (e.get("help") or "").replace("\n\n", "")
        assert "\n" not in text, e["id"]
