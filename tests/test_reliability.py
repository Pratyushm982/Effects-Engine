"""Phase 14: fuzzing, bad inputs, large images, logging and crash handling,
JIT warm-up and cache location."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import engine  # noqa: E402
from engine.core.contract import sample_image  # noqa: E402
from engine.core.registry import all_effects  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LAYER_EFFECTS = [s.id for s in all_effects() if s.stage in ("dither", "effect")]


def random_settings(seed: int) -> dict:
    """A random valid stack: 1-4 layers of any effect with shuffled settings and
    colors, random blend mode, strength and on/off, sometimes an Adjust first."""
    rng = np.random.default_rng(seed)
    stack = []
    if rng.random() < 0.4:
        stack.append(engine.make_node("tone.adjust", params=engine.shuffle_params(
            "tone.adjust", engine.get_effect("tone.adjust").defaults(), seed, amount=1.0)))
    for k in range(int(rng.integers(1, 5))):
        eid = str(rng.choice(LAYER_EFFECTS))
        p = engine.shuffle_params(eid, engine.get_effect(eid).defaults(), seed * 31 + k,
                                  amount=1.0)
        if rng.random() < 0.5:
            p = engine.random_palette(eid, p, seed * 17 + k)
        node = engine.make_node(eid, params=p)
        node["blend"] = str(rng.choice(engine.BLEND_MODES))
        node["opacity"] = float(rng.choice([1.0, 1.0, 0.5, 0.0]))
        node["enabled"] = bool(rng.random() < 0.9)
        stack.append(node)
    return engine.validate_settings({"schema": 1, "seed": int(rng.integers(0, 1 << 30)),
                                     "stack": stack})


@pytest.mark.parametrize("seed", range(100))
def test_fuzz_random_settings_never_crash(seed):
    rng = np.random.default_rng(1000 + seed)
    h, w = int(rng.integers(8, 72)), int(rng.integers(8, 72))
    img = sample_image(h, w)
    if rng.random() < 0.25:                                     # sometimes with alpha
        img = np.dstack([img, (rng.random((h, w)) * 255).astype(np.uint8)])
    s = random_settings(seed)
    scale = float(rng.choice([1.0, 1.0, 0.5, 0.33]))
    out = engine.render(img, s, scale=scale)
    assert out.dtype == np.uint8 and out.ndim == 3 and out.shape[2] == img.shape[2]
    # the settings survive a JSON round trip unchanged
    assert engine.validate_settings(json.loads(json.dumps(s))) == s


def test_tiny_and_odd_images():
    s = engine.preset_settings("example-neon-ridgeline")
    for shape in [(1, 1, 3), (1, 50, 3), (50, 1, 3), (2, 2, 4)]:
        img = np.full(shape, 128, np.uint8)
        assert engine.render(img, s).shape == shape


@pytest.mark.parametrize("data", [b"\xff\xfe\x00\x89garbage", b"", b"[1, 2]", b'{"stack": 5}',
                                  b'{"stack": [{"effect": "no.such"}]}',
                                  b'{"stack": [{"effect": "light.glow", "params": {"intensity": NaN}}]}',
                                  b'{"seed": "x", "stack": []}'])
def test_invalid_settings_files(tmp_path, data):
    f = tmp_path / "s.json"
    f.write_bytes(data)
    with pytest.raises(engine.SettingsError):
        engine.load_settings(f)


@pytest.mark.parametrize("name,data", [("x.png", b"not an image"), ("x.txt", b"hello"),
                                       ("x.jpg", b"\xff\xd8\xff\x00broken"), ("x.gif", b"")])
def test_unsupported_or_broken_images(tmp_path, name, data):
    f = tmp_path / name
    f.write_bytes(data)
    with pytest.raises(engine.ImageLoadError):
        engine.load_image(f)


# -- JIT ----------------------------------------------------------------------------------------
def test_jit_cache_dir(monkeypatch, tmp_path):
    from engine.core import jit
    monkeypatch.delenv("EFFECTS_ENGINE_JIT_CACHE", raising=False)
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert jit.cache_dir() is None                               # dev: next to the code
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert jit.cache_dir() == tmp_path / "EffectsEngine" / "numba_cache"
    monkeypatch.setenv("EFFECTS_ENGINE_JIT_CACHE", str(tmp_path / "c"))
    monkeypatch.delenv("NUMBA_CACHE_DIR", raising=False)
    assert jit.configure_cache() == tmp_path / "c" and (tmp_path / "c").is_dir()
    assert os.environ["NUMBA_CACHE_DIR"] == str(tmp_path / "c")


def test_warm_up_runs_and_stops():
    seen = []
    t = engine.warm_up(progress=lambda d, n: seen.append((d, n)))
    assert seen[-1][0] == seen[-1][1] == len(all_effects()) and t < 60
    seen.clear()
    engine.warm_up(progress=lambda d, n: seen.append(d), stop=lambda: len(seen) >= 3)
    assert len(seen) == 3


# -- app: logging, crash dialog text, large images, memory ----------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from ui.app import create_app
    return create_app()


def test_logging_and_crash_message(app):
    from ui import app as uiapp
    path = uiapp.setup_logging()
    assert path is not None and path.parent.name == "logs"
    assert str(path).startswith(os.environ["EFFECTS_ENGINE_HOME"])
    try:
        raise ValueError("boom")
    except ValueError:
        msg = uiapp.crash_message(*sys.exc_info())
    assert "ValueError: boom" in msg and str(path) in msg
    try:
        raise MemoryError()
    except MemoryError:
        assert "out of memory" in uiapp.crash_message(*sys.exc_info())
    for h in uiapp.log.handlers:
        h.flush()
    text = path.read_text(encoding="utf-8")
    assert "ValueError: boom" in text and "Traceback" in text


def test_crash_hook_keeps_running(app, capsys):
    from ui import app as uiapp
    old_hook, old_thread_hook = sys.excepthook, __import__("threading").excepthook
    try:
        uiapp.install_crash_handler()
        try:
            raise RuntimeError("handled by the hook")
        except RuntimeError:
            sys.excepthook(*sys.exc_info())          # offscreen: printed, not a dialog
        assert "handled by the hook" in capsys.readouterr().err
    finally:
        sys.excepthook = old_hook
        __import__("threading").excepthook = old_thread_hook


def test_large_image_guard(app, monkeypatch):
    import ui.main_window as mw
    monkeypatch.setattr(mw, "LARGE_PIXELS", 10_000)
    w = mw.MainWindow(headless=True)
    w.show()
    big = sample_image(200, 300)                         # 60,000 px > 10,000
    assert w.set_source(big, "big")                      # default: keep
    assert w.source.shape == big.shape
    w.large_image_choice = "downscale"
    assert w.set_source(big, "big")
    h, wd = w.source.shape[:2]
    assert h * wd <= 10_000 and abs(wd / h - 1.5) < 0.05
    w.large_image_choice = "cancel"
    assert not w.set_source(sample_image(300, 300), "x")
    assert w.source.shape[:2] == (h, wd)                 # unchanged
    small = sample_image(50, 60)
    assert w.set_source(small, "small") and w.source is small
    w.close()


def test_memory_errors_are_explained(app, monkeypatch, tmp_path):
    import ui.main_window as mw
    w = mw.MainWindow(headless=True)
    w.show()

    def boom(_path):
        raise MemoryError()
    monkeypatch.setattr(engine, "load_image", boom)
    assert not w.open_image(tmp_path / "x.png")
    assert "out of memory" in w.last_error
    w.show_error("Render failed", "MemoryError: ")
    assert "out of memory" in w.last_error
    w.close()


def test_open_bad_stack_file_reports(app, tmp_path):
    import ui.main_window as mw
    w = mw.MainWindow(headless=True)
    w.show()
    f = tmp_path / "bad.json"
    f.write_bytes(b"\xff\xfe binary")
    before = w.model.snapshot()
    assert not w.open_stack(f)
    assert "Could not open stack" in w.last_error and w.model.snapshot() == before
    w.close()


def test_preset_previews_fast():
    """Every built-in preset renders a <= 1600 px preview in < 500 ms after
    warm-up (median of 3; the acceptance check)."""
    import statistics
    import time

    from engine.core.pipeline import Pipeline
    img = engine.load_image(ROOT / "tests" / "data" / "sample.jpg")
    scale = min(1.0, 1600 / max(img.shape[:2]))
    pipe = Pipeline().set_source(img)
    slow = {}
    for p in engine.list_presets():
        if not p["builtin"]:
            continue
        s = engine.preset_settings(p["id"])
        engine.render(sample_image(32, 32), s)               # compile
        times = []
        for _ in range(3):
            pipe.clear_cache()
            t = time.perf_counter()
            pipe.render(s, scale)
            times.append(time.perf_counter() - t)
        if statistics.median(times) >= 0.5:
            slow[p["id"]] = round(statistics.median(times), 3)
    assert not slow, slow
