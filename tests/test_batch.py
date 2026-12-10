"""Phase 13: batch export (engine, CLI, dialog)."""
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import engine  # noqa: E402
from engine.batch import LOG_NAME, collect_inputs, output_name  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BATCH = ROOT / "tests" / "data" / "batch"
SETTINGS = ROOT / "tests" / "data" / "p3_palette4.json"


@pytest.fixture(scope="module")
def settings():
    return engine.load_settings(SETTINGS)


def test_batch_folder_partial_failure(tmp_path, settings):
    res = engine.batch([BATCH], settings, tmp_path)
    assert len(collect_inputs([BATCH])) == 5
    assert len(res.outputs) == 4 and len(res.errors) == 1 and not res.ok
    assert res.errors[0][0].name == "e_corrupt.png"
    log = (tmp_path / LOG_NAME).read_text(encoding="utf-8")
    assert "e_corrupt.png" in log and "4 written, 1 failed" in log
    for out in res.outputs:                        # same as rendering each file on its own
        src = engine.load_image(BATCH / (out.stem[:-3] + next(
            f.suffix for f in BATCH.iterdir() if f.stem == out.stem[:-3])))
        assert np.array_equal(engine.load_image(out), engine.render(src, settings))


def test_batch_keeps_alpha_and_sizes(tmp_path, settings):
    res = engine.batch([BATCH], settings, tmp_path)
    by = {p.stem: engine.load_image(p) for p in res.outputs}
    assert by["c_square_alpha_e2"].shape == (96, 96, 4)
    assert by["a_portrait_e2"].shape[:2] == (226, 160)
    assert by["d_tall_e2"].shape[:2] == (180, 64)


def test_batch_override_size(tmp_path, settings):
    res = engine.batch([BATCH], settings, tmp_path, long_edge=100)
    assert all(max(engine.load_image(p).shape[:2]) == 100 for p in res.outputs)
    res = engine.batch([BATCH / "b_landscape.jpg"], settings, tmp_path / "s", scale=0.5)
    assert engine.load_image(res.outputs[0]).shape[:2] == (100, 150)


def test_pattern_format_and_collisions(tmp_path, settings):
    a = tmp_path / "in"
    a.mkdir()
    img = engine.load_image(BATCH / "b_landscape.jpg")
    engine.save_image(img, a / "same.png")
    engine.save_image(img, a / "same.jpg")
    res = engine.batch([a], settings, tmp_path / "out", {"format": "jpg"},
                       pattern="{n:03}-{name}")
    names = sorted(p.name for p in res.outputs)
    assert names == ["001-same.jpg", "002-same.jpg"]
    res = engine.batch([a / "same.png", a / "same.jpg"], settings, tmp_path / "o2",
                       pattern="x")
    assert sorted(p.name for p in res.outputs) == ["x.png", "x_2.png"]
    assert output_name("{name}<bad>", Path("p.jpg"), 1, "png") == "p_bad_"
    with pytest.raises(engine.SettingsError):
        output_name("{nope}", Path("p.jpg"), 1, "png")


def test_batch_svg_and_options(tmp_path, settings):
    res = engine.batch([BATCH / "a_portrait.png"], settings, tmp_path,
                       {"format": "svg", "upscale": 2})
    assert res.ok and res.outputs[0].suffix == ".svg"
    photo = {"stack": [engine.make_node("texture.blur")]}
    res = engine.batch([BATCH / "a_portrait.png"], photo, tmp_path / "p", {"format": "svg"})
    assert len(res.errors) == 1 and "flat-color" in res.errors[0][1]


def test_batch_progress_and_cancel(tmp_path, settings):
    seen = []
    res = engine.batch([BATCH], settings, tmp_path, progress=lambda d, t, f: seen.append((d, t)))
    assert seen[0] == (0, 5) and seen[-1] == (5, 5)
    calls = []
    res = engine.batch([BATCH], settings, tmp_path / "c",
                       cancelled=lambda: len(calls.append(1) or calls) > 2)
    assert res.cancelled and len(res.outputs) == 2 and not res.ok


def test_bad_inputs(tmp_path, settings):
    res = engine.batch([tmp_path / "missing.png"], settings, tmp_path / "o")
    assert len(res.errors) == 1
    with pytest.raises(engine.SettingsError):
        engine.batch([BATCH], settings, tmp_path, long_edge=0)


def test_cli_batch(tmp_path, capsys):
    from engine.cli import main
    code = main(["batch", str(BATCH), "--settings", str(SETTINGS), "--out", str(tmp_path)])
    assert code == 1                                   # partial failure
    out = capsys.readouterr()
    assert "4 written, 1 failed" in out.out and "e_corrupt.png" in out.err
    code = main(["batch", str(BATCH / "a_portrait.png"), "--preset", "print-newspaper",
                 "--out", str(tmp_path / "ok"), "--format", "webp", "--long-edge", "80"])
    assert code == 0 and len(list((tmp_path / "ok").glob("*.webp"))) == 1
    empty = tmp_path / "empty"
    empty.mkdir()
    assert main(["batch", str(empty), "--settings", str(SETTINGS), "--out", str(tmp_path)]) == 2


# -- dialog ----------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app():
    pytest.importorskip("PySide6")
    from ui.app import create_app
    return create_app()


def test_batch_dialog_runs(app, tmp_path, settings):
    from ui.main_window import MainWindow
    w = MainWindow(headless=True)
    w.show()
    w.model.set_settings(settings)
    dlg = w.show_batch(show=False)
    assert dlg.input_paths() == []                     # no image open
    dlg.add_paths([BATCH, BATCH])
    assert dlg.input_paths() == [str(BATCH)] and dlg.count.text() == "5 images"
    assert dlg.start_button.isEnabled()
    dlg.out_dir.setText(str(tmp_path))
    dlg.format.setCurrentIndex(dlg.format.findData("tiff"))
    dlg.size_mode.setCurrentIndex(dlg.size_mode.findData("long_edge"))
    dlg.size_value.setValue(64)
    assert dlg.start()
    dlg.wait()
    r = dlg.result
    assert len(r.outputs) == 4 and len(r.errors) == 1
    assert all(p.suffix == ".tif" and max(engine.load_image(p).shape[:2]) == 64
               for p in r.outputs)
    assert "e_corrupt.png" in dlg.log.toPlainText() and "4 written" in dlg.bar.format()
    dlg.pattern.setText("{oops}")
    assert not dlg.start_button.isEnabled()
    dlg.reject()
    w.close()
    app.processEvents()
