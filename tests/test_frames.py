"""Phase 17: animated GIFs, image sequences and moving-pixel animation."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.animate import frame_settings, validate_animate
from engine.cli import main as cli
from engine.frames import (Cancelled, GifFrames, SequenceFrames, StillFrames,
                           export_animation, open_frames, render_frame)
from engine.io.gif_io import read_gif, write_gif
from engine.io.sequence_io import list_sequence, natural_key

DATA = Path(__file__).parent / "data"
ANIM = DATA / "anim.gif"


def _settings(*nodes, seed=1, animate=None):
    s = {"schema": 1, "seed": seed, "stack": [
        {"id": f"n{i + 1}", "effect": e, "params": p} for i, (e, p) in enumerate(nodes)]}
    if animate is not None:
        s["animate"] = animate
    return engine.validate_settings(s)


def _photo(h=48, w=64, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    img = np.dstack([xx * 255 // max(1, w - 1), yy * 255 // max(1, h - 1),
                     np.full((h, w), 90)]).astype(np.uint8)
    return np.clip(img.astype(int) + rng.integers(-8, 9, img.shape), 0, 255).astype(np.uint8)


# -- reading --------------------------------------------------------------------------------
def test_read_gif_frames_durations_loop():
    frames, durations, loop = read_gif(ANIM)
    assert len(frames) == 8 and frames[0].shape == (64, 96, 3)
    assert durations == [120, 80] * 4
    assert loop == 0
    assert not np.array_equal(frames[0], frames[1])      # the disc moves
    assert np.array_equal(frames[0][44:56, 8:88], frames[5][44:56, 8:88])  # the bar stays


def test_gif_disposal_is_composited(tmp_path):
    """A GIF whose later frames are small patches comes back as full pictures."""
    from PIL import Image
    base = Image.fromarray(np.full((20, 30, 3), (200, 30, 30), np.uint8))
    patch = np.full((20, 30, 3), (200, 30, 30), np.uint8)
    patch[5:10, 5:10] = (20, 220, 20)
    base.save(tmp_path / "p.gif", save_all=True, append_images=[Image.fromarray(patch)],
              duration=[50, 50], loop=0)      # Pillow stores frame 2 as a 5x5 patch
    frames, _d, _l = read_gif(tmp_path / "p.gif")
    assert frames[1].shape == (20, 30, 3)
    assert tuple(frames[1][0, 0]) == (200, 30, 30) and tuple(frames[1][7, 7]) == (20, 220, 20)


def test_sequence_natural_order_and_size_check(tmp_path):
    for n in (10, 2, 1):
        engine.save_image(np.full((8, 8, 3), n, np.uint8), tmp_path / f"frame{n}.png")
    (tmp_path / "notes.txt").write_text("x")
    assert [f.name for f in list_sequence(tmp_path)] == ["frame1.png", "frame2.png",
                                                         "frame10.png"]
    src = open_frames(tmp_path)
    assert isinstance(src, SequenceFrames) and src.count == 3
    assert [int(src.frame(i)[0, 0, 0]) for i in range(3)] == [1, 2, 10]
    assert natural_key("a9") < natural_key("a10")
    engine.save_image(np.zeros((9, 8, 3), np.uint8), tmp_path / "frame11.png")
    with pytest.raises(engine.ImageLoadError):
        SequenceFrames(tmp_path).frame(3)


# -- settings -------------------------------------------------------------------------------
def test_animate_block_validation():
    warn = []
    s = engine.validate_settings({"schema": 1, "seed": 3, "stack": [
        {"id": "n1", "effect": "tone.adjust"}], "animate": {
        "frames": 5000, "fps": 0, "seed": "chaos", "tracks": [
            {"node": "n1", "param": "hue", "from": -500, "to": 90},
            {"node": "n9", "param": "hue"},
            {"node": "n1", "param": "nope"}]}}, warn)
    a = s["animate"]
    assert a["frames"] == 1000 and a["fps"] == 1 and a["seed"] == "stable"
    assert a["tracks"] == [{"node": "n1", "param": "hue", "mode": "wave", "from": -180.0,
                            "to": 90.0}]
    assert len(warn) == 2
    assert "animate" not in engine.validate_settings({"schema": 1, "stack": []})
    with pytest.raises(engine.SettingsError):
        validate_animate([], [])


def test_frame_settings_tracks_seed_and_time():
    s = _settings(("tone.adjust", {}), seed=7, animate={
        "frames": 8, "seed": "animated", "tracks": [
            {"node": "n1", "param": "hue", "mode": "ramp", "from": 0, "to": 80},
            {"node": "n1", "param": "contrast", "mode": "wave", "from": 0, "to": 0.5}]})
    f2 = frame_settings(s, 2)
    assert f2["seed"] == 9 and f2["time"] == 0.25 and "animate" not in f2
    assert f2["stack"][0]["params"]["hue"] == 20
    assert f2["stack"][0]["params"]["contrast"] == pytest.approx(0.25)
    f4 = frame_settings(s, 4)
    assert f4["stack"][0]["params"]["contrast"] == pytest.approx(0.5)   # wave peak mid-loop
    assert frame_settings(s, 8) == frame_settings(s, 0)                  # seamless
    stable = frame_settings({**s, "animate": {**s["animate"], "seed": "stable"}}, 5)
    assert stable["seed"] == 7


# -- rendering ------------------------------------------------------------------------------
def test_stable_seed_keeps_static_frames_identical(tmp_path):
    """A static 5-frame GIF: with the stable seed every rendered frame is the
    same (noise included); with the moving seed the grain changes."""
    img = _photo()
    write_gif([img] * 5, tmp_path / "static.gif", [100, 110, 120, 130, 140])
    src = GifFrames(tmp_path / "static.gif")
    # Pillow merges identical frames when writing; rebuild 5 frames in memory
    src.frames = [src.frames[0]] * 5
    src.durations = [100] * 5
    src.count = 5
    grain = ("texture.grain", {"amount": 60})
    stable = _settings(grain, animate={"seed": "stable"})
    moving = _settings(grain, animate={"seed": "animated"})
    outs = [render_frame(src, stable, i) for i in range(5)]
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    outs = [render_frame(src, moving, i) for i in range(5)]
    assert not np.array_equal(outs[0], outs[1])


def test_static_regions_stay_with_stable_seed():
    """Frames that differ only in one area: a per-pixel effect with noise
    leaves the unchanged area identical across frames."""
    a = _photo(seed=1)
    b = a.copy()
    b[:10, :10] = 255
    src = StillFrames(a, 2)
    src.frame = lambda i: (a, b)[i % 2]
    s = _settings(("texture.grain", {"amount": 80}), ("dither.bayer", {}),
                  animate={"seed": "stable"})
    f0, f1 = render_frame(src, s, 0), render_frame(src, s, 1)
    assert np.array_equal(f0[16:, 16:], f1[16:, 16:])
    assert not np.array_equal(f0[:10, :10], f1[:10, :10])


def test_still_animation_loops_seamlessly(tmp_path):
    """24 frames of a still: a looping GIF, frame 24 is exactly frame 0, and
    the frames in between really move."""
    s = json.loads((DATA / "p17_animate_wave.json").read_text())
    s = engine.validate_settings(s)
    img = engine.core.image.resize(engine.load_image(Path("tests/data/sample.jpg")), 0.12)
    src = StillFrames(img, s["animate"]["frames"], s["animate"]["fps"])
    f0, f24 = render_frame(src, s, 0), render_frame(src, s, 24)
    assert np.array_equal(f0, f24)
    assert not np.array_equal(f0, render_frame(src, s, 6))
    out = export_animation(src, s, tmp_path / "loop.gif")
    frames, durations, loop = read_gif(out)
    assert len(frames) == 24 and loop == 0
    assert all(abs(d - 1000 / 12) <= 10 for d in durations)
    assert np.array_equal(frames[0][..., :3], f0[..., :3])


def test_flow_moves_lines_one_period_per_loop():
    img = _photo(64, 64)
    s = _settings(("dither.wave_lines", {"flow": "forward", "grain": 0}),
                  animate={"frames": 4})
    src = StillFrames(img, 4)
    outs = [render_frame(src, s, i) for i in range(5)]
    assert not np.array_equal(outs[0], outs[1])
    assert np.array_equal(outs[0], outs[4])
    still = _settings(("dither.wave_lines", {"flow": "forward", "grain": 0}))
    assert np.array_equal(engine.render(img, still), outs[0])   # t = 0 is the still look


# -- writing --------------------------------------------------------------------------------
def test_gif_round_trip_keeps_frames_and_durations(tmp_path):
    s = engine.load_settings(DATA / "p4_bayer_palette.json")
    src = open_frames(ANIM)
    out = export_animation(src, s, tmp_path / "out.gif")
    frames, durations, loop = read_gif(out)
    assert len(frames) == src.count == 8
    assert all(abs(a - b) <= 10 for a, b in zip(durations, src.durations))
    assert loop == src.loop
    # a palette dither has at most 16 colors: the GIF keeps them exactly
    for i in (0, 5):
        assert np.array_equal(frames[i], render_frame(src, s, i))


def test_gif_palette_modes_and_many_colors(tmp_path):
    frames = [_photo(40, 50, seed=i) for i in range(3)]
    for mode in ("global", "per_frame"):
        p = write_gif(frames, tmp_path / f"{mode}.gif", 50, palette=mode)
        back, _d, _l = read_gif(p)
        assert len(back) == 3
        err = np.mean([np.abs(a.astype(int) - b.astype(int)).mean()
                       for a, b in zip(frames, back)])
        assert err < 6, (mode, err)
    with pytest.raises(engine.ImageSaveError):
        write_gif(frames, tmp_path / "x.gif", 50, palette="nope")


def test_gif_transparency_round_trip(tmp_path):
    fr = np.zeros((10, 12, 4), np.uint8)
    fr[..., :3] = (10, 200, 90)
    fr[..., 3] = 255
    fr[:4, :4, 3] = 0
    fr2 = fr.copy()
    fr2[6:, 6:, :3] = (250, 10, 10)
    for mode in ("global", "per_frame"):
        back, _d, _l = read_gif(write_gif([fr, fr2], tmp_path / f"t_{mode}.gif", 80,
                                          palette=mode))
        assert back[0].shape[2] == 4
        assert (back[1][:4, :4, 3] == 0).all() and (back[1][5:, 5:, 3] == 255).all()
        assert tuple(back[1][8, 8, :3]) == (250, 10, 10)


def test_sequence_export_and_single_frame(tmp_path):
    s = engine.load_settings(DATA / "p4_bayer_palette.json")
    src = open_frames(ANIM)
    folder = export_animation(src, s, tmp_path / "seq", "sequence")
    files = list_sequence(folder)
    assert [f.name for f in files][:2] == ["frame_0000.png", "frame_0001.png"]
    assert len(files) == 8
    assert np.array_equal(engine.load_image(files[3]), render_frame(src, s, 3))
    one = export_animation(src, s, tmp_path / "f5.png", "frame", frame=5)
    assert np.array_equal(engine.load_image(one), render_frame(src, s, 5))


def test_cancel_leaves_nothing(tmp_path):
    s = engine.load_settings(DATA / "p4_bayer_palette.json")
    src = open_frames(ANIM)
    calls = {"n": 0}

    def cancel_after_3():
        calls["n"] += 1
        return calls["n"] > 3

    with pytest.raises(Cancelled):
        export_animation(src, s, tmp_path / "c.gif", cancelled=cancel_after_3)
    calls["n"] = 0
    with pytest.raises(Cancelled):
        export_animation(src, s, tmp_path / "newseq", "sequence", cancelled=cancel_after_3)
    existing = tmp_path / "keep"
    existing.mkdir()
    (existing / "mine.txt").write_text("keep me")
    calls["n"] = 0
    with pytest.raises(Cancelled):
        export_animation(src, s, existing, "sequence", cancelled=cancel_after_3)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["keep"]
    assert [p.name for p in existing.iterdir()] == ["mine.txt"]


def test_100_frame_480p_gif_with_fs_under_60s(tmp_path, record_property):
    """Acceptance: a 100-frame 640x480 GIF through Floyd-Steinberg (palette)
    exports in under 60 s."""
    import cv2
    base = cv2.resize(engine.load_image(Path("tests/data/sample.jpg")), (640, 480),
                      interpolation=cv2.INTER_AREA)
    gif_frames = [np.roll(base, i * 3, axis=1) for i in range(100)]     # a slow pan
    write_gif(gif_frames, tmp_path / "in.gif", 40, palette="per_frame")
    src = open_frames(tmp_path / "in.gif")
    assert src.count == 100 and src.size == (640, 480)
    s = _settings(("dither.floyd_steinberg", {"color_mode": "color", "palette": "retro16"}))
    t = time.perf_counter()
    out = export_animation(src, s, tmp_path / "fs.gif")
    dt = time.perf_counter() - t
    record_property("seconds", round(dt, 2))
    print(f"\n100-frame 480p FS GIF export: {dt:.2f} s")
    assert len(read_gif(out)[0]) == 100
    assert dt < 60


# -- command line ----------------------------------------------------------------------------
def test_cli_gif_sequence_and_frame(tmp_path, capsys):
    s = str(DATA / "p4_bayer_palette.json")
    assert cli(["render", str(ANIM), "--settings", s, "--out", str(tmp_path / "a.gif")]) == 0
    assert len(read_gif(tmp_path / "a.gif")[0]) == 8
    assert cli(["render", str(ANIM), "--settings", s, "--out", str(tmp_path / "seq"),
                "--sequence"]) == 0
    assert len(list_sequence(tmp_path / "seq")) == 8
    assert cli(["render", str(ANIM), "--settings", s, "--out", str(tmp_path / "f.png"),
                "--frame", "2"]) == 0
    assert engine.load_image(tmp_path / "f.png").shape == (64, 96, 3)
    assert cli(["render", str(ANIM), "--settings", s, "--out", str(tmp_path / "z.png")]) == 0
    assert "frame 0 only" in capsys.readouterr().err
    # a still with an animate block -> a moving GIF; --scale renders smaller
    assert cli(["render", "tests/data/sample.jpg", "--settings", str(DATA / "p17_animate_wave.json"),
                "--out", str(tmp_path / "w.gif"), "--scale", "0.1"]) == 0
    frames, _d, _l = read_gif(tmp_path / "w.gif")
    assert len(frames) == 24 and frames[0].shape[0] == round(1442 * 0.1)


# -- UI ---------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def win():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from ui.app import create_app
    from ui.main_window import MainWindow
    create_app()
    w = MainWindow(headless=True)
    w.show()
    yield w
    w.close()


def test_ui_gif_plays_and_exports(win, tmp_path):
    assert win.open_image(ANIM)
    pb = win.playback
    assert pb.bar.isVisibleTo(win) and pb.count == 8
    assert win.top_bar.animate_button.isChecked()
    assert not win.top_bar.animate_button.isEnabled()      # a GIF always animates
    assert win.wait_for_preview(60)
    pb.bar.slider.setValue(5)                                 # scrub
    assert pb.index == 5 and win.wait_for_preview(60)
    assert np.array_equal(win.source, pb.src.frame(5))
    assert np.array_equal(win.preview, render_frame(pb.src, win.model.snapshot(), 5))
    pb.toggle_play()
    assert pb.playing()
    from PySide6.QtCore import QCoreApplication
    end = time.monotonic() + 5
    while pb.index == 5 and time.monotonic() < end:
        QCoreApplication.processEvents()
        time.sleep(0.01)
    pb.toggle_play()
    assert not pb.playing() and pb.index != 5
    assert pb.export(tmp_path / "ui.gif", "gif", wait=True)
    assert len(read_gif(pb.last_export)[0]) == 8


def test_ui_animate_a_still(win, tmp_path):
    img = _photo(60, 80)
    win.set_source(img, "still")
    pb = win.playback
    assert not pb.bar.isVisibleTo(win)
    win.top_bar.animate_button.setChecked(True)
    assert pb.active and pb.bar.isVisibleTo(win) and pb.count == 24
    win.model.set_settings(_settings(("tone.adjust", {})))
    dlg = pb.edit_motion(show=False)
    dlg.add_row()
    assert len(dlg.tracks()) == 1
    nid = win.model.snapshot()["stack"][0]["id"]       # the leading Adjust is the Source node
    pb.set_tracks([{"node": nid, "param": "hue", "mode": "ramp", "from": -180, "to": 120}])
    assert pb.animate["tracks"][0]["node"] == nid
    pb.bar.frames.setValue(6)
    assert pb.count == 6
    pb.set_frame(3)
    assert win.render_settings()["stack"][0]["params"]["hue"] == -30
    assert win.wait_for_preview(60)
    win.export(tmp_path / "frame3.png", "png", wait=True)    # Save = the current frame
    assert np.array_equal(engine.load_image(tmp_path / "frame3.png"),
                          engine.render(img, win.render_settings()))
    win.save_stack(tmp_path / "s.json")
    saved = json.loads((tmp_path / "s.json").read_text())
    assert saved["animate"]["frames"] == 6 and saved["animate"]["tracks"][0]["param"] == "hue"
    win.top_bar.animate_button.setChecked(False)
    assert not pb.active and "time" not in win.render_settings()
    win.open_stack(tmp_path / "s.json")                        # brings Animate back
    assert pb.active and pb.count == 6
    assert pb.export(tmp_path / "seq", "sequence", wait=True)
    assert len(list_sequence(tmp_path / "seq")) == 6
