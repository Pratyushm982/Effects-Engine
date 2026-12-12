"""Phase 18: video in and out (streamed through ffmpeg) and the time effects."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

import engine
from engine.cli import main as cli
from engine.core import RenderContext
from engine.core.registry import get_effect
from engine.frames import Cancelled, VideoFrames, export_animation, open_frames, render_frames
from engine.io.image_io import ImageSaveError
from engine.io.video_io import (VideoReader, VideoWriter, even_size, ffmpeg_exe, mux_audio,
                                video_info)

DATA = Path(__file__).parent / "data"
CLIP = DATA / "clip.mp4"          # 3 s, 320x240, 24 fps, with a 440 Hz tone (AAC)
BAYER = DATA / "p4_bayer_palette.json"


def _marker_clip(path: Path, n: int = 72, fps: float = 24, size=(320, 240)) -> Path:
    """A clip whose frame i has green = 3*i at the top-left and a moving bar."""
    w, h = size
    wr = VideoWriter(path, size, fps, crf=10)
    for i in range(n):
        img = np.full((h, w, 3), 40, np.uint8)
        img[:16, :16, 1] = 3 * i
        x = (i * 6) % (w - 30)
        img[h // 3: 2 * h // 3, x:x + 30] = (250, 220, 30)
        wr.write(img)
    wr.close()
    return path


def _settings(effect_id, **params):
    return {"schema": 1, "seed": 1,
            "stack": [{"id": "n1", "effect": effect_id, "params": params}]}


# -- reading and writing -----------------------------------------------------------------
def test_clip_info():
    info = video_info(CLIP)
    assert info.size == (320, 240) and info.fps == 24 and info.frames == 72
    assert info.audio == "aac" and abs(info.duration - 3.0) < 0.05


def test_reader_streams_and_seeks(tmp_path):
    p = _marker_clip(tmp_path / "m.mp4")
    with VideoReader(p) as r:
        seq = [int(r.frame(i)[4, 4, 1]) for i in range(72)]
        assert all(abs(v - 3 * i) <= 3 for i, v in enumerate(seq))
        for i in (50, 7, 0, 71, 30, 33):               # seeks back and forth land exactly
            assert abs(int(r.frame(i)[4, 4, 1]) - 3 * i) <= 3, i
        assert r.frame(500).shape == (240, 320, 3)     # past the end: the last frame


def test_round_trip_keeps_frames_and_fps(tmp_path):
    """Acceptance: a generated 3 s 320x240 clip round-trips with the same frame
    count (±1) and the same fps."""
    src = _marker_clip(tmp_path / "in.mp4", 72, 24)
    out = export_animation(open_frames(src), json.loads(BAYER.read_text()),
                           tmp_path / "out.mp4")
    a, b = video_info(src), video_info(out)
    assert abs(a.frames - b.frames) <= 1 and a.fps == b.fps and b.size == (320, 240)
    with VideoReader(out) as r:
        n = sum(1 for _ in r)
    assert abs(n - 72) <= 1


def test_odd_size_and_rgba_are_written(tmp_path):
    assert even_size(321, 241) == (320, 240)
    p = tmp_path / "odd.mp4"
    w = VideoWriter(p, (321, 241), 10)
    for _ in range(5):
        w.write(np.dstack([np.full((241, 321, 3), 200, np.uint8),
                           np.full((241, 321), 128, np.uint8)]))
    w.close()
    info = video_info(p)
    assert info.size == (320, 240) and info.frames == 5
    with VideoReader(p) as r:
        assert abs(int(r.frame(2)[100, 100, 0]) - 100) <= 4     # put on black


def test_cancel_leaves_nothing(tmp_path):
    """Acceptance: a cancelled export leaves no partial output."""
    calls = {"n": 0}

    def cancelled():
        calls["n"] += 1
        return calls["n"] > 20

    out = tmp_path / "c.mp4"
    with pytest.raises(Cancelled):
        export_animation(open_frames(CLIP), _settings("tone.adjust"), out, cancelled=cancelled)
    assert list(tmp_path.iterdir()) == []


def test_error_leaves_nothing(tmp_path, monkeypatch):
    import engine.frames as fr

    def boom(*a, **k):
        yield 0, np.zeros((240, 320, 3), np.uint8)
        raise RuntimeError("render failed")
    monkeypatch.setattr(fr, "render_frames", boom)
    with pytest.raises(RuntimeError):
        export_animation(open_frames(CLIP), _settings("tone.adjust"), tmp_path / "e.mp4")
    assert list(tmp_path.iterdir()) == []


def test_sound_is_kept_trimmed_or_left_out(tmp_path):
    s = _settings("tone.adjust")
    a = export_animation(open_frames(CLIP), s, tmp_path / "a.mp4")
    assert video_info(a).audio == "aac"
    b = export_animation(open_frames(CLIP), s, tmp_path / "b.mp4", keep_audio=False)
    assert video_info(b).audio is None
    part = open_frames(CLIP).with_range(24, 48)                # in/out: 1 s from 1 s
    c = export_animation(part, s, tmp_path / "c.mp4")
    info = video_info(c)
    assert info.frames == 24 and info.audio == "aac" and abs(info.duration - 1.0) < 0.1
    # a sound MP4 cannot hold is re-encoded; a source without sound is reported
    assert not mux_audio(a, tmp_path / "nothing.mp4", tmp_path / "x.mp4")
    assert not (tmp_path / "x.mp4").exists()


def test_range_frames_match_the_clip(tmp_path):
    p = _marker_clip(tmp_path / "m.mp4")
    part = VideoFrames(p, 10, 20)
    assert part.count == 10
    assert abs(int(part.frame(0)[4, 4, 1]) - 30) <= 3
    assert abs(int(part.frame(9)[4, 4, 1]) - 57) <= 3
    part.close()


def test_video_to_gif_sequence_and_frame(tmp_path):
    src = open_frames(CLIP).with_range(0, 6)
    s = _settings("tone.adjust")
    g = export_animation(src, s, tmp_path / "v.gif", scale=0.5)
    from engine.io.gif_io import read_gif
    frames, durations, _ = read_gif(g)
    # GIF stores 1/100 s, so 41.7 ms becomes 40
    assert len(frames) <= 6 and durations[0] in (40, 50) and frames[0].shape[:2] == (120, 160)
    d = export_animation(src, s, tmp_path / "seq")
    assert len(list(d.iterdir())) == 6
    f = export_animation(src, s, tmp_path / "f.png", frame=3)
    assert engine.load_image(f).shape == (240, 320, 3)


def test_gif_limit_and_bad_suffix(tmp_path):
    class Long(engine.StillFrames):
        pass
    with pytest.raises(ImageSaveError, match="too many"):
        export_animation(Long(np.zeros((4, 4, 3), np.uint8), 1001, 12), _settings("tone.adjust"),
                         tmp_path / "x.gif")
    with pytest.raises(ImageSaveError):
        export_animation(open_frames(CLIP), _settings("tone.adjust"), tmp_path / "x.webm",
                         kind="video")


def test_still_animation_to_mp4(tmp_path):
    s = json.loads((DATA / "p17_animate_wave.json").read_text())
    s["animate"]["frames"] = 6
    img = engine.load_image("tests/data/sample.jpg")
    src = engine.StillFrames(img[:200, :300], 6, s["animate"]["fps"])
    out = export_animation(src, s, tmp_path / "w.mp4")
    info = video_info(out)
    assert info.frames == 6 and info.fps == s["animate"]["fps"] and info.size == (300, 200)


def test_cli_video(tmp_path, capsys):
    out = tmp_path / "p18.mp4"
    assert cli(["render", str(CLIP), "--settings", str(BAYER), "--out", str(out)]) == 0
    assert video_info(out).frames == 72
    assert cli(["render", str(CLIP), "--settings", str(BAYER), "--out", str(tmp_path / "t.mp4"),
                "--start", "12", "--end", "36", "--crf", "30", "--no-audio"]) == 0
    info = video_info(tmp_path / "t.mp4")
    assert info.frames == 24 and info.audio is None
    assert cli(["render", str(CLIP), "--settings", str(BAYER), "--out",
                str(tmp_path / "f.png"), "--frame", "5"]) == 0


# -- time effects --------------------------------------------------------------------------
TIME_EFFECTS = ["time.trails", "time.afterglow", "time.strobe", "time.datamosh"]


def _frames(n=8, h=48, w=64):
    out = []
    for i in range(n):
        img = np.full((h, w, 3), 0.1, np.float32)
        img[16:32, 4 + 6 * i: 14 + 6 * i] = 0.95
        out.append(img)
    return out


def _run(effect_id, frames, params=None, state=None, start=0):
    spec = get_effect(effect_id)
    p = {**spec.defaults(), **(params or {})}
    state = {} if state is None else state
    res = []
    for k, img in enumerate(frames, start):
        ctx = RenderContext(node_id="n1", full_size=img.shape[:2], state=state, frame_index=k)
        res.append(spec.instance().apply(img, p, ctx))
    return res, state


@pytest.mark.parametrize("eid", TIME_EFFECTS)
def test_time_effects_leave_a_still_alone(eid):
    img = _frames(1)[0]
    ctx = RenderContext(node_id="n1", full_size=img.shape[:2])
    assert np.array_equal(get_effect(eid).instance().apply(img, get_effect(eid).defaults(), ctx),
                          img)


@pytest.mark.parametrize("eid", TIME_EFFECTS)
def test_time_effects_change_a_moving_clip_and_rerender_the_same(eid):
    fr = _frames()
    params = {"flash": 50, "every": 3} if eid == "time.strobe" else None
    out, state = _run(eid, fr, params)
    assert out[0].dtype == np.float32 and out[0].shape == fr[0].shape
    assert any(not np.allclose(o, f) for o, f in zip(out[1:], fr[1:]))
    # rendering the last frame again (a setting below changed) gives the same picture
    again, _ = _run(eid, [fr[-1]], params, state, start=len(fr) - 1)
    assert np.allclose(again[0], out[-1])
    # a jump (scrubbing) starts fresh instead of using the wrong memory
    jump, _ = _run(eid, [fr[2]], params, state, start=40)
    if eid != "time.strobe":
        assert np.allclose(jump[0], fr[2])


def test_trails_and_afterglow_leave_a_trail():
    fr = _frames()
    out, _ = _run("time.trails", fr, {"length": 80})
    assert out[5][20, 24].mean() > fr[5][20, 24].mean() + 0.05     # where the bar was
    out, _ = _run("time.afterglow", fr, {"threshold": 50, "decay": 90})
    assert out[5][20, 24].mean() > fr[5][20, 24].mean() + 0.05


def test_strobe_holds_frames():
    fr = _frames()
    out, _ = _run("time.strobe", fr, {"hold": 3})
    assert np.array_equal(out[1], fr[0]) and np.array_equal(out[2], fr[0])
    assert np.array_equal(out[3], fr[3])


def test_datamosh_smears_and_refreshes():
    fr = _frames()
    out, _ = _run("time.datamosh", fr, {"amount": 100, "refresh": 4, "block": 1})
    assert not np.allclose(out[2], fr[2])
    assert np.array_equal(out[4], fr[4])                # clean frame every 4


def test_time_effects_through_a_clip(tmp_path):
    for eid in TIME_EFFECTS:
        out = export_animation(open_frames(CLIP).with_range(0, 12), _settings(eid),
                               tmp_path / f"{eid}.mp4", keep_audio=False)
        assert video_info(out).frames == 12


def test_frame_key_is_kept_and_reaches_effects():
    s = engine.validate_settings({**_settings("tone.adjust"), "frame": 7})
    assert s["frame"] == 7
    assert engine.frame_settings(_settings("tone.adjust"), 5, 10)["frame"] == 5
    seen = []
    src = engine.StillFrames(np.zeros((8, 8, 3), np.uint8), 4, 12)
    import engine.effects.temporal as tm
    orig = tm.Trails.apply

    def spy(self, img, p, ctx):
        seen.append(ctx.frame_index)
        return orig(self, img, p, ctx)
    tm.Trails.apply = spy
    try:
        list(render_frames(src, _settings("time.trails")))
    finally:
        tm.Trails.apply = orig
    assert seen == [0, 1, 2, 3]


# -- memory -----------------------------------------------------------------------------------
def test_1080p_10s_export_memory(tmp_path):
    """Acceptance: memory stays below 1.5 GB while exporting a 1080p 10 s clip."""
    src = tmp_path / "hd.mp4"
    subprocess.run([ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-f", "lavfi",
                    "-i", "testsrc2=size=1920x1080:rate=30:duration=10", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(src)], check=True)
    code = textwrap.dedent(f"""
        import ctypes, json, sys, time
        from ctypes import wintypes
        sys.path.insert(0, {str(Path.cwd())!r})
        from engine.frames import export_animation, open_frames
        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        t = time.perf_counter()
        export_animation(open_frames({str(src)!r}), json.load(open({str(BAYER)!r})),
                         {str(tmp_path / "hd_out.mp4")!r})
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC),
                                               wintypes.DWORD]
        assert psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        print(json.dumps({{"peak_mb": pmc.PeakWorkingSetSize / 2**20,
                          "private_peak_mb": pmc.PeakPagefileUsage / 2**20,
                          "seconds": time.perf_counter() - t}}))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stderr
    m = json.loads(r.stdout.strip().splitlines()[-1])
    print(f"1080p 10 s export: peak {m['peak_mb']:.0f} MB, {m['seconds']:.1f} s")
    assert 50 < m["peak_mb"] < 1536 and m["private_peak_mb"] < 1536
    assert video_info(tmp_path / "hd_out.mp4").frames == 300


# -- UI ---------------------------------------------------------------------------------------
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


def test_ui_video_scrub_trim_and_export(win, tmp_path):
    assert win.open_image(CLIP)
    pb = win.playback
    assert pb.is_video and pb.count == 72 and pb.bar.in_button.isVisibleTo(win)
    assert win.wait_for_preview(60)
    pb.bar.slider.setValue(30)
    assert pb.index == 30 and win.wait_for_preview(60)
    assert np.array_equal(win.source, pb.src.frame(30))
    pb.set_frame(12)
    pb.set_in()
    pb.set_frame(35)
    pb.set_out()
    assert pb.range == (12, 36) and "In 13" in pb.bar.range_label.text()
    assert pb.export(tmp_path / "ui.mp4", "video", wait=True)
    info = video_info(pb.last_export)
    assert info.frames == 24 and info.audio == "aac"
    pb.clear_range()
    pb.bar.keep_audio.setChecked(False)
    pb.bar.set_quality("small")
    assert pb.bar.crf() == 26
    assert pb.export(tmp_path / "all.mp4", "video", wait=True)
    assert video_info(pb.last_export).frames == 72 and video_info(pb.last_export).audio is None
    win.remove_image()
    assert not pb.active and pb.range is None
