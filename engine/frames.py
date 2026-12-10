"""Frames: multi-frame sources and rendering a stack frame by frame.

A frame source gives `count` frames of one size, each with a duration (ms):

- `StillFrames`: one picture repeated (moving-pixel animation of a still; the
  settings' `animate` block sets the frame count and fps),
- `GifFrames`: the composited frames of an animated GIF,
- `SequenceFrames`: a folder of numbered images, loaded one at a time,
- `VideoFrames`: a video (MP4, MOV, WebM …) decoded as it is read, with an
  optional in/out range.

Frame i is rendered with `animate.frame_settings(settings, i, count)`: the
seed policy, the moving parameters and the loop position t = i / count.

    src = open_frames("in.gif")                   # or StillFrames(img, 24, 12)
    img = render_frame(src, settings, 5)
    export_animation(src, settings, "out.gif")   # or "out.mp4", kind="sequence" / "frame"
"""
from __future__ import annotations

import logging
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .animate import DEFAULTS, frame_settings
from .core.pipeline import Pipeline
from .io.image_io import ImageLoadError, ImageSaveError, load_image

EXPORT_KINDS = ("gif", "sequence", "frame", "video")
VIDEO_OUT_EXTS = (".mp4", ".mov", ".m4v")
GIF_MAX_FRAMES = 1000      # a GIF is built in memory
log = logging.getLogger(__name__)


class Cancelled(Exception):
    """An export was cancelled; nothing was left behind."""


class FrameSource:
    kind = "frames"
    count: int = 1
    durations: list[int]
    loop: int | None = 0
    name: str = ""

    def frame(self, i: int) -> np.ndarray:  # pragma: no cover - overridden
        raise NotImplementedError

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.frame(0).shape[:2]
        return w, h

    @property
    def fps(self) -> float:
        avg = sum(self.durations) / max(1, len(self.durations))
        return 1000.0 / avg if avg else float(DEFAULTS["fps"])

    @property
    def is_animated(self) -> bool:
        return self.count > 1

    def fresh(self) -> "FrameSource":
        """A source that can be read from another thread (videos open a second
        decoder; the others are safe to share)."""
        return self


class StillFrames(FrameSource):
    kind = "still"

    def __init__(self, img: np.ndarray, frames: int = 24, fps: float = 12.0, name: str = ""):
        self.img = img
        self.count = max(1, int(frames))
        self.durations = [int(round(1000.0 / max(1e-3, fps)))] * self.count
        self.loop = 0
        self.name = name

    def frame(self, i: int) -> np.ndarray:
        return self.img

    @property
    def size(self):
        return self.img.shape[1], self.img.shape[0]


class GifFrames(FrameSource):
    kind = "gif"

    def __init__(self, path):
        from .io.gif_io import read_gif
        self.path = Path(path)
        self.frames, self.durations, self.loop = read_gif(path)
        self.count = len(self.frames)
        self.name = self.path.name

    def frame(self, i: int) -> np.ndarray:
        return self.frames[int(i) % self.count]


class SequenceFrames(FrameSource):
    """Frames read on demand (the last one is kept). Every frame must have the
    first frame's size."""
    kind = "sequence"

    def __init__(self, folder, fps: float = 12.0):
        from .io.sequence_io import list_sequence
        self.path = Path(folder)
        self.files = list_sequence(folder)
        self.count = len(self.files)
        self.durations = [int(round(1000.0 / fps))] * self.count
        self.loop = 0
        self.name = self.path.name
        self._last = (None, None)
        self._size = None
        first = self.frame(0)
        self._size = first.shape[:2]

    def frame(self, i: int) -> np.ndarray:
        i = int(i) % self.count
        if self._last[0] == i:
            return self._last[1]
        img = load_image(self.files[i])
        if self._size is not None and img.shape[:2] != self._size:
            raise ImageLoadError(f"{self.files[i].name} is {img.shape[1]}x{img.shape[0]}; "
                                 f"the sequence is {self._size[1]}x{self._size[0]}")
        self._last = (i, img)
        return img


class VideoFrames(FrameSource):
    """A video's frames start..end-1 (frame 0 of this source is `start`),
    decoded on demand: reading in order streams, other frames seek."""
    kind = "video"

    def __init__(self, path, start: int = 0, end: int | None = None, info=None):
        from .io.video_io import video_info
        self.path = Path(path)
        self.info = info or video_info(path)
        total = self.info.frames
        self.start = min(max(0, int(start)), total - 1)
        self.end = total if end is None else min(max(self.start + 1, int(end)), total)
        self.count = self.end - self.start
        self.durations = [int(round(1000.0 / self.info.fps))] * self.count
        self.loop = 0
        self.name = self.path.name
        self._reader = None

    @property
    def total(self) -> int:
        return self.info.frames

    @property
    def fps(self) -> float:
        return self.info.fps

    @property
    def size(self):
        return self.info.size

    def frame(self, i: int) -> np.ndarray:
        from .io.video_io import VideoReader
        if self._reader is None:
            self._reader = VideoReader(self.path, self.info)
        return self._reader.frame(self.start + min(max(0, int(i)), self.count - 1))

    def with_range(self, start: int = 0, end: int | None = None) -> "VideoFrames":
        """The same video with another in/out range (frame numbers of the whole clip)."""
        return VideoFrames(self.path, start, end, self.info)

    def fresh(self) -> "VideoFrames":
        return VideoFrames(self.path, self.start, self.end, self.info)

    def close(self):
        if self._reader is not None:
            self._reader.close()
            self._reader = None


def open_frames(path, settings: dict | None = None) -> FrameSource:
    """A frame source for a file or folder: an animated GIF, a folder of images,
    a video, or a still repeated for the settings' animate block (1 frame when
    there is none)."""
    p = Path(path)
    from .io.video_io import is_video
    if is_video(p):
        return VideoFrames(p)
    if p.is_dir():
        return SequenceFrames(p, (settings or {}).get("animate", {}).get("fps", DEFAULTS["fps"]))
    from .io.gif_io import is_animated
    if is_animated(p):
        return GifFrames(p)
    anim = (settings or {}).get("animate")
    img = load_image(p)
    if anim:
        return StillFrames(img, anim["frames"], anim["fps"], p.name)
    return StillFrames(img, 1, DEFAULTS["fps"], p.name)


def is_multi_frame(path, settings: dict | None = None) -> bool:
    p = Path(path)
    if p.is_dir():
        return True
    from .io.video_io import is_video
    if is_video(p):
        return True
    from .io.gif_io import is_animated
    return is_animated(p) or bool((settings or {}).get("animate"))


# -- rendering ----------------------------------------------------------------------------
def render_frame(src: FrameSource, settings: dict, i: int, scale: float = 1.0,
                 pipeline: Pipeline | None = None) -> np.ndarray:
    """Frame i rendered at `scale` of full size (a still's pipeline cache is
    reused when one is given)."""
    s = frame_settings(settings, i, src.count)
    img = src.frame(i)
    if pipeline is None:
        pipeline = Pipeline()
    if pipeline.source is not img:
        pipeline.set_source(img)
    return pipeline.render(s, scale)


def render_frames(src: FrameSource, settings: dict, scale: float = 1.0, start: int = 0,
                  stop: int | None = None, progress=None, cancelled=None):
    """Yield (i, image) for frames start..stop-1 in order. Temporal effects see
    the frames before (their state is kept for the run)."""
    stop = src.count if stop is None else min(stop, src.count)
    pipe = Pipeline()
    pipe.frame_state = {}
    total = max(0, stop - start)
    for k, i in enumerate(range(start, stop)):
        if cancelled is not None and cancelled():
            raise Cancelled()
        yield i, render_frame(src, settings, i, scale, pipe)
        if progress is not None:
            progress(k + 1, total)


def _frame_durations(src: FrameSource, settings: dict) -> list[int]:
    anim = settings.get("animate")
    if src.kind == "still" and anim:
        return [int(round(1000.0 / anim["fps"]))] * src.count
    return list(src.durations)


def _kind_for(p: Path) -> str:
    ext = p.suffix.lower()
    if ext == ".gif":
        return "gif"
    if ext in VIDEO_OUT_EXTS:
        return "video"
    return "sequence" if not ext else "frame"


def export_animation(src: FrameSource, settings: dict, path, kind: str | None = None,
                     gif_palette: str = "global", frame: int = 0, scale: float = 1.0,
                     pattern: str | None = None, export_options=None, progress=None,
                     cancelled=None, crf: int | None = None,
                     keep_audio: bool = True) -> Path:
    """Render and write the animation.

    kind "gif" (default for a .gif path): an animated GIF that keeps the
    durations and the loop count; "sequence": PNG files in the folder `path`;
    "frame": frame `frame` alone, through `export_image` with `export_options`;
    "video" (default for .mp4/.mov): H.264 MP4 at quality `crf`, streamed
    frame by frame, with the source video's sound when `keep_audio`.
    `scale` < 1 renders smaller. `progress(done, total)`, `cancelled()`.
    A cancel or an error leaves nothing behind (GIFs are written to a temp
    file and renamed; a new sequence folder is removed, files written into an
    existing folder are deleted). Returns the GIF, the folder or the image."""
    from .core.settings import validate_settings
    settings = validate_settings(settings)
    p = Path(path)
    kind = kind or _kind_for(p)
    if kind not in EXPORT_KINDS:
        raise ImageSaveError(f"unknown export kind {kind!r}")
    src = src.fresh()
    if kind == "frame":
        from .io.image_io import export_image
        img = render_frame(src, settings, frame, scale)
        return export_image(img, p, export_options, frame_settings(settings, frame, src.count))
    total = src.count
    if kind == "video":
        return _export_video(src, settings, p, scale, crf, keep_audio, progress, cancelled)
    if kind == "gif":
        from .io.gif_io import write_gif
        if total > GIF_MAX_FRAMES:
            raise ImageSaveError(f"{total} frames is too many for a GIF (at most "
                                 f"{GIF_MAX_FRAMES}); export an MP4 or trim the clip")

        def step(done, _n):          # rendering is 90 % of the work, encoding 10 %
            if progress is not None:
                progress(done, total)

        frames = [img for _i, img in render_frames(src, settings, scale, progress=step,
                                                   cancelled=cancelled)]
        loop = settings.get("animate", {}).get("loop", 0) if src.kind == "still" else src.loop
        return write_gif(frames, p, _frame_durations(src, settings), loop, gif_palette,
                         cancelled=cancelled)
    from .io.sequence_io import DEFAULT_PATTERN, write_frame
    pattern = pattern or DEFAULT_PATTERN
    created = not p.exists()
    p.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    tmpdir = Path(tempfile.mkdtemp(prefix=".tmp_seq_", dir=p))
    try:
        for i, img in render_frames(src, settings, scale, progress=progress,
                                    cancelled=cancelled):
            written.append(write_frame(img, tmpdir, pattern, i))
        for f in written:
            os.replace(f, p / f.name)
    except BaseException:
        shutil.rmtree(tmpdir, ignore_errors=True)
        if created:
            shutil.rmtree(p, ignore_errors=True)
        raise
    shutil.rmtree(tmpdir, ignore_errors=True)
    return p


def _out_fps(src: FrameSource, settings: dict) -> float:
    anim = settings.get("animate")
    if src.kind == "still" and anim:
        return float(anim["fps"])
    return float(src.fps)


def _export_video(src, settings, p: Path, scale, crf, keep_audio, progress, cancelled) -> Path:
    from .io.video_io import DEFAULT_CRF, VideoWriter, mux_audio, temp_path
    if p.suffix.lower() not in VIDEO_OUT_EXTS:
        raise ImageSaveError(f"video export writes MP4 (.mp4, .mov, .m4v), not {p.suffix!r}")
    if not p.parent.is_dir():
        raise ImageSaveError(f"Folder not found: {p.parent}")
    fps = _out_fps(src, settings)
    tmp = temp_path(p)
    writer = None
    try:
        for _i, img in render_frames(src, settings, scale, progress=progress,
                                     cancelled=cancelled):
            if writer is None:
                writer = VideoWriter(tmp, (img.shape[1], img.shape[0]), fps,
                                     DEFAULT_CRF if crf is None else crf)
            writer.write(img)
        writer.close()
        if cancelled is not None and cancelled():
            raise Cancelled()
        info = getattr(src, "info", None)
        if keep_audio and info is not None and info.audio:
            tmp2 = temp_path(p)
            if mux_audio(tmp, src.path, tmp2, src.start / info.fps, src.count / info.fps):
                os.replace(tmp2, tmp)
            else:
                log.warning("could not copy the sound of %s; the video has no sound", src.name)
        os.replace(tmp, p)
    except BaseException:
        if writer is not None:
            writer.abort()
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
    finally:
        src_close = getattr(src, "close", None)
        if src_close is not None:
            src_close()
    return p


__all__ = ["Cancelled", "FrameSource", "StillFrames", "GifFrames", "SequenceFrames",
           "VideoFrames",
           "open_frames", "is_multi_frame", "render_frame", "render_frames",
           "export_animation"]
