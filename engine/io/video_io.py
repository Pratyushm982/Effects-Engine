"""Video in and out through the ffmpeg program bundled with imageio-ffmpeg (D44).

Frames are streamed: a reader decodes one frame at a time, so memory does not
grow with the clip's length. ffmpeg runs as a separate program (a subprocess);
it is only needed when a video is opened or written.

    info = video_info("clip.mp4")             # size, fps, frames, duration, audio
    with VideoReader("clip.mp4") as r:        # frames in order, or r.frame(i) to seek
        for img in r: ...
    w = VideoWriter("out.mp4", (w, h), fps, crf=18)
    w.write(img) ...; w.close()               # then mux_audio(...) for the sound
"""
from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .image_io import ImageLoadError, ImageSaveError

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"}
DEFAULT_CRF = 18           # x264 quality: 0 lossless … 51 worst; 18 looks clean
CRF_RANGE = (0, 51)


def is_video(path) -> bool:
    return Path(path).suffix.lower() in VIDEO_EXTS


def ffmpeg_exe() -> str:
    """Path of the ffmpeg program (bundled with the app or with imageio-ffmpeg)."""
    try:
        import imageio_ffmpeg
    except ImportError:  # pragma: no cover - the requirement is pinned
        raise ImageLoadError("Video needs the imageio-ffmpeg package") from None
    return imageio_ffmpeg.get_ffmpeg_exe()


def _no_window() -> dict:
    """Keep ffmpeg's console window from flashing up in the windowed app."""
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


@dataclass
class VideoInfo:
    path: Path
    size: tuple[int, int]        # (width, height) as decoded (rotation applied)
    fps: float
    duration: float              # seconds
    frames: int                  # estimated from duration × fps (±1)
    audio: str | None            # audio codec name, None when there is no sound


def video_info(path) -> VideoInfo:
    import imageio_ffmpeg
    p = Path(path)
    if not p.is_file():
        raise ImageLoadError(f"File not found: {p}")
    gen = imageio_ffmpeg.read_frames(str(p))
    try:
        meta = next(gen)
    except (RuntimeError, OSError, StopIteration) as e:
        raise ImageLoadError(f"Could not read video {p.name}: {e}") from None
    finally:
        gen.close()
    fps = float(meta.get("fps") or 0) or 25.0
    duration = float(meta.get("duration") or 0)
    frames = max(1, int(round(duration * fps)))
    w, h = meta["size"]
    return VideoInfo(p, (int(w), int(h)), fps, duration, frames, meta.get("audio_codec"))


class VideoReader:
    """Decodes RGB frames in order; `frame(i)` seeks when i is not the next
    frame (restarting ffmpeg at that time). The last frame read is kept, and
    past the end of the stream the last frame is repeated (the frame count is
    an estimate)."""

    def __init__(self, path, info: VideoInfo | None = None, start: int = 0):
        self.info = info or video_info(path)
        self.path = Path(path)
        self._gen = None
        self._next = 0            # index of the frame the open stream gives next
        self._last = (None, None)
        self._start = start

    def _open(self, i: int):
        import imageio_ffmpeg
        self.close()
        fps = self.info.fps
        # seek on the input (fast); half a frame early so frame i is the first one out
        t = max(0.0, (i - 0.5) / fps)
        params = ["-ss", f"{t:.6f}"] if i > 0 else None
        self._gen = imageio_ffmpeg.read_frames(str(self.path), input_params=params)
        next(self._gen)  # metadata
        self._next = i

    def frame(self, i: int) -> np.ndarray:
        i = max(0, int(i))
        if self._last[0] == i:
            return self._last[1]
        if self._gen is None or i != self._next:
            if self._gen is not None and self._next < i <= self._next + 8:
                while self._next < i:     # a few frames ahead: decode through
                    self._read()
            else:
                self._open(i)
        img = self._read()
        self._last = (i, img)
        return img

    def _read(self) -> np.ndarray:
        w, h = self.info.size
        try:
            buf = next(self._gen)
        except StopIteration:
            buf = None
        self._next += 1
        if buf is None or len(buf) < w * h * 3:
            if self._last[1] is not None:
                return self._last[1]
            raise ImageLoadError(f"{self.path.name}: no frame at {self._next - 1}")
        return np.frombuffer(buf, np.uint8)[: w * h * 3].reshape(h, w, 3).copy()

    def __iter__(self):
        for i in range(self._start, self.info.frames):
            yield self.frame(i)

    def close(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):  # pragma: no cover - best effort
        try:
            self.close()
        except Exception:
            pass


def even_size(w: int, h: int) -> tuple[int, int]:
    """H.264 in yuv420p needs even dimensions: drop the last odd row/column."""
    return max(2, w - (w % 2)), max(2, h - (h % 2))


class VideoWriter:
    """Streams RGB frames into an H.264 MP4 (yuv420p, CRF quality). Frames
    with odd sizes lose their last row/column; RGBA is put on black."""

    def __init__(self, path, size: tuple[int, int], fps: float, crf: int = DEFAULT_CRF,
                 preset: str = "medium"):
        import imageio_ffmpeg
        self.path = Path(path)
        self.size = even_size(*size)
        crf = int(min(max(int(crf), CRF_RANGE[0]), CRF_RANGE[1]))
        self._gen = imageio_ffmpeg.write_frames(
            str(self.path), self.size, fps=float(fps), codec="libx264", quality=None,
            macro_block_size=1, pix_fmt_out="yuv420p", ffmpeg_log_level="error",
            output_params=["-crf", str(crf), "-preset", preset, "-movflags", "+faststart"])
        self._gen.send(None)
        self.count = 0

    def write(self, img: np.ndarray) -> None:
        if img.ndim == 3 and img.shape[2] == 4:
            a = img[..., 3:4].astype(np.uint16)
            img = (img[..., :3].astype(np.uint16) * a // 255).astype(np.uint8)
        elif img.ndim == 2:
            img = np.repeat(img[..., None], 3, axis=2)
        w, h = self.size
        if img.shape[0] < h or img.shape[1] < w:
            raise ImageSaveError(f"frame {self.count} is {img.shape[1]}x{img.shape[0]}, "
                                 f"the video is {w}x{h}")
        self._gen.send(np.ascontiguousarray(img[:h, :w, :3]))
        self.count += 1

    def close(self) -> None:
        if self._gen is not None:
            gen, self._gen = self._gen, None
            gen.close()

    def abort(self) -> None:
        """Stop ffmpeg and delete the unfinished file."""
        try:
            self.close()
        except Exception:
            pass
        _unlink(self.path)


def _unlink(p: Path) -> None:
    try:
        p.unlink()
    except FileNotFoundError:
        pass
    except OSError:  # pragma: no cover - file still locked; try once more later
        pass


def mux_audio(video: Path, source: Path, out: Path, start_s: float = 0.0,
              duration_s: float | None = None) -> bool:
    """Copy `source`'s sound (from start_s, for duration_s) into `video`,
    writing `out`. The sound is copied as it is; if MP4 cannot hold it, it is
    re-encoded to AAC. Returns False when that fails too (`out` not written)."""
    src_in = ["-ss", f"{start_s:.6f}"] if start_s > 0 else []
    if duration_s is not None:
        src_in += ["-t", f"{duration_s:.6f}"]
    base = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", str(video),
            *src_in, "-i", str(source), "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy"]
    tail = ["-shortest", "-movflags", "+faststart", str(out)]
    for audio in (["-c:a", "copy"], ["-c:a", "aac", "-b:a", "192k"]):
        r = subprocess.run(base + audio + tail, capture_output=True, **_no_window())
        if r.returncode == 0 and out.is_file() and out.stat().st_size > 0:
            return True
        _unlink(out)
    return False


def temp_path(final: Path, suffix: str = ".mp4") -> Path:
    """A hidden temp file name next to `final` (same drive, so it can be renamed)."""
    fd, name = tempfile.mkstemp(prefix=".tmp_e2_", suffix=suffix, dir=final.parent)
    os.close(fd)
    return Path(name)


__all__ = ["VIDEO_EXTS", "DEFAULT_CRF", "VideoInfo", "VideoReader", "VideoWriter",
           "even_size", "ffmpeg_exe", "is_video", "mux_audio", "temp_path", "video_info"]
