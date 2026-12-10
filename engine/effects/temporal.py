"""Time effects: they remember earlier frames of a clip or an animation.

Each one keeps its memory in `ctx.state` (a dict the frame renderer keeps for
one node while the frames are rendered in order). Without that memory (a
still picture, or the first frame) they show the picture unchanged, so they
are safe anywhere in a stack.

Memory is tied to the frame number: frame k continues from frame k-1;
rendering frame k again (a setting changed) restarts from the memory before
k; any other jump (scrubbing) starts fresh.
"""
from __future__ import annotations

import cv2
import numpy as np

from engine.core import Choice, Color, Int, effect
from engine.core.params import hex_to_rgb01
from engine.dither.common import pct

from ._filters import f32


def _base(img, ctx):
    """The memory to continue from (None = start fresh) and a function that
    stores the new memory for this frame."""
    st = ctx.state
    if st is None:
        return None, lambda acc: None
    k = int(ctx.frame_index)
    prev = None
    if st.get("shape") == img.shape:
        if st.get("i") == k - 1:
            prev = st.get("acc")
        elif st.get("i") == k:
            prev = st.get("before")

    def keep(acc):
        st.update(i=k, shape=img.shape, before=prev, acc=acc)
    return prev, keep


def _luma(img):
    return f32(img[..., 0] * 0.299 + img[..., 1] * 0.587 + img[..., 2] * 0.114)


@effect(id="time.trails", label="Trails", category="Time", order=1,
        summary="Moving things leave a fading trail", time_budget_s=0.5, scale_tolerance=0.01)
class Trails:
    """Mixes each frame with the frames before it, so motion leaves ghost
    trails. Needs a video, GIF or animation (a still is unchanged)."""

    params = [pct("length", 70, "Length", hi=98,
                  help="How long the trails last: the share of the last frame kept."),
              Choice("mode", ["mix", "lighten", "darken"], "mix", label="Mode",
                     labels={"mix": "Mix", "lighten": "Lighten", "darken": "Darken"},
                     help="Mix: soft ghosting. Lighten: bright things streak. "
                          "Darken: dark things streak.")]

    def apply(self, img, p, ctx):
        prev, keep = _base(img, ctx)
        if prev is None:
            keep(img.copy())
            return img
        k = np.float32(p["length"] / 100.0)
        if p["mode"] == "lighten":
            acc = np.maximum(img, prev * k + img * (1 - k))
        elif p["mode"] == "darken":
            acc = np.minimum(img, prev * k + img * (1 - k))
        else:
            acc = prev * k + img * (1 - k)
        acc = f32(acc)
        keep(acc)
        return acc


@effect(id="time.afterglow", label="Afterglow", category="Time", order=2,
        summary="Bright parts glow on after they move", time_budget_s=0.5,
        scale_tolerance=0.02)
class Afterglow:
    """Bright parts of each frame leave a glow that fades over the next
    frames, like a phosphor screen. Needs a video, GIF or animation."""

    params = [pct("threshold", 60, "Threshold", help="How bright a part must be to glow."),
              pct("decay", 80, "Persistence", hi=98, help="How slowly the glow fades."),
              pct("strength", 80, "Strength", hi=200),
              Color("color", "#ffffff", label="Tint",
                    help="Color of the glow (white keeps the picture's colors).")]

    def apply(self, img, p, ctx):
        prev, keep = _base(img, ctx)
        th = p["threshold"] / 100.0
        bright = np.clip((_luma(img) - th) / max(1e-3, 1.0 - th), 0.0, 1.0)[..., None] * img
        if prev is None:
            keep(f32(bright))
            return img
        glow = f32(np.maximum(bright, prev * np.float32(p["decay"] / 100.0)))
        keep(glow)
        tint = np.array(hex_to_rgb01(p["color"]), np.float32)
        add = (glow - bright) * tint * np.float32(p["strength"] / 100.0)
        return f32(1.0 - (1.0 - img) * (1.0 - np.clip(add, 0.0, 1.0)))   # screen


@effect(id="time.strobe", label="Strobe", category="Time", order=3,
        summary="Stutter (hold frames) and flashes", time_budget_s=0.5, scale_tolerance=0.02)
class Strobe:
    """Holds each frame for a few frames (a choppy, low-frame-rate look) and
    can flash every few frames. Needs a video, GIF or animation."""

    params = [Int("hold", 1, 24, 2, label="Hold frames",
                  help="Each shown frame stays for this many frames."),
              Int("every", 2, 120, 8, label="Flash every",
                  help="A flash every this many frames."),
              pct("flash", 0, "Flash", help="How strong the flash is (0: no flash)."),
              Color("color", "#ffffff", label="Flash color")]

    def apply(self, img, p, ctx):
        st = ctx.state
        if st is None:
            return img
        k = int(ctx.frame_index)
        hold = int(p["hold"])
        start = k - k % hold
        out = img
        if hold > 1:
            held = st.get("held")
            if (k != start and held is not None and held[0] == start
                    and held[1].shape == img.shape):
                out = held[1]
            else:                       # first frame of a hold (or no memory of it)
                st["held"] = (start, img.copy())
        if p["flash"] > 0 and k % int(p["every"]) == 0:
            c = np.array(hex_to_rgb01(p["color"]), np.float32)
            a = np.float32(p["flash"] / 100.0)
            out = f32(out * (1 - a) + c * a)
        return out


@effect(id="time.datamosh", label="Datamosh", category="Time", order=4,
        summary="Motion smears the old picture (broken-video look)", time_budget_s=1.5,
        scale_tolerance=0.03)
class Datamosh:
    """Moves the previous frame's pixels along the new frame's motion instead
    of showing the new frame, like a video that lost its key frames. Needs a
    video, GIF or animation."""

    params = [pct("amount", 85, "Amount", help="How much of the smeared picture is kept."),
              Int("block", 1, 64, 16, label="Block size", pixel_unit=True,
                  help="Motion moves in square blocks (1: smooth)."),
              Int("refresh", 0, 300, 0, label="Clean frame every",
                  help="Show a clean frame every this many frames (0: never)."),
              pct("motion", 100, "Motion", hi=300, help="Exaggerates the movement.")]

    def apply(self, img, p, ctx):
        st = ctx.state
        if st is None:
            return img
        k = int(ctx.frame_index)
        prev_out = prev_in = None
        if st.get("shape") == img.shape:
            if st.get("i") == k - 1:
                prev_out, prev_in = st.get("acc"), st.get("src")
            elif st.get("i") == k:
                prev_out, prev_in = st.get("before"), st.get("before_src")
        refresh = int(p["refresh"])
        if prev_out is None or (refresh and k % refresh == 0):
            out = img
        else:
            flow = self._flow(prev_in, img, ctx)
            flow *= np.float32(p["motion"] / 100.0)
            b = max(1, int(round(p["block"])))
            h, w = img.shape[:2]
            if b > 1:
                small = cv2.resize(flow, (max(1, w // b), max(1, h // b)),
                                   interpolation=cv2.INTER_AREA)
                flow = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
            gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            warped = cv2.remap(prev_out, gx + flow[..., 0], gy + flow[..., 1],
                               interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            a = np.float32(p["amount"] / 100.0)
            out = f32(warped * a + img * (1 - a))
        st.update(i=k, shape=img.shape, before=prev_out, before_src=prev_in, acc=out,
                  src=img.copy())
        return out

    @staticmethod
    def _flow(prev, cur, ctx):
        """Backward motion (where each pixel of `cur` was in `prev`), worked
        out on a picture at most 480 px wide, then scaled up."""
        h, w = cur.shape[:2]
        f = min(1.0, 480.0 / max(h, w))
        sw, sh = max(8, int(w * f)), max(8, int(h * f))

        def gray(x):
            g = (np.clip(_luma(x), 0, 1) * 255).astype(np.uint8)
            return cv2.resize(g, (sw, sh), interpolation=cv2.INTER_AREA)
        flow = cv2.calcOpticalFlowFarneback(gray(cur), gray(prev), None, 0.5, 3, 15, 3, 5,
                                            1.2, 0)
        flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
        flow[..., 0] *= w / sw
        flow[..., 1] *= h / sh
        return flow
