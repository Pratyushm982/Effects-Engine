"""Per-node render context: scale, seed, frame and seeded randomness."""
from __future__ import annotations

import zlib
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RenderContext:
    scale: float = 1.0        # working size / full-resolution size
    seed: int = 0
    frame: int = 0
    node_id: str = ""
    full_size: tuple = (0, 0)  # (height, width) of the full-resolution source
    t: float = 0.0            # loop position 0-1 of an animation (0 for a still)
    state: dict | None = None  # per-node memory between frames (temporal effects)
    frame_index: int = 0      # frame number in a clip; `frame` (above) feeds rng() instead

    def rng(self, salt: str = "") -> np.random.Generator:
        """Deterministic generator for this node (and optional salt).

        The same seed, node id, frame and salt always give the same numbers.
        """
        key = zlib.crc32(f"{self.node_id}|{salt}".encode("utf-8"))
        return np.random.default_rng([int(self.seed) & 0xFFFFFFFF, key, int(self.frame)])

    def px(self, full_res_pixels: float, minimum: float = 1.0) -> float:
        """Convert a full-resolution pixel size to the working size."""
        return max(minimum, full_res_pixels * self.scale)
