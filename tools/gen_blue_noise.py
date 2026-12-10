"""Generate the blue-noise threshold texture with the void-and-cluster method
(Ulichney, 1993). Run once; the result is committed as engine/data/blue_noise_64.npy.

    .\\.venv\\Scripts\\python tools\\gen_blue_noise.py --size 64 --seed 1
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def gaussian_kernel(n: int, sigma: float) -> np.ndarray:
    """Toroidal Gaussian centred at (0, 0) on an n x n grid."""
    d = np.minimum(np.arange(n), n - np.arange(n)).astype(np.float64)
    g = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * sigma * sigma))
    return g


def void_and_cluster(n: int = 64, sigma: float = 1.5, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    kernel = gaussian_kernel(n, sigma)
    kf = np.fft.rfft2(kernel)

    def energy(bits):
        return np.fft.irfft2(np.fft.rfft2(bits) * kf, s=(n, n))

    def shifted(y, x):
        return np.roll(kernel, (y, x), axis=(0, 1))

    total = n * n
    ones = max(1, total // 10)
    bits = np.zeros((n, n), np.float64)
    bits.flat[rng.choice(total, ones, replace=False)] = 1.0

    # Phase 0: spread the initial points evenly (swap tightest cluster <-> largest void)
    e = energy(bits)
    for _ in range(total * 4):
        cy, cx = np.unravel_index(np.argmax(np.where(bits == 1, e, -np.inf)), e.shape)
        bits[cy, cx] = 0.0
        e -= shifted(cy, cx)
        vy, vx = np.unravel_index(np.argmin(np.where(bits == 0, e, np.inf)), e.shape)
        bits[vy, vx] = 1.0
        e += shifted(vy, vx)
        if (vy, vx) == (cy, cx):
            break
    proto = bits.copy()
    proto_e = e.copy()
    rank = np.zeros((n, n), np.int64)

    # Phase 1: remove points from the tightest clusters, ranks counting down
    bits, e = proto.copy(), proto_e.copy()
    for r in range(ones - 1, -1, -1):
        cy, cx = np.unravel_index(np.argmax(np.where(bits == 1, e, -np.inf)), e.shape)
        bits[cy, cx] = 0.0
        e -= shifted(cy, cx)
        rank[cy, cx] = r

    # Phase 2: fill the largest voids up to half, ranks counting up
    bits, e = proto.copy(), proto_e.copy()
    r = ones
    while r < total // 2:
        vy, vx = np.unravel_index(np.argmin(np.where(bits == 0, e, np.inf)), e.shape)
        bits[vy, vx] = 1.0
        e += shifted(vy, vx)
        rank[vy, vx] = r
        r += 1

    # Phase 3: invert; the tightest clusters of remaining zeros get the next ranks
    inv = 1.0 - bits
    e = energy(inv)
    while r < total:
        cy, cx = np.unravel_index(np.argmax(np.where(inv == 1, e, -np.inf)), e.shape)
        inv[cy, cx] = 0.0
        e -= shifted(cy, cx)
        rank[cy, cx] = r
        r += 1
    return ((rank + 0.5) / total).astype(np.float32)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=str(ROOT / "engine" / "data" / "blue_noise_64.npy"))
    a = ap.parse_args(argv)
    tex = void_and_cluster(a.size, seed=a.seed)
    assert len(np.unique(tex)) == a.size * a.size
    np.save(a.out, tex)
    print(f"wrote {a.out} ({a.size}x{a.size})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
