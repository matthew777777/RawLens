# SPDX-License-Identifier: Apache-2.0
"""Sub-pixel coverage of a burst on the green (quincunx) lattice: per tile, the largest hole left between green samples once the
reference (offset 0) and the frames' flows are placed. 1.0 = reference only / all frames on the same phase (deep hole = R/B site),
~0.7 = two ideal phases. Mirrors MobileMerge.holeFloor (CPU) -> blend_floor.comp."""
import numpy as np

_P = None


def probes(n=8):
    global _P
    if _P is None or _P.shape[0] != 2 * n * n:
        ys, xs = np.meshgrid((np.arange(n) + 0.5) / n, (np.arange(2 * n) + 0.5) / n, indexing='ij')
        _P = np.stack([xs.ravel(), ys.ravel()], 1)   # [0,2) x [0,1): one quincunx cell
    return _P


def hole(offsets):
    """offsets (..., S, 2) sample offsets incl. the reference 0 -> (...) largest hole (px)."""
    P = probes()
    d = P[None, :, None, :] - offsets.reshape(-1, 1, offsets.shape[-2], 2)   # (T, probes, S, 2)
    u = (d[..., 0] + d[..., 1]) / 2; v = (d[..., 0] - d[..., 1]) / 2
    dist = np.sqrt(2.0) * np.hypot(u - np.round(u), v - np.round(v))
    return dist.min(-1).max(-1).reshape(offsets.shape[:-2])


def floor_of(h, h0, h1):
    t = np.clip((h - h0) / (h1 - h0), 0, 1); return t * t * (3 - 2 * t)
