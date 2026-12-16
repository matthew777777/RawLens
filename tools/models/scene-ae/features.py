# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Meter features. MUST stay bit-for-bit in step with SceneExposureMeter.kt.

Input: normalised camera-linear samples (CFA sites or 1:2:1 RGB votes)
with their position in the metered region, the data's clip ceiling, the
capture EV100 (optional) and the tap/centre focus point (optional).
"""
from __future__ import annotations

import math

import numpy as np

LOG_FLOOR = -14.0
HIST_BINS = 48
HIST_LO, HIST_HI = -14.0, 4.0
GRID_X, GRID_Y = 8, 6
PERCENTILES = (0.01, 0.10, 0.25, 0.50, 0.75, 0.90, 0.99, 0.999)
CLIP_FRACTION_OF_CEILING = 0.97
GREY_AT_CORRECT = 0.127
FOCUS_RADIUS = 0.15
SKY_PROTECTION_DEFAULT = 0.85
N_FEATURES = HIST_BINS + GRID_X * GRID_Y + 2 + len(PERCENTILES) + 2 + 2 + 4 + 1


def features(values: np.ndarray, xs: np.ndarray, ys: np.ndarray, *,
             ev100: float | None, focus: tuple[float, float] | None,
             sky: float = SKY_PROTECTION_DEFAULT) -> np.ndarray:
    """values float32 (n,), xs/ys in [0,1) region-normalised; returns float64 (N_FEATURES,)."""
    v = values.astype(np.float64)
    n = v.size
    pos = np.maximum(v, 0.0)
    lg = np.log2(np.maximum(v, 2.0 ** LOG_FLOOR))
    out = np.zeros(N_FEATURES, np.float64)
    o = 0
    # 1) log histogram (fractions)
    idx = np.floor((lg - HIST_LO) / ((HIST_HI - HIST_LO) / HIST_BINS)).astype(np.int64)
    idx = np.clip(idx, 0, HIST_BINS - 1)
    out[o:o + HIST_BINS] = np.bincount(idx, minlength=HIST_BINS) / n
    o += HIST_BINS
    # 2) grid of cell means relative to the frame mean
    mean = float(pos.mean())
    lmean = math.log2(max(mean, 2.0 ** LOG_FLOOR))
    cx = np.minimum((xs * GRID_X).astype(np.int64), GRID_X - 1)
    cy = np.minimum((ys * GRID_Y).astype(np.int64), GRID_Y - 1)
    cell = cy * GRID_X + cx
    sums = np.bincount(cell, weights=pos, minlength=GRID_X * GRID_Y)
    cnts = np.bincount(cell, minlength=GRID_X * GRID_Y)
    for c in range(GRID_X * GRID_Y):
        if cnts[c] > 0:
            m = sums[c] / cnts[c]
            out[o + c] = min(max(math.log2(max(m, 2.0 ** LOG_FLOOR)) - lmean, -8.0), 8.0)
    o += GRID_X * GRID_Y
    # 3) frame levels
    out[o] = lmean
    out[o + 1] = float(lg.mean())
    o += 2
    s = np.sort(lg)
    for p in PERCENTILES:
        out[o] = s[min(max(int((n - 1) * p), 0), n - 1)]
        o += 1
    # 4) clipping
    ceiling = max(1.0, float(v.max()))
    out[o] = float(np.count_nonzero(v >= CLIP_FRACTION_OF_CEILING * ceiling)) / n
    out[o + 1] = math.log2(ceiling)
    o += 2
    # 5) absolute scene level (EV100 of the frame's geometric mean)
    if ev100 is not None:
        out[o] = (ev100 + float(lg.mean()) - math.log2(GREY_AT_CORRECT)) / 8.0
        out[o + 1] = 1.0
    o += 2
    # 6) focus
    if focus is not None:
        fx, fy = focus
        out[o], out[o + 1], out[o + 2] = 1.0, fx, fy
        sel = (np.abs(xs - fx) < FOCUS_RADIUS) & (np.abs(ys - fy) < FOCUS_RADIUS)
        if sel.any():
            m = float(pos[sel].mean())
            out[o + 3] = min(max(math.log2(max(m, 2.0 ** LOG_FLOOR)) - lmean, -8.0), 8.0)
    o += 4
    # 7) user bias: sky protection slider, log2(default / value) (0 = default)
    out[o] = math.log2(SKY_PROTECTION_DEFAULT / sky)
    o += 1
    assert o == N_FEATURES
    return out


def cfa_samples(cfa: np.ndarray, stride: int):
    """Odd linear stride over the CFA, like the Kotlin meter (both Bayer columns)."""
    h, w = cfa.shape
    flat = cfa.reshape(-1)
    idx = np.arange(0, flat.size, stride)
    x = (idx % w + 0.5) / w
    y = (idx // w + 0.5) / h
    return flat[idx], x, y
