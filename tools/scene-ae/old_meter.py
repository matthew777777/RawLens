# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Python replica of the REMOVED AdaptiveDevelopmentExposure (2.4.67) for A/B.

Default tuning (headroom 1.0 / soft 0.85 / shoulder 1 / no centre weight).
The noise gate gets the simulator's true sigma (the app fitted it blindly),
which can only flatter the old meter.
"""
import math

import numpy as np

CLIP = 0.97
FLOOR = 1e-4


def _shoulder(x):
    t = (x - 0.9) / 0.8
    return np.where(x > 0.9, 0.9 + 0.8 * (1 - np.exp(-t)), x)


def _pct(s, f):
    return s[min(max(int((len(s) - 1) * f), 0), len(s) - 1)]


def analyze(values, sigma_fn=None, single_frame=True):
    s = np.sort(values[np.isfinite(values) & (values > FLOOR)].astype(np.float32))
    n = len(s)
    if n < 64:
        return 0.0
    guard = n
    while guard > 0 and s[guard - 1] >= CLIP:
        guard -= 1
    if guard < 64:
        guard = n
    s = _shoulder(s.astype(np.float64)).astype(np.float32)
    low, hi = _pct(s, 0.05), _pct(s, 0.95)
    sel = s[(s >= low) & (s <= hi)]
    log_avg = float(np.mean(np.log2(sel.astype(np.float64))))
    highlight = float(_pct(s, 0.995))
    spike = float(_pct(s[:guard], 0.99))
    broad = float(_pct(s[:guard], 0.95))
    mid = 2 ** log_avg
    mid_corr = math.log2(0.18 / mid)
    dr = math.log2(max(highlight, 1e-6) / max(mid, 1e-9))
    noise_limited = sigma_fn is not None and mid / sigma_fn(mid) < 10.0
    hdr_scene = (not noise_limited) and dr > 4.0 and broad > 0.05
    max_pos = 2.5 if hdr_scene else 1.5
    c = mid_corr
    c = min(c, math.log2(1.0 / max(spike, 1e-6)))
    c = min(c, math.log2(0.85 / max(broad, 1e-6)))
    c = max(c, min(mid_corr, 0.0))
    median, upper = float(_pct(s, 0.5)), float(_pct(s, 0.9))
    low_key = noise_limited or (median < 0.012 and upper < 0.05)
    if low_key and c > 0 and not hdr_scene:
        c *= 0.25
    if low_key and not noise_limited and not hdr_scene and c > 0:
        sp, br = max(spike, 1e-6), max(broad, 1e-6)
        if math.log2(sp / br) >= 2.0:
            tier = min(min(math.log2(0.18 / max(mid, 1e-9)), math.log2(4.0 / sp)),
                       min(math.log2(0.85 / br), 1.5))
            c = max(c, tier)
    return float(min(max(c, -1.5), max_pos))


def analyze_hdr(values):
    s = np.sort(values[np.isfinite(values) & (values > FLOOR)].astype(np.float64))
    n = len(s)
    if n < 64:
        return 0.0
    s = _shoulder(s)
    low, hi = _pct(s, 0.05), _pct(s, 0.95)
    sel = s[(s >= low) & (s <= hi)]
    log_avg = float(np.mean(np.log2(sel)))
    mid = 2 ** log_avg
    highlight, broad = float(_pct(s, 0.995)), float(_pct(s, 0.95))
    mid_corr = math.log2(0.18 / mid)
    c = mid_corr
    c = min(c, math.log2(16.0 / max(highlight, 1e-6)))
    c = min(c, math.log2(0.85 / max(broad, 1e-6)))
    dr = math.log2(max(highlight, 1e-6) / max(mid, 1e-9))
    c = min(c, 1.5 + max(0.0, dr - 4.0))
    c = max(c, min(mid_corr, 0.0))
    if float(_pct(s, 0.5)) < 0.012 and float(_pct(s, 0.9)) < 0.05 and c > 0:
        c *= 0.25
    return float(min(max(c, -1.5), 6.0))
