# SPDX-License-Identifier: Apache-2.0
"""DNG OpcodeList2 GainMap (lens shading, DNG 1.3 opcode 9): read it and apply it to a merged linear RGB image.

The camera's own shading correction, which a raw converter applies before demosaicing. Colour shading is part of it, so without it
corners and shadows take a tint. This is the lens map, not noise: plan section 8 forbids only noise metadata.
"""
import struct

import numpy as np


def gain_maps(path):
    """List of dicts (top, left, bottom, right, plane, planes, row_pitch, col_pitch, points (v, h), spacing, origin, map (planes, v, h))."""
    import tifffile
    raw = None
    with tifffile.TiffFile(path) as t:
        for p in t.pages:
            for q in [p] + list(p.pages or []):
                if 51009 in q.tags:
                    raw = q.tags[51009].value
                    break
    if raw is None:
        return []
    b = bytes(raw) if not isinstance(raw, bytes) else raw
    n, = struct.unpack(">I", b[:4])
    o, out = 4, []
    for _ in range(n):
        op, _ver, _flags, size = struct.unpack(">IIII", b[o:o + 16])
        o += 16
        d = b[o:o + size]
        o += size
        if op != 9:
            continue
        top, left, bottom, right, plane, planes, rp, cp, pv, ph = struct.unpack(">10I", d[:40])
        sv, sh, ov, oh = struct.unpack(">4d", d[40:72])
        mp, = struct.unpack(">I", d[72:76])
        g = np.frombuffer(d[76:76 + 4 * pv * ph * mp], ">f4").reshape(pv, ph, mp).transpose(2, 0, 1).astype(np.float64)
        out.append(dict(top=top, left=left, bottom=bottom, right=right, plane=plane, planes=planes, row_pitch=rp, col_pitch=cp,
                        spacing=(sv, sh), origin=(ov, oh), map=g))
    return out


def gain_at(m, H, W):
    """Gain of one GainMap on the full (H, W) raw grid (map coordinates are relative to the image, 0..1), bilinear, edges held."""
    from scipy.ndimage import map_coordinates
    pv, ph = m["map"].shape[1:]
    y = (np.arange(H) + 0.5) / H
    x = (np.arange(W) + 0.5) / W
    gy = np.clip((y - m["origin"][0]) / m["spacing"][0], 0, pv - 1)
    gx = np.clip((x - m["origin"][1]) / m["spacing"][1], 0, ph - 1)
    yy, xx = np.meshgrid(gy, gx, indexing="ij")
    return map_coordinates(m["map"][0], [yy, xx], order=1, mode="nearest")


def bayer_gains(path, H, W, offset=(0, 0)):
    """(R, G, B) gain planes on the RGGB-normalised raw grid (H, W): the four Bayer GainMaps, greens averaged. offset = (ox, oy) crop of to_rggb."""
    maps = gain_maps(path)
    if len(maps) < 4:
        return None
    ox, oy = offset
    G = {}
    for m in maps:
        full = gain_at(m, H + oy + 2, W + ox + 2)[oy:oy + H, ox:ox + W]
        G[(m["top"] - oy) % 2, (m["left"] - ox) % 2] = full
    return np.stack([G[(0, 0)], 0.5 * (G[(0, 1)] + G[(1, 0)]), G[(1, 1)]], -1)


def applied_fraction(gain_green, pre):
    """D65: the camera often applies a part of its own map before saving: pre ~ map ** alpha. alpha by least squares of log pre on
    log map (both quad grids, same shape); 0 when nothing was applied."""
    if pre is None:
        return 0.0
    x, y = np.log(gain_green).ravel(), np.log(pre).ravel()
    x, y = x - x.mean(), y - y.mean()
    return float(np.clip((x @ y) / max(x @ x, 1e-12), 0.0, 1.0))


def fit_applied_fraction(frames, masks, floor, gain_green, grid=4, size=384):
    """D65b: alpha with pre-applied gain = map ** alpha, from the noise of grid x grid crops. Each crop's variance at its own median
    level is compared with the centre's noise model at that level: v = g a m + g^2 b gives g; then log g = alpha log map (least
    squares through 0). Robust where a crop's own (a, b) fit collapses (dark or textured corners). gain_green: (H, W) map of green."""
    from . import pipeline
    H, W = frames[0].shape
    c = slice(H // 2 - size // 2, H // 2 + size // 2), slice(W // 2 - size // 2, W // 2 + size // 2)
    a0, b0 = pipeline.estimate_noise([f[c] for f in frames], [m[c] for m in masks], floor).mosaic()
    xs, ys = [], []
    for gy in range(grid):
        for gx in range(grid):
            y = int(round(gy * (H - size) / (grid - 1))) // 2 * 2
            x = int(round(gx * (W - size) / (grid - 1))) // 2 * 2
            cr = [f[y:y + size, x:x + size] for f in frames]
            try:
                a, b = pipeline.estimate_noise(cr, [m[y:y + size, x:x + size] for m in masks], floor).mosaic()
            except Exception:
                continue
            m = float(np.median(cr[0]))
            v = a * m + b
            mp = float(gain_green[y + size // 2, x + size // 2])
            if v <= 0 or m <= 0 or mp < 1.2:
                continue
            g = (-a0 * m + np.sqrt((a0 * m) ** 2 + 4 * max(b0, 1e-12) * v)) / (2 * max(b0, 1e-12)) if b0 > 1e-12 else v / (a0 * m)
            if g > 0:
                xs.append(np.log(mp)), ys.append(np.log(g))
    if len(xs) < 3:
        return 0.0
    x, y = np.array(xs), np.array(ys)
    return float(np.clip((x @ y) / (x @ x), 0.0, 1.0))
