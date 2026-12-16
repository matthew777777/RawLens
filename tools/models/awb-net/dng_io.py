# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read a DNG into what the white balance network sees.

Canonical space: camera RGB -> XYZ through the inverse of the DNG's D65
ColorMatrix -> linear sRGB primaries. A D65 light is (1,1,1) there for every
camera, so one network serves all sensors. A light of chromaticity xy has
canonical colour S @ XYZ(xy) (darktable's colour-calibration convention, D65
matrix only); in the app the camera neutral is CM_D65 @ S^-1 @ canonical.
"""
import datetime
import math

import numpy as np
import rawpy
import tifffile

# XYZ (D65 white) -> linear sRGB
S = np.array([[3.2404542, -1.5371385, -0.4985314],
              [-0.9692660, 1.8760108, 0.0415560],
              [0.0556434, -0.2040259, 1.0572252]])
D65_ILLUMINANTS = {21, 20, 22}  # D65, D55, D75: take the daylight one
GRID = 64  # cells along the long side
CLIP = 0.95


def _num(v):
    if isinstance(v, (tuple, list)):
        if len(v) == 2 and all(isinstance(a, int) for a in v):
            return v[0] / v[1] if v[1] else None
        return _num(v[0])
    return float(v)


def _rationals(v):
    v = list(v)
    if v and isinstance(v[0], (tuple, list)):
        return [a / b if b else 0.0 for a, b in v]
    if len(v) % 2 == 0 and all(isinstance(a, int) for a in v) and len(v) in (18, 6):
        return [v[i] / v[i + 1] if v[i + 1] else 0.0 for i in range(0, len(v), 2)]
    return [float(a) for a in v]


def tags(path):
    out = {}
    with tifffile.TiffFile(path) as tf:
        t = tf.pages[0].tags
        def get(code):
            return t[code].value if code in t else None
        cm1, cm2 = get(50721), get(50722)
        il1, il2 = get(50778), get(50779)
        out["cm1"] = np.array(_rationals(cm1)).reshape(3, 3) if cm1 is not None else None
        out["cm2"] = np.array(_rationals(cm2)).reshape(3, 3) if cm2 is not None else None
        out["il1"], out["il2"] = il1, il2
        asn = get(50728)
        out["as_shot"] = np.array(_rationals(asn)) if asn is not None else None
        exif = get(34665) or {}
        for name, key in (("ExposureTime", "t"), ("ISOSpeedRatings", "iso"), ("FNumber", "f"),
                          ("Flash", "flash"), ("DateTimeOriginal", "dt")):
            if name in exif:
                out[key] = exif[name]
        for code, key in ((33434, "t"), (34855, "iso"), (33437, "f"), (36867, "dt"), (37385, "flash")):
            if key not in out and get(code) is not None:
                out[key] = get(code)
    for k in ("t", "iso", "f"):
        if k in out:
            out[k] = _num(out[k])
    return out


def d65_matrix(tg):
    """XYZ->camera at D65 (the daylight-calibrated ColorMatrix)."""
    if tg["cm2"] is not None and tg["il2"] in D65_ILLUMINANTS:
        return tg["cm2"]
    if tg["cm1"] is not None and (tg["il1"] in D65_ILLUMINANTS or tg["cm2"] is None):
        return tg["cm1"]
    return tg["cm2"] if tg["cm2"] is not None else tg["cm1"]


def cam_to_canonical(cm):
    """3x3 camera RGB -> canonical, scaled so the D65 neutral maps to (1,1,1)."""
    m = S @ np.linalg.inv(cm)
    d65 = np.array([0.95047, 1.0, 1.08883])
    neutral = cm @ d65
    g = m @ neutral
    return m / g[:, None]  # rows scaled: canonical(cam D65 neutral) = 1,1,1


def xy_to_canonical(x, y):
    X, Z = x / y, (1 - x - y) / y
    rgb = S @ np.array([X, 1.0, Z])
    d = S @ np.array([0.95047, 1.0, 1.08883])
    return rgb / d


def meta(tg):
    """EV100, local hour, day of year, flash; None when unknown."""
    ev = None
    if tg.get("t") and tg.get("iso"):
        ev = math.log2((tg.get("f") or 1.8) ** 2 / tg["t"]) - math.log2(tg["iso"] / 100.0)
    hour = doy = None
    dt = tg.get("dt")
    if isinstance(dt, str) and len(dt) >= 19:
        try:
            d = datetime.datetime.strptime(dt[:19], "%Y:%m:%d %H:%M:%S")
            hour = d.hour + d.minute / 60.0
            doy = d.timetuple().tm_yday
        except ValueError:
            pass
    flash = None
    if tg.get("flash") is not None:
        try:
            flash = int(tg["flash"]) & 1
        except (TypeError, ValueError):
            flash = None
    return ev, hour, doy, flash


def cells(path):
    """Camera-RGB cell grid (normalised 0..1, h x w x 3) and a clipped mask."""
    with rawpy.imread(path) as r:
        raw = r.raw_image_visible.astype(np.float32)
        pattern = r.raw_pattern
        black = np.array(r.black_level_per_channel, np.float32)
        white = float(r.white_level)
        colors = r.color_desc.decode()
    if raw.ndim != 2 or pattern is None or pattern.shape != (2, 2):
        return None
    h, w = raw.shape
    h -= h % 2
    w -= w % 2
    raw = raw[:h, :w]
    planes = {}
    for dy in range(2):
        for dx in range(2):
            c = int(pattern[dy, dx])
            v = (raw[dy::2, dx::2] - black[c]) / (white - black[c])
            planes.setdefault(colors[c], []).append(v)
    if not all(k in planes for k in "RGB"):
        return None
    rgb = np.stack([np.mean(planes["R"], 0), np.mean(planes["G"], 0), np.mean(planes["B"], 0)], -1)
    mx = np.stack([np.max(planes["R"], 0), np.max(planes["G"], 0), np.max(planes["B"], 0)], -1)
    hh, ww = rgb.shape[:2]
    gx = GRID if ww >= hh else max(8, round(GRID * ww / hh))
    gy = max(8, round(gx * hh / ww)) if ww >= hh else GRID
    by, bx = hh // gy, ww // gx
    rgb = rgb[:gy * by, :gx * bx].reshape(gy, by, gx, bx, 3)
    mx = mx[:gy * by, :gx * bx].reshape(gy, by, gx, bx, 3)
    mean = rgb.mean((1, 3))
    clipped = mx.max((1, 3, 4)) > CLIP
    return mean.astype(np.float32), clipped


CFA_COLORS = {0: "RGGB", 1: "GRBG", 2: "GBRG", 3: "BGGR"}


def cells_from_mosaic(mosaic, cfa, black, white, max_quads=None):
    """[cells] on a raw mosaic array (the app's path: Camera2 CFA code, 4 blacks
    by 2x2 position). max_quads: sample at most this many quads per block side
    (evenly strided), as the app does on full-resolution frames."""
    pat = CFA_COLORS[cfa]
    m = np.asarray(mosaic, np.float64)
    h, w = m.shape
    h -= h % 2
    w -= w % 2
    sites = []
    for i in range(4):
        dy, dx = i >> 1, i & 1
        sites.append((m[dy:h:2, dx:w:2] - black[i]) / (white - black[i]))
    r = sum(s for s, c in zip(sites, pat) if c == "R")
    b = sum(s for s, c in zip(sites, pat) if c == "B")
    g = sum(s for s, c in zip(sites, pat) if c == "G") / 2
    rgb = np.stack([r, g, b], -1)
    mx = np.max(np.stack(sites, -1), -1)
    hh, ww = rgb.shape[:2]
    gx = GRID if ww >= hh else max(8, round(GRID * ww / hh))
    gy = max(8, round(gx * hh / ww)) if ww >= hh else GRID
    by, bx = hh // gy, ww // gx
    sy = 1 if not max_quads else max(1, by // max_quads)
    sx = 1 if not max_quads else max(1, bx // max_quads)
    rgb = rgb[:gy * by, :gx * bx].reshape(gy, by, gx, bx, 3)[:, ::sy, :, ::sx]
    mx = mx[:gy * by, :gx * bx].reshape(gy, by, gx, bx)[:, ::sy, :, ::sx]
    return rgb.mean((1, 3)), mx.max((1, 3)) > CLIP
