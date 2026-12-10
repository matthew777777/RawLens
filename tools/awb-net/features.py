# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Network input: two log-chroma histograms + capture metadata.

Cells are canonical RGB (dng_io). u = ln(G/R), v = ln(G/B); D65 is (0, 0),
tungsten about (-0.6, 1.2), sodium about (-0.9, 2.3), shade about (0.2, -0.3).
 channel 0: cell chroma, weighted by brightness (soft noise knee), area-normalised
            then square-rooted so one big surface cannot outvote the rest;
 channel 1: chroma of the local colour gradient (gray-edge: flat walls vote
            nothing, edges and textures carry the light).
Meta (time-aware AWB, Afifi et al. ICCV 2025 idea, own implementation):
 EV100, local hour and day of year as sin/cos, flash, each with a known flag,
 plus the camera's own AWB (HAL as-shot neutral, u/v) when the route has one:
 the net may keep or correct it, and works without it (aux lenses, no HAL AWB).
The same code runs in the app (AwbNet.kt); keep them in step.
"""
import math

import numpy as np

BINS = 32
U_LO, U_HI = -1.5, 0.7
V_LO, V_HI = -0.8, 2.8
NOISE_KNEE = 2e-3  # normalised RAW level where a cell's vote reaches half weight
N_META = 12


def uv(rgb):
    rgb = np.maximum(rgb, 1e-6)
    return np.log(rgb[..., 1] / rgb[..., 0]), np.log(rgb[..., 1] / rgb[..., 2])


def _hist(u, v, w):
    h, _, _ = np.histogram2d(u, v, BINS, [[U_LO, U_HI], [V_LO, V_HI]], weights=w)
    s = h.sum()
    if s > 0:
        h = h / s
    return np.sqrt(h).astype(np.float32)


def histograms(canon, clipped):
    c = np.asarray(canon, np.float64)
    ok = ~np.asarray(clipped, bool) & (c.min(-1) > 0)
    y = c[..., 1]
    w0 = np.where(ok, y / (y + NOISE_KNEE), 0.0)
    u, v = uv(c)
    h0 = _hist(u[ok], v[ok], w0[ok])
    gx = np.abs(c[:, 1:] - c[:, :-1])
    gy = np.abs(c[1:, :] - c[:-1, :])
    okx = ok[:, 1:] & ok[:, :-1]
    oky = ok[1:, :] & ok[:-1, :]
    g = np.concatenate([gx[okx], gy[oky]])
    gm = g.sum(-1)
    keep = g.min(-1) > 0
    gu, gv = uv(g[keep])
    h1 = _hist(gu, gv, gm[keep])
    return np.stack([h0, h1])


def meta_vector(ev, hour, doy, flash, as_shot=None):
    m = np.zeros(N_META, np.float32)
    if ev is not None and math.isfinite(ev):
        m[0], m[1] = ev / 10.0, 1.0
    if hour is not None and math.isfinite(hour):
        a = 2 * math.pi * hour / 24.0
        m[2], m[3], m[4] = math.sin(a), math.cos(a), 1.0
    if doy is not None and math.isfinite(doy):
        a = 2 * math.pi * doy / 365.25
        m[5], m[6] = math.sin(a), math.cos(a)
    if flash is not None and flash >= 0:
        m[7], m[8] = float(flash), 1.0
    if as_shot is not None and np.all(np.isfinite(as_shot)) and np.all(np.asarray(as_shot) > 0):
        u, v = uv(np.asarray(as_shot, np.float64))
        m[9], m[10], m[11] = u, v, 1.0
    return m


def angular_deg(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    c = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def uv_to_rgb(u, v):
    return np.stack([np.exp(-u), np.ones_like(u), np.exp(-v)], -1)
