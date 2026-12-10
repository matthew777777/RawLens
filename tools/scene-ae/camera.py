# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Phone camera simulator + oracle exposure labels.

Scene (grey-card units, absolute key EV100) -> capture AE choice (shutter,
ISO, f-number) -> Bayer RAW with shot/read noise, clipping, quantisation,
optional burst merge (noise / sqrt N) and optional HDR merge (clip ceiling
above 1).  The meter only ever sees the normalised CFA plus capture
metadata; the oracle sees the scene layers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from scenes import Scene

# A grey card at the ISO-"correct" exposure (EV100 of the card = capture EV100)
# lands at this normalised raw level (~0.5 EV of highlight headroom above
# 0.18).  Devices scatter around it; the meter must not rely on it exactly.
GREY_AT_CORRECT = 0.127
K_REFLECTED = 12.5


def ev100(f_number: float, exposure_s: float, iso: float) -> float:
    return math.log2(f_number ** 2 / exposure_s) - math.log2(iso / 100.0)


def illuminant_rgb(cct: float) -> np.ndarray:
    """Typical phone sensor raw response to a grey under ``cct`` (green = 1)."""
    mired = 1e6 / cct
    # anchor points (mired -> r/g, b/g) from typical Sony/Samsung phone sensors
    m = np.array([80, 140, 180, 250, 330, 450], np.float32)
    rg = np.array([0.38, 0.45, 0.52, 0.62, 0.78, 0.95], np.float32)
    bg = np.array([0.95, 0.72, 0.60, 0.48, 0.36, 0.26], np.float32)
    return np.array([np.interp(mired, m, rg), 1.0, np.interp(mired, m, bg)], np.float32)


@dataclass
class Capture:
    cfa: np.ndarray          # HxW float32, normalised (black 0, sensor white 1)
    ceiling: float           # clip level of the data (1 single/LDR merge, >1 HDR merge)
    iso: float
    exposure_s: float
    f_number: float
    merged_frames: int
    grey_raw: float          # raw level (green) of the key grey card; oracle only
    truth_y: np.ndarray      # noiseless unclipped green-equivalent luminance, raw units
    clip_y: np.ndarray       # luminance the develop can still show (clipped data)
    device_ev: float
    ae_mode: str
    white_level: int
    black_level: int


def capture(scene: Scene, rng: np.random.Generator) -> Capture:
    h, w = scene.lum.shape
    dev = float(rng.normal(0.0, 0.35))
    g0 = GREY_AT_CORRECT * 2.0 ** dev
    ill = illuminant_rgb(scene.cct)
    rgb_rel = scene.lum[..., None] * scene.chroma * ill[None, None, :]   # grey-card units, raw RGB

    # ---- capture AE (phone-like; deliberately imperfect) -----------------
    # Exposure that puts the arithmetic green mean at the AE target.
    lum_mean = float(np.mean(rgb_rel[..., 1]))
    target = 0.16 * 2.0 ** rng.normal(0.0, 0.35)
    # card level needed: g = target / lum_mean ; g = g0 * 2^(key_ev - cap_ev)
    roll = rng.random()
    mode = "mean"
    if roll < 0.15:
        # highlight-protecting AE: keep the 99.5th non-point percentile under 0.9
        mode = "protect"
        p = float(np.percentile(np.max(rgb_rel, axis=-1)[~scene.emitter | scene.sky], 99.5))
        target_g = min(target / lum_mean, 0.9 / max(p, 1e-6))
    elif roll < 0.27:
        # RawLens ETTR: put the 99.5th non-point percentile at 0.8-0.95 of white,
        # up OR down (low-contrast scenes land very bright)
        mode = "ettr"
        p = float(np.percentile(np.max(rgb_rel, axis=-1)[~scene.emitter | scene.sky], 99.5))
        target_g = rng.uniform(0.8, 0.95) / max(p, 1e-6)
    elif roll < 0.39:
        mode = "error"
        target_g = target / lum_mean * 2.0 ** rng.uniform(-3.0, 2.5)
    else:
        target_g = target / lum_mean
    want_cap_ev = scene.key_ev - math.log2(target_g / g0)

    # ---- program: f fixed, shutter up to a handheld cap, then ISO -------
    f_number = float(rng.choice([1.6, 1.7, 1.8, 1.9, 2.2, 2.8]))
    night_cap = rng.random() < 0.3
    t_max = 1 / 3 if night_cap else (1 / 15 if rng.random() < 0.6 else 1 / 30)
    iso_min, iso_max = 50.0, float(rng.choice([3200.0, 6400.0, 12800.0]))
    # EV100 = log2(N^2/t) - log2(ISO/100)
    t = f_number ** 2 / 2.0 ** (want_cap_ev + math.log2(iso_min / 100.0))
    iso = iso_min
    if t > 1 / 60:
        t_keep = max(1 / 60, min(t, t_max))
        iso = iso_min * t / t_keep
        t = t_keep
        if iso > iso_max:
            t = min(t * iso / iso_max, t_max)
            iso = iso_max
    t = max(t, 1 / 32000)
    cap_ev = ev100(f_number, t, iso)
    gain = g0 * 2.0 ** (scene.key_ev - cap_ev)  # raw level of grey card under key

    # ---- sensor -----------------------------------------------------------
    raw_rgb = (rgb_rel * gain).astype(np.float32)
    merged = 1
    if rng.random() < 0.4:
        merged = int(rng.choice([4, 6, 8, 12, 16]))
    ceiling = 1.0
    if rng.random() < 0.12:
        ceiling = float(2.0 ** rng.uniform(1.0, 4.0))  # HDR bracket merge
    # noise: sigma^2 = a*v + b in normalised units
    a = (iso / 100.0) / (3500.0 * 2.0 ** rng.normal(0, 0.4))
    b = (1.2e-4 * (iso / 100.0)) ** 2 + (5e-4) ** 2
    bayer = np.empty((h, w), np.float32)
    bayer[0::2, 0::2] = raw_rgb[0::2, 0::2, 0]
    bayer[0::2, 1::2] = raw_rgb[0::2, 1::2, 1]
    bayer[1::2, 0::2] = raw_rgb[1::2, 0::2, 1]
    bayer[1::2, 1::2] = raw_rgb[1::2, 1::2, 2]
    clean = np.minimum(bayer, ceiling)
    sigma = np.sqrt(np.maximum(a * clean + b, 0.0) / merged)
    noisy = clean + sigma * rng.standard_normal((h, w)).astype(np.float32)
    white, black = (1023, 64) if rng.random() < 0.6 else (4095, 256)
    if ceiling <= 1.0:
        codes = np.clip(np.round(noisy * (white - black) + black), 0, white)
        if merged > 1:  # merges keep fractional precision
            cfa = np.clip(noisy, -black / (white - black), 1.0)
        else:
            cfa = (codes - black) / (white - black)
    else:
        cfa = np.clip(noisy, -0.05, ceiling)
    truth_y = (scene.lum * gain).astype(np.float32)  # WB'd luminance ~ green
    # a pixel whose brightest raw channel clipped renders at most at the
    # luminance where that channel hits the ceiling
    peak_ratio = np.max(scene.chroma * ill[None, None, :], axis=-1)
    clip_y = np.minimum(truth_y, ceiling / np.maximum(peak_ratio, 1e-3)).astype(np.float32)
    return Capture(cfa.astype(np.float32), ceiling, iso, t, f_number, merged, gain,
                   truth_y, clip_y, dev, mode, white, black)


# ----------------------------------------------------------------- oracle
MIDDLE_GREY = 0.18
DIFFUSE_WHITE = 1.0   # scene-linear level where every mapper starts to flatten
LAMBDA_HIGHLIGHT = 4.0
LAMBDA_SHADOW = 1.0
EV_GRID = np.arange(-6.0, 8.0001, 0.02)


NIGHT_DEPTH = 0.75  # EV at full night; was 1.5, halved after the user's own edits (scene-ae-v2.md)


def night_offset(key_ev: float) -> float:
    """Night stays night: darker key as the key illuminant falls (EV100 8 -> -2)."""
    x = min(max((8.0 - key_ev) / 10.0, 0.0), 1.0)
    return -NIGHT_DEPTH * x * x * (3 - 2 * x)


SKY_PROTECTION_DEFAULT = 0.85   # the app's "sky protection" slider (0.6..1.0)


FOCUS_RADIUS = 0.15  # same window as features.FOCUS_RADIUS


def oracle_ev(scene: Scene, cap: Capture, focus,
              sky: float = SKY_PROTECTION_DEFAULT, white_mult: float = 1.0) -> tuple[float, dict]:
    """``focus`` is the tap / centre point (x, y) in [0,1) or None.
    ``sky`` is the user's sky-protection slider: a lower value means stronger
    protection, i.e. broad highlights start to count earlier and weigh more."""
    # white_mult: where broad highlights start to cost (x diffuse white);
    # the app's Sigmoid still renders detail somewhat above 1.0.
    white = DIFFUSE_WHITE * white_mult * sky / SKY_PROTECTION_DEFAULT
    lam = LAMBDA_HIGHLIGHT * (SKY_PROTECTION_DEFAULT / sky) ** 4
    ev_key_scene = math.log2(MIDDLE_GREY / cap.grey_raw)
    ev_key = ev_key_scene
    if focus is not None:
        # What a tap means: half spot reading (the tapped area's own level to
        # middle grey, phone convention) and half incident reading at the
        # tap (so tapped snow is not greyed); the tap decides 75 %.
        h, w = scene.lum.shape
        yy, xx = np.mgrid[0:h, 0:w]
        win = (np.abs((xx + 0.5) / w - focus[0]) < FOCUS_RADIUS) & \
              (np.abs((yy + 0.5) / h - focus[1]) < FOCUS_RADIUS)
        spot = math.log2(MIDDLE_GREY / max(float(np.median(cap.clip_y[win])), 1e-6))
        lit = win & ~scene.emitter
        incident = ev_key_scene - float(np.median(scene.illum_ev[lit])) if lit.any() else spot
        ev_focus = float(np.clip(0.5 * spot + 0.5 * incident, ev_key_scene - 4.0, ev_key_scene + 4.0))
        ev_key = 0.25 * ev_key_scene + 0.75 * ev_focus
    ev_key += night_offset(scene.key_ev)

    # Point emitters may clip. Pixels the capture already clipped leave the
    # highlight term too: darkening cannot bring them back, it only greys them.
    keep = (~scene.emitter | scene.sky) & (cap.clip_y >= cap.truth_y * 0.999)
    yk = cap.clip_y[keep][::7].astype(np.float64)
    ys = cap.clip_y[scene.subject][::5].astype(np.float64) if scene.subject.any() else None
    gains = np.exp2(EV_GRID)[:, None]
    over = np.zeros_like(EV_GRID)
    if yk.size:
        over = np.maximum(np.log2(np.maximum(yk[None, :] * gains, 1e-12) / white), 0).mean(1) \
            * keep.mean()
    cost = (EV_GRID - ev_key) ** 2 + lam * over
    if ys is not None and len(ys):
        under = np.maximum(np.log2(0.02 / np.maximum(ys[None, :] * gains, 1e-12)), 0).mean(1)
        cost = cost + LAMBDA_SHADOW * under * scene.subject.mean() ** 0.5
    i = int(np.argmin(cost))
    return float(EV_GRID[i]), {"ev_key": ev_key, "ev_key_scene": ev_key_scene}
