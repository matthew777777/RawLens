# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Procedural physically-scaled scenes for scene-referred AE training.

Every scene is built in *grey-card units*: a pixel value of 1.0 is the
luminance of an 18 % grey card under the scene's KEY illuminant, whose
absolute level is ``key_ev`` (EV100 of that grey card).  Layers we keep
for the oracle (never visible to the meter):

* ``lum``      – luminance (grey-card units), float32 HxW
* ``chroma``   – per-pixel RGB reflectance colour (sum-normalised to green=1)
* ``illum_ev`` – log2 illumination relative to the key illuminant
* ``emitter``  – mask of self-luminous pixels (lamps, sun, screens, windows)
* ``subject``  – mask of the main subject
* ``sky``      – mask of sky (a broad emitter that *should* keep gradation)

Scene types cover day/night/indoor, high/low key, high/low contrast.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

SCENE_TYPES = [
    "sunny", "overcast", "backlit", "snow_beach", "low_key_day", "shade_portrait",
    "indoor_bright", "indoor_dim", "indoor_window", "dusk", "sunset",
    "night_street", "night_dark", "night_neon", "stage", "fog_flat", "document",
    "sky_heavy", "black_subject_white_bg", "white_subject_black_bg",
    # appended 2026-12-08 (indices of the types above must not move):
    # well-exposed frames whose bright source clips over 1-8 % of the frame
    "sun_glare", "indoor_lamp",
    # nearly featureless frames (plain wall / clear sky / paper close-up)
    "plain_surface",
]

# (min, max) EV100 of the grey card under the key illuminant.
KEY_EV = {
    "sunny": (13.5, 15.5), "overcast": (10.5, 13.0), "backlit": (11.0, 13.0),
    "snow_beach": (14.0, 16.0), "low_key_day": (11.0, 14.5), "shade_portrait": (10.5, 12.5),
    "indoor_bright": (6.5, 9.5), "indoor_dim": (3.5, 6.5), "indoor_window": (5.5, 8.5),
    "dusk": (4.0, 9.0), "sunset": (8.0, 12.0), "night_street": (-1.0, 4.5),
    "night_dark": (-5.0, 0.0), "night_neon": (0.0, 5.0), "stage": (5.0, 9.0),
    "fog_flat": (9.0, 13.0), "document": (6.0, 10.0), "sky_heavy": (11.0, 15.0),
    "black_subject_white_bg": (8.0, 14.0), "white_subject_black_bg": (4.0, 12.0),
    "sun_glare": (11.0, 15.0), "indoor_lamp": (4.5, 8.5),
    "plain_surface": (-2.0, 15.5),
}

# Correlated colour temperature ranges (K) of the key illuminant.
CCT = {
    "sunny": (5000, 6000), "overcast": (6000, 7500), "backlit": (5500, 7500),
    "snow_beach": (5500, 7000), "low_key_day": (5000, 7000), "shade_portrait": (6500, 8500),
    "indoor_bright": (3000, 5000), "indoor_dim": (2400, 3500), "indoor_window": (3000, 5000),
    "dusk": (6500, 12000), "sunset": (2500, 4000), "night_street": (2000, 4500),
    "night_dark": (3500, 9000), "night_neon": (2500, 7000), "stage": (2800, 6000),
    "fog_flat": (5500, 7500), "document": (3000, 6500), "sky_heavy": (5500, 7500),
    "black_subject_white_bg": (3500, 6500), "white_subject_black_bg": (3000, 6500),
    "sun_glare": (4000, 6500), "indoor_lamp": (2600, 4500),
    "plain_surface": (2600, 7500),
}


@dataclass
class Scene:
    kind: str
    key_ev: float
    cct: float
    lum: np.ndarray
    chroma: np.ndarray
    illum_ev: np.ndarray
    emitter: np.ndarray
    subject: np.ndarray
    sky: np.ndarray
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------- helpers
def fbm(rng, h, w, octaves=5, base=4, persistence=0.55):
    """Fractal value noise in [-1, 1] (bilinear upsampled random grids)."""
    out = np.zeros((h, w), np.float32)
    amp, total = 1.0, 0.0
    for o in range(octaves):
        gh, gw = base * 2 ** o + 1, int(base * 2 ** o * w / h) + 2
        grid = rng.standard_normal((gh, gw)).astype(np.float32)
        ys = np.linspace(0, gh - 1.001, h)
        xs = np.linspace(0, gw - 1.001, w)
        y0, x0 = ys.astype(int), xs.astype(int)
        fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
        g = grid
        v = (g[y0][:, x0] * (1 - fy) * (1 - fx) + g[y0 + 1][:, x0] * fy * (1 - fx) +
             g[y0][:, x0 + 1] * (1 - fy) * fx + g[y0 + 1][:, x0 + 1] * fy * fx)
        out += amp * v
        total += amp
        amp *= persistence
    return out / total


def coords(h, w):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    return (x + 0.5) / w, (y + 0.5) / h


def ellipse(h, w, cx, cy, rx, ry, angle=0.0):
    x, y = coords(h, w)
    aspect = w / h
    dx, dy = (x - cx) * aspect, y - cy
    c, s = math.cos(angle), math.sin(angle)
    u, v = dx * c + dy * s, -dx * s + dy * c
    return (u / max(rx, 1e-3)) ** 2 + (v / max(ry, 1e-3)) ** 2 <= 1.0


def rect(h, w, x0, y0, x1, y1):
    x, y = coords(h, w)
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)


def gauss(h, w, cx, cy, sigma):
    x, y = coords(h, w)
    aspect = w / h
    return np.exp(-(((x - cx) * aspect) ** 2 + (y - cy) ** 2) / (2 * sigma ** 2)).astype(np.float32)


def random_colour(rng, sat_max=0.6):
    """Reflectance colour, green-normalised RGB."""
    hue = rng.uniform(0, 2 * math.pi)
    sat = rng.uniform(0, sat_max) ** 1.5
    rgb = np.array([1 + sat * math.cos(hue), 1 + sat * math.cos(hue - 2.094),
                    1 + sat * math.cos(hue + 2.094)], np.float32)
    return rgb / rgb[1]


def log_uniform(rng, lo, hi):
    return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))


def reflectance_texture(rng, h, w, mean, spread=0.5):
    """Log-normal-ish reflectance texture around ``mean`` (clipped 0.02..0.95)."""
    t = fbm(rng, h, w, octaves=6, base=int(rng.integers(2, 8)))
    return np.clip(mean * np.exp2(spread * 2.0 * t), 0.015, 0.95).astype(np.float32)


class Builder:
    def __init__(self, rng, h, w):
        self.rng, self.h, self.w = rng, h, w
        self.refl = np.full((h, w), 0.18, np.float32)
        self.col = np.ones((h, w, 3), np.float32)
        self.illum = np.zeros((h, w), np.float32)   # log2 relative to key
        self.emit_lum = np.zeros((h, w), np.float32)  # grey-card units
        self.emit_col = np.ones((h, w, 3), np.float32)
        self.emitter = np.zeros((h, w), bool)
        self.subject = np.zeros((h, w), bool)
        self.sky = np.zeros((h, w), bool)

    def paint(self, mask, refl_mean, spread=0.4, colour=None, sat=0.5):
        if not mask.any():
            return
        tex = reflectance_texture(self.rng, self.h, self.w, refl_mean, spread)
        self.refl[mask] = tex[mask]
        c = colour if colour is not None else random_colour(self.rng, sat)
        self.col[mask] = c
        self.emitter[mask] = False
        self.sky[mask] = False

    def emit(self, mask, level, colour=None, texture=0.15, sky=False):
        if not mask.any():
            return
        t = np.exp2(texture * 2 * fbm(self.rng, self.h, self.w, octaves=4, base=3))
        self.emit_lum[mask] = (level * t)[mask]
        self.emit_col[mask] = colour if colour is not None else np.ones(3, np.float32)
        self.emitter[mask] = True
        self.sky[mask] = sky

    def scene(self, kind, key_ev, cct, **meta):
        refl_lum = self.refl / 0.18 * np.exp2(self.illum)
        lum = np.where(self.emitter, self.emit_lum, refl_lum).astype(np.float32)
        chroma = np.where(self.emitter[..., None], self.emit_col, self.col).astype(np.float32)
        return Scene(kind, key_ev, cct, lum, chroma, self.illum.copy(), self.emitter.copy(),
                     self.subject.copy(), self.sky.copy(), meta)


# --------------------------------------------------------------- composers
def _subject(b, rng, refl=None, centre_bias=0.7, size=(0.12, 0.35), illum=0.0):
    cx = 0.5 + rng.normal(0, 0.18 * (1 - centre_bias) + 0.05)
    cy = 0.55 + rng.normal(0, 0.12 * (1 - centre_bias) + 0.04)
    r = rng.uniform(*size)
    m = ellipse(b.h, b.w, cx, cy, r * rng.uniform(0.5, 0.9), r, rng.uniform(-0.4, 0.4))
    # head + body composite half the time (portrait-like)
    if rng.random() < 0.5:
        m |= ellipse(b.h, b.w, cx, cy - r * 1.2, r * 0.38, r * 0.45)
    if refl is None:
        # skin, clothing, objects: wide but realistic reflectance prior
        refl = rng.choice([rng.uniform(0.22, 0.45), log_uniform(rng, 0.03, 0.85)])
    b.paint(m, refl, spread=0.35, sat=0.5)
    b.illum[m] = illum + 0.25 * fbm(rng, b.h, b.w, 3, 3)[m]
    b.subject |= m
    return m, (float(np.clip(cx, 0, 1)), float(np.clip(cy, 0, 1)))


def _ground_and_sky(b, rng, horizon, sky_level, sky_colour, refl_mean, sun_illum=0.0):
    x, y = coords(b.h, b.w)
    tilt = rng.normal(0, 0.05)
    edge = horizon + tilt * (x - 0.5) + 0.03 * fbm(rng, b.h, b.w, 4, 3)
    sky = y < edge
    ground = ~sky
    b.paint(ground, refl_mean, spread=0.6)
    b.illum[ground] = sun_illum
    # vertical gradient: brighter near horizon
    grad = np.exp2(rng.uniform(0.0, 1.2) * (y / max(horizon, 1e-3) - 1.0))
    clouds = np.exp2(rng.uniform(0.0, 0.8) * np.maximum(fbm(rng, b.h, b.w, 5, 2), 0))
    b.emit(sky, 1.0, sky_colour, texture=0.05, sky=True)
    b.emit_lum[sky] = (sky_level * grad * clouds)[sky]
    return sky


def _blocks(b, rng, n, refl_range=(0.04, 0.8), illum_sd=0.6, region=None):
    for _ in range(n):
        x0, y0 = rng.uniform(0, 0.9), rng.uniform(0, 0.9)
        m = rect(b.h, b.w, x0, y0, x0 + rng.uniform(0.05, 0.5), y0 + rng.uniform(0.05, 0.5))
        if region is not None:
            m &= region
        b.paint(m, log_uniform(rng, *refl_range), spread=0.4)
        b.illum[m] = rng.normal(0, illum_sd)


def _lamps(b, rng, n, level_ev, radius=(0.005, 0.03), pools=True, colour_sat=0.4, region=None):
    for _ in range(n):
        cx, cy = rng.uniform(0.02, 0.98), rng.uniform(0.02, 0.7)
        r = log_uniform(rng, *radius)
        m = ellipse(b.h, b.w, cx, cy, r, r)
        if region is not None:
            m &= region
        b.emit(m, float(np.exp2(rng.uniform(*level_ev))), random_colour(rng, colour_sat), 0.1)
        if pools:
            pool = gauss(b.h, b.w, cx, min(cy + rng.uniform(0.1, 0.4), 1.0), rng.uniform(0.08, 0.3))
            b.illum = np.log2(np.exp2(b.illum) + rng.uniform(0.5, 3.0) * pool).astype(np.float32)


LAYERS = ("lum", "chroma", "illum_ev", "emitter", "subject", "sky")


def make_scene(kind: str, rng: np.random.Generator, h: int = 288, w: int = 384) -> Scene:
    """Landscape sensor frame; ~30 % are portrait compositions rotated into it."""
    portrait = rng.random() < 0.3
    sc = _compose(kind, rng, w, h) if portrait else _compose(kind, rng, h, w)
    if portrait:
        k = 1 if rng.random() < 0.5 else 3
        for a in LAYERS:
            setattr(sc, a, np.ascontiguousarray(np.rot90(getattr(sc, a), k)))
    if rng.random() < 0.5:
        for a in LAYERS:
            setattr(sc, a, np.ascontiguousarray(getattr(sc, a)[:, ::-1]))
    sc.meta["portrait"] = portrait
    return sc


def _compose(kind: str, rng: np.random.Generator, h: int, w: int) -> Scene:
    b = Builder(rng, h, w)
    key_ev = float(rng.uniform(*KEY_EV[kind]))
    cct = float(rng.uniform(*CCT[kind]))
    meta = {}
    blue = np.array([0.75, 1.0, 1.35], np.float32)
    grey = np.ones(3, np.float32)

    if kind in ("sunny", "sky_heavy", "low_key_day"):
        horizon = rng.uniform(0.55, 0.85) if kind == "sky_heavy" else rng.uniform(0.15, 0.55)
        refl = log_uniform(rng, 0.03, 0.09) if kind == "low_key_day" else log_uniform(rng, 0.08, 0.3)
        _ground_and_sky(b, rng, horizon, float(np.exp2(rng.uniform(-0.5, 1.5))), blue, refl)
        # shadows from the sun: illumination -2..-3.5 EV in shadow areas
        shade = fbm(rng, h, w, 4, 3) > rng.uniform(-0.2, 0.4)
        shade &= ~b.sky
        b.illum[shade] -= rng.uniform(1.8, 3.5)
        _blocks(b, rng, int(rng.integers(0, 5)), illum_sd=0.3, region=~b.sky)
        if rng.random() < 0.6:
            _subject(b, rng, illum=0.0 if rng.random() < 0.7 else -2.5)
        if rng.random() < 0.1:
            # sun disk in frame
            m = ellipse(h, w, rng.uniform(0.1, 0.9), rng.uniform(0.05, horizon * 0.8), 0.02, 0.02)
            b.emit(m, float(np.exp2(rng.uniform(12, 15))), grey, 0.0)
    elif kind == "overcast" or kind == "fog_flat":
        horizon = rng.uniform(0.2, 0.6)
        sky_level = float(np.exp2(rng.uniform(1.0, 3.0) if kind == "overcast" else rng.uniform(0.3, 1.2)))
        _ground_and_sky(b, rng, horizon, sky_level, np.array([0.95, 1, 1.05], np.float32),
                        log_uniform(rng, 0.06, 0.4))
        _blocks(b, rng, int(rng.integers(0, 4)), illum_sd=0.15, region=~b.sky)
        if kind == "fog_flat":
            # veiling glare: compress contrast toward a haze level
            haze = rng.uniform(0.4, 0.8)
            lit = ~b.emitter
            b.refl[lit] = (1 - haze) * b.refl[lit] + haze * 0.5
        if rng.random() < 0.6:
            _subject(b, rng)
    elif kind == "backlit":
        horizon = rng.uniform(0.3, 0.7)
        _ground_and_sky(b, rng, horizon, float(np.exp2(rng.uniform(1.5, 4.0))), blue,
                        log_uniform(rng, 0.05, 0.25), sun_illum=-rng.uniform(0.5, 2.0))
        _subject(b, rng, size=(0.2, 0.4), illum=0.0)  # key illuminant = shade on subject
        b.illum[~b.sky & ~b.subject] += rng.uniform(-0.5, 1.5)
    elif kind == "shade_portrait":
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.05, 0.4), spread=0.6)
        sunlit = fbm(rng, h, w, 3, 2) > rng.uniform(0.0, 0.5)
        b.illum[sunlit] = rng.uniform(2.0, 3.5)  # sunlit background, subject in shade
        _subject(b, rng, size=(0.2, 0.42), illum=0.0)
    elif kind == "snow_beach":
        horizon = rng.uniform(0.15, 0.5)
        _ground_and_sky(b, rng, horizon, float(np.exp2(rng.uniform(0.0, 1.5))), blue,
                        rng.uniform(0.55, 0.9))
        b.refl[~b.sky] = np.clip(b.refl[~b.sky], 0.4, 0.95)
        if rng.random() < 0.7:
            _subject(b, rng)
    elif kind in ("indoor_bright", "indoor_dim", "document"):
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.1, 0.6), spread=0.4)
        _blocks(b, rng, int(rng.integers(2, 8)), illum_sd=0.5)
        x, y = coords(h, w)
        b.illum += (rng.uniform(-1.5, 0.5) * (x - 0.5) + rng.uniform(-1, 0.5) * (y - 0.3)).astype(np.float32)
        if kind == "document":
            m = rect(h, w, rng.uniform(0.05, 0.25), rng.uniform(0.05, 0.25),
                     rng.uniform(0.75, 0.95), rng.uniform(0.75, 0.95))
            b.paint(m, rng.uniform(0.7, 0.9), spread=0.05, sat=0.05)
            b.subject |= m
            # text lines
            ink = m & (np.sin(coords(h, w)[1] * rng.uniform(80, 200)) > 0.6) & \
                (fbm(rng, h, w, 6, 30) > 0)
            b.refl[ink] = 0.04
        else:
            _subject(b, rng)
            if rng.random() < 0.6:
                _lamps(b, rng, int(rng.integers(1, 4)), (5.0, 9.0), (0.01, 0.04), pools=True)
    elif kind == "indoor_window":
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.1, 0.5), spread=0.4)
        _blocks(b, rng, int(rng.integers(1, 5)), illum_sd=0.4)
        win = rect(h, w, rng.uniform(0.05, 0.5), rng.uniform(0.05, 0.3),
                   rng.uniform(0.55, 0.98), rng.uniform(0.45, 0.8))
        outdoor = rng.uniform(3.0, 8.0)  # outdoors is 3..8 EV above the room key
        b.emit(win, float(np.exp2(outdoor)), random_colour(rng, 0.2), texture=0.6)
        b.sky |= win  # broad bright area that should keep gradation if possible
        x, y = coords(h, w)
        b.illum[~win] += (1.5 * gauss(h, w, (rng.uniform(0.2, 0.8)), 0.5, 0.4))[~win]
        if rng.random() < 0.7:
            _subject(b, rng, illum=rng.uniform(-0.5, 1.0))
    elif kind in ("dusk", "sunset"):
        horizon = rng.uniform(0.3, 0.75)
        sky_level = float(np.exp2(rng.uniform(1.0, 4.5)))
        col = np.array([1.4, 1.0, 0.7], np.float32) if kind == "sunset" else blue
        _ground_and_sky(b, rng, horizon, sky_level, col, log_uniform(rng, 0.04, 0.25),
                        sun_illum=-rng.uniform(0.0, 2.5))
        if kind == "sunset" and rng.random() < 0.6:
            m = ellipse(h, w, rng.uniform(0.2, 0.8), horizon - 0.04, 0.03, 0.03)
            b.emit(m, float(np.exp2(rng.uniform(7, 11))), np.array([1.3, 1, 0.6], np.float32), 0.0)
        if kind == "dusk" and rng.random() < 0.7:
            _lamps(b, rng, int(rng.integers(2, 15)), (4.0, 8.0), (0.004, 0.015),
                   pools=False, region=~b.sky)
        if rng.random() < 0.5:
            _subject(b, rng, illum=-rng.uniform(0.0, 1.5))
    elif kind in ("night_street", "night_neon"):
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.05, 0.3), spread=0.6)
        b.illum[:] = -rng.uniform(1.5, 5.0)  # unlit areas far below the lit pools
        _blocks(b, rng, int(rng.integers(1, 6)), illum_sd=0.8)
        n = int(rng.integers(1, 12))
        _lamps(b, rng, n, (5.0, 11.0) if kind == "night_street" else (3.0, 7.0),
               (0.004, 0.03), pools=True, colour_sat=0.3 if kind == "night_street" else 0.9)
        if kind == "night_neon":
            for _ in range(int(rng.integers(2, 8))):
                x0, y0 = rng.uniform(0, 0.9), rng.uniform(0, 0.7)
                m = rect(h, w, x0, y0, x0 + rng.uniform(0.05, 0.3), y0 + rng.uniform(0.01, 0.06))
                b.emit(m, float(np.exp2(rng.uniform(2.0, 6.0))), random_colour(rng, 1.0), 0.2)
        if rng.random() < 0.4:  # dark sky
            sky = coords(h, w)[1] < rng.uniform(0.1, 0.4)
            b.emit(sky & ~b.emitter, float(np.exp2(rng.uniform(-4, -1))), blue, 0.1, sky=True)
        if rng.random() < 0.5:
            _subject(b, rng, illum=rng.uniform(-1.0, 0.5))
    elif kind == "night_dark":
        horizon = rng.uniform(0.3, 0.7)
        _ground_and_sky(b, rng, horizon, float(np.exp2(rng.uniform(-3.0, 0.5))),
                        np.array([0.8, 1.0, 1.3], np.float32), log_uniform(rng, 0.05, 0.3))
        if rng.random() < 0.5:
            _lamps(b, rng, int(rng.integers(1, 6)), (6.0, 12.0), (0.002, 0.01), pools=False)
        if rng.random() < 0.3:  # moon
            m = ellipse(h, w, rng.uniform(0.1, 0.9), rng.uniform(0.05, horizon * 0.7), 0.012, 0.012)
            b.emit(m, float(np.exp2(rng.uniform(8, 12))), grey, 0.05)
    elif kind == "stage":
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.03, 0.2), spread=0.5)
        b.illum[:] = -rng.uniform(3.0, 7.0)
        _subject(b, rng, size=(0.12, 0.35), illum=0.0)
        _lamps(b, rng, int(rng.integers(0, 8)), (4.0, 9.0), (0.005, 0.02), pools=False, colour_sat=1.0)
    elif kind == "sun_glare":
        # sun (+ its veiling glare halo) in frame over a normally lit or
        # backlit scene: the clipped blob is a light source, not overexposure
        horizon = rng.uniform(0.35, 0.8)
        _ground_and_sky(b, rng, horizon, float(np.exp2(rng.uniform(-0.5, 2.0))), blue,
                        log_uniform(rng, 0.04, 0.3), sun_illum=-rng.uniform(0.0, 3.0))
        cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.05, horizon)
        r = rng.uniform(0.04, 0.14)
        halo = gauss(h, w, cx, cy, r * rng.uniform(1.0, 2.5))
        b.emit_lum = (b.emit_lum + b.sky * halo * float(np.exp2(rng.uniform(3.0, 7.0)))).astype(np.float32)
        m = ellipse(h, w, cx, cy, r, r)
        b.emit(m, float(np.exp2(rng.uniform(9.0, 14.0))), grey, 0.0)
        if rng.random() < 0.6:
            _subject(b, rng, illum=-rng.uniform(0.0, 2.5))
    elif kind == "indoor_lamp":
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.08, 0.5), spread=0.4)
        _blocks(b, rng, int(rng.integers(1, 6)), illum_sd=0.4)
        for _ in range(int(rng.integers(1, 4))):
            cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.05, 0.6)
            m = ellipse(h, w, cx, cy, rng.uniform(0.04, 0.12), rng.uniform(0.02, 0.08))
            b.emit(m, float(np.exp2(rng.uniform(5.0, 10.0))), random_colour(rng, 0.3), 0.05)
            pool = gauss(h, w, cx, min(cy + 0.25, 1.0), rng.uniform(0.2, 0.4))
            b.illum = np.log2(np.exp2(b.illum) + rng.uniform(0.3, 1.5) * pool).astype(np.float32)
        if rng.random() < 0.7:
            _subject(b, rng, illum=rng.uniform(-0.5, 0.5))
    elif kind == "plain_surface":
        if rng.random() < 0.25:
            # clear sky filling the frame: an emitter that should keep gradation
            b.emit(np.ones((h, w), bool), float(np.exp2(rng.uniform(-0.5, 2.0))),
                   np.array([0.75, 1.0, 1.35], np.float32), texture=0.03, sky=True)
        else:
            b.paint(np.ones((h, w), bool), log_uniform(rng, 0.03, 0.9),
                    spread=rng.uniform(0.0, 0.12), sat=0.4)
        x, y = coords(h, w)
        b.illum += (rng.uniform(-0.6, 0.6) * (x - 0.5) + rng.uniform(-0.6, 0.6) * (y - 0.5)).astype(np.float32)
    elif kind == "black_subject_white_bg":
        b.paint(np.ones((h, w), bool), rng.uniform(0.6, 0.9), spread=0.1, sat=0.1)
        _subject(b, rng, refl=log_uniform(rng, 0.02, 0.06), size=(0.15, 0.4))
    elif kind == "white_subject_black_bg":
        b.paint(np.ones((h, w), bool), log_uniform(rng, 0.015, 0.04), spread=0.2, sat=0.1)
        _subject(b, rng, refl=rng.uniform(0.6, 0.9), size=(0.12, 0.35))
    else:
        raise ValueError(kind)

    return b.scene(kind, key_ev, cct, **meta)
