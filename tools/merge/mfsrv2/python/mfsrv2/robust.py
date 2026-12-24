# SPDX-License-Identifier: Apache-2.0
"""N12-N14, N18 (M1.6): per-pixel robustness (ghost rejection) of a moving frame.

Sources (paper text only): IPOL'23 section 2.2.2, Eq.17-21, Alg.6-9 (and Alg.10 via noise.monte_carlo_guide);
Wronski'19 section 5.2, Eq.5-9 and supplement S.3.

Output r_n in [0, 1] on the reference RAW grid (IPOL, D11), or on the quad grid with grid="quad" (runtime
candidate): how much frame n may contribute at that point. The reference itself always has r = 1.

IPOL Alg.6 lines 12-13 and 25-26 disagree on which frame is warped, and neither paper says whose sigma is
used. Here the MOVING frame's mean is warped to the reference, and sigma comes from the reference by default
(ledger D37; sigma_from = "moving" / "max" are toggles).
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

from . import coords

T_BIAS, S_MOVING, S_STATIC, M_TH = 0.12, 2.0, 12.0, 0.8      # IPOL Eq.17, 20


# ---------------------------------------------------------------- N12 / N13

def guide(J):
    """Half-resolution RGB guide of a phase-normalised RGGB mosaic: R, mean G, B of each quad (Alg.7)."""
    return np.stack([J[0::2, 0::2], 0.5 * (J[0::2, 1::2] + J[1::2, 0::2]), J[1::2, 1::2]], axis=-1)


def local_stats(g):
    """3x3 mean and population std per channel (Alg.8); the border replicates the edge quads."""
    m = uniform_filter(g, size=(3, 3, 1), mode="nearest")
    v = uniform_filter(g * g, size=(3, 3, 1), mode="nearest") - m * m
    return m, np.sqrt(np.maximum(v, 0.0))


@dataclass
class RefStats:
    """Reference statistics, computed once per burst."""
    mu: np.ndarray
    sigma: np.ndarray
    shape: tuple
    alias: np.ndarray = None      # D99: green detail (std) the guide misses, per quad


ALIAS_K2, ALIAS_STATIC, ALIAS_MOVING = 4.0, 1.0, 0.5      # D99


def missed_detail(J1, sigma_g, model):
    """D99: std of the detail that averaging the two greens of a quad removes from the guide, over its 3x3 window, beyond noise and beyond
    what the guide itself still shows. Fine periodic texture (perforated metal, mesh) beats to nothing in the guide in some places; there the
    paper's excuse for aliasing (d and sigma comparable) fails and another frame's sampling phase looks like motion. A plain edge shows in the
    guide too and gets nothing."""
    g1, g2 = J1[0::2, 1::2], J1[1::2, 0::2]
    box = lambda v: uniform_filter(v, size=3, mode="nearest")
    lost = box((0.5 * (g1 - g2)) ** 2) - 0.5 * np.maximum(model.a[1] * box(0.5 * (g1 + g2)) + model.b[1], 0.0)
    return np.sqrt(np.maximum(ALIAS_K2 * lost - sigma_g ** 2, 0.0))


def reference_stats(J1, model=None):
    m, s = local_stats(guide(J1))
    return RefStats(m, s, J1.shape, None if model is None else missed_detail(J1, s[..., 1], model))


# ---------------------------------------------------------------- resampling

def dodgson_weights(f, kind="approximating"):
    """Weights of samples -1, 0, +1 at offset f in [-1/2, 1/2] from the centre sample.

    Dodgson 1997: h(s) = -2r s^2 + (r+1)/2 for |s| <= 1/2, r s^2 - (2r + 1/2)|s| + 3(r+1)/4 up to 3/2.
    r = 1/2 "approximating" (the quadratic B-spline, smooth) or r = 1 "interpolating". IPOL does not say
    which; its stated reason is anti-aliasing, hence the default.
    """
    r = {"approximating": 0.5, "interpolating": 1.0}[kind]
    out = lambda s: r * s * s - (2 * r + 0.5) * s + 0.75 * (r + 1)
    return out(1 + f), -2 * r * f * f + 0.5 * (r + 1), out(1 - f)


BICUBIC_CLAMP = True                # D88b: bicubic clamped to its 4 nearest texels
RESAMPLE_KIND = "approximating"     # default guide resampling (paper / IPOL); MFSRv2 passes Options.guide_resample = "bicubic" (D88)


def resample(img, x, y, kind=None):
    """Quad-grid image (H, W, C) at raw coordinates (x, y), 3x3 Dodgson quadratic (or 4x4 Keys bicubic), edge-clamped."""
    kind = kind or RESAMPLE_KIND
    H, W = img.shape[:2]
    qx, qy = coords.raw_to_quad(x), coords.raw_to_quad(y)
    if kind == "bicubic":                                              # sharper: keeps sub-quad detail a misregistration moves
        ix, iy = np.floor(qx).astype(np.int64), np.floor(qy).astype(np.int64)
        k = lambda t: [((-0.5 * t + 1.0) * t - 0.5) * t, (1.5 * t - 2.5) * t * t + 1.0,
                       ((-1.5 * t + 2.0) * t + 0.5) * t, (0.5 * t - 0.5) * t * t]
        wx, wy = k(qx - ix), k(qy - iy)
        out = 0.0
        for j in range(4):
            yy = np.clip(iy + j - 1, 0, H - 1)
            row = 0.0
            for i in range(4):
                row = row + wx[i][..., None] * img[yy, np.clip(ix + i - 1, 0, W - 1)]
            out = out + wy[j][..., None] * row
        if BICUBIC_CLAMP:                                              # no overshoot: ringing at a colour step differs between frames
            c = [img[np.clip(iy + j, 0, H - 1), np.clip(ix + i, 0, W - 1)] for j in (0, 1) for i in (0, 1)]
            out = np.clip(out, np.minimum.reduce(c), np.maximum.reduce(c))
        return out
    ix, iy = np.floor(qx + 0.5).astype(np.int64), np.floor(qy + 0.5).astype(np.int64)
    wx, wy = dodgson_weights(qx - ix, kind), dodgson_weights(qy - iy, kind)
    out = 0.0
    for j in range(3):
        yy = np.clip(iy + j - 1, 0, H - 1)
        row = 0.0
        for i in range(3):
            row = row + wx[i][..., None] * img[yy, np.clip(ix + i - 1, 0, W - 1)]
        out = out + wy[j][..., None] * row
    return out


# ---------------------------------------------------------------- motion prior

def flow_span(flow):
    """M per tile: length of the x/y span of the tile vectors in the 3x3 tile neighbourhood (Eq.20)."""
    ny, nx = flow.shape[:2]
    p = np.pad(flow, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n = np.stack([p[j:j + ny, i:i + nx] for j in range(3) for i in range(3)])
    return np.hypot(*np.moveaxis(n.max(0) - n.min(0), -1, 0))


def at_tiles(tile_values, x, y, tile, grey_step):
    """Per-tile values at raw coordinates (tile-constant, D12)."""
    ny, nx = tile_values.shape[:2]
    ty = np.clip(coords.tile_index(y, tile, grey_step), 0, ny - 1)
    tx = np.clip(coords.tile_index(x, tile, grey_step), 0, nx - 1)
    return tile_values[ty, tx]


# ---------------------------------------------------------------- N18: supplement S.3 (off by default, D9)

S3_SIGNAL = 0.5      # S.3 counts a region when its signal variance exceeds this many noise variances (today's MFSR: 16)


def variance_loss(J1, model, win=7):
    """Share of the local signal variance that the 3x3 guide mean removes, per quad, in [0, 1].

    S.3 compares "the local variance before and after the lowpass filtering" without numbers. Before = the
    green samples at raw resolution, after = the guide's 3x3 mean (the statistic the robustness test uses),
    both over the same win x win quads and with their expected noise variance removed. 0 where the region
    has no signal above noise.
    """
    g1, g2 = J1[0::2, 1::2], J1[1::2, 0::2]
    box = lambda v: uniform_filter(v, size=win, mode="nearest")
    mean = box(0.5 * (g1 + g2))
    var_n = np.maximum(model.a[1] * mean + model.b[1], model.floor)
    before = box(0.5 * (g1 * g1 + g2 * g2)) - mean * mean - var_n
    low = uniform_filter(0.5 * (g1 + g2), size=3, mode="nearest")
    after = np.maximum(box(low * low) - box(low) ** 2 - var_n / 18.0, 0.0)
    sig = before > S3_SIGNAL * var_n
    return np.where(sig, np.clip(1.0 - after / np.where(sig, before, 1.0), 0.0, 1.0), 0.0)


# ---------------------------------------------------------------- N14

@dataclass
class Robustness:
    r: np.ndarray            # final map (after the minimum, or the opening when set)
    R: np.ndarray            # before the minimum
    d2s2: np.ndarray         # d^2 / sigma^2 (noise-corrected)
    M: np.ndarray            # per tile flow span


# D104: extra noise variance (x the guide's own) allowed where motion varies, fading out above this signal / noise; divided by the squared
# exposure ratio, because a longer frame's mistake counts that much more
NOISE_MOVING, NOISE_SNR = 0.0, 4.0      # OFF: 33TJ ghosts in dark moving areas (tail light on the wheel)


def robustness(ref, Jn, tf, tables, gain=1.0, sigma_from="ref", noise_correct=True, prior=True, span=None,
               t=T_BIAS, s_moving=S_MOVING, s_static=S_STATIC, m_th=M_TH, window=5, kind=None,
               grid="raw", s3=None, s3_loss=0.8, opening=None):
    """Robustness of frame Jn against the reference statistics `ref`, given its TileFlow.

    tables: per guide channel Monte-Carlo curves (noise.monte_carlo_guide). gain: exposure of Jn relative to
    the reference (D34; 1 in pure mode). span: per-tile motion span to use instead of Eq.20.
    s3: variance_loss map of the reference enables the S.3 rejection where it exceeds s3_loss and M > m_th.
    opening: (max, min) window sizes on this grid replacing the Eq.21 minimum (sr-pipeline rob_open:
    a max first removes rejections smaller than max, then a wider min keeps the same margin on real ones).
    Points whose match lies outside frame n get r = 0 and do not erode their neighbours.
    """
    H, W = ref.shape
    if grid == "raw":
        y, x = np.mgrid[0:H, 0:W].astype(np.float64)
    else:
        qy, qx = np.mgrid[0:H // 2, 0:W // 2].astype(np.float64)
        x, y = coords.quad_to_raw(qx), coords.quad_to_raw(qy)
    v = at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
    xn, yn = x + v[..., 0], y + v[..., 1]
    mu_n, sg_n = local_stats(guide(Jn) / gain)
    mu1, mun = resample(ref.mu, x, y, kind), resample(mu_n, xn, yn, kind)
    if sigma_from == "ref":
        sg = resample(ref.sigma, x, y, kind)
    elif sigma_from == "moving":
        sg = resample(sg_n, xn, yn, kind)
    elif sigma_from == "max":
        sg = np.maximum(resample(ref.sigma, x, y, kind), resample(sg_n, xn, yn, kind))
    elif sigma_from == "both":                                               # D59: an edge excuses a difference only if both show it
        sg = np.minimum(resample(ref.sigma, x, y, kind), resample(sg_n, xn, yn, kind))
    else:
        raise ValueError(f"unknown sigma_from {sigma_from!r}")
    d = np.abs(mu1 - mun)
    if noise_correct:
        st = np.stack([tables[c].sigma_at(mu1[..., c]) for c in range(3)], -1)
        dt = np.stack([tables[c].d_at(mu1[..., c]) for c in range(3)], -1)
        sg = np.maximum(sg, st)                                              # Eq.18a
        d = d * d * d / np.maximum(d * d + dt * dt, 1e-30)                   # Eq.18b
    M = flow_span(tf.flow) if span is None else span
    Mx = at_tiles(M, x, y, tf.tile, tf.grey_step)
    d2, s2 = (d * d).sum(-1), (sg * sg).sum(-1)                              # Eq.19
    if ref.alias is not None:                                                # D99 (colours by the local mean: the detail is taken as neutral)
        al = resample(ref.alias[..., None], x, y, kind) * mu1 / np.maximum(mu1[..., 1:2], 1e-4)
        s2 = s2 + np.where(Mx > m_th, ALIAS_MOVING, ALIAS_STATIC) ** 2 * (al * al).sum(-1)
    if noise_correct and NOISE_MOVING > 0 and ref.alias is not None:         # D104: a noise dip of the reference must not reject every other frame
        q4 = (np.maximum(mu1, mun) / np.maximum(st * NOISE_SNR, 1e-9)) ** 4
        s2 = s2 + np.where(Mx > m_th, NOISE_MOVING / max(gain * gain, 1.0), 0.0) * (st * st / (1.0 + q4)).sum(-1)
    q = d2 / np.maximum(s2, 1e-30)
    s = np.where(Mx > m_th, s_moving, s_static) if prior else s_static
    R = np.clip(s * np.exp(-q) - t, 0.0, 1.0)                                # Eq.17
    if s3 is not None:
        hf = (s3 if grid == "quad" else np.repeat(np.repeat(s3, 2, 0), 2, 1)) > s3_loss
        R = np.where(hf & (Mx > m_th), 0.0, R)
    out = (xn < -0.5) | (xn > W - 0.5) | (yn < -0.5) | (yn > H - 0.5)
    k = window if grid == "raw" else max(window // 2 | 1, 1)                 # 5 raw px ~ 3 quads
    base = np.where(out, 1.0, R)
    if opening is not None:
        r = minimum_filter(maximum_filter(base, size=opening[0], mode="nearest"),
                           size=opening[1], mode="nearest")
    else:
        r = minimum_filter(base, size=k, mode="nearest")                     # Eq.21
    return Robustness(np.where(out, 0.0, r), R, q, M)


# ---------------------------------------------------------------- D44: both sides of a tile border agree

def cross_tile(r, tf, M, rob):
    """Lower r towards each tile border to what the vector of the tile across that border would give there.

    Without it, a tile that accepts a frame next to one that rejects it prints a step at the border (moving
    water, people: F23). hat = 1 at the border, 0 at the tile centre. rob(tf_pixel, span_pixel) -> r map.
    """
    from dataclasses import replace
    H, W = r.shape
    T = tf.tile * tf.grey_step
    ny, nx = tf.flow.shape[:2]
    y, x = (np.arange(H) + 0.5) / T, (np.arange(W) + 0.5) / T
    iy, ix = np.minimum(y.astype(int), ny - 1), np.minimum(x.astype(int), nx - 1)
    jy = np.clip(np.round(y).astype(int) * 2 - 1 - iy, 0, ny - 1)
    jx = np.clip(np.round(x).astype(int) * 2 - 1 - ix, 0, nx - 1)
    hy, hx = np.clip(1 - 2 * np.abs(y - np.round(y)), 0, 1), np.clip(1 - 2 * np.abs(x - np.round(x)), 0, 1)
    span = M[iy[:, None], ix[None, :]]
    px = lambda f: replace(tf, flow=f, tile=1, grey_step=1)
    a = np.minimum(r, rob(px(tf.flow[jy[:, None], ix[None, :]]), span))
    b = np.minimum(r, rob(px(tf.flow[iy[:, None], jx[None, :]]), span))
    return np.minimum(r + hy[:, None] * (a - r), r + hx[None, :] * (b - r))


# ---------------------------------------------------------------- D59: shift across the local edge

EDGE_SIGMA, EDGE_SCALE, EDGE_NOISE, EDGE_COHERENCE = 1.5, 0.3, 1.5, (0.3, 0.6)      # px, px, sigmas, range of (l1 - l2) / (l1 + l2)
EDGE_STILL = 1e9           # D67: where tiles agree, the part of a shift across an edge that is let through (px); 1e9 = off
EDGE_SPAN = 0.5         # only where the motion of neighbouring tiles differs by more (px): aliased detail of still scenes looks like a shift


def edge_shift(G1, Gw, noise_var):
    """Remaining shift (px) ACROSS the local edge between the reference grey and frame n warped onto it, beyond the noise.

    The structure tensor of the pair gives the edge normal; least squares along it gives the shift. A shift along an edge changes
    nothing and is ignored, which a local mean / variance test cannot do: at an edge its variance is large and excuses any shift.
    """
    from scipy.ndimage import gaussian_filter
    f = lambda z: gaussian_filter(z, EDGE_SIGMA, mode="nearest")
    gy, gx = np.gradient(0.5 * (G1 + Gw))
    d = Gw - G1
    xx, xy, yy, bx, by = f(gx * gx), f(gx * gy), f(gy * gy), f(gx * d), f(gy * d)
    r = np.hypot(xx - yy, 2.0 * xy)
    l1 = 0.5 * (xx + yy + r) + 1e-30
    t = 0.5 * np.arctan2(2.0 * xy, xx - yy)
    e = np.abs(np.cos(t) * bx + np.sin(t) * by) / l1
    sd = np.sqrt(4.0 * noise_var / (l1 * 4.0 * np.pi * EDGE_SIGMA ** 2))
    c = np.clip((r / (xx + yy + 1e-30) - EDGE_COHERENCE[0]) / (EDGE_COHERENCE[1] - EDGE_COHERENCE[0]), 0.0, 1.0)
    return np.maximum(e - EDGE_NOISE * sd, 0.0) * c


def edge_weight(shift):
    return np.exp(-(shift / EDGE_SCALE) ** 2)


# ---------------------------------------------------------------- D68: unblocker (reference-only aliasing cap, idea: today's MFSR / Jamy-L)

UNBLOCK_T, UNBLOCK_S, UNBLOCK_CAP = 0.45, (128.0 / 9.0) ** 0.5, 0.2


def unblock_score(J1, model, ts=8):
    """Per 8x8-quad tile: how much fine (pixel-level) green detail the reference has beyond what a blurred version keeps, beyond noise.
    High = aliasing that a misaligned frame turns into blocks. Returns a map on the raw grid in [0, UNBLOCK_CAP]."""
    H, W = J1.shape
    g1, g2 = J1[0::2, 1::2], J1[1::2, 0::2]
    h, w = (H // 2) // ts, (W // 2) // ts
    if not h or not w:
        return np.zeros((H, W))
    blur = lambda v: uniform_filter(v, size=3, mode="reflect")
    tile = lambda v: v[:h * ts, :w * ts].reshape(h, ts, w, ts)
    coarse = tile(blur(0.5 * (g1 + g2))).var(axis=(1, 3))
    fine = np.stack([tile(g1), tile(g2)]).var(axis=(0, 2, 4))
    m = np.stack([tile(g1), tile(g2)]).mean(axis=(0, 2, 4))
    fine = fine - 2.0 * (model.a[1] * np.maximum(m, 0) + model.b[1])
    score = np.where(coarse > 0, UNBLOCK_CAP * (np.sqrt(np.maximum(fine, 0) / np.maximum(coarse, 1e-30)) / UNBLOCK_S - UNBLOCK_T), UNBLOCK_CAP)
    score = np.clip(uniform_filter(np.clip(score, 0, 1), 3, mode="nearest"), 0, 1)
    full = np.repeat(np.repeat(score, 2 * ts, 0), 2 * ts, 1)
    out = np.zeros((H, W))
    out[:full.shape[0], :full.shape[1]] = full[:H, :W]
    return out
