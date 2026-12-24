# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""NumPy reference of the shared local tone mapping (LTM).

grid  = per cell (long edge <= GRID): mean log2 luminance m, noise, and a bilateral grid: the 16 taps of 2 x 2 boxes
        per cell splatted linearly into Z_BINS bins of 1 EV (weight, weight * L), so the cost per cell is fixed
        (shaders/ltm/ltm.glsl does the same)
blur  = Gaussian in x and y (radius * long edge) and in light (RANGE_SIGMA EV): Chen, Paris & Durand 2007
base  = trilinear slice at (x, y, L), sum / weight;  gain = curve(base) - base (EV);  rgb *= 2^gain
The guided filter this replaces (2026-12-16..20) kept only 59 % of the texture beside a 6 EV edge; the grid keeps all
of it and is closer to the local Laplacian reference on real scenes (~/RawLens-prior/ltm/bilgrid_proto.py).
"""
from dataclasses import dataclass

import cv2
import numpy as np

AP1_Y = np.array([.2722287, .6740818, .0536895], np.float32)
GREY = np.log2(.18)
GRID = 128
NOISE_EDGE = 2040     # noise is measured on boxes of long edge / NOISE_EDGE px: one Bayer quad at 12 MP
FLOOR = 2.0 ** -14
SI = SC = 48
LO, HI = -13.0, 7.0
Z_LO, Z_BINS = -12.0, 24            # bin k holds light Z_LO + k EV
RANGE_K = np.exp(-np.arange(5) ** 2 / (2 * 1.5 ** 2)).astype(np.float32)   # RANGE_SIGMA 1.5 EV, 4 bins each side
AUTO_HIGHLIGHTS = 1.125           # Auto highlight amount, shadows stay at 1 (user, 2026-12-20)
SUPPORT_EPS = 1e-3                  # weight (a cell's taps sum to 1) under which the base falls back to L


def load_lut(path):
    """VfToneLut atlas -> [i][y][x][rgb]."""
    a = np.fromfile(path, "<f4").reshape(SC, SI, SC, 4)[..., :3]
    return a.transpose(1, 0, 2, 3)


def tone(lut, rgb):
    """VfToneLut.lookup: encoded sRGB 0..1."""
    a = np.maximum(rgb, 0).astype(np.float32)
    s = a.sum(-1)
    pi = np.clip((np.log2(s + 2 ** LO) - LO) / (HI - LO), 0, 1) * (SI - 1)
    d = np.maximum(s, 1e-12)
    px = np.clip(a[..., 0] / d, 0, 1) * (SC - 1)
    py = np.clip(a[..., 2] / d, 0, 1) * (SC - 1)
    i0, x0, y0 = (np.minimum(p.astype(np.int32), n - 2) for p, n in ((pi, SI), (px, SC), (py, SC)))
    fi, fx, fy = pi - i0, px - x0, py - y0
    out = 0
    for k in range(8):
        di, dx, dy = k & 1, k >> 1 & 1, k >> 2 & 1
        w = (fi if di else 1 - fi) * (fx if dx else 1 - fx) * (fy if dy else 1 - fy)
        out = out + w[..., None] * lut[i0 + di, y0 + dy, x0 + dx]
    return np.clip(out, 0, 1)


RAMP_EV = np.linspace(-9, 8, 1701)


AUTO_STRENGTH = {"AGX": .5, "SIGMOID": 1.0, "ACES_2": 1.0, "OPENDRT": 1.0}      # user's choice 2026-12-16


def window(lut, lo=.10, hi=.825):
    """Scene range (EV from grey) the mapper shows, and its grey ramp. hi is a share of the mapper's own
    peak: AgX never reaches display white."""
    v = tone(lut, np.repeat(.18 * 2 ** RAMP_EV[:, None], 3, 1).astype(np.float32))[:, 1]
    # hi .825 + AUTO_HIGHLIGHTS: the 'hybrid' the user chose 2026-12-20 (.85 matched the old CPU LocalHighlightCompression)
    return float(RAMP_EV[np.argmax(v >= lo)]), float(RAMP_EV[np.argmax(v >= hi * v[-1])]), v


NOISE_VISIBLE = .012      # display noise (sigma, encoded 0..1) a lifted shadow may show


def noise_lift(win, sigma, x):
    """Largest lift (EV) at x EV under grey that keeps log noise sigma under NOISE_VISIBLE on the display."""
    slope = np.gradient(win[2], RAMP_EV)
    ok = (RAMP_EV <= 0) & (RAMP_EV >= -x) & (slope * sigma > NOISE_VISIBLE)
    return float(RAMP_EV[np.argmax(ok)] + x) if ok.any() else x


def shadow_noise(noise, m):
    """Lower quartile (flat cells) of the cell noise in the darkest quarter of the frame."""
    return float(np.percentile(noise[m <= np.percentile(m, 25)], 25))


@dataclass
class Params:
    strength: float = 1.0
    highlights: float = 1.0
    shadows: float = 1.0
    local_contrast: float = 0.0
    radius: float = .04          # Gaussian-equivalent radius, part of the long edge
    max_lift: float = 2.0        # EV
    min_slope: float = .4
    night: float = 0.0           # 0 day .. 1 full night: the meter's own night look; keeps the dark dark


def luma_log(rgb):
    return light(rgb @ AP1_Y)


def cell_of(shape):
    return max(1, int(np.ceil(max(shape) / GRID)))


def box_of(shape):
    return max(1, int(round(max(shape) / NOISE_EDGE)))


def taps(s, b):
    """4 x 4 tap corners in a cell of size s, index j * 4 + i; a tap is 2 x 2 boxes of b x b px, staggered."""
    slot = [i * s // 4 for i in range(4)]
    shift = max(s // 4 - 2 * b, 0)
    return [(slot[i] + (j & 1) * shift, slot[j] + (i & 1) * shift) for j in range(4) for i in range(4)]


def light(y):
    return np.where(y > 0, np.log2(np.where(y > 0, y, 0) + FLOOR), -14.0).astype(np.float32) - np.float32(GREY)


def reduce(rgb):
    """Grid of m (mean L), bilateral splats (W, S), noise (log2 sigma at box scale), cell size."""
    y = rgb @ AP1_Y
    y = np.where(y > 0, y, 0).astype(np.float32)        # NaN and negatives count as black
    H, W = y.shape
    s, b = cell_of(y.shape), box_of(y.shape)
    h, w = H // s, W // s

    def box(x0, y0):
        acc = 0
        for v in range(b):
            for u in range(b):
                acc = acc + y[np.ix_(np.minimum(np.arange(h) * s + y0 + v, H - 1), np.minimum(np.arange(w) * s + x0 + u, W - 1))]
        return light(acc / (b * b))
    sub = [[0, 0], [0, 0]]
    noise = 0
    zw = np.zeros((Z_BINS, h, w), np.float32)
    zs = np.zeros_like(zw)
    for n, (x, yy) in enumerate(taps(s, b)):
        q = [box(x, yy), box(x + b, yy), box(x, yy + b), box(x + b, yy + b)]
        sub[n // 8][n % 4 // 2] = sub[n // 8][n % 4 // 2] + sum(q) / 16
        noise = noise + np.abs(q[0] - q[1] - q[2] + q[3]) / 16
        splat(zw, zs, sum(q) / 4, 1 / 16)
    subs = sum(sub, [])
    return sum(subs) / 4, (zw, zs), noise * np.float32(.5 * 1.2533), s


def bin_of(t):
    z = np.clip(t - Z_LO, 0, Z_BINS - 1)
    z0 = np.minimum(np.floor(z), Z_BINS - 2).astype(int)
    return z0, (z - z0).astype(np.float32)


def splat(W, S, t, wt):
    z0, f = bin_of(t)
    iy, ix = np.indices(t.shape)
    for k, v in ((z0, (1 - f) * wt), (z0 + 1, f * wt)):
        np.add.at(W, (k, iy, ix), v)
        np.add.at(S, (k, iy, ix), v * t)


def blur_grid(splats, p):
    """Gaussian in x, light (zero outside the bins) and y; spatial borders repeat the edge cell."""
    W, S = splats
    sig = p.radius * max(W.shape[1:]) / 2
    k = 2 * int(np.ceil(3 * sig)) + 1
    rk = np.concatenate([RANGE_K[:0:-1], RANGE_K])
    rk /= rk.sum()

    def blur(V):
        V = np.stack([cv2.GaussianBlur(v, (k, k), sig, borderType=cv2.BORDER_REPLICATE) for v in V])
        return np.apply_along_axis(lambda a: np.convolve(a, rk, "same"), 0, V).astype(np.float32)
    return blur(W), blur(S)


def slice_cells(grid, t):
    """Base at each cell centre for light t (grid shape)."""
    W, S = grid
    z0, f = bin_of(t)
    iy, ix = np.indices(t.shape)
    w = W[z0, iy, ix] * (1 - f) + W[z0 + 1, iy, ix] * f
    s = S[z0, iy, ix] * (1 - f) + S[z0 + 1, iy, ix] * f
    return (s + SUPPORT_EPS * t) / (w + SUPPORT_EPS)


def slice_full(grid, cell, L):
    """Base per pixel: bilinear between cells like a GPU sampler, linear between bins."""
    W, S = grid
    z0, f = bin_of(L)
    w = np.zeros_like(L)
    s = np.zeros_like(L)
    for k in range(Z_BINS):
        m = (z0 == k) | (z0 + 1 == k)
        if not m.any():
            continue
        wz = np.where(z0 == k, 1 - f, np.where(z0 + 1 == k, f, 0)).astype(np.float32)
        w += wz * upsample(W[k], cell, L.shape)
        s += wz * upsample(S[k], cell, L.shape)
    return (s + SUPPORT_EPS * L) / (w + SUPPORT_EPS)


def upsample(x, s, shape):
    """Bilinear with texel centres aligned, as a GPU sampler does."""
    h, w = shape
    xs = (np.arange(w, dtype=np.float32) + .5) / s - .5
    ys = (np.arange(h, dtype=np.float32) + .5) / s - .5
    return cv2.remap(x, *np.meshgrid(xs, ys), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def side(span, room, amount, p):
    """c of x / (1 + c x) that maps the scene span into the mapper's room; 0 = fits already."""
    if span <= room or amount <= 0:
        return 0.0
    c = (1 / room - 1 / span) * amount
    return min(c, (p.min_slope ** -.5 - 1) / span)      # slope at the end of the span >= min_slope


def curve_params(base, win, p, sigma=0.0):
    lo, hi = np.percentile(base, [.5, 99.5])
    ch = side(max(hi, 0), win[1], min(p.strength * p.highlights * AUTO_HIGHLIGHTS, 2.0), p)
    cs = side(max(-lo, 0), -win[0], p.strength * p.shadows * (1 - p.night), p)
    cap = 0.0
    if cs > 0:                                          # lift at the dark end: noise and hard cap
        cap = min(noise_lift(win, sigma, -lo), p.max_lift, cs * lo * lo / (1 - cs * lo))
        cs = cap / (-lo * max(-lo - cap, 1e-3))
    return ch, cs, cap, lo, hi


def gain_ev(b, ch, cs, cap):
    """Monotone: slope 1 at grey, and 1 again below the dark end (constant lift)."""
    return np.where(b >= 0, b / (1 + ch * np.maximum(b, 0)) - b,
                    np.minimum(b / (1 + cs * np.maximum(-b, 0)) - b, cap))


def apply(rgb, win, p=Params(), info=None):
    L = luma_log(rgb)
    g, splats, noise, s = reduce(rgb)
    grid = blur_grid(splats, p)
    sigma = shadow_noise(noise, g)
    ch, cs, cap, lo, hi = curve_params(slice_cells(grid, g), win, p, sigma)
    base = slice_full(grid, s, L)
    ev = gain_ev(base, ch, cs, cap)
    if p.local_contrast:
        ev = ev + p.local_contrast * np.clip(L - base, -1, 1)
    if info is not None:
        info.update(ch=ch, cs=cs, cap=cap, sigma=sigma, lo=lo, hi=hi, ev=ev, base=base)
    return rgb * np.exp2(ev)[..., None].astype(np.float32)


def apply_llf(rgb, win, p=Params(), levels=24, sigma=1.0):
    """Reference: fast local Laplacian (Aubry 2014) with the same tone curve on the edges > sigma."""
    L = luma_log(rgb)
    g, splats, noise, s = reduce(rgb)
    ch, cs, cap, *_ = curve_params(slice_cells(blur_grid(splats, p), g), win, p, shadow_noise(noise, g))
    n = int(np.log2(min(L.shape))) - 3
    f = lambda x: x + gain_ev(x, ch, cs, cap)
    gp = [L]
    for _ in range(n):
        gp.append(cv2.pyrDown(gp[-1]))
    out = [np.zeros_like(x) for x in gp[:-1]] + [f(gp[-1]).astype(np.float32)]
    ks = np.linspace(L.min(), L.max(), levels, dtype=np.float32)
    step = ks[1] - ks[0]
    for k in ks:
        d = L - k
        # detail (|d| < sigma) kept; larger steps follow the curve around k
        far = np.sign(d) * sigma
        r = np.where(np.abs(d) <= sigma, k + d, k + far + (f(L) - f(k + far))).astype(np.float32)
        for i in range(n):
            nx = cv2.pyrDown(r)
            lap = r - cv2.pyrUp(nx, dstsize=r.shape[1::-1])
            out[i] += lap * np.maximum(1 - np.abs(gp[i] - k) / step, 0)
            r = nx
    r = out[-1]
    for i in range(n - 1, -1, -1):
        r = cv2.pyrUp(r, dstsize=out[i].shape[1::-1]) + out[i]
    return rgb * np.exp2(r - L)[..., None].astype(np.float32)
