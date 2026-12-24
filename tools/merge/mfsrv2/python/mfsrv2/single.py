# SPDX-License-Identifier: Apache-2.0
"""Fallback where the burst is rejected (M2a, ledger D60, D61): a real demosaic of the reference frame alone.

IPOL Alg.11 averages the samples of each colour separately with a wide kernel; on one frame that blurs and leaves colour fringes
(finding F45). Here the full green plane comes first, interpolated along the smoother axis (classical Hamilton-Adams idea), then one
5x5 gather along the merge kernels gives green, and red and blue follow green through their LOCAL colour ratio. The ratio makes
white balance unnecessary; where noise dominates it goes to 0 and the plain kernel mean of the colour remains.
"""
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, map_coordinates

from . import coords, kernel

GREEN_SCALE, COLOUR_SCALE, COLOUR_MIN, RATIO_MAX = 2.0, 4.0, 0.6, 2.0     # Omega factors, added variance (px^2), ratio limit
GUIDE_SIGMAS = 3.0           # D89: red / blue samples weighted by green similarity (noise sigmas); 0 = off
SWITCH, SWITCH_BLUR = (3.0, 6.0), 1.5        # D75 / D86: merged-frame count range of the blend (D75 1.5 -> 3; D86: a few frames through thin kernels
                                             # sample the output sparsely -> checker on water / leaves); blur of Rc (raw px)
SWITCH_DARK, SWITCH_SNR = (1.0, 3.0), (6.0, 14.0)      # D107
_PAD = 6
_B5 = np.outer([1, 4, 6, 4, 1], [1, 4, 6, 4, 1]) / 256.0


def _sites(H, W):
    y, x = np.mgrid[:H, :W]
    return (y % 2 == 0) & (x % 2 == 0), (y + x) % 2 == 1, (y % 2 == 1) & (x % 2 == 1)


def _levelled(J, a, b):
    """Red and blue samples scaled to the local green level, so that second differences across colours are meaningful."""
    sites, out = _sites(*J.shape), J.copy()
    mean = [convolve(J * m, _B5, mode="mirror") / convolve(m * 1.0, _B5, mode="mirror") for m in sites]
    for c in (0, 2):
        nu = 0.1 * (a * np.clip(mean[c], 0, None) + b)
        out = np.where(sites[c], J * np.clip(mean[1] * mean[c] / (mean[c] ** 2 + nu), 0.0, 8.0), out)
    return out


def green_plane(J, a, b):
    """Green at every raw pixel. a, b: noise variance a * signal + b of the mosaic."""
    P = np.pad(np.asarray(J, dtype=np.float64), _PAD, mode="reflect")     # even, so the RGGB phase stays
    K = _levelled(P, a, b)
    at = lambda dy, dx: np.roll(K, (dy, dx), (0, 1))
    est, weight = [], []
    noise = 8.0 * (a * np.clip(convolve(K, np.ones((5, 5)) / 25, mode="mirror"), 0, None) + b)     # energy of noise alone
    for p, m, pp, mm in ((at(0, 1), at(0, -1), at(0, 2), at(0, -2)), (at(1, 0), at(-1, 0), at(2, 0), at(-2, 0))):
        second = 2.0 * K - pp - mm
        est.append(0.5 * (p + m) + 0.25 * second)
        e = convolve((np.abs(p - m) + np.abs(second)) ** 2, np.ones((5, 5)), mode="mirror") / 25
        weight.append(1.0 / (np.maximum(e - noise, 0.0) + 0.15 * noise) ** 2)
    g = (weight[0] * est[0] + weight[1] * est[1]) / (weight[0] + weight[1])
    g = g[_PAD:-_PAD, _PAD:-_PAD]
    return np.where(_sites(*g.shape)[1], J, g)


def _mirror(i, n):
    return np.abs(i) - 2 * np.maximum(i - n + 1, 0)


def reconstruct(J, omega, a, b, s):
    """One RGGB mosaic -> (H s, W s, 3)."""
    H, W = J.shape
    g = green_plane(J, a, b)
    y, x = np.meshgrid(coords.out_to_raw(np.arange(H * s), s), coords.out_to_raw(np.arange(W * s), s), indexing="ij")
    O = kernel.fetch(omega, x, y)
    Og, Oc = kernel.invert(O * GREEN_SCALE), kernel.invert(O * COLOUR_SCALE + COLOUR_MIN * np.array([1.0, 0.0, 1.0]))
    cy, cx = coords.nearest_index(y), coords.nearest_index(x)
    g0 = g[_mirror(cy, H), _mirror(cx, W)]                       # D89: green at the output pixel
    gs2 = (GUIDE_SIGMAS ** 2) * 2.0 * (a * np.clip(g0, 0, None) + b) if GUIDE_SIGMAS else None
    gn = gd = 0.0
    n, d, l, d2 = ({0: 0.0, 2: 0.0} for _ in range(4))
    for oy in range(-2, 3):
        for ox in range(-2, 3):
            iy, ix = cy + oy, cx + ox
            v, u = _mirror(iy, H), _mirror(ix, W)
            w = kernel.weight(Og, ix - x, iy - y)
            gn, gd = gn + w * g[v, u], gd + w
            w = kernel.weight(Oc, ix - x, iy - y)
            if gs2 is not None:                                       # D89: a sample across a colour edge has another green
                w = w * (np.exp(-0.5 * (g[v, u] - g0) ** 2 / np.maximum(gs2, 1e-12)) + 1e-4)
            for c in (0, 2):
                e = w * ((v % 2 == c // 2) & (u % 2 == c // 2))
                n[c], d[c], l[c], d2[c] = n[c] + e * J[v, u], d[c] + e, l[c] + e * g[v, u], d2[c] + e * e
    G = gn / gd
    out = [None, G, None]
    for c in (0, 2):
        colour, level = n[c] / d[c], l[c] / d[c]
        nu = (a * np.clip(level, 0, None) + b) * d2[c] / d[c] ** 2
        out[c] = colour + np.clip(colour * level / (level * level + nu), 0.0, RATIO_MAX) * (G - level)
    return np.stack(out, -1)


def green_snr(J, a, b):
    g = np.clip(gaussian_filter(green_plane(J, a, b), SWITCH_BLUR), 0.0, None)
    return g / np.sqrt(np.maximum(a * g + b, 1e-12))


def burst_share(Rc, r_max, s, snr=None):
    """Share of the burst merge in the output, (H s, W s): 0 below r_max accepted frames, 1 above twice that, smooth in between."""
    H, W = Rc.shape
    y, x = np.meshgrid(coords.out_to_raw(np.arange(H * s), s), coords.out_to_raw(np.arange(W * s), s), indexing="ij")
    r = map_coordinates(gaussian_filter(Rc, SWITCH_BLUR), [y, x], order=1, mode="nearest")   # D75: frames, not x r_max
    lo, hi = SWITCH
    if snr is not None:                                                    # D107: keep the burst longer where one frame is mostly noise
        t = np.clip((map_coordinates(snr, [y, x], order=1, mode="nearest") - SWITCH_SNR[0]) / (SWITCH_SNR[1] - SWITCH_SNR[0]), 0.0, 1.0)
        t = t * t * (3.0 - 2.0 * t)
        lo, hi = (d + t * (v - d) for d, v in zip(SWITCH_DARK, SWITCH))
    u = np.clip((r - lo) / (hi - lo), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ---------------------------------------------------------------- D64: merge red and blue as differences from green

def green_at_rb(J):
    """Green at the red and blue sites of one RGGB mosaic: mean of the two green neighbours along the smoother axis (all four when
    equal). Green sites keep their sample."""
    P = np.pad(np.asarray(J, dtype=np.float64), 2, mode="reflect")
    at = lambda dy, dx: P[2 + dy:P.shape[0] - 2 + dy, 2 + dx:P.shape[1] - 2 + dx]
    h, v = 0.5 * (at(0, -1) + at(0, 1)), 0.5 * (at(-1, 0) + at(1, 0))
    gh = np.abs(at(0, -1) - at(0, 1)) + np.abs(2 * at(0, 0) - at(0, -2) - at(0, 2))
    gv = np.abs(at(-1, 0) - at(1, 0)) + np.abs(2 * at(0, 0) - at(-2, 0) - at(2, 0))
    g = np.where(gh < gv, h, np.where(gv < gh, v, 0.5 * (h + v)))
    return np.where(_sites(*J.shape)[1], J, g)


def white_balance(J):
    """Gains (R, B) that bring red and blue to the green level of this frame: ratio of channel medians over the brighter half."""
    s = _sites(*J.shape)
    m = [np.median(J[k][J[k] > np.median(J[k])]) for k in s]
    return m[1] / max(m[0], 1e-6), m[1] / max(m[2], 1e-6)


def to_differences(J, wb):
    """R and B sites become wb * C - green there (smooth for most scenes, so their sparse sampling aliases far less)."""
    s, g = _sites(*J.shape), green_at_rb(J)
    return np.where(s[0], wb[0] * J - g, np.where(s[2], wb[1] * J - g, J))


def from_differences(rgb, wb):
    out = rgb.copy()
    out[..., 0] = (rgb[..., 0] + rgb[..., 1]) / wb[0]
    out[..., 2] = (rgb[..., 2] + rgb[..., 1]) / wb[1]
    return out


def to_differences_merged(Jn, wb, green, s, flow):
    """D64 with the burst's own green: at each red / blue sample of frame n, green is read from the merged green (output grid, scale s)
    where that sample lands on the reference. flow: (H, W, 2) raw px of frame n per reference pixel; the sample's own position is
    used to look it up (motion varies slowly)."""
    from scipy.ndimage import map_coordinates
    H, W = Jn.shape
    y, x = np.mgrid[:H, :W].astype(np.float64)
    gy, gx = (y - flow[..., 1]), (x - flow[..., 0])                 # approximately where sample (x, y) of frame n sits in the reference
    g = map_coordinates(green, [(gy + 0.5) * s - 0.5, (gx + 0.5) * s - 0.5], order=3, mode="nearest")
    sites = _sites(H, W)
    return np.where(sites[0], wb[0] * Jn - g, np.where(sites[2], wb[1] * Jn - g, Jn))


# ---------------------------------------------------------------- D66: colour noise after the merge, guided by green

def _box(a, r):
    from scipy.ndimage import uniform_filter
    return uniform_filter(a, 2 * r + 1, mode="reflect")


CHROMA_LIMIT = 1.5


WIDE_FADE = 3.0         # D105: the wide pass fades out where the change is above WIDE_LIMIT / sqrt(3) noise stds


def chroma_denoise(rgb, model, frames_merged, s, wb, radius=None, strength=2.0, wide=True):
    """D66 + D66b: a wide pass first where few frames merged (single-frame colour noise is coarse), then the fine pass everywhere."""
    om = base_weights(rgb, model, wb)                               # D80: once, from the merged image (GPU: host)
    if wide:
        few = np.clip(1.0 - (frames_merged - 1.0) / WIDE_FRAMES, 0.0, 1.0)
        if NOISY_WIDE:                                              # D66c: also where the merged colour noise is high (night blotches)
            few = np.maximum(few, np.clip((chroma_rel_noise(rgb, model, frames_merged, wb) - NOISY_WIDE[0]) / (NOISY_WIDE[1] - NOISY_WIDE[0]), 0.0, 1.0))
        if few.max() > 0:
            w = chroma_denoise_pass(rgb, model, frames_merged, s, wb, WIDE_RADIUS * s, strength, WIDE_LIMIT, om, sub=WIDE_SUB, fade=WIDE_FADE)
            rgb = rgb + few[..., None] * (w - rgb)
    return chroma_denoise_pass(rgb, model, frames_merged, s, wb, radius or 3 * s, strength, CHROMA_LIMIT, om)


WIDE_FRAMES, WIDE_RADIUS, WIDE_LIMIT = 3.0, 10, 3.0
WIDE_SUB = 2            # D95: the wide pass's guided-filter coefficients on a 2x2-averaged grid (He & Sun 2015, fast guided filter)


def _down2(x):
    """2 x 2 means (an odd last row / column is repeated)."""
    H, W = x.shape
    x = np.pad(x, ((0, H % 2), (0, W % 2)), mode="edge")
    return 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])


def _up2(x, H, W):
    """Bilinear from the 2 x 2 grid back to H x W: sample centres at (i + 0.5) / 2 - 0.5, edges held (GPU: clamp-to-edge)."""
    def axis(n, m):
        c = (np.arange(n) + 0.5) / 2.0 - 0.5
        i0 = np.clip(np.floor(c).astype(int), 0, m - 1)
        i1 = np.clip(i0 + 1, 0, m - 1)
        f = np.clip(c - np.floor(c), 0.0, 1.0)
        f = np.where(c < 0, 0.0, f)
        return i0, i1, f
    y0, y1, fy = axis(H, x.shape[0])
    x0, x1, fx = axis(W, x.shape[1])
    r0 = x[y0][:, x0] * (1 - fx) + x[y0][:, x1] * fx
    r1 = x[y1][:, x0] * (1 - fx) + x[y1][:, x1] * fx
    return r0 * (1 - fy[:, None]) + r1 * fy[:, None]
NOISY_WIDE = (0.05, 0.25)  # D66c: (relative colour noise where the wide pass starts, where it is full); None = off


def chroma_rel_noise(rgb, model, frames_merged, wb):
    """Merged noise of the colour difference wb R - G relative to green, smoothed (8 px): the night-blotch indicator."""
    from scipy.ndimage import gaussian_filter
    a, b = np.asarray(model.a, float), np.asarray(model.b, float)
    G = np.clip(rgb[..., 1], 1e-6, None)
    var = (wb[0] ** 2 * (a[0] * np.clip(rgb[..., 0], 0, None) + b[0]) + a[1] * G + b[1]) / frames_merged
    return gaussian_filter(np.sqrt(var) / G, 8.0)


# D108: noise spectrum (8 x 8 DCT, separable) of a flat merge kernel of std LUMA_SIGMA raw px at output scale 1 and 2 (bench/luma_dct_table.py)
LUMA_SIGMA = np.array([0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0])
LUMA_SPECTRUM = np.array([
    [[2.2041, 2.1735, 2.1293, 2.1938, 2.1858, 2.2147, 2.2202, 2.1854], [1.9014, 1.8602, 1.8166, 1.8522, 1.8182, 1.8306, 1.8143, 1.7814],
     [1.7268, 1.6713, 1.6177, 1.6075, 1.5426, 1.5188, 1.4701, 1.4279], [1.6248, 1.5500, 1.4774, 1.4153, 1.3147, 1.2455, 1.1594, 1.1027],
     [1.5219, 1.4006, 1.2788, 1.1209, 0.9496, 0.7978, 0.6527, 0.5703], [1.4715, 1.3094, 1.1426, 0.9172, 0.6938, 0.4964, 0.3339, 0.2465],
     [1.4397, 1.2350, 1.0178, 0.7314, 0.4661, 0.2562, 0.1179, 0.0557], [1.4664, 1.2196, 0.9671, 0.6392, 0.3493, 0.1478, 0.0483, 0.0214],
     [1.4713, 1.1898, 0.9148, 0.5703, 0.2748, 0.0932, 0.0313, 0.0371]],
    [[3.2358, 3.0552, 2.8519, 2.5438, 1.9478, 1.8098, 1.5212, 1.3268], [3.0784, 2.8351, 2.5602, 2.1534, 1.3631, 1.2640, 0.9396, 0.7286],
     [2.9354, 2.6134, 2.2627, 1.7810, 0.9452, 0.8406, 0.5354, 0.3525], [2.7843, 2.3823, 1.9638, 1.4333, 0.6574, 0.5383, 0.2917, 0.1590],
     [2.4865, 1.9430, 1.4287, 0.8672, 0.3155, 0.1985, 0.0797, 0.0296], [2.3513, 1.6585, 1.0555, 0.5052, 0.1466, 0.0644, 0.0205, 0.0061],
     [2.6620, 1.6274, 0.7887, 0.2387, 0.0453, 0.0118, 0.0055, 0.0041], [2.5847, 1.4512, 0.5873, 0.1316, 0.0256, 0.0132, 0.0105, 0.0095],
     [2.5260, 1.3387, 0.4792, 0.0975, 0.0265, 0.0228, 0.0194, 0.0168]]])
LUMA_KEEP = 0.6            # share of the removed grain that stays: fully denoised jeans, hair and jackets look like plastic (owner)
LUMA_THRESHOLD, LUMA_WIENER, LUMA_SHARE = 2.5, 0.3, 0.9     # share: the texture test makes flat kernels a little narrower than their nominal std


def noise_from_motion(flows, sigma, s):
    """D108: noise variance x frames of each merged channel, (3,): with thin kernels it depends on where the frames' samples fall.
    Median over tiles of the mean over the output pixels of one RGGB quad of sum w^2 / (sum w)^2. flows: (NY, NX, 2) raw px per moving frame."""
    F = np.stack([np.asarray(f, float).reshape(-1, 2) for f in flows])
    F = F[:, :: max(F.shape[1] // 1500, 1)]
    F = np.concatenate([np.zeros((1,) + F.shape[1:]), F])
    q = (np.arange(2 * s) + 0.5) / s - 0.5
    X, Y = F[..., 0] + q[:, None, None], F[..., 1] + q[:, None, None]                        # (positions, frames, tiles)
    cx, cy = np.floor(X + 0.5), np.floor(Y + 0.5)
    A, B = np.zeros((2, 3, 2 * s, 2 * s, F.shape[1]))
    for j in (-1, 0, 1):
        for i in (-1, 0, 1):
            d2 = ((cy + j - Y) ** 2)[:, None] + ((cx + i - X) ** 2)[None]
            c = ((cy + j) % 2)[:, None] + ((cx + i) % 2)[None]
            for k in range(3):
                w = np.exp(-0.5 * d2 / (LUMA_SHARE * sigma) ** 2 * (1.0 if k == 1 else 0.5)) * (c == k)
                A[k] += w.sum(2)
                B[k] += (w * w).sum(2)
    return np.median((B / np.maximum(A * A, 1e-30)).mean((1, 2)), -1) * F.shape[0]


def luma_dct(rgb, model, Rc, s, sigma, eff, wb, grain=None):
    """D108: brightness noise taken out after the merge in overlapping 8 x 8 DCT blocks (every 4 pixels): a pilot without the coefficients below
    LUMA_THRESHOLD noise stds, then a Wiener filter with the pilot's energy. Fine stripes stay: their energy sits in few coefficients.
    Rc: frames merged besides the reference, (H s, W s). sigma: std of the merge kernel in flat areas, raw px. eff: noise_from_motion."""
    from scipy.fft import dctn, idctn
    from scipy.ndimage import uniform_filter
    w = np.array([0.25, 0.5, 0.25])
    t = np.clip(LUMA_SHARE * sigma, LUMA_SIGMA[0], LUMA_SIGMA[-1])
    p = np.exp([np.interp(t, LUMA_SIGMA, np.log(LUMA_SPECTRUM[s - 1][:, i])) for i in range(8)])
    p /= p.mean()
    # the colour step keeps the base om . (wR, G, wB) and smooths the differences, so every channel carries the base's noise
    k, om = np.array([wb[0], 1.0, wb[1]]), base_weights(rgb, model, wb)
    q = (w / k).sum() ** 2 * om ** 2 * k ** 2 * eff
    H, W = rgb.shape[:2]
    pad = lambda v: np.pad(v, ((4, 4 + (-H) % 4), (4, 4 + (-W) % 4)), "symmetric")
    blocks = lambda v: np.lib.stride_tricks.sliding_window_view(v, (8, 8))[::4, ::4]
    h = np.sin(np.pi * np.arange(1, 9) / 9) ** 2
    win = np.outer(h, h)

    def gather(b, weight, shape):
        n, d = np.zeros((2,) + shape)
        for i in range(8):
            for j in range(8):
                v = weight * win[i, j]
                a = (slice(i, i + 4 * b.shape[0], 4), slice(j, j + 4 * b.shape[1], 4))
                n[a] += v * b[:, :, i, j]
                d[a] += v
        return n / np.maximum(d, 1e-30)
    Y = pad(rgb @ w)
    noise = sum(q[c] * (model.a[c] * np.maximum(blocks(pad(rgb[..., c])).mean((2, 3)), 0.0) + model.b[c]) for c in range(3))
    noise = (np.maximum(noise, 1e-12) / (1.0 + blocks(pad(Rc)).mean((2, 3))))[..., None, None] * np.outer(p, p)
    D = dctn(blocks(Y), axes=(2, 3), norm="ortho")
    keep = D * D > LUMA_THRESHOLD ** 2 * noise
    keep[..., 0, 0] = True
    pilot = gather(idctn(D * keep, axes=(2, 3), norm="ortho"), 1.0 / keep.sum((2, 3)), Y.shape)
    pilot = pad(pilot[4:4 + H, 4:4 + W])
    E = dctn(blocks(pilot), axes=(2, 3), norm="ortho") ** 2
    g = E / (E + LUMA_WIENER * noise)
    g[..., 0, 0] = 1.0
    d = gather(idctn(D * g, axes=(2, 3), norm="ortho"), 1.0 / (g * g).sum((2, 3)), Y.shape)[4:4 + H, 4:4 + W] - rgb @ w
    m = np.stack([uniform_filter(rgb[..., c], 5, mode="reflect") for c in range(3)], -1)
    return rgb + (1.0 - (LUMA_KEEP if grain is None else grain)) * d[..., None] * np.clip(m / np.maximum(m @ w, 1e-4)[..., None], 0.0, 4.0)


def base_weights(rgb, model, wb):
    """D80: weights om of the brightness base Y = om . (wR, G, wB): inverse noise variance at the image's mean levels, green >= 0.5
    (green is rebuilt from Y and the colour differences, so its change is at most 2x theirs). LUMA_BASE False: (0, 1, 0) = D66."""
    if not LUMA_BASE:
        return np.array([0.0, 1.0, 0.0])
    a, b = np.asarray(model.a, float), np.asarray(model.b, float)
    k = np.array([wb[0], 1.0, wb[1]])
    v = k * k * (a * np.clip(rgb.reshape(-1, 3).mean(0), 0, None) + b) * np.array([1.0, 0.5, 1.0])
    iv = 1.0 / np.maximum(v, 1e-3 * v.max() + 1e-20)                # a fitted b < 0 can make a variance ~0
    om = iv / iv.sum()
    if om[1] < 0.5:
        om[[0, 2]] *= 0.5 / (1.0 - om[1])
        om[1] = 0.5
    return om


def _tent(v, s, axis):
    n = v.shape[axis]
    i = np.arange(n)
    r = lambda j: np.where(j < 0, -j - 1, np.where(j >= n, 2 * n - j - 1, j))
    return 0.25 * np.take(v, r(i - s), axis) + 0.5 * v + 0.25 * np.take(v, r(i + s), axis)


def chroma_denoise_pass(rgb, model, frames_merged, s, wb, radius, strength, limit, om=None, sub=1, fade=0.0):
    """Guided filter (He et al.) of the colour differences with the brightness as the guide: colour is smoothed only where the
    brightness is flat, so it cannot spread across an edge. eps = the noise left in the colour difference at that pixel
    (noise model / frames merged there), so clean areas are hardly touched. frames_merged: (H s, W s) >= 1.
    D80: base Y = om . (wR, G, wB) (base_weights), differences wR - Y and wB - Y; each pixel keeps its Y, so its brightness noise is
    the weighted mean of all three channels. With the D66 base (G, wR - G, wB - G) red and blue copied the noise of green: dark specks."""
    r = radius
    a, b = np.asarray(model.a, float), np.asarray(model.b, float)
    k = np.array([wb[0], 1.0, wb[1]])
    om = base_weights(rgb, model, wb) if om is None else om
    v = np.stack([k[c] ** 2 * (a[c] * np.clip(rgb[..., c], 0, None) + b[c]) * (0.5 if c == 1 else 1.0) for c in range(3)], -1) / frames_merged[..., None]
    w = rgb * k
    Y = w @ om
    Cn = {}
    step, far = {}, 0.0
    if REL_CHROMA:
        # D84: colour relative to brightness, c = (wC - Y) / Ys, guided by log Ys. The additive difference scales with brightness, so a
        # window over a bright light and dark hair carried the light's large difference into the hair (green halos round moving
        # heads); a ratio carries at most the neighbour's hue. Ys >= 2 x the brightness noise keeps near-black pixels from blowing up.
        vY = np.maximum(v @ (om ** 2), 1e-20)
        Ys = np.maximum(Y, 2.0 * np.sqrt(vY))
        L = np.log(Ys)
    for c, coef in ((0, (1 - om[0], -om[1], -om[2])), (2, (-om[0], -om[1], 1 - om[2]))):
        C = w[..., c] - Y
        var = np.maximum(v @ (np.array(coef) ** 2), 1e-12)
        if REL_CHROMA:
            C, var, Yg = C / Ys, var / (Ys * Ys), L
        else:
            Yg = Y
        if sub == 2:                                              # D95: coefficients on the 2 x 2 grid, applied to the full guide
            Yd, Cd, vd, rd = _down2(Yg), _down2(C), _down2(var), max(r // 2, 1)
        else:
            Yd, Cd, vd, rd = Yg, C, var, r
        eps = strength * _box(vd, rd)
        mG, mC = _box(Yd, rd), _box(Cd, rd)
        cov = _box(Yd * Cd, rd) - mG * mC
        vG = _box(Yd * Yd, rd) - mG * mG
        A = cov / (vG + eps)
        B = mC - A * mG
        mA, mB = _box(A, rd), _box(B, rd)
        if sub == 2:
            mA, mB = _up2(mA, *Yg.shape), _up2(mB, *Yg.shape)
        C2 = mA * Yg + mB
        lim = limit * np.sqrt(var)                                # change only by noise-sized amounts: real colour edges stay
        step[c] = np.clip(C2 - C, -lim, lim)
        if fade:                                                 # 1 2 1 mean at raw-pixel steps: cancels a checker, which is no colour
            t3 = lambda v: _tent(_tent(v, s, 0), s, 1)
            far = far + ((mA * t3(Yg) + mB - t3(C)) / lim) ** 2
        Cn[c] = C
    f = 1.0 / (1.0 + (fade * far) ** 2)                               # D105: far beyond the noise it is real colour, not noise
    for c in (0, 2):
        Cn[c] = (Cn[c] + f * step[c]) * (Ys if REL_CHROMA else 1.0)
    out = rgb.copy()
    out[..., 0], out[..., 2] = (Y + Cn[0]) / k[0], (Y + Cn[2]) / k[2]
    out[..., 1] = Y - (om[0] * Cn[0] + om[2] * Cn[2]) / om[1]
    return out


REL_CHROMA = True       # D84: colour as a ratio to brightness (guided by log brightness); False = additive (D66 / D80)
LUMA_BASE = True        # D80: brightness base with inverse-noise weights; False = green base (D66)

COLOUR_EDGE = 0.15     # D64b: relative colour gradient above which the plain merge is kept


def colour_edge_weight(rgb, s):
    """1 where colour (R/G, B/G) is locally smooth, falling to 0 at strong colour edges (colour patches): there the differences from a
    slightly blurred green are wrong."""
    from scipy.ndimage import gaussian_filter
    g = np.maximum(rgb[..., 1], 1e-4)
    e = 0.0
    for c in (0, 2):
        q = gaussian_filter(rgb[..., c] / g, 0.7 * s)
        gy, gx = np.gradient(q)
        e = np.maximum(e, np.hypot(gx, gy) * s / np.maximum(gaussian_filter(q, 2.0 * s), 0.05))
    e = gaussian_filter(e, 1.0 * s)
    return np.exp(-(e / COLOUR_EDGE) ** 2)


# ---------------------------------------------------------------- D81: colour differences of the merge low-passed (red / blue detail)

DIFF_SIGMA = 0.6       # D81: Gaussian sigma (output px / s) of wR - G and wB - G


def diff_lowpass(rgb, wb, s):
    """D81: red and blue merged on their own from half as many samples as green miss its fine detail (pink gaps between dark grass
    blades) and carry pixel-scale colour noise. Where colour is locally smooth (colour_edge_weight), wR - G and wB - G are low-passed
    (sigma DIFF_SIGMA s) and green added back, so red and blue get green's detail; strong colour edges keep the merge (GPU: dl_*.comp)."""
    from scipy.ndimage import gaussian_filter
    G, out = rgb[..., 1], rgb.copy()
    for c, k in ((0, wb[0]), (2, wb[1])):
        out[..., c] = (gaussian_filter(k * rgb[..., c] - G, DIFF_SIGMA * s) + G) / k
    w = colour_edge_weight(rgb, s)
    return rgb + w[..., None] * (out - rgb)


# ---------------------------------------------------------------- D70: grain evening where few frames merged (brightness)

EVEN_TARGET, EVEN_SIGMA, EVEN_LIMIT = 4.0, 1.0, 1.0


def grain_even(rgb, model, frames_merged, s, target=None, sigma=None, limit=None):
    """Where fewer than `target` frames merged, pull each pixel towards a small gaussian mean by at most `limit` x the noise it has
    in excess of a `target`-frame merge. Same change on all three channels (brightness only; colour is D66's). Edges and texture
    differ from the mean by more than the noise and keep most of their contrast."""
    from scipy.ndimage import gaussian_filter
    target, sigma, limit = target or EVEN_TARGET, (sigma or EVEN_SIGMA) * s, limit or EVEN_LIMIT
    a, b = np.asarray(model.a, float), np.asarray(model.b, float)
    G = rgb[..., 1]
    var1 = np.maximum(a[1] * np.clip(G, 0, None) + b[1], 1e-12)                  # one frame's noise of green
    excess = np.sqrt(np.maximum(var1 / frames_merged - var1 / target, 0.0))
    if not excess.any():
        return rgb
    d = gaussian_filter(G, sigma) - G
    dG = np.clip(d, -limit * excess, limit * excess)
    return rgb + dG[..., None] * (rgb / np.maximum(G, 1e-6)[..., None]).clip(0, 4)


# ---------------------------------------------------------------- D74: isolated outliers where few frames merged

SPECKLE_SHARE, SPECKLE_K = 0.5, 2.0


def despeckle(rgb, model, frames_merged, frames, s=1, share=None, k=None):
    """Where fewer than `share` of the burst merged, a pixel whose luma lies outside the range of its 8 neighbours by more than
    k x its noise is pulled to that range (all channels scaled together). Detail is never isolated this way and keeps its contrast;
    the stray samples of partly rejected moving areas are."""
    from scipy.ndimage import maximum_filter, minimum_filter
    share, k = share or SPECKLE_SHARE, k or SPECKLE_K
    L = rgb.mean(-1)
    fp = np.ones((3, 3), bool); fp[1, 1] = False
    hi, lo = maximum_filter(L, footprint=fp, mode="reflect"), minimum_filter(L, footprint=fp, mode="reflect")
    a, b = float(np.mean(model.a)), float(np.mean(model.b))
    sd = np.sqrt(np.maximum(a * np.clip(L, 0, None) + b, 1e-12) / np.maximum(frames_merged, 1.0))
    few = frames_merged < share * frames
    t = np.clip(L, lo - k * sd, hi + k * sd)
    t = np.where(few, t, L)
    return rgb * (t / np.maximum(L, 1e-6))[..., None]


# ---------------------------------------------------------------- D76: detail restore (HDR+ Wiener principle, pixel domain)

RESTORE_SIGMA, RESTORE_WIN, RESTORE_C = 1.0, 2.0, 1.0


def detail_restore(rgb, J0, model, s=1, sigma=None, win=None, c=None):
    """Hasinoff et al. 2016 shrink each frame's difference to the reference by |D|^2 / (|D|^2 + c sigma^2); here the merge plays the
    other frame. D = fine detail of the reference's green minus the merge's; local energy E of D against the noise the reference adds
    to it. w = max(E - n, 0) / E is the part of D that is structure the merge lost (swaying grass, water): put back, with the
    reference's own grain. Where D is only the reference's noise (static, well merged) w -> 0 and the merge stays clean."""
    from scipy.ndimage import gaussian_filter, zoom
    sigma, win, c = (sigma or RESTORE_SIGMA) * s, (win or RESTORE_WIN) * s, c or RESTORE_C
    Gr = green_at_rb(J0)
    if s > 1:
        Gr = zoom(Gr, s, order=1)
    hp = lambda g: g - gaussian_filter(g, sigma)
    D = hp(Gr) - hp(rgb[..., 1])
    a1 = float(np.asarray(model.a).ravel()[min(1, np.size(model.a) - 1)]); b1 = float(np.asarray(model.b).ravel()[min(1, np.size(model.b) - 1)])
    rng = np.random.default_rng(0)
    z = rng.standard_normal((64, 64)); gain = float(hp(green_at_rb(z) if s == 1 else zoom(green_at_rb(z), s, order=1)).var())   # noise gain of the path
    n = c * gain * np.maximum(a1 * np.clip(gaussian_filter(rgb[..., 1], win), 0, None) + b1, 1e-12)
    E = gaussian_filter(D * D, win)
    w = np.clip((E - n) / np.maximum(E, 1e-12), 0.0, 1.0)
    return rgb + (w * D)[..., None], w


# ---------------------------------------------------------------- D79: grain cap (LK-R Lite look rule, own Apache code)

GRAIN_M, GRAIN_BLOCK = 1.0, 8


def grain_cap(rgb, model, frames_merged, s=1, m=None, block=None):
    """Uniform film-like luma grain: relative noise is capped at m x the merged noise mid-grey has; only the noise above the cap is
    removed (shadows and few-frame areas), by a Wiener shrink of 8x8 DCT coefficients of luma (half-overlapping blocks, sine
    window). Midtones and highlights keep their grain; edges are large coefficients and stay. Same change on all channels."""
    from scipy.fft import dctn, idctn
    m, B = m or GRAIN_M, block or GRAIN_BLOCK
    L = rgb.mean(-1)
    a = float(np.mean(model.a)); b = float(np.mean(model.b))
    var_m = np.maximum(a * np.clip(L, 0, None) + b, 1e-14) / np.maximum(frames_merged, 1.0)
    mid = float(np.median(L)); fm_mid = float(np.median(frames_merged))
    r_cap = m * np.sqrt((a * mid + b) / fm_mid) / max(mid, 1e-9)                  # relative noise of mid-grey
    ex = np.maximum(var_m - (r_cap * np.clip(L, 0, None)) ** 2, 0.0)            # excess noise variance per pixel
    if not ex.any():
        return rgb
    H, W = L.shape
    P = B // 2
    Lp = np.pad(L, ((B, B), (B, B)), mode="reflect"); Ep = np.pad(ex, ((B, B), (B, B)), mode="reflect")
    w1 = np.sin(np.pi * (np.arange(B) + 0.5) / B); win = np.outer(w1, w1)
    out = np.zeros_like(Lp); wsum = np.zeros_like(Lp)
    for y in range(0, Lp.shape[0] - B + 1, P):
        blocks = np.stack([Lp[y:y + B, x:x + B] for x in range(0, Lp.shape[1] - B + 1, P)])
        evar = np.stack([Ep[y:y + B, x:x + B].mean() for x in range(0, Lp.shape[1] - B + 1, P)])
        c = dctn(blocks, axes=(1, 2), norm="ortho")
        g = c * c / (c * c + evar[:, None, None]); g[:, 0, 0] = 1.0
        rb = idctn(c * g, axes=(1, 2), norm="ortho")
        for j, x in enumerate(range(0, Lp.shape[1] - B + 1, P)):
            out[y:y + B, x:x + B] += rb[j] * win; wsum[y:y + B, x:x + B] += win
    Ld = (out / np.maximum(wsum, 1e-12))[B:B + H, B:B + W]
    return rgb + (Ld - L)[..., None]


CLIP_LO, CLIP_HI = 0.90, 0.97   # D85: share of the clip level where a merged channel starts / is fully treated as clipped


def highlight_opposed(rgb, wb, clip=1.0):
    """D85, MFSRv2-choice (the open "inpaint opposed" idea of darktable / RawTherapee, own code): merged channels at the clip level hold
    no colour, and after white balance clipped red / blue sit above clipped green: pink highlights. A raw reader cannot repair them in
    our DNG (lens-shading gain and BaselineExposure move the clip level off the white level), so the merge does: in white-balanced
    units every clipped channel becomes at least the mean of the other two plus that channel's chrominance, averaged over unclipped
    pixels on the rim of the clipped areas (one value per channel for the image). wb = (gain R, gain B); clip: scalar or (H, W) clip
    level of the merged values (1 = white; below 1 where the camera's shading was undone)."""
    from scipy.ndimage import binary_dilation
    k = np.array([wb[0], 1.0, wb[1]])
    cl = np.broadcast_to(np.asarray(clip, float), rgb.shape[:2])[..., None] * k      # clip level per channel, white-balanced
    w = rgb * k
    u = np.clip((w / cl - CLIP_LO) / (CLIP_HI - CLIP_LO), 0.0, 1.0)
    clipped = u > 0
    anyc = clipped.any(-1)
    if not anyc.any():
        return rgb
    ring = binary_dilation(anyc, iterations=3) & ~binary_dilation(anyc, iterations=1)
    out = w.copy()
    for c in range(3):
        o = (w.sum(-1) - w[..., c]) / 2                                             # opposed: mean of the other two channels
        chroma = float(np.mean((w[..., c] - o)[ring])) if ring.any() else 0.0
        rec = np.maximum(w[..., c], o + chroma)
        out[..., c] = w[..., c] + u[..., c] * (rec - w[..., c])
    return out / k


def natural_texture(rgb, before, frames_merged, a, b, wb, s=1, colour=0.5, detail=1.0, rel=0.1, sds=3.0, checker=1.0, floor_share=0.5):
    """D111 (twin of texture.hpp / tx_*.comp): half of the finest colour grain the colour steps took away comes back; then twicing (Tukey
    1977) on brightness where 2 to 6 frames merged, without its checkerboard part, limited near edges and near black.
    rgb / before: (H s, W s, 3) after / before the colour steps; frames_merged: Rc (H, W); a, b: green's noise model; wb: (R, 1, B) gains."""
    from scipy.ndimage import correlate1d

    def blur(x, sg):
        r = int(np.ceil(3 * sg)); k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sg * sg)); k /= k.sum()
        return correlate1d(correlate1d(x, k, 1, mode="nearest"), k, 0, mode="nearest")
    ramp = lambda x, lo, hi: (lambda t: t * t * (3 - 2 * t))(np.clip((x - lo) / (hi - lo), 0, 1))
    wb = np.asarray(wb, float); d = before - rgb
    out = rgb + colour * np.stack([d[..., c] - blur(d[..., c], 1.2 * s) for c in range(3)], -1)
    f = blur(np.repeat(np.repeat(frames_merged, s, 0), s, 1), 2.0 * s)
    y = out @ (np.array([0.25, 0.5, 0.25]) * wb); q = blur(y, 0.6 * s); e = y - q
    k = np.array([1.0, -2.0, 1.0]) / 4
    e = e - checker * correlate1d(correlate1d(e, k, 1, mode="nearest"), k, 0, mode="nearest")
    m = np.maximum(q, 0); var = np.maximum(a * m + b, 1e-12); lim = rel * m + sds * np.sqrt(var / 2)
    t = ramp(f, 2.0, 6.0) * np.clip(detail * (1 - 0.5 * ramp(m / np.sqrt(var), 8.0, 25.0)) * e, -lim, lim)
    return out + np.maximum(t, -floor_share * np.maximum(y, 0))[..., None] / wb
