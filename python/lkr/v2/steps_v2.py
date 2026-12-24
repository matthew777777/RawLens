# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite v2: the steps that so far existed only in C++ / GLSL, as plain NumPy (float64). Written from the formulas, not for speed.
steps_parity.py compares them with the shipped code. Images are 3 x H x W (R, G, B), samples K x h x w (RGGB).

  frame_check   weights of every frame from its residual energy and window mean   shaders/v2q_cons*.comp
  restart       raw-Nyquist part of z from the reference where few frames are left shaders/v2q_unalias.comp
  fine_map      where the reference shows a pattern as fine as its pixels          host/v2_fine.h
  top_cut       checker and top of the spectrum                                    host/v2_topcut.h
  shrink        noise removal per detail size                                      host/v2_shrink.h, nodes/shrink.cpp
  pepper, contrast                                                                 nodes/contrast.cpp
"""
import numpy as np

B3 = np.array([1, 4, 6, 4, 1]) / 16


def sep(a, k, step=1, mode='reflect'):
    """Symmetric kernel k (odd length, taps `step` apart) in x and y over the last two axes; edges mirrored about the border pixel."""
    r = len(k) // 2 * step
    for ax in (-1, -2):
        n = a.shape[ax]
        i = np.arange(-r, n + r)
        i = np.clip(i, 0, n - 1) if mode == 'edge' else (n - 1) - np.abs((n - 1) - np.abs(i))
        p = np.take(a, i, axis=ax)
        a = sum(kt * np.take(p, np.arange(n) + t * step, axis=ax) for t, kt in enumerate(k))
    return a


def luma(z):
    return 0.25 * z[0] + 0.5 * z[1] + 0.25 * z[2]


def half(a):
    """Means of 2 x 2 (an odd last row / column counts twice)."""
    H, W = a.shape
    a = np.pad(a, ((0, H & 1), (0, W & 1)), 'edge')
    return 0.25 * (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2])


def full(q, H, W):
    """Bilinear x 2, pixel centres aligned."""
    for ax, n in ((0, H), (1, W)):
        m = q.shape[ax]
        x = np.arange(n)
        near = x // 2
        far = np.clip(np.where(x & 1, near + 1, near - 1), 0, m - 1)
        q = 0.75 * np.take(q, near, ax) + 0.25 * np.take(q, far, ax)
    return q


def top_cut(z, s):
    if s == 1:
        return z - sep(z, np.array([1, -4, 6, -4, 1]) / 16)
    r = z
    for _ in range(4):
        r = r - sep(r, np.array([0.25, 0.5, 0.25]))
    z = z - r                                              # 1 - (1 - P)^4
    return z - sep(z, np.array([1, -4, 6, -4, 1]) / 16, 2)


# share of one frame's sigma / sqrt(frames) the solve leaves in each detail size, finest first: luma, colour
NL = {1: (.80, .23, .10, .05, .03), 2: (.72, .48, .19, .09, .05)}
NC = {1: (.33, .08, .06, .04, .04), 2: (.27, .15, .10, .07, .05)}
KHALF = (1.0, .717, .929, .982, .982)


def frames_kept(z, cov, s, K, a, b, level):
    v = cov.sum(0) * s * s * (a * np.maximum(luma(z), 0) + b) / (a * level + b)
    return sep(np.minimum(v, K), np.array([.0625, .25, .375, .25, .0625]), 2)


def shrink(z, cov, s, K, a, b, level, kl=1.2, kc=1.5, sizes=2, floor=None, up=3.0, floor2=None):
    floor = (.45 if s == 1 else .25) if floor is None else floor
    floor2 = (.8 if s == 1 else .75) if floor2 is None else floor2
    H, W = z.shape[1:]
    fr = frames_kept(z, cov, s, K, a, b, level)
    Y, C = luma(z), (z[0] - z[1], z[2] - z[1])
    vn = (a * np.maximum(sep(half(Y), B3), 0) + b) / np.maximum(half(fr), 1)   # noise power of one kept average

    def keep(e, e_up, n2, n2_up, k, lo):   # signal power: this size's excess, or `up` x the next size's
        sig = np.maximum(e - k * n2 * vn, up * (e_up - k * n2_up * vn))
        return np.maximum(sig / np.maximum(sig + n2 * vn, 1e-20), lo)

    # luma: sizes 0 .. sizes - 1 cleaned, the rest kept
    low = [Y]
    for l in range(sizes + 1):
        low.append(sep(low[-1], B3, 1 << l))
    band = [low[l] - low[l + 1] for l in range(sizes + 1)]
    power = [sep(half(d * d), B3, 1 if l < 2 else 2) for l, d in enumerate(band)]
    nl = np.square(NL[s])
    y = low[sizes].copy()
    for l in range(sizes):
        y += band[l] * full(keep(power[l], power[l + 1], nl[l], nl[l + 1], kl, floor2 if l else floor), H, W)
    # colour: finest size on full resolution, sizes 1 .. sizes on 2 x 2 means
    nc = np.square(NC[s]) * KHALF
    out = []
    for c in C:
        lo = sep(c, B3)
        d = c - lo
        q = [half(lo)]
        for l in range(sizes + 1):
            q.append(sep(q[-1], B3, 1 << l))
        bands = [None] + [q[l] - q[l + 1] for l in range(sizes + 1)]
        power = [sep(half(d * d), B3, 2)] + [sep(v * v, B3, 2) for v in bands[1:]]
        w = [keep(power[l], power[l + 1], nc[l], nc[l + 1], kc, 0.0) for l in range(sizes + 1)]
        fix = -sum(bands[l] * (1 - w[l]) for l in range(1, sizes + 1))
        out.append(d * full(w[0], H, W) + lo + full(fix, H, W))
    g = y - 0.25 * (out[0] + out[1])
    return np.stack([g + out[0], g, g + out[1]])


def pepper(z, a, b):
    """Pixels darker than all 8 neighbours: up to the lowest of them, by at most 4 sigma of one frame."""
    L = luma(z)
    n = [L[1 + dy:L.shape[0] - 1 + dy, 1 + dx:L.shape[1] - 1 + dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    mn = np.min(n, 0)
    d = np.zeros_like(L)
    d[1:-1, 1:-1] = np.clip(mn - L[1:-1, 1:-1], 0, 4 * np.sqrt(a * np.maximum(mn, 0) + b))
    return z + d


def gauss(a, sigma):
    r = max(1, int(3 * sigma + .5))
    k = np.exp(-.5 * np.arange(-r, r + 1) ** 2 / sigma ** 2)
    return sep(a, k / k.sum(), 1, 'edge')


def contrast(z, cov, s, a, b, g, sigma, q, kn):
    """z += (g w - q (1 - w)) (L - G_sigma L), w = the band's signal share. At 2x pepper() first."""
    if s == 2 and kn > 0:
        z = pepper(z, a, b)
    L = luma(z)
    T = gauss(L, sigma)
    if kn <= 0:
        return z + g * (L - T)
    V = gauss((L - T) ** 2, 2.0)
    vn = (a * np.maximum(T, 0) + b) / np.maximum(cov[1] * s * s, .25)
    w = np.maximum(1 - kn * vn / np.maximum(V, 1e-20), 0)
    return z + (g * w - q * (1 - w)) * (L - T)


def fine_map(rgb, a, b, lo, hi, n1=.54, n2=.027, area=256.0):
    """None = no such pattern in the tile."""
    h, w = rgb.shape[1:]
    if h < 32 or w < 32:
        return None
    L = luma(rgb)
    b1 = sep(L, B3)
    b2 = sep(b1, B3, 2)
    n = a * np.maximum(half(b2), 0) + b
    e1, e2 = half((L - b1) ** 2) - n1 * n, half((b1 - b2) ** 2) - n2 * n
    e1, e2 = (sep(sep(e, B3), B3, 2) for e in (e1, e2))
    r = np.maximum(e1 - n, 0) / np.maximum(e2, .05 * n + 1e-12)
    m = np.clip((r - lo) / (hi - lo), 0, 1)
    return None if 4 * m.sum() < area else np.repeat(np.repeat(m, 2, 0), 2, 1)


def _win(v, r=2):
    """Sum over the 5 x 5 samples around each sample (outside the tile: nothing)."""
    v = np.pad(v, r)
    for ax in (0, 1):
        n = v.shape[ax] - 2 * r
        v = sum(np.take(v, np.arange(n) + t, ax) for t in range(2 * r + 1))
    return v


def frame_check(weight, residual, predicted, ref_residual, spread, ref_pos, k0, a, b, boost, tau, c2, limit, cr, wide, fine=None, fine_c=0.0, shipped=True):
    """Returns (weight, weight x residual). residual = predicted - raw, 0 = invalid sample; ref_residual: the same for the reference-only image;
    spread: ReferenceCheck's map; ref_pos[k] = (row, column) maps of the reference sample a quad of frame k falls on.
    shipped: with a fine pattern, v2q_cons.comp's mean test does not use the shared contrast `al` (as its comment says and the energy test does)
    but, by a hidden name (`vec4 al` inside the loop), component c of this frame's own contrast: the quad's sample (0,0), (0,1), (1,0) for
    R, G, B. False = as meant."""
    K, h, w = weight.shape
    i, j = np.mgrid[:h, :w]
    ch = (i & 1) + (j & 1)
    out = weight.copy()
    for k in range(K):
        if k == k0:
            out[k] *= boost
            continue
        if tau <= 0:
            continue
        r, v, rr = residual[k], predicted[k], ref_residual[k]
        ok = (r != 0) & ~((v - r >= 1) & (r >= 0))             # clipped, and the solve is above the clip too: no evidence
        e = _win(ok * r * r)
        nv = _win(ok * (a * np.maximum(v, 0) + b))
        A = fine[ref_pos[k]] if fine is not None else np.zeros((h, w))
        ca = wide + (cr - wide) * np.clip(spread[ref_pos[k]], 0, 1)
        ct = bs = mz = mr = 0.0
        for c in range(3):
            o = ok & (ch == c)
            n, s1, s2 = _win(o * 1.0), _win(o * v), _win(o * v * v)
            nn = np.maximum(n, 1)
            var = s2 - s1 * s1 / nn
            ct = ct + np.maximum(var, 0)
            vs = a * np.maximum(s1, 0) + b * nn
            y, zz = v - r, v - r + rr
            both = np.minimum(_win(o * y * y) - _win(o * y) ** 2 / nn, _win(o * zz * zz) - _win(o * zz) ** 2 / nn)
            al = np.maximum(both - vs, 0)                      # contrast the frame and the reference image both show
            bs = bs + al
            vs = vs + 1e-12
            sd2 = nn * np.maximum(var - vs, 0)
            if shipped:
                al = np.repeat(np.repeat(sd2[(c >> 1)::2, (c & 1)::2], 2, 0), 2, 1)
            x = A * fine_c ** 2 * nn * al
            mz = mz + _win(o * r) ** 2 / (vs + cr * cr * sd2 + x)
            mr = mr + _win(o * rr) ** 2 / (2 * vs + ca * ca * sd2 + x)
        sh = np.maximum(ct - nv, 0)
        sh = c2 * (1 - A) * sh + A * fine_c ** 2 * bs
        f = np.clip(2 - e / np.maximum(nv + sh, 1e-12) / tau, 0, 1) ** 2
        if limit > 0:
            f = f * np.clip(2 - np.maximum(mz, mr) / (3 * limit), 0, 1) ** 2
        out[k] *= f
    return out, out * residual


def restart(z, x, cov, cov_all, K, a, b, level, frames_end, parts):
    """level = noise variance at the level of the data weights. 2x only: quads of 2 x 2 output pixels = one raw pixel."""
    lx = luma(x)
    share = (cov / np.maximum(cov_all, 1e-6)).min(0)
    kept = K * share * (a * np.maximum(lx, 0) + b) / level
    rj = np.clip((frames_end - kept) / (frames_end - 1), 0, 1)
    k0, k1 = np.array([.25, .5, .25]), np.array([-.25, .5, -.25])
    out = z.copy()
    for c in range(3):
        m = half(z[c] - x[c])
        P = np.pad(m, 1, 'edge')
        n, q = m.shape
        e = 0.0
        for u in range(3):
            for t in range(3):
                g = k1[u] * k1[t] + (k0[u] * k1[t] + k1[u] * k0[t] if parts > 1 else 0)
                e = e + g * P[u:u + n, t:t + q]
        out[c] -= rj * np.repeat(np.repeat(e, 2, 0), 2, 1)
    return out
