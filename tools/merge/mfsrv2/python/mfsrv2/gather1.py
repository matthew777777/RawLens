# SPDX-License-Identifier: Apache-2.0
"""B7 (M1.9 experiment, off by default): order-1 gather. Instead of the kernel-weighted mean (order 0, Wronski Eq.2),
fit c + g . d per output pixel and colour by weighted least squares over the same samples and weights, and output c.

Moments per output pixel and channel: S0 = sum w, S1 = sum w d, S2 = sum w d d^T, Y0 = sum w y, Y1 = sum w d y.
Ridge on the slope: lambda = kappa * S0 (scale-free). Where the 3 x 3 system is ill-conditioned (cond > COND_MAX) or
the few-frames rule fired, the order-0 result is kept.
"""
import numpy as np

from . import coords, kernel, merge, robust

COND_MAX = 1e4


class Moments:
    def __init__(self, shape, s):
        H, W = shape
        self.m = np.zeros((H * s, W * s, 3, 9))       # S0, S1x, S1y, S2xx, S2xy, S2yy, Y0, Y1x, Y1y
        self.s = s


def _gather(mm, J, omega, xn, yn, weight):
    H, W = J.shape
    Oi = kernel.invert(kernel.fetch(omega, xn, yn))
    cx, cy = coords.nearest_index(xn), coords.nearest_index(yn)
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            ix, iy = cx + ox, cy + oy
            ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
            dx, dy = ix - xn, iy - yn
            w = np.where(ok, weight * kernel.weight(Oi, dx, dy), 0.0)
            y = J[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)]
            terms = np.stack([w, w * dx, w * dy, w * dx * dx, w * dx * dy, w * dy * dy, w * y, w * dx * y, w * dy * y], -1)
            c = (ix & 1) + (iy & 1)
            for k in range(3):
                mm[..., k, :] += np.where((c == k)[..., None], terms, 0.0)


def accumulate(mm, Jn, tf, omega_n, r):
    H, W = Jn.shape
    for sl, x, y in merge._chunks(H, W, mm.s):
        v = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
        _gather(mm.m[sl], Jn, omega_n, x + v[..., 0], y + v[..., 1], merge._nearest(r, x, y))


def accumulate_reference(mm, J1, omega_1):
    H, W = J1.shape
    for sl, x, y in merge._chunks(H, W, mm.s):
        _gather(mm.m[sl], J1, omega_1, x, y, np.ones(x.shape))


def solve(mm, order0, fallback, kappa=0.1):
    """Intercepts where the fit is well posed, order-0 values elsewhere. Returns (rgb, share solved)."""
    m = mm.m
    S0 = m[..., 0]
    A = np.stack([np.stack([S0, m[..., 1], m[..., 2]], -1),
                  np.stack([m[..., 1], m[..., 3] + kappa * S0, m[..., 4]], -1),
                  np.stack([m[..., 2], m[..., 4], m[..., 5] + kappa * S0], -1)], -2)
    b = m[..., 6:9]
    ok = (S0 > 0) & ~fallback[..., None]
    out = order0.copy()
    if ok.any():
        Ao, bo = A[ok], b[ok]
        cond = np.linalg.cond(Ao)
        good = np.isfinite(cond) & (cond < COND_MAX)
        sol = np.zeros(len(Ao))
        sol[good] = np.linalg.solve(Ao[good], bo[good][..., None])[..., 0, 0]
        vals = out[ok]
        vals[good] = sol[good]
        out[ok] = vals
        return out, float(good.sum()) / ok.size
    return out, 0.0
