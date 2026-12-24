# SPDX-License-Identifier: Apache-2.0
"""N15-N17 (M1.7): kernel-regression gather merge (IPOL'23 Alg.4, Alg.11, Eq.25-27; Wronski'19 Eq.2-4).

For every output pixel: map its centre to the reference raw grid, add the tile's flow, take the 3x3 nearest
samples of frame n ON ITS OWN grid, weight each by r_n * exp(-d^T Omega_n^-1 d / 2) and add it to the
accumulator of its own colour. Moving frames first, the reference last with the Rc rule.

accumulate_loop / accumulate_reference_loop are the algorithm as printed, for tests only.
"""
from dataclasses import dataclass

import numpy as np

from . import coords, kernel, robust

C_FALLBACK, RMAX_IPOL, N_IPOL = 8.0, 8.0, 20      # IPOL Eq.27; tuned there with N = 20 frames
ROWS = 128                                        # output rows per chunk (memory only, no effect on results)


@dataclass
class Accumulator:
    num: np.ndarray           # (H s, W s, 3)
    den: np.ndarray           # (H s, W s, 3)
    Rc: np.ndarray            # (H, W) sum of r_n over the moving frames (Eq.25)
    s: int

    @classmethod
    def empty(cls, shape, s):
        H, W = shape
        return cls(np.zeros((H * s, W * s, 3)), np.zeros((H * s, W * s, 3)), np.zeros((H, W)), s)


def r_max(n_frames, scaled=True):
    """Threshold of the Rc rule. IPOL's 8 with 20 frames = 8/19 of the moving frames; with the literal 8 a
    burst of 9 frames or fewer would always fall back to the reference alone (ledger D40)."""
    return RMAX_IPOL * (n_frames - 1) / (N_IPOL - 1) if scaled else RMAX_IPOL


CHROMA_SCALE = 1.0     # D77: exponent factor of red / blue samples (GPU: 1 - 0.125 x code, bits 13-15); set by pipeline per merge


def _gather(num, den, J, omega, xn, yn, weight, half=1, omega_scale=None, interp="bilinear"):
    """Add the (2 half + 1)^2 nearest samples of mosaic J around (xn, yn) to num/den (views, in place). D77: with half = 1 red and
    blue samples weigh exp(-q / 2)^CHROMA_SCALE (a wider kernel, as fm_window.glsl); the 5x5 fallback (half = 2) does not."""
    H, W = J.shape
    Om = kernel.fetch(omega, xn, yn, interp)
    if omega_scale is not None:
        Om = Om * omega_scale[..., None]
    Oi = kernel.invert(Om)
    cx, cy = coords.nearest_index(xn), coords.nearest_index(yn)
    for oy in range(-half, half + 1):
        for ox in range(-half, half + 1):
            ix, iy = cx + ox, cy + oy
            ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
            c = (ix & 1) + (iy & 1)                             # RGGB: 0 = R, 1 = G, 2 = B
            wk = kernel.weight(Oi, ix - xn, iy - yn)
            if half == 1 and CHROMA_SCALE != 1.0:
                wk = np.where(c == 1, wk, wk ** CHROMA_SCALE)
            w = np.where(ok, weight * wk, 0.0)
            v = w * J[np.clip(iy, 0, H - 1), np.clip(ix, 0, W - 1)]
            for k in range(3):
                m = c == k
                num[..., k] += np.where(m, v, 0.0)
                den[..., k] += np.where(m, w, 0.0)


def _chunks(H, W, s):
    for y0 in range(0, H * s, ROWS):
        sl = slice(y0, min(y0 + ROWS, H * s))
        y, x = np.meshgrid(coords.out_to_raw(np.arange(sl.start, sl.stop), s),
                           coords.out_to_raw(np.arange(W * s), s), indexing="ij")
        yield sl, x, y


def _nearest(img, x, y):
    H, W = img.shape
    return img[np.clip(coords.nearest_index(y), 0, H - 1), np.clip(coords.nearest_index(x), 0, W - 1)]


def accumulate(acc, Jn, tf, omega_n, r, interp="bilinear"):
    """Alg.4 for one moving frame; r is its robustness on the reference raw grid (nearest fetch, D11)."""
    H, W = acc.Rc.shape
    for sl, x, y in _chunks(H, W, acc.s):
        v = robust.at_tiles(tf.flow, x, y, tf.tile, tf.grey_step)
        _gather(acc.num[sl], acc.den[sl], Jn, omega_n, x + v[..., 0], y + v[..., 1], _nearest(r, x, y), interp=interp)
    acc.Rc += r


def accumulate_reference(acc, J1, omega_1, rmax=None, interp="bilinear"):
    """Alg.11: add the reference; where Rc < rmax drop the burst and use the reference alone with
    C * Omega on 5x5 samples. rmax None switches the rule off. Returns the fallback mask (output grid)."""
    H, W = acc.Rc.shape
    out = np.zeros(acc.num.shape[:2], bool)
    for sl, x, y in _chunks(H, W, acc.s):
        num, den = acc.num[sl], acc.den[sl]
        few = np.zeros(x.shape, bool) if rmax is None else _nearest(acc.Rc, x, y) < rmax
        num[few], den[few] = 0.0, 0.0
        if not few.all():
            _gather(num, den, J1, omega_1, x, y, np.where(few, 0.0, 1.0), interp=interp)
        if few.any():
            a, b = np.zeros((1, int(few.sum()), 3)), np.zeros((1, int(few.sum()), 3))
            xf, yf = x[few][None], y[few][None]
            _gather(a, b, J1, omega_1, xf, yf, np.ones(xf.shape), half=2,
                    omega_scale=np.full(xf.shape, C_FALLBACK), interp=interp)
            num[few], den[few] = a[0], b[0]
        out[sl] = few
    return out


def divide(acc):
    """num / den (N17). The reference always covers every colour inside its 3x3, so den > 0 in float64; the
    weights span ~1e-60..1 on edge kernels, which FP32 cannot hold (finding F18, for M2)."""
    if not (acc.den > 0).all():
        raise FloatingPointError("empty accumulator: was the reference merged?")
    return acc.num / acc.den


# ---------------------------------------------------------------- reference implementations (tests only)

def _loop_pixel(J, omega, xn, yn, r, half, scale):
    H, W = J.shape
    Oi = kernel.invert(kernel.fetch(omega, np.array(xn), np.array(yn)) * scale)
    num, den = np.zeros(3), np.zeros(3)
    cx, cy = int(np.floor(xn + 0.5)), int(np.floor(yn + 0.5))
    for v in range(cy - half, cy + half + 1):
        for u in range(cx - half, cx + half + 1):
            if 0 <= u < W and 0 <= v < H:
                d = np.array([u - xn, v - yn])
                w = np.exp(-0.5 * d @ np.array([[Oi[0], Oi[1]], [Oi[1], Oi[2]]]) @ d)
                c = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 2}[(v % 2, u % 2)]
                num[c] += r * w * J[v, u]
                den[c] += r * w
    return num, den


def merge_loop(J, flows, omegas, rs, s, rmax=None):
    """Whole merge as printed (Alg.4 + Alg.11), one output pixel at a time. J[0] is the reference."""
    H, W = J[0].shape
    out = np.zeros((H * s, W * s, 3))
    Rc = sum(rs) if rs else np.zeros((H, W))
    for y in range(H * s):
        for x in range(W * s):
            x1, y1 = (x + 0.5) / s - 0.5, (y + 0.5) / s - 0.5
            px, py = min(int(np.floor(x1 + 0.5)), W - 1), min(int(np.floor(y1 + 0.5)), H - 1)
            num, den = np.zeros(3), np.zeros(3)
            few = rmax is not None and Rc[py, px] < rmax
            if not few:
                for Jn, tf, om, r in zip(J[1:], flows, omegas[1:], rs):
                    g = (px, py) if tf.grey_step == 1 else (int(np.floor((x1 + 0.5) / 2)), int(np.floor((y1 + 0.5) / 2)))
                    v = tf.flow[min(g[1] // tf.tile, tf.flow.shape[0] - 1), min(g[0] // tf.tile, tf.flow.shape[1] - 1)]
                    a, b = _loop_pixel(Jn, om, x1 + v[0], y1 + v[1], r[py, px], 1, 1.0)
                    num, den = num + a, den + b
            a, b = _loop_pixel(J[0], omegas[0], x1, y1, 1.0, 2 if few else 1, C_FALLBACK if few else 1.0)
            out[y, x] = (num + a) / (den + b)
    return out
