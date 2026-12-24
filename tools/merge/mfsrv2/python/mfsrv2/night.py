# SPDX-License-Identifier: Apache-2.0
"""D131 night cleaner, reference for shaders/nodes/nc_*.comp (src/main/cpp/tools/night_vk.hpp), 1x.

Works on the merge before the colour stage, in units of the noise of one merged pixel, so all thresholds are fixed numbers:
broad colour on 64 .. 2 px grids, judged on a calmer copy, a clean pilot from five detail sizes, then one mean of similar pixels, film grain and measured texture."""
import numpy as np
from scipy.ndimage import convolve, convolve1d, gaussian_filter as G, map_coordinates, rank_filter, uniform_filter as U

M = np.array([.25, .5, .25])
AREA = {2: .8, 4: 1.3, 8: 2.3, 16: 3.0, 32: 3.6, 64: 3.6}                 # colour noise of f x f means = AREA / f^2
LUMA, COLOUR = (.15, .13, .051, .015, .0052), (.056, .056, .029, .0098, .0032)     # noise power per detail size
ENERGY, CLEAN = .125, (12., 25.)                           # finest detail of pure noise; brightness / noise where the cleaner fades out
K = np.array([1, 4, 6, 4, 1]) / 16.
RING = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]]) / 8.


def _down(v):
    return convolve1d(convolve1d(v, K, 0, mode="nearest"), K, 1, mode="nearest")[::2, ::2]


def _up(v, sh):
    o = np.zeros((v.shape[0] * 2, v.shape[1] * 2) + v.shape[2:])
    o[::2, ::2] = v
    return convolve1d(convolve1d(o, 2 * K, 0, mode="nearest"), 2 * K, 1, mode="nearest")[:sh[0], :sh[1]]


def _box(v, f):
    h, w = v.shape[:2]
    H, W = -(-h // f), -(-w // f)
    p = np.pad(v, ((0, H * f - h), (0, W * f - w)) + ((0, 0),) * (v.ndim - 2), mode="edge")
    return p.reshape((H, f, W, f) + v.shape[2:]).mean((1, 3))


def _grow(d, f, sh):
    y, x = (np.clip((np.arange(n) + .5) / f - .5, 0, m - 1) for n, m in zip(sh, d.shape))
    g = np.meshgrid(y, x, indexing="ij")
    return np.dstack([map_coordinates(d[..., i], g, order=1) for i in range(d.shape[-1])])


def _despeck(v, room):
    F = RING > 0
    return np.clip(v, rank_filter(v, 1, footprint=F) - room, rank_filter(v, -2, footprint=F) + room)


def _disc(r, step=1):
    return [(y, x) for y in range(-r, r + 1, step) for x in range(-r, r + 1, step) if (y or x) and y * y + x * x <= r * r]


def _at(v, dy, dx):
    return v[np.clip(np.arange(v.shape[0]) + dy, 0, v.shape[0] - 1)][:, np.clip(np.arange(v.shape[1]) + dx, 0, v.shape[1] - 1)]


def _wide(c, n, f, strength):
    """mean of the colours c over places of grid f that agree in colour and brightness n within the known noise"""
    k = AREA[f] / f ** 2
    cs, ns = (G(v, (.8, .8) + (0,) * (v.ndim - 2), truncate=1.3) for v in (c, n))       # 0.3 of the noise power: places do not only meet their like
    num, den = c.copy(), np.ones(n.shape)
    for dy, dx in _disc(4 if f == 2 else 6):
        r = _at(c, dy, dx)
        e = ((_at(cs, dy, dx) - cs) ** 2).sum(-1) / (1.2 * k * strength)
        w = np.exp(-2 * np.maximum(e - .6, 0) - (_at(ns, dy, dx) - ns) ** 2 / (1.68 * k + (.05 * ns) ** 2))
        num += w[..., None] * r
        den += w
    return num / den[..., None]


def _pilot(v):
    P = [v]
    for _ in LUMA:
        P.append(_down(P[-1]))
    g = P[-1]
    for i in range(len(LUMA) - 1, -1, -1):
        sh = P[i].shape
        u, B = _up(g, sh), P[i] - _up(P[i + 1], sh)
        e = B[..., 0] ** 2
        ring = convolve(e, RING, mode="nearest")
        slope = sum(((_at(u[..., 0], y, x) - _at(u[..., 0], -y, -x)) / 2) ** 2 for y, x in ((1, 0), (0, 1)))
        p = np.maximum((8 * ring + np.minimum(e, 2 * ring)) / 9 - 3 * LUMA[i], 0) + .5 * slope
        w = 5 if i else 3
        q = np.maximum(U(B[..., 1:] ** 2, (w, w, 1)) - 3 * COLOUR[i], 0).max(-1)
        g = u + np.dstack([B[..., 0] * p / (p + 3 * LUMA[i]), B[..., 1:] * (q / (q + 3 * COLOUR[i]))[..., None]])
    return g


def clean(merged, frames, a, b, wb, finished, strength=1., grain=1.):
    """merged: H x W x 3 before the colour stage; frames: frames merged per pixel; a, b: noise of one frame (scalars or per channel); wb: white
    balance gains; finished: the picture after the colour and texture steps, returned untouched where the merge is clean."""
    sh = merged.shape[:2]
    lev = np.maximum(_grow(_box(np.maximum(merged, 0), 4), 4, sh), 0)
    v = (np.asarray(a) * lev + b) * np.asarray(wb) ** 2 / frames[..., None]
    sy, sc = np.sqrt((v[..., 0] + 2 * v[..., 1] + v[..., 2]) / 16), np.sqrt(np.stack([v[..., 0] + v[..., 1], v[..., 2] + v[..., 1]], -1))
    w = merged * wb
    n, c = (w @ M) / sy, np.stack([w[..., 0] - w[..., 1], w[..., 2] - w[..., 1]], -1) / sc
    N = np.dstack([_despeck(n, 1.), _despeck(c[..., 0], 1.5), _despeck(c[..., 1], 1.5)])
    change = None
    for f in (64, 32, 16, 8, 4, 2):
        t = _box(c, f)
        z = t if change is None else t + _grow(change, 2, t.shape[:2])
        change = _wide(z, _box(n, f), f, strength) - t
    N[..., 1:] += _grow(change, 2, sh)
    p = _pilot(N)
    s, d = N.copy(), np.ones(sh + (2,))
    for dy, dx in _disc(6, 2):
        e = (_at(p, dy, dx) - p) ** 2
        k = np.stack([np.exp(-e[..., 0] / .45 ** 2), np.exp(-e[..., 0] / (2 * .7 ** 2) - e[..., 1:].sum(-1) / 1.5 ** 2)], -1)
        s += k[..., [0, 1, 1]] * _at(N, dy, dx)
        d += k
    s /= d[..., [0, 1, 1]]
    took = n - s[..., 0]
    fine = took - G(took, 1.2, truncate=2.5)
    q = np.maximum(G((n - G(n, 1.2, truncate=2.5)) ** 2, 4., truncate=2) / ENERGY - 1.7, 0)
    q /= q + .6
    # what the pilot does not hold makes the colour of the place lighter or darker (grey steps would need the exact white balance)
    more = (s[..., 0] - p[..., 0] + grain * (.4 * took + .6 * fine) * (1 - q) + took * q) * sy
    y, col = p[..., 0] * sy, s[..., 1:] * sc
    g = y - col.sum(-1) / 4
    o = np.dstack([g + col[..., 0], g, g + col[..., 1]]) / wb
    near = np.clip((p[..., 0] - 1) / 2, 0, 1)
    near = (near * near * (3 - 2 * near))[..., None]
    around = _grow(_box(merged, 32), 32, sh)
    way = around / np.maximum((around * wb) @ M, 1e-7)[..., None] * (1 - near) + o / np.maximum(y, 1e-7)[..., None] * near
    o = o + more[..., None] * np.clip(way, 0, 4)
    f = np.clip((G(n, 4.) * .8 - CLEAN[0]) / (CLEAN[1] - CLEAN[0]), 0, 1)
    f = (f * f * (3 - 2 * f))[..., None]
    return np.where(f >= 1, finished, o * (1 - f) + finished * f)
