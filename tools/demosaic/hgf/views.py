# SPDX-License-Identifier: Apache-2.0
"""Quad sensors whose 2x2 same-colour pixels share one lens: away from focus the four pixels see shifted views, so the
step inside a block is k pixels instead of 1, and beyond the point where k passes 0 the pixels are in reversed order: every
network then draws dots along edges. fix_views finds those regions and turns the blocks around (both axes: focus moves
them together). SLOPE predicts the in-block step a plain sensor would show from the block means around it, which are
always valid (least-squares fit on photos). Score = correlation of the measured with the predicted step over ~64 px:
about +.55 on a plain sensor, about -.55 reversed; turned below -LIMIT, so fine patterns that fool the prediction and
flat areas stay as they are. (Adding the rest of the step, 1 - |k|, was tried: no gain.)
Reference of app/src/main/cpp/hgfu/views.h."""
import cv2, numpy as np

# [red/blue, green][row distance 0..2][column distance 1..2]; odd in x, even in y; rows 1 and 2 are split over both sides
SLOPE = np.float32([[[.2997, .0512], [.0169, -.1396], [.0040, .0564]], [[.1764, -.0292], [.2479, -.0149], [-.0900, .0010]]])
TILE = 16  # blocks
LIMIT = .1
NOISE = float(sum((SLOPE[t, r, x] ** 2) * (1 if r else 2) for t in (0, 1) for r in range(3) for x in (0, 1))) / 2 / 4  # of the prediction, per sample variance


def kernel(t):
    k = np.zeros((5, 5), np.float32)
    for r in range(3):
        for x in (1, 2):
            for s in {r, -r}: k[2 + s, 2 + x] = SLOPE[t, r, x - 1] / (2 if r else 1); k[2 + s, 2 - x] = -k[2 + s, 2 + x]
    return k


def fix_views(m, idx, a=0., b=0., clip=1e9, debug=False):
    """m: HW balanced linear Quad mosaic, blocks aligned to even positions; idx: colour index per pixel; a, b: noise."""
    h, w = m.shape; q = m.reshape(h // 2, 2, w // 2, 2).transpose(0, 2, 1, 3).astype(np.float32); green = idx[::2, ::2] == 1; h2, w2 = green.shape
    B = q.mean((2, 3)); f = lambda k: cv2.filter2D(B, -1, k, borderType=cv2.BORDER_REFLECT_101)
    top = q.max((2, 3)) >= clip; ok = cv2.dilate(top.astype(np.uint8), np.ones((5, 5))) == 0; th, tw = max(h2 // TILE, 1), max(w2 // TILE, 1)
    ty, tx = np.minimum(np.arange(h2) // TILE, th - 1), np.minimum(np.arange(w2) // TILE, tw - 1); at = (ty[:, None] * tw + tx[None]).ravel()
    tiles = lambda v: np.bincount(at, (v * ok).ravel(), th * tw).reshape(th, tw).astype(np.float32)
    def smooth(v):
        for _ in range(2): v = cv2.sepFilter2D(v, -1, np.float32([.25, .5, .25]), np.float32([.25, .5, .25]), borderType=cv2.BORDER_REPLICATE)
        return v
    ds = ss = dd = 0
    for d, tr in (((q[..., 1] - q[..., 0]).mean(2), 0), ((q[:, :, 1] - q[:, :, 0]).mean(2), 1)):
        k0, k1 = [kernel(t).T if tr else kernel(t) for t in (0, 1)]; s = np.where(green, f(k1), f(k0))
        ds, ss, dd = ds + tiles(d * s), ss + tiles(s * s), dd + tiles(d * d)
    n = tiles(np.ones_like(B)); lev = np.maximum(tiles(B) / np.maximum(n, 1), 0); wt = 1 / (lev + 1e-3); ds, ss, dd, nn = [smooth(wt * v) for v in (ds, ss, dd, 2 * n * (a * lev + b))]
    # noise only hides the relation: its share comes out of both energies, at most three quarters of them
    c = ds / np.sqrt(np.maximum(ss - nn * NOISE, .25 * ss) * np.maximum(dd - nn, .25 * dd) + 1e-20)
    pos = lambda n, t: np.clip((np.arange(n) + .5) / TILE - .5, 0, t - 1).astype(np.float32)
    c = cv2.remap(c, *np.meshgrid(pos(w2, tw), pos(h2, th)), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    o = np.where((c < -LIMIT)[..., None, None], q[:, :, ::-1, ::-1], q).transpose(0, 2, 1, 3).reshape(h, w)
    return (o, c) if debug else o
