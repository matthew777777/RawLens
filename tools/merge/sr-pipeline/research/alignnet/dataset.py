# SPDX-License-Identifier: Apache-2.0
"""Tile samples for the MFSR alignment refinement network, from align_bench/scenes.py bursts.

MFSR tile flow points from a reference tile to the matching content in frame k (merge reads ref + F).
scenes.py labels map frame-k pixels to reference positions, so each visible frame pixel p with reference
position q adds the displacement p - q to the reference tile holding q; the tile target is the median.
Tiles with too few samples or mixed motion (spread > 0.35 px) are skipped: they have no single true shift.

Sample = (ref grey patch, frame grey patch sampled at ref + coarse flow), both TILE + 2 MARGIN wide, and the
residual target D - coarse. Coarse = D + error (training: random; evaluation: also the real aligners).

usage: dataset.py OUT.npz SCENE_DIR... [--per 300] [--draws 2] [--seed 0]
"""
import argparse, sys
import numpy as np
import rawpy
from scipy.ndimage import convolve, map_coordinates

import os
TILE = 16
MARGIN = int(os.environ.get("ALIGNNET_MARGIN", "4"))   # v2: 12 (40 px patches, wider context)
P = TILE + 2 * MARGIN
K121 = np.outer([1, 2, 1], [1, 2, 1]) / 16.0


def grey(path, ev):
    """CFA -> grey with a [1 2 1]^2 kernel (removes the Bayer modulation), exposure-normalised."""
    raw = rawpy.imread(path).raw_image_visible.astype(np.float32)
    lin = (raw - 64.0) / (1023.0 - 64.0) / (2.0 ** ev)
    return convolve(lin, K121, mode='mirror').astype(np.float32)


def tile_targets(flow, vis, s):
    """flow (S,S,2) frame px -> ref px, vis (S,S) -> per ref tile median displacement (ref -> frame), mask."""
    n = s // TILE
    ys, xs = np.mgrid[0:s, 0:s].astype(np.float32) + 0.5
    q = flow[vis]                                   # ref positions (x, y)
    d = np.stack([xs[vis], ys[vis]], -1) - q        # ref -> frame displacement
    tx = np.clip((q[:, 0] // TILE).astype(int), 0, n - 1); ty = np.clip((q[:, 1] // TILE).astype(int), 0, n - 1)
    tid = ty * n + tx
    order = np.argsort(tid, kind='stable'); tid, d = tid[order], d[order]
    cuts = np.searchsorted(tid, np.arange(n * n + 1))
    D = np.full((n * n, 2), np.nan, np.float32)
    for t in range(n * n):
        seg = d[cuts[t]:cuts[t + 1]]
        if len(seg) < TILE * TILE * 0.8:
            continue
        m = np.median(seg, 0)
        if np.percentile(np.abs(seg - m).max(1), 90) > 0.35:
            continue
        D[t] = m
    return D.reshape(n, n, 2)


def patch(img, x0, y0, dx=0.0, dy=0.0):
    """P x P samples at pixel centres (x0 - MARGIN + i + 0.5 + dx, ...), bilinear, edge-clamped."""
    g = np.arange(P, dtype=np.float32) + 0.5 - MARGIN
    yy, xx = np.meshgrid(y0 + g + dy - 0.5, x0 + g + dx - 0.5, indexing='ij')
    return map_coordinates(img, [yy, xx], order=1, mode='nearest')


def coarse_error(rng, n):
    """Typical aligner errors: most within +-0.6 px, a tail out to +-2 px (block-match neighbours)."""
    e = rng.uniform(-0.6, 0.6, (n, 2))
    u = rng.random(n)
    far = u < 0.35
    e[far] = rng.uniform(-2.0, 2.0, (far.sum(), 2))
    if os.environ.get("ALIGNNET_FINE", "0") == "1":   # v2: a third near-converged (second-pass inputs)
        fine = u > 0.67
        e[fine] = rng.uniform(-0.25, 0.25, (fine.sum(), 2))
    return e.astype(np.float32)


def scene_samples(d, rng, per, draws):
    lab = np.load(f'{d}/labels.npz')
    ev = lab['ev'] if 'ev' in lab else np.zeros(8)
    ref = grey(f'{d}/f000.dng', ev[0])
    s = ref.shape[0]
    X, Y, M = [], [], []
    for k in range(1, lab['flow'].shape[0]):
        D = tile_targets(lab['flow'][k], lab['vis'][k], s)
        mov = grey(f'{d}/f{k:03}.dng', ev[k])
        ok = np.argwhere(~np.isnan(D[..., 0]))
        ok = ok[(ok[:, 0] > 0) & (ok[:, 1] > 0) & (ok[:, 0] < D.shape[0] - 1) & (ok[:, 1] < D.shape[1] - 1)]
        if len(ok) == 0:
            continue
        pick = ok[rng.permutation(len(ok))[:per]]
        for ty, tx in pick:
            t = D[ty, tx]
            r = patch(ref, tx * TILE, ty * TILE)
            for e in coarse_error(rng, draws):
                c = t + e
                X.append(np.stack([r, patch(mov, tx * TILE, ty * TILE, c[0], c[1])]))
                Y.append(t - c)
                M.append((k, ty, tx))
    return X, Y, M


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out'); ap.add_argument('scenes', nargs='+')
    ap.add_argument('--per', type=int, default=300); ap.add_argument('--draws', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    X, Y, C = [], [], []
    for i, d in enumerate(a.scenes):
        x, y, _ = scene_samples(d, rng, a.per, a.draws)
        X += x; Y += y; C += [d.rstrip('/').split('/')[-1].rsplit('_', 1)[0]] * len(x)
        print(f'{d}: {len(x)} samples', flush=True)
    np.savez(a.out, x=np.array(X, np.float16), y=np.array(Y, np.float32), cat=np.array(C))
    print(len(X), 'samples ->', a.out)


if __name__ == '__main__':
    sys.exit(main())
