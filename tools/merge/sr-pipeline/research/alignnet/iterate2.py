# SPDX-License-Identifier: Apache-2.0
"""AlignNet v2 evaluation on whole tile grids: passes + confidence-weighted neighbour smoothing.

usage: iterate2.py NET.pt SCENE_DIR... [--iters 2] [--smooth B] [--seed 9]
Every tile with a single true shift is scored (dataset.py rules); coarse = truth + coarse_error.
--coarse DIR: start from a real aligner's dumped flow (DIR/<scene>/pre_XX.f32, MobileMerge SRP_R_DUMP)
instead of synthetic coarse errors; 16 px tile grids only.
--smooth B: tiles whose predicted Laplace scale b > B take the 1/b^2-weighted mean of their 3 x 3 neighbourhood.
'textured' = tile mean of the scene's texture label >= 0.004 (sensor-noise-scale detail present).
"""
import argparse, os, sys
import numpy as np
import dataset as ds
import train as T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('net'); ap.add_argument('scenes', nargs='+')
    ap.add_argument('--iters', type=int, default=2); ap.add_argument('--smooth', type=float, default=0.0)
    ap.add_argument('--seed', type=int, default=9); ap.add_argument('--frames', type=int, default=3)
    ap.add_argument('--coarse', default=None)
    a = ap.parse_args()
    net = T.load_net(a.net); v2 = net.head.out_features == 3
    rng = np.random.default_rng(a.seed)
    rows = []   # (cat, textured, err_pass0, err_final)
    for d in a.scenes:
        lab = np.load(f'{d}/labels.npz'); ev = lab['ev'] if 'ev' in lab else np.zeros(8)
        ref = ds.grey(f'{d}/f000.dng', ev[0]); s = ref.shape[0]; n = s // ds.TILE
        tex = lab['texture'].reshape(n, 2 * ds.TILE, n, 2 * ds.TILE).mean((1, 3))
        cat = d.rstrip('/').split('/')[-1].rsplit('_', 1)[0]
        name = d.rstrip('/').split('/')[-1]
        if a.coarse and not os.path.exists(f'{a.coarse}/{name}/flow_00_{n}x{n}.f32'):
            print(f'{name}: no {n}x{n} dump, skipped'); continue
        for k in rng.permutation(np.arange(1, lab['flow'].shape[0]))[:a.frames]:
            D = ds.tile_targets(lab['flow'][k], lab['vis'][k], s)
            mov = ds.grey(f'{d}/f{k:03}.dng', ev[k])
            ok = np.argwhere(~np.isnan(D[..., 0]))
            ok = ok[(ok > 0).all(1) & (ok[:, 0] < n - 1) & (ok[:, 1] < n - 1)]
            if len(ok) < 4:
                continue
            t = D[ok[:, 0], ok[:, 1]]
            if a.coarse:
                F = np.fromfile(f'{a.coarse}/{name}/pre_{k - 1:02}.f32', np.float32).reshape(n, n, 2)
                c = F[ok[:, 0], ok[:, 1]].copy()
            else:
                c = t + ds.coarse_error(rng, len(ok))
            c0 = c.copy()
            refp = np.stack([ds.patch(ref, tx * ds.TILE, ty * ds.TILE) for ty, tx in ok])
            b = np.ones(len(ok), np.float32)
            for _ in range(a.iters):
                movp = np.stack([ds.patch(mov, tx * ds.TILE, ty * ds.TILE, *cc) for (ty, tx), cc in zip(ok, c)])
                out = T.predict(net, T.normalise(np.stack([refp, movp], 1).astype(np.float32)))
                c = c + out[:, :2]
                if v2: b = np.exp(np.clip(out[:, 2], -6, 3))
            if a.smooth > 0 and v2:
                grid = np.full((n, n, 2), np.nan, np.float32); bg = np.full((n, n), np.inf, np.float32)
                grid[ok[:, 0], ok[:, 1]] = c; bg[ok[:, 0], ok[:, 1]] = b
                cs = c.copy()
                for i, (ty, tx) in enumerate(ok):
                    if b[i] <= a.smooth:
                        continue
                    w = 1.0 / bg[ty - 1:ty + 2, tx - 1:tx + 2] ** 2; f = grid[ty - 1:ty + 2, tx - 1:tx + 2]
                    m = np.isfinite(w) & ~np.isnan(f[..., 0])
                    if m.sum() > 1:
                        cs[i] = (f[m] * w[m][:, None]).sum(0) / w[m].sum()
                c = cs
            e0 = np.linalg.norm(t - c0, axis=1); e1 = np.linalg.norm(t - c, axis=1)
            textured = tex[ok[:, 0], ok[:, 1]] >= 0.004
            rows += [(cat, tt, x0, x1) for tt, x0, x1 in zip(textured, e0, e1)]
    cats = np.array([r[0] for r in rows]); tx = np.array([r[1] for r in rows])
    e0 = np.array([r[2] for r in rows]); e1 = np.array([r[3] for r in rows])
    T.report('coarse  all', e0, cats); T.report('refined all', e1, cats)
    T.report('refined textured', e1[tx], cats[tx]); T.report('refined flat', e1[~tx], cats[~tx])
    print(f'textured share {tx.mean() * 100:.0f} %')
    for k in sorted(set(cats)):
        m = cats == k; mt = m & tx
        print(f'  {k:13s} all {e1[m].mean():.3f} (med {np.median(e1[m]):.3f})  textured {e1[mt].mean() if mt.any() else float("nan"):.3f} n={mt.sum()}')


if __name__ == '__main__':
    sys.exit(main())
