# SPDX-License-Identifier: Apache-2.0
"""Iterative AlignNet evaluation on test scenes: refine, re-sample the frame patch at the new flow, refine again.

usage: iterate.py NET.pt SCENE_DIR... [--per 120] [--iters 3] [--seed 9]
Prints mean/median/p95 EPE after each pass, per category, against the tile ground truth (dataset.py rules).
"""
import argparse, sys
import numpy as np
import torch
import dataset as ds
import train as T


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('net'); ap.add_argument('scenes', nargs='+')
    ap.add_argument('--per', type=int, default=120); ap.add_argument('--iters', type=int, default=3)
    ap.add_argument('--seed', type=int, default=9)
    a = ap.parse_args()
    net = T.AlignNet().to(T.DEV); net.load_state_dict(torch.load(a.net, map_location=T.DEV)); net.eval()
    rng = np.random.default_rng(a.seed)
    errs = [[] for _ in range(a.iters + 1)]; cats = []
    for d in a.scenes:
        lab = np.load(f'{d}/labels.npz'); ev = lab['ev'] if 'ev' in lab else np.zeros(8)
        ref = ds.grey(f'{d}/f000.dng', ev[0]); s = ref.shape[0]
        cat = d.rstrip('/').split('/')[-1].rsplit('_', 1)[0]
        for k in range(1, lab['flow'].shape[0]):
            D = ds.tile_targets(lab['flow'][k], lab['vis'][k], s)
            mov = ds.grey(f'{d}/f{k:03}.dng', ev[k])
            ok = np.argwhere(~np.isnan(D[..., 0]))
            ok = ok[(ok > 0).all(1) & (ok[:, 0] < D.shape[0] - 1) & (ok[:, 1] < D.shape[1] - 1)]
            pick = ok[rng.permutation(len(ok))[:a.per]]
            if len(pick) == 0:
                continue
            t = D[pick[:, 0], pick[:, 1]]
            c = t + ds.coarse_error(rng, len(pick))
            refp = np.stack([ds.patch(ref, tx * ds.TILE, ty * ds.TILE) for ty, tx in pick])
            errs[0].append(np.linalg.norm(t - c, axis=1))
            for it in range(a.iters):
                movp = np.stack([ds.patch(mov, tx * ds.TILE, ty * ds.TILE, *cc) for (ty, tx), cc in zip(pick, c)])
                x = T.normalise(np.stack([refp, movp], 1).astype(np.float32))
                c = c + T.predict(net, x)
                errs[it + 1].append(np.linalg.norm(t - c, axis=1))
            cats += [cat] * len(pick)
        print(d.split('/')[-1], flush=True)
    cats = np.array(cats)
    for it, e in enumerate(errs):
        T.report(f'pass {it}', np.concatenate(e), cats)
    last = np.concatenate(errs[-1])
    for k in sorted(set(cats)):
        print(f'  {k:13s} {last[cats == k].mean():.3f}  median {np.median(last[cats == k]):.3f}')


if __name__ == '__main__':
    sys.exit(main())
