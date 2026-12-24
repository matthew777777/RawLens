# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""One synthetic tile + the Python LiteV2 result, for tools/merge/lkr-v2 `v2_tile check CASE MODEL`.

  python export_tile_case.py runs/s2_b/last.pt OUT [--h 64] [--seed 7] [--block 1]
writes OUT.meta (h w s K block dx dy k0 a b) and OUT.f32: y, p0, z0, x (no prior), p (no prior), x (prior), p (prior),
float32, computed on the CPU in float32 (the GPU graph's precision; the 6x6 solves are float64 in both).
"""
import argparse
import glob
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import torch

import lite_train as LT
from lite_model import LiteV2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt'); ap.add_argument('out')
    ap.add_argument('--h', type=int, default=64); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--block', type=int, default=None)
    ap.add_argument('--hdr', action='store_true', help='force an exposure-bracket burst')
    ap.add_argument('--force-seed', default='', help='override the run seed (bilinear / rcd / avg)')
    ap.add_argument('--force-wlevel', default='', help='override the run wlevel (tile / image)')
    ap.add_argument('--force-censor', type=int, default=-1)
    a = ap.parse_args()
    run = os.path.dirname(a.ckpt)
    meta = json.load(open(os.path.join(run, 'meta.json')))
    censor = bool(meta.get('censor', False)) if a.force_censor < 0 else bool(a.force_censor)
    m = LiteV2(meta['schedule'], meta['width'], meta['levels'], censor=censor, lk_robust=float(meta.get('lk_robust', 0.0)), lowlock=int(meta.get('lowlock', 0)), rej=int(meta.get('rej', 0)),
               field_ridge=float(meta.get('field_ridge', 0.1)), field_max=float(meta.get('field_max', 1.0)))
    m.load_state_dict(torch.load(a.ckpt, map_location='cpu')['model'])
    LT.SEED = a.force_seed or meta.get('seed', 'bilinear')
    LT.WLEVEL = a.force_wlevel or meta.get('wlevel', 'tile')
    LT.HDR_P = 1.0 if a.hdr else 0.0
    rcd_keep = {}
    if LT.SEED == 'avg':                       # keep the RCD fill (the GPU starts from it and runs seedAvg)
        orig = LT.avg_seed
        def keep(y, p0, clip, gain, rcd, cfa, s, a, b, **kw):
            rcd_keep['z'] = rcd.clone()
            return orig(y, p0, clip, gain, rcd, cfa, s, a, b, **kw)
        LT.avg_seed = keep
    m.eval()
    paths = sorted(glob.glob(os.path.expanduser('~/RawLens-prior/data/zurich/*.jpg')))[-16:]
    sc = LT.Scenes(paths, cache=4, seed=a.seed)
    g = torch.Generator().manual_seed(a.seed)
    bt = LT.make_burst(sc, meta['s'], a.h, g, torch.device('cpu'), block=a.block, train=False)
    outs = []
    with torch.no_grad():
        for up in (False, True):
            x, p, _ = m(bt['y'], bt['p0'], bt['z0'], meta['s'], bt['a'], bt['b'], bt['cfa'], bt['clip'], use_prior=up, trace=True,
                        level=bt['level'], gain=bt['gain'])
            outs += [x, p]
    K = bt['K']
    blk, dx, dy = bt['cfa']
    with open(a.out + '.meta', 'w') as f:
        f.write(f"{a.h} {a.h} {meta['s']} {K} {blk} {dx} {dy} 0 {bt['a']:.9g} {bt['b']:.9g}\n")
        # line 2 (optional for the reader): seed level censor gains...
        gl = [1.0] * K if bt['gain'] is None else [float(v) for v in bt['gain']]
        f.write(f"{LT.SEED} {0.0 if bt['level'] is None else bt['level']:.9g} {int(censor)} " + ' '.join(f'{v:.9g}' for v in gl) + '\n')
    z_in = rcd_keep.get('z', bt['z0'])
    arrs = [bt['y'], bt['p0'], z_in] + outs + ([bt['z0']] if 'z' in rcd_keep else [])
    np.concatenate([t.float().numpy().ravel() for t in arrs]).astype('<f4').tofile(a.out + '.f32')
    print(a.out, 'K', K, 'cfa', bt['cfa'], 'a %.3g b %.3g' % (bt['a'], bt['b']))


if __name__ == '__main__':
    main()
