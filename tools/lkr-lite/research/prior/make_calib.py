# SPDX-License-Identifier: Apache-2.0
"""int8 calibration tiles for export_tflite.py: real Lite pre-denoise tiles (pair 'x' = trace hybrid), packed like
lkrl_prior.cpp MakeInput (packed=true) + the training centring: (sqrt(x) - 0.5) * 4, channel c*4 + dy*2 + dx, and
100 sigma = 100 sqrt(0.18 a) * ns (2x2 mean). Output N x h x w x 13 float32 .npy.

  make_calib.py OUT.npy PAIR_DIR [PAIR_DIR ...] [--n 96] [--h 264]
"""
import argparse, glob, os
import numpy as np


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('dirs', nargs='+')
    ap.add_argument('--n', type=int, default=96); ap.add_argument('--h', type=int, default=264)
    a = ap.parse_args(); rng = np.random.default_rng(5); S = 2 * a.h
    files = sorted(f for d in a.dirs for f in glob.glob(os.path.join(d, 'pair_*.npz')))
    files = [files[i] for i in rng.permutation(len(files))[:a.n]]
    out = []
    for f in files:
        z = np.load(f); x = z['x'].astype(np.float32)
        ns = z['ns'].astype(np.float32) if 'ns' in z.files else np.ones(x.shape[:2], np.float32)
        if x.shape[0] < S:   # 512 tiles -> reflect pad to the model tile
            p = (S - x.shape[0] + 1) // 2
            x = np.pad(x, ((p, p), (p, p), (0, 0)), 'reflect'); ns = np.pad(ns, p, 'reflect')
        i = int(rng.integers(0, x.shape[0] - S + 1)) // 2 * 2; j = int(rng.integers(0, x.shape[1] - S + 1)) // 2 * 2
        x, ns = x[i:i + S, j:j + S], ns[i:i + S, j:j + S]
        xp = ((np.sqrt(np.clip(x, 0, None)) - 0.5) * 4).reshape(a.h, 2, a.h, 2, 3).transpose(0, 2, 4, 1, 3).reshape(a.h, a.h, 12)
        sg = 100 * np.sqrt(0.18 * float(z['noise'])) * ns.reshape(a.h, 2, a.h, 2).mean((1, 3))
        out.append(np.concatenate([xp, sg[..., None]], -1))
    out = np.stack(out).astype(np.float32); np.save(a.out, out)
    print(a.out, out.shape, 'x range', out[..., :12].min(), out[..., :12].max(), 'sigma range', out[..., 12].min(), out[..., 12].max())


if __name__ == '__main__':
    main()
