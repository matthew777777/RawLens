# SPDX-License-Identifier: Apache-2.0
"""Calibration tiles for export_tflite.py, bias-free UNT2 nets (2026-12-09 step 1): in-loop z + ns from gen_pairs_v2
pairs, packed as the UNT2 pack: sqrt(z) * 4 (no offset), ch c*4 + dy*2 + dx, ch 12 = 100 sqrt(0.18 a) * ns (2x2 mean).
Edge-replicate padded to the model tile (as the app pads). Output N x h x w x 13 float32 .npy.
  make_calib_bf.py OUT.npy PAIR_DIR [--n 96] [--h 336]"""
import argparse, glob, os
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('dir')
ap.add_argument('--n', type=int, default=96); ap.add_argument('--h', type=int, default=336)
a = ap.parse_args(); rng = np.random.default_rng(5); S = 2 * a.h
fs = sorted(glob.glob(os.path.join(a.dir, 'pair_*.meta.npy'))); out = []
for k in range(a.n):
    f = fs[int(rng.integers(len(fs)))]; b = f[:-9]
    z = np.load(b + '.z.npy', mmap_mode='r'); ns = np.load(b + '.ns.npy', mmap_mode='r'); m = np.load(f)
    j = int(rng.integers(z.shape[0])); H, W = z.shape[2:]
    if H >= S: i0 = int(rng.integers(0, H - S + 1)) // 2 * 2; j0 = int(rng.integers(0, W - S + 1)) // 2 * 2; sl = (slice(i0, i0 + S), slice(j0, j0 + S))
    else: sl = (slice(0, H), slice(0, W))
    x = np.asarray(z[j][:, sl[0], sl[1]], np.float32).transpose(1, 2, 0); n = np.asarray(ns[j][sl], np.float32)
    if x.shape[0] < S: p = S - x.shape[0]; x = np.pad(x, ((0, p), (0, p), (0, 0)), 'edge'); n = np.pad(n, ((0, p), (0, p)), 'edge')
    xp = (np.sqrt(np.clip(x, 0, None)) * 4).reshape(a.h, 2, a.h, 2, 3).transpose(0, 2, 4, 1, 3).reshape(a.h, a.h, 12)
    sg = 100 * np.sqrt(0.18 * float(m[0])) * n.reshape(a.h, 2, a.h, 2).mean((1, 3))
    out.append(np.concatenate([xp, sg[..., None]], -1))
np.save(a.out, np.stack(out).astype(np.float32)); print('calib', a.out, len(out))
