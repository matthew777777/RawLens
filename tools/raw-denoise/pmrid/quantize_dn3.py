# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-training INT8 calibration of dn3 (qdn3.py: NNAPI-exact simulation).
  quantize_dn3.py NET.pt OUT.q.pt --cache CACHE_V4 --pairs pairs_train.npz [--batches 48]
Calibration batches: half real burst pairs, half synthetic (darkened 1..16x, a up to 6e-3) like train_dn3.py."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dn3model, qdn3
ap = argparse.ArgumentParser(); ap.add_argument('net'); ap.add_argument('out'); ap.add_argument('--cache', required=True)
ap.add_argument('--pairs', required=True); ap.add_argument('--batches', type=int, default=48)
A = ap.parse_args()
C = np.load(os.path.join(os.path.expanduser(A.cache), 'crops.npy'), mmap_mode='r')
P = np.load(os.path.expanduser(A.pairs)); PN, PAB = P['noisy'], P['ab']
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def prep(n, a, b):
    g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
    return (gat(n, a, b) - g0) / g1, (1.0 / g1).expand(-1, 1, *n.shape[2:])
rng = np.random.default_rng(3); p = 256
q = qdn3.QDN3(dn3model.load(A.net).eval()); q.eval(); q.mode = 'calib'; q.ema = 0.1
torch.set_num_threads(4)
with torch.no_grad():
    for i in range(A.batches):
        if i % 2:
            idx = rng.integers(0, len(PN), 8); n = torch.from_numpy(PN[idx].astype(np.float32))
            a = torch.from_numpy(PAB[idx, 0].reshape(8, 1, 1, 1).copy()); b = torch.from_numpy(PAB[idx, 1].reshape(8, 1, 1, 1).copy())
        else:
            idx = rng.integers(64, len(C), 8); t = torch.from_numpy(np.stack([np.asarray(C[k, :, :p, :p], np.float32) for k in idx]))
            t = torch.clamp(t / torch.from_numpy(np.exp(rng.uniform(0, np.log(16), (8, 1, 1, 1))).astype(np.float32)), min=0)
            a = torch.from_numpy(np.exp(rng.uniform(np.log(1e-5), np.log(6e-3), (8, 1, 1, 1))).astype(np.float32))
            b = a * torch.from_numpy(np.exp(rng.uniform(np.log(1e-4), np.log(0.6), (8, 1, 1, 1))).astype(np.float32))
            n = a * torch.poisson(t / a) + torch.randn_like(t) * torch.sqrt(b)
        q(*prep(n, a, b))
q.mode = 'q'
for k in ('in', 'inc.sb', 'out'):
    sc, zp = q.range(k).qparams(); print('  %-8s lo %+.4f hi %+.4f scale %.2e zp %d' % (k, float(q.range(k).lo), float(q.range(k).hi), sc, zp))
qdn3.save(q, A.out); print('saved', A.out, len(q.order), 'tensors')
