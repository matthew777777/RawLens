# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-training INT8 calibration of dn3r (qdn3.py NNAPI simulation; input = noisy + classic GAT planes).
  quantize_dn3r.py NET.pt OUT.q.pt --train cset_train [--batches 64]
Calibration crops from make_classic_set.py (real burst pairs + synthetic). QAT afterwards: train_dn3r.py --qat OUT.q.pt."""
import argparse, os, sys, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dn3model, qdn3
ap = argparse.ArgumentParser(); ap.add_argument('net'); ap.add_argument('out'); ap.add_argument('--train', required=True)
ap.add_argument('--batches', type=int, default=64)
A = ap.parse_args()
g = lambda k: np.load(os.path.join(A.train, k + '.npy'), mmap_mode='r')
N, C, AB = g('noisy'), g('classic'), np.load(os.path.join(A.train, 'ab.npy'))
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
rng = np.random.default_rng(4)
q = qdn3.QDN3(dn3model.load(A.net).eval()); q.eval(); q.mode = 'calib'; q.ema = 0.1
torch.set_num_threads(4)
with torch.no_grad():
    for _ in range(A.batches):
        idx = np.sort(rng.choice(len(N), 8, replace=False))
        n = torch.from_numpy(np.asarray(N[idx], np.float32)); c = torch.from_numpy(np.asarray(C[idx], np.float32))
        a = torch.from_numpy(AB[idx, 0].reshape(8, 1, 1, 1).copy()); b = torch.from_numpy(AB[idx, 1].reshape(8, 1, 1, 1).copy())
        g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
        q(torch.cat([(gat(n, a, b) - g0) / g1, (gat(c, a, b) - g0) / g1], 1), (1.0 / g1).expand(-1, 1, *n.shape[2:]))
q.mode = 'q'
for k in ('in', 'inc.sb', 'out'):
    sc, zp = q.range(k).qparams(); print('  %-8s lo %+.4f hi %+.4f scale %.2e zp %d' % (k, float(q.range(k).lo), float(q.range(k).hi), sc, zp))
qdn3.save(q, A.out); print('saved', A.out, len(q.order), 'tensors')
