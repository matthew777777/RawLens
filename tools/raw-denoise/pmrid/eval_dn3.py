# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Gate for dn3: real held-out burst pairs (make_burst_pairs.py: car 184641, night 194618, paris 133623), PSNR of the
noisy frame, the classic Vulkan rawdn (host binary, grain 0, our a/b) and dn3 nets vs the burst mean.
Display domain: per burst exposure so the clean 99th percentile = 1, gamma 1/2.2, burst-mask only.
  eval_dn3.py pairs_eval.npz --host rawdn_host --spv SPVDIR [--net NAME=PATH (.pt float or .q.pt INT8) ...]"""
import argparse, os, sys, subprocess, tempfile, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument('pairs'); ap.add_argument('--host'); ap.add_argument('--spv')
ap.add_argument('--net', action='append', default=[]); ap.add_argument('--max', type=int, default=40)
A = ap.parse_args()
P = np.load(A.pairs); N, C, M, AB, ID, names = P['noisy'], P['clean'], P['mask'], P['ab'], P['burst'], P['dirs']
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def igat(z, a, b):
    z = torch.clamp(z, min=1.0); s = 1.5 ** 0.5
    i0 = 0.25 * z * z + 0.25 * s / z - 11.0 / 8.0 / (z * z) + 5.0 / 8.0 * s / (z ** 3) - 0.125
    return a * i0 - b / a
nets = {}
for spec in A.net:
    k, p = spec.split('=', 1)
    if p.endswith('.q.pt'): import qdn3; nets[k] = qdn3.load(p)
    else: import dn3model; nets[k] = dn3model.load(p).eval()
def run_net(net, x, a, b):
    t = torch.from_numpy(x[None]); at = torch.tensor(a).view(1, 1, 1, 1); bt = torch.tensor(b).view(1, 1, 1, 1)
    g0 = gat(torch.zeros_like(at), at, bt); g1 = gat(torch.ones_like(at), at, bt) - g0
    u = (gat(t, at, bt) - g0) / g1; s = (1.0 / g1).expand(1, 1, *x.shape[1:])
    with torch.no_grad(): o = net(u, s)
    return igat(o * g1 + g0, at, bt)[0].numpy()
def run_classic(x, a, b, tmp):
    h, w = x.shape[1] * 2, x.shape[2] * 2; cfa = np.empty((h, w), np.float32)
    cfa[0::2, 0::2], cfa[0::2, 1::2], cfa[1::2, 0::2], cfa[1::2, 1::2] = x
    BK, WH = 1000.0, 61000.0
    np.clip(np.round(cfa * (WH - BK) + BK), 0, 65535).astype('<u2').tofile(tmp + '/i.u16')
    r = subprocess.run([A.host, A.spv, tmp + '/i.u16', str(w), str(h), '0', str(BK), str(WH), '2.0', '1.8', tmp + '/o.u16', repr(a), repr(b), '0'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    o = (np.fromfile(tmp + '/o.u16', '<u2').reshape(h, w).astype(np.float32) / 65535.0 - 1.0 / 16) * 16.0 / 15   # rawdn output encoding
    return np.stack([o[0::2, 0::2], o[0::2, 1::2], o[1::2, 0::2], o[1::2, 1::2]])
def disp(x, e): return np.clip(x * e, 0, 1) ** (1 / 2.2)
res = {}
with tempfile.TemporaryDirectory() as tmp:
    for bi in np.unique(ID):
        idx = np.where(ID == bi)[0][: A.max]
        cl = C[idx].astype(np.float32); e = 1.0 / max(np.percentile(cl, 99), 1e-4)
        acc = {}
        for i in idx:
            x, t, m = N[i].astype(np.float32), C[i].astype(np.float32), M[i].astype(bool)
            a, b = float(AB[i, 0]), float(AB[i, 1])
            outs = {'noisy': x}
            if A.host: outs['classic'] = run_classic(x, a, b, tmp)
            for k, net in nets.items(): outs[k] = run_net(net, x, a, b)
            T = disp(t, e)
            for k, o in outs.items():
                mse = float(((disp(o, e) - T) ** 2)[:, m].mean()); acc.setdefault(k, []).append(mse)
        res[str(names[bi])] = {k: -10 * np.log10(np.mean(v)) for k, v in acc.items()}
keys = list(next(iter(res.values())).keys())
print('%-28s' % 'burst' + ''.join('%10s' % k for k in keys))
for n, r in res.items(): print('%-28s' % n[:28] + ''.join('%10.2f' % r[k] for k in keys))
