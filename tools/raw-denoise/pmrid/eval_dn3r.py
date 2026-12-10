# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""dn3r gate: display PSNR per held-out burst (make_classic_set.py set) for noisy, classic and each net (.pt float, .q.pt INT8 sim).
Correction applied as the app does: classic + igat(refined) - igat(GAT(classic)).
  eval_dn3r.py CSET NAME=PATH [...]"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dn3model, qdn3
D = sys.argv[1]; g = lambda k: np.load(os.path.join(D, k + '.npy'), mmap_mode='r')
EN, EC, ET, EM, AB = g('noisy'), g('classic'), g('clean'), g('mask'), np.load(os.path.join(D, 'ab.npy'))
nets = {k: (qdn3.load(p) if p.endswith('.q.pt') else dn3model.load(p).eval()) for k, p in (s.split('=', 1) for s in sys.argv[2:])}
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def igat(z, a, b):
    z = torch.clamp(z, min=1.0); s = 1.5 ** 0.5
    return a * (0.25 * z * z + 0.25 * s / z - 11.0 / 8.0 / (z * z) + 5.0 / 8.0 * s / z ** 3 - 0.125) - b / a
print('%-10s' % 'a' + ''.join('%10s' % k for k in ['noisy', 'classic'] + list(nets)))
for av in np.unique(AB[:, 0]):
    idx = np.where(np.isclose(AB[:, 0], av))[0]; e = 1 / max(np.percentile(np.asarray(ET[idx], np.float32), 99), 1e-4)
    acc = {}
    for i in idx:
        n, c, t = (torch.from_numpy(np.asarray(T[i:i + 1], np.float32)) for T in (EN, EC, ET)); mk = torch.from_numpy(EM[i].astype(bool))
        a = torch.tensor(float(AB[i, 0])).view(1, 1, 1, 1); b = torch.tensor(float(AB[i, 1])).view(1, 1, 1, 1)
        g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
        un, uc = (gat(n, a, b) - g0) / g1, (gat(c, a, b) - g0) / g1; s = (1 / g1).expand(1, 1, *n.shape[2:])
        outs = {'noisy': n, 'classic': c}
        for k, m in nets.items():
            with torch.no_grad(): o = m(torch.cat([un, uc], 1), s)
            outs[k] = c + igat(o * g1 + g0, a, b) - igat(uc * g1 + g0, a, b)
        Dp = lambda x: torch.clamp(x * e, 0, 1) ** (1 / 2.2)
        for k, v in outs.items(): acc.setdefault(k, []).append(float(((Dp(v) - Dp(t)) ** 2)[0][:, mk].mean()))
    print('%-10s' % ('%.2e' % av) + ''.join('%10.2f' % (-10 * np.log10(np.mean(v))) for v in acc.values()))
