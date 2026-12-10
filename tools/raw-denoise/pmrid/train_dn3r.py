# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""dn3r: refine the classic Vulkan rawdn output with the plain-conv dn3 U-Net (input noisy + classic, output classic
+ correction, zero-init = exactly classic at step 0). Sets from make_classic_set.py.
  train_dn3r.py OUT.pt --train cset_train --eval cset_eval [--steps 30000] [--init X.pt] [--qat X.q.pt]
Validation every 1000 it = the gate: display PSNR (per-burst exposure, gamma 1/2.2, burst mask) vs the clean burst
mean for noisy / classic / net on the real held-out bursts; best = highest mean gain over classic.
--qat: train through the INT8 simulation (qdn3, ranges from quantize_dn3.py style calibration in X.q.pt)."""
import argparse, os, time, threading, queue, numpy as np, torch, torch.nn.functional as F
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dn3model, qdn3
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--train', required=True); ap.add_argument('--eval', required=True)
ap.add_argument('--steps', type=int, default=30000); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--patch', type=int, default=128)
ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--init', default=None); ap.add_argument('--qat', default=None)
ap.add_argument('--resume', action='store_true'); ap.add_argument('--width', default='student')
A = ap.parse_args()
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
def L(d):
    g = lambda k: np.load(os.path.join(d, k + '.npy'), mmap_mode='r')
    return g('noisy'), g('classic'), g('clean'), g('mask'), np.load(os.path.join(d, 'ab.npy'))
TN, TC, TT, TM, TAB = L(A.train); EN, EC, ET, EM, EAB = L(A.eval)
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def igat(z, a, b):
    z = torch.clamp(z, min=1.0); s = 1.5 ** 0.5
    return a * (0.25 * z * z + 0.25 * s / z - 11.0 / 8.0 / (z * z) + 5.0 / 8.0 * s / z ** 3 - 0.125) - b / a
def norm(a, b):
    g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0; return g0, g1
def prep(n, c, a, b):
    g0, g1 = norm(a, b)
    return torch.cat([(gat(n, a, b) - g0) / g1, (gat(c, a, b) - g0) / g1], 1), (1.0 / g1).expand(-1, 1, *n.shape[2:]), g0, g1
def batch(rng):
    B, p = A.batch, A.patch; idx = rng.integers(0, len(TN), B); X = []
    for i in idx:
        y = rng.integers(0, TN.shape[2] - p + 1); z = rng.integers(0, TN.shape[3] - p + 1)
        ar = [np.asarray(T[i, :, y:y + p, z:z + p], np.float32) for T in (TN, TC, TT)] + [np.asarray(TM[i, y:y + p, z:z + p], np.float32)[None]]
        if rng.random() < 0.5: ar = [q[[0, 2, 1, 3]].transpose(0, 2, 1) if q.shape[0] == 4 else q.transpose(0, 2, 1) for q in ar]
        X.append(ar)
    n, c, t, m = (torch.from_numpy(np.ascontiguousarray(np.stack([x[k] for x in X]))) for k in range(4))
    a = torch.from_numpy(TAB[idx, 0].reshape(B, 1, 1, 1).copy()); b = torch.from_numpy(TAB[idx, 1].reshape(B, 1, 1, 1).copy())
    u, s, g0, g1 = prep(n, c, a, b)
    return u, s, (gat(t, a, b) - g0) / g1, m
def hp(x): return x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
def lossf(o, ut, s, m):
    w = 1.0 / s[:, :1, :1, :1]; ew = w * (o - ut) * m
    return ew.abs().mean() + sum(F.avg_pool2d(ew, k).abs().mean() for k in (4, 16)) + (w * (hp(o) - hp(ut)) * m).abs().mean()
cfg = dict(dn3model.STUDENT if A.width == 'student' else dn3model.TEACHER); cfg['refine'] = True
m = dn3model.DN3(**cfg).to(dev)
if A.init: m.load_state_dict(dn3model.load(A.init, dev).state_dict())
net = m
if A.qat:
    net = qdn3.load(A.qat, dev); m = net.m; net.train(); net.mode = 'q'; net.ema = 0.001
print('params', sum(p_.numel() for p_ in m.parameters()), m.cfg, 'train', len(TN), 'dev', dev, 'qat' if A.qat else '', flush=True)
# gate: per held-out burst (eval set rows grouped by a/b = burst) display PSNR
EB = [np.where(np.isclose(EAB[:, 0], a))[0] for a in np.unique(EAB[:, 0])]
def gate():
    net.eval(); res = []
    with torch.no_grad():
        for idx in EB:
            e = 1.0 / max(np.percentile(np.asarray(ET[idx], np.float32), 99), 1e-4); acc = {'noisy': [], 'classic': [], 'net': []}
            for i in idx:
                n, c, t = (torch.from_numpy(np.asarray(T[i:i + 1], np.float32)) for T in (EN, EC, ET)); mk = torch.from_numpy(EM[i].astype(bool))
                a = torch.tensor(float(EAB[i, 0])).view(1, 1, 1, 1); b = torch.tensor(float(EAB[i, 1])).view(1, 1, 1, 1)
                u, s, g0, g1 = prep(n, c, a, b)
                # correction as a difference of inverses: classic + (igat(refined) - igat(classic)) = classic exactly at
                # zero correction (the plain inverse of GAT(classic) is biased in the shadows: -0.15 dB at night)
                o = c + igat(net(u.to(dev), s.to(dev)).cpu() * g1 + g0, a, b) - igat(u[:, 4:] * g1 + g0, a, b)
                D = lambda x: torch.clamp(x * e, 0, 1) ** (1 / 2.2)
                for k, v in (('noisy', n), ('classic', c), ('net', o)): acc[k].append(float(((D(v) - D(t)) ** 2)[0][:, mk].mean()))
            res.append({k: -10 * np.log10(np.mean(v)) for k, v in acc.items()})
    net.train(); return res
opt = torch.optim.Adam(m.parameters(), A.lr if not A.qat else A.lr * 0.1); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.steps, A.lr * 0.02)
start, best, ST = 0, -1e9, A.out + '.state'
if A.resume and os.path.exists(ST):
    S = torch.load(ST, map_location=dev, weights_only=False)
    net.load_state_dict(S['model']); opt.load_state_dict(S['opt']); sch.load_state_dict(S['sch']); start, best = S['it'], S['best']; print('resumed', start, flush=True)
rng = np.random.default_rng([2, start]); Q = queue.Queue(maxsize=4)
def producer():
    while True: Q.put(batch(rng))
for _ in range(2): threading.Thread(target=producer, daemon=True).start()
def store():
    if A.qat: qdn3.save(net, A.out)
    else: dn3model.save(m, A.out)
t0 = time.time()
for it in range(start + 1, A.steps + 1):
    u, s, ut, mk = (t.to(dev) for t in Q.get())
    loss = lossf(net(u, s), ut, s, mk)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    if it <= 1000 and not A.qat:
        for g in opt.param_groups: g['lr'] = A.lr * it / 1000
    opt.step()
    if it > 1000: sch.step()
    if it % 1000 == 0 or it == 1:
        r = gate(); gain = float(np.mean([x['net'] - x['classic'] for x in r]))
        if gain > best: best = gain; store()
        print('it %d loss %.4f | ' % (it, loss.item()) + ' | '.join('noisy %.2f classic %.2f net %.2f' % (x['noisy'], x['classic'], x['net']) for x in r)
              + ' | gain %+.3f best %+.3f %.2f it/s' % (gain, best, (it - start) / (time.time() - t0)), flush=True)
        torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it, best=best), ST + '.tmp'); os.replace(ST + '.tmp', ST)
