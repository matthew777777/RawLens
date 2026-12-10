# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Train dn3 (dn3model.py): teacher (float, big) or student (small, distilled from the teacher, optional QAT later).
  train_dn3.py OUT.pt --cache CACHE_V4 --pairs pairs_train.npz [--arch teacher|student] [--teacher T.pt] [--steps N]
Each batch: --realfrac real burst pairs (noisy ref frame vs motion-robust burst mean, a/b estimated per burst),
rest synthetic Poisson-Gaussian (+ weak row / LF chroma) on clean crops darkened 1..16x (train_pmrid.py synthesis).
Loss in noise-std units: L1 + LF blocks (4, 16) + high-pass; real pairs masked where the burst mean is not a real average.
Student: + KD on the teacher output (--kd) and decoder features through 1x1 adapters (--feat)."""
import argparse, os, time, threading, queue, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dn3model
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--cache', required=True); ap.add_argument('--pairs', required=True)
ap.add_argument('--arch', default='teacher'); ap.add_argument('--teacher', default=None)
ap.add_argument('--steps', type=int, default=60000); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--patch', type=int, default=128)
ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--realfrac', type=float, default=0.4)
ap.add_argument('--kd', type=float, default=1.0); ap.add_argument('--feat', type=float, default=0.1)
ap.add_argument('--struct', type=float, default=0.2); ap.add_argument('--amax', type=float, default=6e-3); ap.add_argument('--resume', action='store_true')
A = ap.parse_args()
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
C = np.load(os.path.join(os.path.expanduser(A.cache), 'crops.npy'), mmap_mode='r')
P = np.load(os.path.expanduser(A.pairs)); PN, PC, PM, PAB = P['noisy'], P['clean'], P['mask'], P['ab']
nval = 64; tr = np.arange(nval, len(C)); va = np.arange(nval)
def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def norm(n, t, a, b):
    g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
    return (gat(n, a, b) - g0) / g1, (gat(t, a, b) - g0) / g1, (1.0 / g1)
def synth(B, p, rng, src, idx):
    X = np.empty((B, 4, p, p), np.float32)
    for k, i in enumerate(idx):
        c = src[i]; y = rng.integers(0, c.shape[1] - p + 1); z = rng.integers(0, c.shape[2] - p + 1)
        q = np.asarray(c[:, y:y + p, z:z + p], np.float32)
        if rng.random() < 0.5: q = q[[0, 2, 1, 3]].transpose(0, 2, 1)
        X[k] = q
    e = np.exp(rng.uniform(0, np.log(16), (B, 1, 1, 1))).astype(np.float32)
    a = np.exp(rng.uniform(np.log(1e-5), np.log(A.amax), (B, 1, 1, 1))).astype(np.float32)
    b = (a * np.exp(rng.uniform(np.log(1e-4), np.log(0.6), (B, 1, 1, 1)))).astype(np.float32)
    t = torch.from_numpy(np.maximum(X / e, 0)); at = torch.from_numpy(a); bt = torch.from_numpy(b)
    n = at * torch.poisson(t / at) + torch.randn_like(t) * torch.sqrt(bt)
    if A.struct > 0:
        sw = torch.sqrt(at * t + bt)
        kr = torch.from_numpy(rng.uniform(0, 0.30, (B, 1, 1, 1)).astype(np.float32)) * A.struct
        kc = torch.from_numpy(rng.uniform(0, 0.35, (B, 1, 1, 1)).astype(np.float32)) * A.struct
        lf = F.interpolate(torch.randn(B, 4, p // 8 + 2, p // 8 + 2), size=(p + 16, p + 16), mode='bicubic', align_corners=False)[:, :, 8:8 + p, 8:8 + p]
        n = n + sw * (kr * torch.randn(B, 4, p, 1) + kc * lf / lf.std((2, 3), keepdim=True).clamp(min=1e-6))
    u, ut, s = norm(n, t, at, bt)
    return u, s.expand(-1, 1, p, p), ut, torch.ones(B, 1, p, p)
def real(B, p, rng):
    idx = rng.integers(0, len(PN), B); N_, T_, M_ = [], [], []
    for i in idx:
        y = rng.integers(0, PN.shape[2] - p + 1); z = rng.integers(0, PN.shape[3] - p + 1)
        n = PN[i, :, y:y + p, z:z + p].astype(np.float32); t = PC[i, :, y:y + p, z:z + p].astype(np.float32); m = PM[i, y:y + p, z:z + p].astype(np.float32)
        if rng.random() < 0.5: n, t, m = n[[0, 2, 1, 3]].transpose(0, 2, 1), t[[0, 2, 1, 3]].transpose(0, 2, 1), m.T
        N_.append(n); T_.append(t); M_.append(m[None])
    a = torch.from_numpy(PAB[idx, 0].reshape(B, 1, 1, 1).astype(np.float32)); b = torch.from_numpy(PAB[idx, 1].reshape(B, 1, 1, 1).astype(np.float32))
    u, ut, s = norm(torch.from_numpy(np.stack(N_)), torch.from_numpy(np.stack(T_)), a, b)
    return u, s.expand(-1, 1, p, p), ut, torch.from_numpy(np.stack(M_))
def batch(rng):
    nr = int(round(A.batch * A.realfrac)); ns = A.batch - nr
    S = synth(ns, A.patch, rng, C, rng.choice(tr, ns)); R = real(nr, A.patch, rng)
    return tuple(torch.cat([x, y]) for x, y in zip(S, R))
def hp(x): return x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
def lossf(o, ut, s, m):
    w = 1.0 / s[:, :1, :1, :1]; ew = w * (o - ut) * m
    return ew.abs().mean() + sum(F.avg_pool2d(ew, k).abs().mean() for k in (4, 16)) + (w * (hp(o) - hp(ut)) * m).abs().mean()

m = dn3model.DN3(**(dn3model.TEACHER if A.arch == 'teacher' else dn3model.STUDENT)).to(dev)
T = None; adapt = nn.ModuleList()
if A.teacher:
    T = dn3model.load(A.teacher, dev).eval()
    for p_ in T.parameters(): p_.requires_grad_(False)
    sc, tc = m.cfg['ch'], T.cfg['ch']
    adapt = nn.ModuleList([nn.Conv2d(sc[i], tc[i], 1) for i in (4, 3, 2, 1, 0)]).to(dev)
params = list(m.parameters()) + list(adapt.parameters())
print('params', sum(p_.numel() for p_ in m.parameters()), m.cfg, 'pairs', len(PN), 'crops', len(C), 'dev', dev, flush=True)
opt = torch.optim.Adam(params, A.lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.steps, A.lr * 0.02)
vr = np.random.default_rng(7); VS = [tuple(t.to(dev) for t in synth(8, 256, vr, C, vr.choice(va, 8))) for _ in range(4)]
start, best, ST = 0, 1e9, A.out + '.state'
if A.resume and os.path.exists(ST):
    S = torch.load(ST, map_location=dev, weights_only=False)
    m.load_state_dict(S['model']); adapt.load_state_dict(S['adapt']); opt.load_state_dict(S['opt']); sch.load_state_dict(S['sch']); start, best = S['it'], S['best']
    print('resumed at', start, flush=True)
rng = np.random.default_rng([1, start]); Q = queue.Queue(maxsize=4)
def producer():
    while True: Q.put(batch(rng))
for _ in range(2): threading.Thread(target=producer, daemon=True).start()
t0 = time.time()
for it in range(start + 1, A.steps + 1):
    u, s, ut, mk = (t.to(dev) for t in Q.get())
    y, fs = m.features(u, s); o = u + m.gain * s * y
    loss = lossf(o, ut, s, mk)
    if T is not None:
        with torch.no_grad(): ty, tf = T.features(u, s); to = u + T.gain * s * ty
        loss = loss + A.kd * lossf(o, to, s, torch.ones_like(mk))
        loss = loss + A.feat * sum(F.l1_loss(ad(f), g) for ad, f, g in zip(adapt, fs, tf))
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0)
    if it <= 1000:
        for g in opt.param_groups: g['lr'] = A.lr * it / 1000
    opt.step()
    if it > 1000: sch.step()
    if it % 500 == 0 or it == 1:
        m.eval()
        with torch.no_grad(): vl = float(np.mean([float(((m(a, b) - c).abs() / b[:, :1, :1, :1]).mean()) for a, b, c, _ in VS]))
        m.train()
        if vl < best: best = vl; dn3model.save(m, A.out)
        print('it %d loss %.4f val %.4f best %.4f %.2f it/s' % (it, loss.item(), vl, best, (it - start) / (time.time() - t0)), flush=True)
        torch.save(dict(model=m.state_dict(), adapt=adapt.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it, best=best), ST + '.tmp'); os.replace(ST + '.tmp', ST)
