# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Train the dn3 network (dn3model.py) on REAL pairs only: HDR+ bursts (make_hdrp_pairs.py) and optionally more
burst-pair files. No synthetic scenes: dn3 trained mostly on synthesis lost to the classic denoiser on real photos.
  train_hdrp.py OUT.pt --pairs-dir DIR [--extra pairs.npz ...] [--val pairs_eval.npz ...] [--arch student|teacher]
Augmentation, all keeping real sensor noise in the input:
  * flips / transpose (transpose swaps Gr and Gb, as the CFA does)
  * exposure scale g: n, t *= g with a *= g, b *= g^2 (exact for Poisson-Gaussian)
  * noise boost k: n += sqrt((k - 1) (a t + b)) N(0, 1), the network is told k a, k b: covers darker scenes
Validation on real held-out pairs only: every --val-every th HDR+ burst + the --val files (e.g. the user's phone),
masked; the best checkpoint is picked on them. Metric: masked mean |error| in noise sigmas and display PSNR."""
import argparse, os, glob, time, threading, queue, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import dn3model   # works under python -I

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--pairs-dir', required=True)
ap.add_argument('--extra', nargs='*', default=[]); ap.add_argument('--val', nargs='*', default=[]); ap.add_argument('--val-every', type=int, default=10)
ap.add_argument('--arch', default='student'); ap.add_argument('--teacher', default=None)
ap.add_argument('--steps', type=int, default=60000); ap.add_argument('--batch', type=int, default=16); ap.add_argument('--patch', type=int, default=128)
ap.add_argument('--lr', type=float, default=3e-4); ap.add_argument('--boost', type=float, default=8.0); ap.add_argument('--pboost', type=float, default=0.5)
ap.add_argument('--kd', type=float, default=1.0); ap.add_argument('--feat', type=float, default=0.1); ap.add_argument('--resume', action='store_true'); ap.add_argument("--every", type=int, default=1000)
A = ap.parse_args()
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'

def stack(files):
    N, C, M, AB = [], [], [], []
    for f in files:
        z = np.load(f)
        if 'noisy' not in z.files: continue
        N.append(z['noisy']); C.append(z['clean']); M.append(z['mask']); AB.append(z['ab'][:, :2].astype(np.float32))
    return (np.concatenate(N), np.concatenate(C), np.concatenate(M), np.concatenate(AB)) if N else None

bursts = sorted(glob.glob(os.path.join(os.path.expanduser(A.pairs_dir), '*.npz')))
vb = bursts[::A.val_every]; tb = [b for b in bursts if b not in vb]
PN, PC, PM, PAB = stack(tb + A.extra)
VAL = {'hdr+ held-out': stack(vb)}
for f in A.val: VAL[os.path.basename(f)] = stack([f])
print('train crops', len(PN), 'from', len(tb), 'bursts; val', {k: len(v[0]) for k, v in VAL.items()}, flush=True)

def gat(x, a, b): return (2.0 / a) * torch.sqrt(torch.clamp(a * x + 0.375 * a * a + b, min=0))
def norm(n, t, a, b):
    g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
    return (gat(n, a, b) - g0) / g1, (gat(t, a, b) - g0) / g1, (1.0 / g1)

def flipc(q, fv, fh):
    """Bayer-preserving flip (Liu et al. 2019): packed (4, p+1, p+1) -> mosaic, flip, drop one row / column so RGGB
    stays at the origin, repack to (4, p, p)."""
    P1 = q.shape[1]; c = np.empty((2 * P1, 2 * P1), np.float32)
    c[0::2, 0::2], c[0::2, 1::2], c[1::2, 0::2], c[1::2, 1::2] = q
    c = c[::-1][1:-1] if fv else c[:-2]
    c = c[:, ::-1][:, 1:-1] if fh else c[:, :-2]
    return np.stack([c[0::2, 0::2], c[0::2, 1::2], c[1::2, 0::2], c[1::2, 1::2]])

def flipm(m, fv, fh):
    """Mask to match flipc: a flipped packed pixel straddles two old ones, keep it only if both were kept."""
    m = np.minimum(m[::-1][:-1], m[::-1][1:]) if fv else m[:-1]
    return np.minimum(m[:, ::-1][:, :-1], m[:, ::-1][:, 1:]) if fh else m[:, :-1]

def real(B, p, rng):
    idx = rng.integers(0, len(PN), B); N_, T_, M_, AB_ = [], [], [], []
    for i in idx:
        y = rng.integers(0, PN.shape[2] - p); z = rng.integers(0, PN.shape[3] - p)   # p + 1: room for a flip crop
        n = PN[i, :, y:y + p + 1, z:z + p + 1].astype(np.float32); t = PC[i, :, y:y + p + 1, z:z + p + 1].astype(np.float32)
        m = PM[i, y:y + p + 1, z:z + p + 1].astype(np.float32); a, b = PAB[i]
        fv, fh = rng.random() < 0.5, rng.random() < 0.5
        n, t, m = flipc(n, fv, fh), flipc(t, fv, fh), flipm(m, fv, fh)
        if rng.random() < 0.5: n, t, m = n[[0, 2, 1, 3]].transpose(0, 2, 1), t[[0, 2, 1, 3]].transpose(0, 2, 1), m.T   # exact: Gr <-> Gb
        g = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
        n = n * g; t = t * g; a = a * g; b = b * g * g
        if rng.random() < A.pboost:
            k = float(np.exp(rng.uniform(0, np.log(A.boost))))
            n = n + np.sqrt((k - 1) * np.maximum(a * np.maximum(t, 0) + b, 0)) * rng.standard_normal(n.shape).astype(np.float32)
            a, b = a * k, b * k
        N_.append(np.ascontiguousarray(n)); T_.append(np.ascontiguousarray(t)); M_.append(np.ascontiguousarray(m)[None]); AB_.append((a, b))
    ab = np.array(AB_, np.float32)
    a = torch.from_numpy(ab[:, 0].reshape(B, 1, 1, 1)); b = torch.from_numpy(ab[:, 1].reshape(B, 1, 1, 1))
    u, ut, s = norm(torch.from_numpy(np.stack(N_)), torch.from_numpy(np.stack(T_)), a, b)
    return u, s.expand(-1, 1, p, p), ut, torch.from_numpy(np.stack(M_))

def hp(x): return x - F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3, 1)
def lossf(o, ut, s, m):
    w = 1.0 / s[:, :1, :1, :1]; ew = w * (o - ut) * m
    return ew.abs().mean() + sum(F.avg_pool2d(ew, k).abs().mean() for k in (4, 16)) + (w * (hp(o) - hp(ut)) * m).abs().mean()

def igat(u, a, b):   # unbiased-enough inverse for scoring (algebraic; the app path uses its own)
    g0 = gat(torch.zeros_like(a), a, b); g1 = gat(torch.ones_like(a), a, b) - g0
    v = (u * g1 + g0) * a / 2
    return (v * v - 0.375 * a * a - b) / a

def evaluate(m, V):
    N, C, M, AB = V; l1, ps = [], []
    for i in range(0, len(N), 8):
        n = torch.from_numpy(N[i:i + 8].astype(np.float32)).to(dev); t = torch.from_numpy(C[i:i + 8].astype(np.float32)).to(dev)
        mk = torch.from_numpy(M[i:i + 8].astype(np.float32)).to(dev)[:, None]
        a = torch.from_numpy(AB[i:i + 8, 0]).to(dev).view(-1, 1, 1, 1); b = torch.from_numpy(AB[i:i + 8, 1]).to(dev).view(-1, 1, 1, 1)
        u, ut, s = norm(n, t, a, b)
        with torch.no_grad(): o = m(u, s.expand(-1, 1, *u.shape[2:]))
        l1.append(float((((o - ut).abs() / s) * mk).sum() / (mk.sum() * 4)))
        x = igat(o, a, b)
        for j in range(len(n)):   # display PSNR as eval_cores: clean 99th pct = 1, gamma 1/2.2, masked
            w = float(torch.quantile(t[j].flatten().float()[::7], 0.99)) + 1e-6
            d = lambda v: torch.clamp(v / w, 0, 1) ** (1 / 2.2)
            e = ((d(x[j]) - d(t[j])) ** 2 * mk[j]).sum() / (mk[j].sum() * 4)
            ps.append(float(-10 * torch.log10(e + 1e-12)))
    return float(np.mean(l1)), float(np.mean(ps))

m = dn3model.DN3(**(dn3model.TEACHER if A.arch == 'teacher' else dn3model.STUDENT)).to(dev)
T = None; adapt = nn.ModuleList()
if A.teacher:
    T = dn3model.load(A.teacher, dev).eval()
    for p_ in T.parameters(): p_.requires_grad_(False)
    sc, tc = m.cfg['ch'], T.cfg['ch']
    adapt = nn.ModuleList([nn.Conv2d(sc[i], tc[i], 1) for i in (4, 3, 2, 1, 0)]).to(dev)
params = list(m.parameters()) + list(adapt.parameters())
print('params', sum(p_.numel() for p_ in m.parameters()), m.cfg, 'dev', dev, flush=True)
# identity baseline (output = noisy input): the floor every checkpoint must clear
print('val identity', {k: evaluate(lambda u, s: u, v) for k, v in VAL.items()}, flush=True)
opt = torch.optim.Adam(params, A.lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, A.steps, A.lr * 0.02)
start, best, ST = 0, 1e9, A.out + '.state'
if A.resume and os.path.exists(ST):
    S = torch.load(ST, map_location=dev, weights_only=False)
    m.load_state_dict(S['model']); adapt.load_state_dict(S['adapt']); opt.load_state_dict(S['opt']); sch.load_state_dict(S['sch']); start, best = S['it'], S['best']
    print('resumed at', start, flush=True)
rng = np.random.default_rng([2, start]); Q = queue.Queue(maxsize=4)
def producer():
    while True: Q.put(real(A.batch, A.patch, rng))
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
    if it % A.every == 0 or it == 1:
        m.eval(); r = {k: evaluate(m, v) for k, v in VAL.items()}; m.train()
        vl = float(np.mean([v[0] for v in r.values()]))
        if vl < best: best = vl; dn3model.save(m, A.out)
        print('it %d loss %.4f val %s best %.4f %.2f it/s' % (it, loss.item(), {k: (round(a, 4), round(p, 2)) for k, (a, p) in r.items()}, best,
              (it - start) / (time.time() - t0)), flush=True)
        torch.save(dict(model=m.state_dict(), adapt=adapt.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it, best=best), ST + '.tmp'); os.replace(ST + '.tmp', ST)
