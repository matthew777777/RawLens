# SPDX-License-Identifier: Apache-2.0
"""KernelNet retrain = ss.py held-out loss + structure regularisers from the burst-averaged reference (kcompare.reference):
  flat px: log(anisotropy)^2 (no invented structure where the whole burst says flat)
  edge px: rotated-covariance correlation^2 in the reference edge frame (kernel axes must follow the edge; does not force
           elongation, the held-out loss decides how much).
usage: ss2.py DATA_DIR OUT [--steps N] [--lf 0.05] [--lo 0.05] [--init PT]"""
import argparse, glob, os, time
import numpy as np, torch
import kn, ss, kcompare
torch.set_grad_enabled(True)

DEV = kn.DEV
EMIN = 1.5


def struct_terms(cov, cls, tan):
    xx, xy, yy = cov[..., 0], cov[..., 1], cov[..., 2]
    l1, l2, _ = kcompare.eig2(xx, xy, yy)
    flat = cls == 0; edge = cls == 1
    lf = (0.5 * torch.log(l1 / l2)) ** 2
    c, s = torch.cos(tan), torch.sin(tan)
    off = (yy - xx) * s * c + xy * (c * c - s * s)                  # covariance off-diagonal in the (tangent, normal) frame
    lo = off * off / (xx * yy).clamp_min(1e-8)
    le = torch.relu(0.5 * torch.log(torch.tensor(EMIN ** 2)) - 0.5 * torch.log(l1 / l2)) ** 2   # edges: at least EMIN elongation
    z = cov.sum() * 0
    return (lf[flat].mean() if flat.any() else z), (lo[edge].mean() if edge.any() else z), (le[edge].mean() if edge.any() else z)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--init', default=os.path.expanduser('~/RawLens-prior/kernelnet/ss/kernelnet_ss.pt'))
    ap.add_argument('--test', nargs='+', default=['IMG_20260919_184641', 'IMG_20210228_133623', 'Samsung'])
    ap.add_argument('--crop', type=int, default=256); ap.add_argument('--lf', type=float, default=0.05); ap.add_argument('--lo', type=float, default=0.05); ap.add_argument('--le', type=float, default=0.0); ap.add_argument('--s0', type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/results.txt', 'a')
    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
    say(vars(a))
    dirs = sorted(d for d in glob.glob(f'{a.data}/*') if os.path.exists(f'{d}/meta.txt') and os.path.exists(f'{d}/wronski_cov.f32'))
    data = []
    for d in dirs:
        s = ss.load(d)
        if not torch.isfinite(s['cov']).all(): s['cov'] = torch.nan_to_num(s['cov'], nan=0.41)
        with torch.no_grad(): ref = kcompare.reference(s)
        s['cls'], s['tan'] = ref['cls'], ref['tangent']; data.append(s)
    test = [s for s in data if any(t in s['name'] for t in a.test)]; train = [s for s in data if s not in test]
    say(f'{len(train)} train / {len(test)} test')
    net = kn.load_widened(a.init, s0=a.s0).to(DEV)
    def net_cov(c, model):
        g = kn.half_grey(c['cfa'][0]); an, bn = c['noise']; sc = g.mean().clamp_min(1e-3)
        cv = model(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(an * g.clamp_min(0) + bn) / torch.sqrt(sc) * 10, c['K'], 1)
        return kcompare.to_half(cv, g.shape)
    def evaluate(model):
        rows = []
        with torch.no_grad():
            for s in test:
                L = []; fl = []; h = s['n'] // 2
                for y0 in (0, h):
                    for x0 in (0, h):
                        c = ss.crop(s, y0, x0, h); cv = net_cov(c, model)
                        for j in range(1, s['K']):
                            l, _ = ss.held_out_loss(c, cv, j); L.append(float(l)); fl.append(ss.noise_floor(c, j))
                rows.append((s['name'], (np.mean(L) - np.mean(fl)) / np.mean(fl)))
        return rows
    base = kn.load_widened(a.init, s0=a.s0).to(DEV).eval()
    rng = np.random.default_rng(1)
    opt = torch.optim.Adam(net.parameters(), lr=2e-4); t0 = time.time(); run = np.zeros(4)
    for step in range(a.steps):
        s = train[int(rng.integers(len(train)))]
        y0, x0 = (int(rng.integers(0, (s['n'] - a.crop) // 2 + 1)) * 2 for _ in range(2))
        c = ss.crop(s, y0, x0, a.crop); j = int(rng.integers(1, s['K']))
        cv = net_cov(c, net)
        l, wsum = ss.held_out_loss(c, cv, j)
        if wsum < 100: continue
        hy, hx, hn = y0 // 2, x0 // 2, a.crop // 2
        zf, zo, ze = struct_terms(cv, s['cls'][hy:hy + hn, hx:hx + hn].to(DEV), s['tan'][hy:hy + hn, hx:hx + hn].to(DEV))
        lm = l / max(ss.noise_floor(c, j), 1e-9)
        loss = lm + a.lf * zf + a.lo * zo + a.le * ze
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        run = 0.99 * run + 0.01 * np.array([float(lm), float(zf), float(zo), float(ze)])
        if step % 250 == 0 or step == a.steps - 1:
            r = run / (1 - 0.99 ** (step + 1))
            say(f'step {step} merge {r[0]:.4f} flat {r[1]:.4f} orient {r[2]:.4f} elong {r[3]:.4f} ({time.time() - t0:.0f}s)')
            torch.save(net.state_dict(), f'{a.out}/kernelnet_ss2.pt')
    net.eval()
    say('held-out merge error (MSE - floor) / floor, lower is better:')
    for (n0, e0), (_, e1) in zip(evaluate(base), evaluate(net)): say(f'{n0:44s} ss {e0:8.4f}  ss2 {e1:8.4f}')
