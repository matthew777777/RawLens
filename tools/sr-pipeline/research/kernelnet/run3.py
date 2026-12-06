# SPDX-License-Identifier: Apache-2.0
"""Round 3: KernelNet at 1x AND 2x, anti-softness loss (L1 + gradient L1), scale input; init from round 2.
Baselines: app Wronski (merge_app units) and the round-2 net. Metrics per scale: PSNR, textured PSNR, sharpness ratio.
usage: run3.py OUT --train DIR... --test DIR... [--steps N] [--lam L]"""
import argparse, os, time
import numpy as np, torch
import kn

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--train', nargs='+'); ap.add_argument('--test', nargs='+')
ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--crop', type=int, default=192); ap.add_argument('--lam', type=float, default=1.0)
ap.add_argument('--init', default=os.path.expanduser('~/RawLens-prior/kernelnet/r2/kernelnet.pt')); ap.add_argument('--s0', type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
log = open(f'{a.out}/results.txt', 'a')
def say(*s):
    m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
t0 = time.time(); train = [kn.load_scene(d) for d in a.train]; test = [kn.load_scene(d) for d in a.test]
say(f'{len(train)} train / {len(test)} test, load {time.time() - t0:.0f}s, lam {a.lam}')
rng = np.random.default_rng(0)
def rcrop(s, n):
    return kn.crop(s, int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2, int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2, n)
app = dict(kd=0.33 * 0.85, kn=5.0 * 1.3, dth=0.81, dtr=1.24, kst=3.0, ksh=2.0, kmin=0.64)
names = ['kd', 'kn', 'dth', 'dtr', 'kst', 'ksh', 'kmin']
wapp = lambda c, s: kn.wronski_cov(kn.half_grey(c['cfa'][0]), *[app[k] for k in names], unit=1.0)
r2 = (kn.load_widened(a.init) if a.s0 > 1 else kn.KernelNet().to(kn.DEV)).to(kn.DEV)
if a.s0 == 1: r2.load_state_dict(torch.load(a.init, map_location=kn.DEV))
r2.eval()
net = kn.load_widened(a.init, s0=a.s0).to(kn.DEV)
fwd = lambda m, c, s: m(*kn.net_inputs(c), c['frames'], s) if (m is net or m.cin > 3) else m(*kn.net_inputs(c), c['frames'])
opt = torch.optim.Adam(net.parameters(), lr=1e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps)
t0 = time.time(); run = 0.0
for step in range(a.steps):
    s = 1 + (step % 2)
    n = a.crop if s == 1 else 128   # 2x crop = 256 output px
    c = kn.degrade(rcrop(train[int(rng.integers(len(train)))], n), rng)
    out, den = kn.merge_s(c, fwd(net, c, s), s)
    tgt = c['target'] if s == 1 else c['target2']
    l = kn.sharp_loss(out, tgt, 4 * s, a.lam)
    opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    run = 0.99 * run + 0.01 * float(l.detach())
    if step % 500 == 0 or step == a.steps - 1:
        say(f'step {step} loss {run / (1 - 0.99 ** (step + 1)):.5f} ({time.time() - t0:.0f}s)')
        torch.save(net.state_dict(), f'{a.out}/kernelnet_r3.pt')
net.eval()
kernels = [('wronski', lambda c, s: wapp(c, s)), ('net_r2', lambda c, s: fwd(r2, c, s)), ('net_r3', lambda c, s: fwd(net, c, s))]
for s in (1, 2):
    rows = {k: [] for k, _ in kernels}
    with torch.no_grad():
        for sc in test:
            erng = np.random.default_rng(902); h = sc['S'] // 2 if s == 1 else sc['S'] // 4
            cs = [kn.degrade(kn.crop(sc, y0, x0, h), erng, err=0.15, gain=g) for g in (1.0, 3.0)
                  for y0 in (0, sc['S'] // 2) for x0 in (0, sc['S'] // 2)][:: (1 if s == 1 else 2)]
            for k, fn in kernels:
                v = []
                for c in cs:
                    out, den = kn.merge_s(c, fn(c, s), s); tgt = c['target'] if s == 1 else c['target2']
                    v.append((kn.psnr(out, den, tgt, 8 * s), kn.psnr_textured(out, tgt, 8 * s), kn.sharpness_ratio(out, tgt, 8 * s)))
                rows[k].append((sc['cat'], *np.mean(v, 0)))
    say(f'== {s}x test (ISO x1 + x3): PSNR | textured PSNR | sharpness (1.00 = truth, <1 soft)')
    say(f'{"scene":14s} ' + ' '.join(f'{k:>8s}' for k, _ in kernels) + ' | ' + ' '.join(f'{k:>8s}' for k, _ in kernels) + ' | ' + ' '.join(f'{k:>8s}' for k, _ in kernels))
    for i in range(len(test)):
        say(f'{rows["net_r3"][i][0]:14s} ' + ' '.join(f'{rows[k][i][1]:8.2f}' for k, _ in kernels) + ' | ' +
            ' '.join(f'{rows[k][i][2]:8.2f}' for k, _ in kernels) + ' | ' + ' '.join(f'{rows[k][i][3]:8.3f}' for k, _ in kernels))
    say(f'{"MEAN":14s} ' + ' '.join(f'{np.mean([r[1] for r in rows[k]]):8.2f}' for k, _ in kernels) + ' | ' +
        ' '.join(f'{np.mean([r[2] for r in rows[k]]):8.2f}' for k, _ in kernels) + ' | ' + ' '.join(f'{np.mean([r[3] for r in rows[k]]):8.3f}' for k, _ in kernels))
