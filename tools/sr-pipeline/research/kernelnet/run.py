# SPDX-License-Identifier: Apache-2.0
"""Tuned Wronski vs learned kernel net. usage: run.py SCENES_DIR OUT_DIR [--steps N]
Seed 901 scenes train, 902 test (same 18 categories). Results -> OUT_DIR/results.txt, net -> OUT_DIR/kernelnet.pt."""
import argparse, glob, os, sys, time
import numpy as np
import torch
from scipy.optimize import minimize
import kn

ap = argparse.ArgumentParser(); ap.add_argument('scenes'); ap.add_argument('out'); ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--crop', type=int, default=256); ap.add_argument('--quick', action='store_true')
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
log = open(f'{a.out}/results.txt', 'a')
def say(*s):
    m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()

dirs = sorted(glob.glob(f'{a.scenes}/*_90[12]'))
if a.quick: dirs = dirs[:4] + dirs[-4:]
t0 = time.time(); scenes = [kn.load_scene(d) for d in dirs]
train = [s for s in scenes if s['name'].endswith('_901')]; test = [s for s in scenes if s['name'].endswith('_902')]
say(f'{len(train)} train / {len(test)} test scenes, load {time.time() - t0:.0f}s, device {kn.DEV}')

rng = np.random.default_rng(0)
def rcrop(s, n):
    y0 = int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2; x0 = int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2
    return kn.crop(s, y0, x0, n)

# ---- 1. Wronski, tuned on the train scenes (fixed crops) ----
tune_crops = [kn.degrade(rcrop(s, a.crop), rng) for s in train for _ in range(1 if not a.quick else 2)]
names = ['kd', 'kn', 'dth', 'dtr', 'kst', 'ksh', 'kmin']
app = dict(kd=0.33 * 0.85, kn=5.0 * 1.3, dth=0.81, dtr=1.24, kst=3.0, ksh=2.0, kmin=0.64)   # app pre-film tuning (low clip)
def wloss(p, crops, unit=2.0):
    with torch.no_grad():
        L = 0.0
        for c in crops:
            cov = kn.wronski_cov(kn.half_grey(c['cfa'][0]), *p, unit=unit)
            out, den = kn.merge(c, cov); L += float(kn.loss_fn(out, den, c['target'])[0])
    return L / len(crops)
x0 = np.log([app[k] for k in names])
t0 = time.time()
say(f'app-default Wronski train loss {wloss(np.exp(x0), tune_crops):.5f}')
res = minimize(lambda x: wloss(np.exp(x), tune_crops), x0, method='Nelder-Mead',
               options=dict(maxfev=40 if a.quick else 100, xatol=1e-3, fatol=1e-6))
wt = np.exp(res.x)
say(f'tuned Wronski {dict(zip(names, np.round(wt, 4)))} train loss {res.fun:.5f} ({time.time() - t0:.0f}s)')

# ---- 2. net ----
torch.manual_seed(0)
net = kn.KernelNet().to(kn.DEV)
say(f'net params {sum(p.numel() for p in net.parameters())}')
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
t0 = time.time(); run = 0.0
for step in range(a.steps):
    c = kn.degrade(rcrop(train[step % len(train)], a.crop), rng)
    g, sg = kn.net_inputs(c)
    out, den = kn.merge(c, net(g, sg, c['frames']))
    L, _ = kn.loss_fn(out, den, c['target'])
    opt.zero_grad(); L.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    run = 0.98 * run + 0.02 * float(L.detach())
    if step % 200 == 0 or step == a.steps - 1:
        say(f'step {step} loss {run / (1 - 0.98 ** (step + 1)):.5f} ({time.time() - t0:.0f}s)')
torch.save(net.state_dict(), f'{a.out}/kernelnet.pt')

# ---- 3. test: full scenes in 4 quadrant crops of 320 (+ none of the train scenes) ----
def evaluate(kernel):
    rows = []; erng = np.random.default_rng(902)   # same degradations for every kernel
    with torch.no_grad():
        for s in test:
            ps = []
            for y0 in (0, s['S'] // 2):
                for x0 in (0, s['S'] // 2):
                    c = kn.degrade(kn.crop(s, y0, x0, s['S'] // 2), erng)
                    out, den = kn.merge(c, kernel(c)); ps.append((kn.psnr(out, den, c['target']), kn.psnr_textured(out, c['target'])))
            rows.append((s['cat'], float(np.mean([p[0] for p in ps])), float(np.mean([p[1] for p in ps]))))
    return rows
wapp = lambda c: kn.wronski_cov(kn.half_grey(c['cfa'][0]), *[app[k] for k in names], unit=2.0)
wtun = lambda c: kn.wronski_cov(kn.half_grey(c['cfa'][0]), *wt, unit=2.0)
knet = lambda c: net(*kn.net_inputs(c), c['frames'])
R = {k: evaluate(f) for k, f in [('wronski_app', wapp), ('wronski_tuned', wtun), ('net', knet)]}
say('test PSNR (dB, 1x, perfect alignment):')
say(f'{"category":14s} {"app":>7s} {"tuned":>7s} {"net":>7s} {"net-tuned":>9s} | textured: {"app":>7s} {"tuned":>7s} {"net":>7s} {"net-tuned":>9s}')
for i, (cat, _, _) in enumerate(R['net']):
    v = [R[k][i][1] for k in ('wronski_app', 'wronski_tuned', 'net')]; t = [R[k][i][2] for k in ('wronski_app', 'wronski_tuned', 'net')]
    say(f'{cat:14s} {v[0]:7.2f} {v[1]:7.2f} {v[2]:7.2f} {v[2] - v[1]:+9.2f} |           {t[0]:7.2f} {t[1]:7.2f} {t[2]:7.2f} {t[2] - t[1]:+9.2f}')
m = {k: np.mean([r[1] for r in R[k]]) for k in R}; mt = {k: np.mean([r[2] for r in R[k]]) for k in R}
say(f'{"MEAN":14s} {m["wronski_app"]:7.2f} {m["wronski_tuned"]:7.2f} {m["net"]:7.2f} {m["net"] - m["wronski_tuned"]:+9.2f} |           '
    f'{mt["wronski_app"]:7.2f} {mt["wronski_tuned"]:7.2f} {mt["net"]:7.2f} {mt["net"] - mt["wronski_tuned"]:+9.2f}')
