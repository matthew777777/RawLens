# SPDX-License-Identifier: Apache-2.0
"""Round 2: more scenes, ISO x1..x4 noise boost, varied alignment error; baselines app / tuned / SNR-adaptive Wronski.
usage: run2.py OUT --train DIR... --test DIR... [--steps N]"""
import argparse, glob, os, time
import numpy as np, torch
from scipy.optimize import minimize
import kn

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--train', nargs='+'); ap.add_argument('--test', nargs='+')
ap.add_argument('--steps', type=int, default=8000); ap.add_argument('--crop', type=int, default=256); ap.add_argument('--fev', type=int, default=150)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
log = open(f'{a.out}/results.txt', 'a')
def say(*s):
    m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
t0 = time.time()
train = [kn.load_scene(d) for d in a.train]; test = [kn.load_scene(d) for d in a.test]
say(f'{len(train)} train / {len(test)} test, load {time.time() - t0:.0f}s')
rng = np.random.default_rng(0)
def rcrop(s, n):
    return kn.crop(s, int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2, int(rng.integers(0, (s['S'] - n) // 2 + 1)) * 2, n)

names = ['kd', 'kn', 'dth', 'dtr', 'kst', 'ksh', 'kmin']
app = dict(kd=0.33 * 0.85, kn=5.0 * 1.3, dth=0.81, dtr=1.24, kst=3.0, ksh=2.0, kmin=0.64)
def wcov(c, p, adapt=None, unit=2.0):
    p = list(p)
    if adapt is not None:   # width follows the burst's relative noise: kd, kmin x (snr/0.01)^ad0, kn x (snr/0.01)^ad1
        r = max(kn.burst_snr(c), 1e-4) / 0.01
        p[0] *= r ** adapt[0]; p[6] *= r ** adapt[0]; p[1] *= r ** adapt[1]
    return kn.wronski_cov(kn.half_grey(c['cfa'][0]), *p, unit=unit)
tune = [kn.degrade(rcrop(s, a.crop), rng) for s in train[::max(1, len(train) // 24)]]
def L(fn):
    with torch.no_grad():
        return float(np.mean([float(kn.loss_fn(*kn.merge(c, fn(c)), c['target'])[0]) for c in tune]))
x0 = np.log([app[k] for k in names]) + np.log([0.5, 1, 1, 1, 1, 1, 0.5])   # app widths in unit 2 (kd, kmin)
say(f'tune crops {len(tune)}; app loss {L(lambda c: wcov(c, [app[k] for k in names], unit=1.0)):.5f}')
t0 = time.time()
r1 = minimize(lambda x: L(lambda c: wcov(c, np.exp(x))), x0, method='Nelder-Mead', options=dict(maxfev=a.fev))
wt = np.exp(r1.x); say(f'tuned {np.round(wt, 4).tolist()} loss {r1.fun:.5f} ({time.time() - t0:.0f}s)')
t0 = time.time()
r2 = minimize(lambda x: L(lambda c: wcov(c, np.exp(x[:7]), x[7:])), np.concatenate([x0, [0.5, 0.5]]), method='Nelder-Mead',
              options=dict(maxfev=int(a.fev * 1.5)))
wa, ad = np.exp(r2.x[:7]), r2.x[7:]; say(f'adaptive {np.round(wa, 4).tolist()} exps {np.round(ad, 3).tolist()} loss {r2.fun:.5f} ({time.time() - t0:.0f}s)')

torch.manual_seed(0); net = kn.KernelNet().to(kn.DEV)
opt = torch.optim.Adam(net.parameters(), lr=2e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=a.steps)
t0 = time.time(); run = 0.0
for step in range(a.steps):
    c = kn.degrade(rcrop(train[int(rng.integers(len(train)))], a.crop), rng)
    out, den = kn.merge(c, net(*kn.net_inputs(c), c['frames']))
    l, _ = kn.loss_fn(out, den, c['target'])
    opt.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sched.step()
    run = 0.99 * run + 0.01 * float(l.detach())
    if step % 500 == 0 or step == a.steps - 1:
        say(f'step {step} loss {run / (1 - 0.99 ** (step + 1)):.5f} ({time.time() - t0:.0f}s)')
        torch.save(net.state_dict(), f'{a.out}/kernelnet.pt')

# merge_app takes the covariance in sensor px^2: the app baseline is unit 1
kernels = [('app', lambda c: wcov(c, [app[k] for k in names], unit=1.0)), ('tuned', lambda c: wcov(c, wt)),
           ('adaptive', lambda c: wcov(c, wa, ad)), ('net', lambda c: net(*kn.net_inputs(c), c['frames']))]
rows = {k: [] for k, _ in kernels}
with torch.no_grad():
    for s in test:
        for gain in (1.0, 3.0):   # each test scene at its own noise and at ISO x3
            erng = np.random.default_rng(902)
            cs = [kn.degrade(kn.crop(s, y0, x0, s['S'] // 2), erng, err=0.18, gain=gain)
                  for y0 in (0, s['S'] // 2) for x0 in (0, s['S'] // 2)]
            for k, fn in kernels:
                v = [(kn.psnr(*kn.merge(c, fn(c)), c['target']), kn.psnr_textured(kn.merge(c, fn(c))[0], c['target'])) for c in cs]
                rows[k].append((s['cat'], gain, np.mean([x[0] for x in v]), np.mean([x[1] for x in v])))
say('test PSNR 1x (all | textured), each scene at ISO x1 and x3:')
say(f'{"scene":18s} ' + ' '.join(f'{k:>8s}' for k, _ in kernels) + ' | ' + ' '.join(f'{k:>8s}' for k, _ in kernels))
for i in range(len(rows['net'])):
    cat, g = rows['net'][i][:2]
    say(f'{cat + " x" + str(int(g)):18s} ' + ' '.join(f'{rows[k][i][2]:8.2f}' for k, _ in kernels) + ' | ' + ' '.join(f'{rows[k][i][3]:8.2f}' for k, _ in kernels))
for g in (1.0, 3.0):
    say(f'{"MEAN x" + str(int(g)):18s} ' + ' '.join(f'{np.mean([r[2] for r in rows[k] if r[1] == g]):8.2f}' for k, _ in kernels) + ' | ' +
        ' '.join(f'{np.mean([r[3] for r in rows[k] if r[1] == g]):8.2f}' for k, _ in kernels))
np.savez(f'{a.out}/wronski.npz', tuned=wt, adaptive=wa, exps=ad)
