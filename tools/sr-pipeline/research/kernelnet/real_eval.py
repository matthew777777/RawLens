# SPDX-License-Identifier: Apache-2.0
"""Real-burst held-out scoring of KernelNet candidates (ss2.evaluate protocol):
merge without frame j, predict j's raw samples; metric (MSE - noise floor)/floor,
lower is better. Inference only, on the ss2 test scenes of ~/RawLens-prior/kernelnet/real.

usage: real_eval.py OUT_TXT [--data DIR] [--cand NAME=PATH ...]
"""
import argparse, glob, os

import numpy as np
import torch

import kn, ss, kcompare

DEV = kn.DEV
BASE = os.path.expanduser('~/RawLens-prior/kernelnet/oi10k')
DEFAULT_CANDS = {
    'run1': f'{BASE}/run1/kernelnet_oi.pt',
    'run2_zurich': f'{BASE}/run2_zurich/kernelnet_oi.pt',
    'run3_wb_emp': f'{BASE}/run3_wb_emp/kernelnet_oi.pt',
    'run4_mix': f'{BASE}/run4_mix/kernelnet_oi.pt',
    'shipped': os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'),
}
TEST_NAMES = ['IMG_20260919_184641', 'IMG_20210228_133623', 'Samsung']


def net_cov(c, model):
    g = kn.half_grey(c['cfa'][0]); an, bn = c['noise']; sc = g.mean().clamp_min(1e-3)
    cv = model(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(an * g.clamp_min(0) + bn) / torch.sqrt(sc) * 10, c['K'], 1)
    return kcompare.to_half(cv, g.shape)


def evaluate(fn, test):
    rows = []
    with torch.no_grad():
        for s in test:
            L, fl = [], []
            h = s['n'] // 2
            for y0 in (0, h):
                for x0 in (0, h):
                    c = ss.crop(s, y0, x0, h); cv = fn(c)
                    for j in range(1, s['K']):
                        l, _ = ss.held_out_loss(c, cv, j); L.append(float(l)); fl.append(ss.noise_floor(c, j))
            rows.append((s['name'], (np.mean(L) - np.mean(fl)) / np.mean(fl)))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--data', default=os.path.expanduser('~/RawLens-prior/kernelnet/real'))
    ap.add_argument('--cand', action='append', default=[])
    a = ap.parse_args()
    cands = dict(DEFAULT_CANDS)
    for kv in a.cand:
        k, v = kv.split('=', 1); cands[k] = v
    logf = open(a.out, 'a')

    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); logf.write(m + '\n'); logf.flush()

    dirs = sorted(d for d in glob.glob(f'{a.data}/*')
                  if os.path.exists(f'{d}/meta.txt') and os.path.exists(f'{d}/wronski_cov.f32'))
    data = []
    for d in dirs:
        s = ss.load(d)
        if not torch.isfinite(s['cov']).all():
            s['cov'] = torch.nan_to_num(s['cov'], nan=0.41)
        data.append(s)
    test = [s for s in data if any(t in s['name'] for t in TEST_NAMES)]
    say(f'{len(data)} scenes, {len(test)} test: {[s["name"] for s in test]}')

    fns = {'wronski': lambda c: c['cov']}
    for name, path in cands.items():
        if not os.path.exists(path):
            say(f'skip {name}: missing {path}'); continue
        m = kn.load_widened(path, cin=4, s0=2).to(DEV).eval()
        fns[name] = (lambda net: lambda c: net_cov(c, net))(m)
    results = {name: evaluate(fn, test) for name, fn in fns.items()}
    say('held-out merge error (MSE-floor)/floor per scene, lower is better:')
    say(f"{'scene':44s} " + ' '.join(f'{n:>12s}' for n in fns))
    for i, (scene, _) in enumerate(results['wronski']):
        say(f'{scene:44s} ' + ' '.join(f'{results[n][i][1]:12.4f}' for n in fns))
    say(f"{'MEAN':44s} " + ' '.join(f"{np.mean([r[i][1] for i in range(len(test))]):12.4f}" for r in [results[n] for n in fns]))
    say('done')


if __name__ == '__main__':
    main()
