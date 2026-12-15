# SPDX-License-Identifier: Apache-2.0
"""Cross-evaluate KernelNet candidates on every held-out distribution used by
run1..run4 (oi10k.py), plus the shipped q net and Wronski. Inference only.

usage: cross_eval.py OUT_TXT [--eval-images 16]
Candidates (all cin=4, s0=2): run1, run2_zurich, run3_wb_emp, run4_mix under
~/RawLens-prior/kernelnet/oi10k/*/kernelnet_oi.pt with --cand NAME=PATH overrides.
"""
import argparse, glob, os

import numpy as np
import torch

import kn
import oi10k

BASE = os.path.expanduser('~/RawLens-prior/kernelnet/oi10k')
DEFAULT_CANDS = {
    'run1': f'{BASE}/run1/kernelnet_oi.pt',
    'run2_zurich': f'{BASE}/run2_zurich/kernelnet_oi.pt',
    'run3_wb_emp': f'{BASE}/run3_wb_emp/kernelnet_oi.pt',
    'run4_mix': f'{BASE}/run4_mix/kernelnet_oi.pt',
    'shipped': os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'),
}
OI_DATA = os.path.expanduser('~/RawLens-prior/openimages10k')
OI_LIST = os.path.expanduser('~/Downloads/image_list.txt')
ZURICH_TILES = f'{BASE}/zurich_tiles'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--eval-images', type=int, default=16)
    ap.add_argument('--cand', action='append', default=[], help='NAME=PATH (repeatable, replaces defaults by name)')
    a = ap.parse_args()
    cands = dict(DEFAULT_CANDS)
    for kv in a.cand:
        k, v = kv.split('=', 1); cands[k] = v
    logf = open(a.out, 'a')

    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); logf.write(m + '\n'); logf.flush()

    nets = {}
    for name, path in cands.items():
        if not os.path.exists(path):
            say(f'skip {name}: missing {path}'); continue
        m = kn.load_widened(path, cin=4, s0=2).to(oi10k.DEV).eval()
        nets[name] = (lambda net: lambda c, s: net(*kn.net_inputs(c), c['frames'], s))(m)
    nets['wronski'] = lambda c, s: kn.wronski_cov(kn.half_grey(c['cfa'][0]),
                                                  *[oi10k.APP[k] for k in oi10k.NAMES], unit=1.0)
    say('candidates: ' + ', '.join(nets))

    ids = [l.strip().split('/')[-1] for l in open(OI_LIST) if l.strip()]
    oi_paths = [p for p in (os.path.join(OI_DATA, f'{i}.jpg') for i in ids) if os.path.exists(p)]
    from concurrent import futures
    with futures.ThreadPoolExecutor(max_workers=8) as ex:
        ok = list(ex.map(lambda p: oi10k.eligible(p, 256), oi_paths))
    oi_paths = [p for p, k in zip(oi_paths, ok) if k]
    oi_test = oi_paths[49::50][:a.eval_images]

    zpaths = sorted(glob.glob(os.path.join(ZURICH_TILES, '**', '*.jpg'), recursive=True))
    _, z_test, _, _ = oi10k.zurich_split(zpaths, a.eval_images)

    dists = [
        ('OI plain (run1 protocol)', oi_test, False, False, False),
        ('OI +WB +empirical (run3/run4 protocol)', oi_test, False, True, True),
        ('Zurich empirical-noise', z_test, True, True, True),
        ('Zurich paper noise (run2 protocol)', z_test, True, True, False),
    ]
    for label, files, zurich, wb, emp in dists:
        say(f'==== {label} ({len(files)} imgs) ====')
        oi10k.evaluate(nets, files, 192, 128, say, zurich, wb, emp)
    say('done')


if __name__ == '__main__':
    main()
