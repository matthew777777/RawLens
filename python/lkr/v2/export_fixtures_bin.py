# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Flatten fixtures/*.npz to raw files for the Vulkan check (tools/merge/lkr-v2/host/v2_adjoint_check.cpp).

Per fixture NAME: NAME.meta (one line: h w s K cfa_block dx dy LB has_field nby nbx) and NAME.f64 with
float64 arrays in this order: p(K*6) field(K*nby*nbx*2 or 0) z(3*H*W) r(K*h*w) fwd(K*h*w)
adj(3*H*W) valid(K*h*w) jac(K*h*w*6) coverage(3*H*W).
Run: python -I export_fixtures_bin.py OUTDIR  (reads fixtures/ next to this file)."""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
out = sys.argv[1]
os.makedirs(out, exist_ok=True)
for fn in sorted(glob.glob(os.path.join(HERE, 'fixtures', '*.npz'))):
    d = np.load(fn)
    name = os.path.basename(fn)[:-4]
    fl = d['field']
    has = int(fl.size > 0)
    nby, nbx = (fl.shape[1], fl.shape[2]) if has else (0, 0)
    meta = [int(d[k]) for k in ('h', 'w', 's', 'K', 'cfa_block', 'dx', 'dy', 'LB')] + [has, nby, nbx]
    with open(os.path.join(out, name + '.meta'), 'w') as f:
        f.write(' '.join(map(str, meta)) + '\n')
    arrs = [d['p'], fl, d['z'], d['r'], d['fwd'], d['adj'], d['valid'], d['jac'], d['coverage']]
    with open(os.path.join(out, name + '.f64'), 'wb') as f:
        for a in arrs:
            f.write(np.ascontiguousarray(a, dtype='<f8').tobytes())
    print(name, meta)
