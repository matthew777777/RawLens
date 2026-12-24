# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Export a lite-protocol checkpoint for tools/merge/lkr-v2: one JSON header + one fp32 blob.

  python export_lite_v2.py runs/s2_a/last.pt out/lkrv2_s2

writes out/lkrv2_s2.json (schedule, per-token mu/eta/alpha/gamma, layer table with blob offsets)
and out/lkrv2_s2.f32 (conv weights, OIHW, little-endian fp32, in layer-table order).
The tail conv is part of the table; alpha is applied by the graph's pull node, not folded into it,
so the same weights serve every P token.
"""
import json
import os
import sys

import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]
from lite_model import LiteV2


def main():
    ck, out = sys.argv[1], sys.argv[2]
    run = os.path.dirname(ck)
    meta = json.load(open(os.path.join(run, 'meta.json')))
    m = LiteV2(meta['schedule'], meta['width'], meta['levels'], censor=meta.get('censor', False), lk_robust=float(meta.get('lk_robust', 0.0)), lowlock=int(meta.get('lowlock', 0)), rej=int(meta.get('rej', 0)), widths=[int(c) for c in meta['widths'].split(',')] if meta.get('widths') else None,
               field_ridge=float(meta.get('field_ridge', 0.1)), field_max=float(meta.get('field_max', 1.0)))
    m.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    layers, blobs, off = [], [], 0
    for name, p in m.prior.named_parameters():
        a = p.detach().float().contiguous().numpy()
        layers.append(dict(name=name, shape=list(a.shape), offset=off, count=int(a.size)))
        blobs.append(a.ravel())
        off += a.size
    rej_off = None
    if m.rej is not None:   # P3b: fp32 after the prior (a.w, a.b, b.w, b.b, c.w, c.b), read by v2_reja / v2_rejb
        rej_off = off
        for p in (m.rej.a.weight, m.rej.a.bias, m.rej.b.weight, m.rej.b.bias, m.rej.c.weight, m.rej.c.bias):
            a = p.detach().float().contiguous().numpy(); blobs.append(a.ravel()); off += a.size
    hdr = dict(format='lkrv2-lite-1', protocol=meta.get('protocol', 'lite'), s=meta['s'],
               schedule=meta['schedule'], width=meta['width'], levels=meta['levels'],
               mu=m.log_mu.exp().tolist(), eta=m.log_eta.exp().tolist(),
               alpha=torch.sigmoid(m.logit_alpha).tolist(), gamma=m.log_gamma.exp().tolist(),
               robust_k=m.robust_k, prior_inputs=['z/m (3)', 'gamma*sigma(z)/m', 'coverage*s^2/K'],
               layers=layers, floats=int(off))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(hdr, open(out + '.json', 'w'), indent=1)
    np.concatenate(blobs).astype('<f4').tofile(out + '.f32')
    with open(out + '.txt', 'w') as f:      # the same header for tools/merge/lkr-v2 (no JSON parser there)
        f.write(f"schedule {meta['schedule']}\ns {meta['s']} levels {meta['levels']} width {meta['width']} robust_k {m.robust_k}\n")
        for k in ('mu', 'eta', 'alpha', 'gamma'):
            f.write(f"{k} {len(hdr[k])} " + ' '.join(f'{v:.9g}' for v in hdr[k]) + '\n')
        f.write(f'layers {len(layers)}\n')
        for l in layers:
            f.write(f"prior.{l['name']} {len(l['shape'])} {' '.join(map(str, l['shape']))} {l['offset']} {l['count']}\n")
        f.write(f"seed {meta.get('seed', 'bilinear')}\n")
        f.write(f"wlevel {meta.get('wlevel', 'tile')}\n")
        f.write(f"censor {int(bool(meta.get('censor', False)))}\n")
        f.write(f"hdr {int(float(meta.get('hdr', 0)) > 0)}\n")
        f.write(f"lk {m.lk_levels} {m.lk_iters} {m.lk_robust}\n")
        if 'B' in meta['schedule']:
            f.write(f"field {m.field_ridge:.9g} {m.field_max:.9g}\n")
        f.write(f"lowlock {m.lowlock}\n")
        if rej_off is not None:
            f.write(f"rej {m.rej.c.weight.shape[1]} {rej_off}\n")
    print(out, off, 'floats', meta['schedule'])


if __name__ == '__main__':
    main()
