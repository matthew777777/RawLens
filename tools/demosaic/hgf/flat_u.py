# SPDX-License-Identifier: Apache-2.0
"""Fixed grid left on smooth colours: flat_u.py CKPT:BLOCK ... (peak to peak and rms of the clean flat answer, % of the level)."""
import sys, numpy as np, torch
from unified import load_u, demosaic_u, cfa_index
torch.set_grad_enabled(False); torch.set_num_threads(4)
N = 192; rng = np.random.default_rng(5); c = np.exp(rng.uniform(np.log(.05), 0, (24, 3))); c = c / c.max(1, keepdims=True) * .5
C = [(.5, .3, .1), (.4, .4, .4), (.2, .4, .3), (.3, .5, .8), (.15, .3, .1)] + [tuple(v) for v in c]
for arg in sys.argv[1:]:
    f, b = arg.rsplit(":", 1); b = int(b); net = load_u(f); r = []
    for v in C:
        v = np.array(v, np.float32); m = np.take_along_axis(np.broadcast_to(v, (N, N, 3)), cfa_index(N, N, b)[..., None], 2)[..., 0].copy()
        e = ((demosaic_u(net, torch.from_numpy(m), b).numpy() - v) / v.max() * 100)[48:-48, 48:-48]
        r.append((np.ptp(e, (0, 1)).max(), e.std((0, 1)).max(), np.abs(e.mean((0, 1))).max()))
    r = np.array(r); print(f"{f.split('/')[-1]:20} ordinary p-p {r[:5, 0].max():.2f} rms {r[:5, 1].max():.2f} | random colours p-p median {np.median(r[5:, 0]):.2f} max {r[5:, 0].max():.2f} rms max {r[5:, 1].max():.2f} offset max {r[:, 2].max():.2f}", flush=True)
