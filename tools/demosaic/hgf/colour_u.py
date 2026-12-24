# SPDX-License-Identifier: Apache-2.0
"""Does a network wash out small coloured detail? Share of the TRUE colour-difference detail (R-G, B-G) kept per band and
the colour error, next to AMaZE. Held-out own photos.  colour_u.py NAME=CKPT ... [--kind bayer|quad|nona|hexa] [--noise ...]"""
import argparse, os
import numpy as np, torch
from detail_u import test_set, band
from unified import demosaic_u, load_u, cfa_index, KINDS
from evaluate import amaze

p = argparse.ArgumentParser(); p.add_argument("nets", nargs="+"); p.add_argument("--kind", default="bayer"); p.add_argument("--noise", nargs="+", type=float, default=[0, 1e-4, 1e-3]); p = p.parse_args()
torch.set_grad_enabled(False); dev = "mps"; blk = KINDS[p.kind]; W = {n.split("=")[0]: load_u(n.split("=")[1], dev) for n in p.nets}
B = [(.02, .05), (.05, .1), (.1, .2), (.2, .35)]; s = lambda q: np.sqrt(np.clip(q, 0, 1)); it = test_set("real"); it = [it[i] for i in (0, 2, 14, 20, 22, 26, 34, 44, 56, 70)]
print(f"{p.kind}: true colour detail kept at .02-.05/.05-.1/.1-.2/.2-.35 c/px | colour error, share of the true detail")
for na in p.noise:
    R = {}; rng = np.random.default_rng(5)
    for f, ld in it:
        g = ld(f)[:648, :648].astype(np.float32); idx = cfa_index(*g.shape[:2], blk); c = np.take_along_axis(g, idx[..., None], 2)[..., 0]
        if na: c = (c + rng.standard_normal(c.shape) * np.sqrt(na * c + na * .01)).astype(np.float32)
        t = torch.from_numpy(c).to(dev); O = {k: demosaic_u(n, t, blk, a=na, b=na * .01).cpu().numpy() for k, n in W.items()}; b = c
        if blk > 1: bi = cfa_index(*c.shape, 1); b = np.where(bi == idx, c, np.take_along_axis(next(iter(O.values())), bi[..., None], 2)[..., 0]).astype(np.float32)
        O["AMaZE"] = amaze(os.path.expanduser("~/RawLens-prior/data/hgf/amaze"), b)
        for k, o in O.items():
            r = []
            for lo, hi in B:
                n = d = e = 0
                for ch in (0, 2):
                    x, y = [band((s(q)[..., ch] - s(q)[..., 1])[16:-16, 16:-16], lo, hi) for q in (o, g)]; n += (x * y).sum(); d += (y * y).sum(); e += ((x - y) ** 2).sum()
                r += [n / d, np.sqrt(e / d)]
            R.setdefault(k, []).append(r)
    for k, v in R.items(): m = np.mean(v, 0); print(f"noise {na:<6g} {k:10s} " + " ".join(f"{q:.2f}" for q in m[0::2]) + " | " + " ".join(f"{q:.2f}" for q in m[1::2]), flush=True)
