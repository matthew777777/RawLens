# SPDX-License-Identifier: Apache-2.0
"""Score an HGF-U checkpoint per pattern and noise level, mean sRGB/luma/chroma/hard dB.
Bayer rows also run an HGF checkpoint on the same mosaic (no denoise in HGF), and every row runs the
zero-network prior (per-colour 6x6 mean) as the floor.
  eval_u.py CKPT [--hgf weights/hgf24x8_r7.pt] [--sets oi kodak mcm real] [--noise 0 1e-3 4e-3]"""
import argparse
import numpy as np, torch
from common import test_set, metrics, NAMES
from model import load_net, demosaic
from unified import load_u, demosaic_u, cfa_index, masks, HGFU

a = argparse.ArgumentParser(); a.add_argument("ckpt"); a.add_argument("--hgf", default="weights/hgf24x8_r7.pt")
a.add_argument("--sets", nargs="+", default=["oi", "kodak", "mcm"]); a.add_argument("--noise", nargs="+", type=float, default=[0, 1e-3, 4e-3])
a.add_argument("--limit", type=int, default=0); a.add_argument("--kinds", nargs="+", default=["bayer", "quad", "nona", "hexa"]); a = a.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
net = load_u(a.ckpt, dev); hgf = load_net(a.hgf, dev) if a.hgf else None; floor = HGFU(4, 1).to(dev).collapse().eval()
for name in a.sets:
    items = test_set(name)[:a.limit or None]; gts = [l(f) for f, l in items]
    for kind, blk in [(k, b) for k, b in (("bayer", 1), ("quad", 2), ("nona", 3), ("hexa", 4)) if k in a.kinds]:
        for na in a.noise:
            r = {"u": [], "prior": [], "hgf": []}
            for i, g in enumerate(gts):
                H, W = g.shape[0] // 24 * 24, g.shape[1] // 24 * 24; g = g[:H, :W]; idx = cfa_index(H, W, blk)
                mos = (g.transpose(2, 0, 1) * masks(idx).numpy()).sum(0)
                if na: mos = mos + np.random.default_rng(i).normal(size=mos.shape).astype(np.float32) * np.sqrt(na * np.maximum(mos, 0) + na * .01)
                c = torch.from_numpy(mos.astype(np.float32)).to(dev)
                with torch.no_grad():
                    r["u"].append(metrics(demosaic_u(net, c, blk, a=na, b=na * .01).cpu().numpy(), g))
                    r["prior"].append(metrics(demosaic_u(floor, c, blk, a=na, b=na * .01).cpu().numpy(), g))
                    if hgf is not None and blk == 1: r["hgf"].append(metrics(demosaic(hgf, c).cpu().numpy(), g))
            for k, v in r.items():
                if v: print(f"{name:6s} {kind:5s} noise {na:<6g} {k:5s}", " ".join(f"{n} {x:6.2f}" for n, x in zip(NAMES[1:], np.mean(v, 0)[1:])), flush=True)
