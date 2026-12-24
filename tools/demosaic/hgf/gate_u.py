# SPDX-License-Identifier: Apache-2.0
"""Replacement gate: HGF-U Bayer weights vs HGF (r7) and AMaZE on every set, clean and noisy, plus edge sharpness.
Per set: mean dB (lin srgb luma chroma hard), wins vs HGF, and on clean data the luma band energy kept / truth and the
band error (sqrt luma, bands in cycles/px) -- the measure behind "AMaZE keeps edges better".
  gate_u.py U.pt [--hgf weights/hgf24x8_r7.pt] [--amaze ~/RawLens-prior/data/hgf/amaze] [--sets real oi kodak mcm] [--noise 0 1e-3]"""
import argparse, os
import numpy as np, torch
from common import NAMES, metrics, test_set, mosaic
from model import demosaic, load_net
from unified import load_u, demosaic_u
from evaluate import amaze

BANDS = ((.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5))


def bands(x, g):
    """kept[b] = energy of the output's sqrt luma in band b / truth's; err[b] = rms error in band b / truth rms."""
    y = lambda v: np.sqrt(np.clip(v, 0, 1)) @ np.array([.25, .6, .15], np.float32)
    X, G = np.fft.rfft2(y(x)[16:-16, 16:-16]), np.fft.rfft2(y(g)[16:-16, 16:-16])
    fy = np.fft.fftfreq(X.shape[0])[:, None]; fx = np.fft.rfftfreq(y(g)[16:-16, 16:-16].shape[1])[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2); kept, err = [], []
    for lo, hi in BANDS:
        m = (r >= lo) & (r < hi); eg = (np.abs(G[m]) ** 2).sum() + 1e-12
        kept.append(np.sqrt((np.abs(X[m]) ** 2).sum() / eg)); err.append(np.sqrt((np.abs(X[m] - G[m]) ** 2).sum() / eg))
    return np.array(kept), np.array(err)


a = argparse.ArgumentParser(); a.add_argument("u"); a.add_argument("--hgf", default="weights/hgf24x8_r7.pt")
a.add_argument("--amaze", default=os.path.expanduser("~/RawLens-prior/data/hgf/amaze")); a.add_argument("--sets", nargs="+", default=["real", "oi", "kodak", "mcm"])
a.add_argument("--noise", nargs="+", type=float, default=[0, 1e-3]); a.add_argument("--limit", type=int, default=0); a = a.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
u = load_u(a.u, dev); h = load_net(a.hgf, dev)
for s in a.sets:
    items = test_set(s); items = items[::max(1, len(items) // a.limit)][:a.limit] if a.limit else items
    for na in a.noise:
        R = {"hgf-u": [], "hgf": [], "amaze": []}; B = {k: [] for k in R}; rng = np.random.default_rng(5)
        for f, ld in items:
            g = ld(f); g = g[:g.shape[0] // 2 * 2, :g.shape[1] // 2 * 2]; c = mosaic(g)
            if na: c = (c + rng.standard_normal(c.shape) * np.sqrt(na * np.maximum(c, 0) + na * .01)).astype(np.float32)
            ct = torch.from_numpy(c).to(dev)
            with torch.no_grad():
                out = {"hgf-u": demosaic_u(u, ct, 1, a=na, b=na * .01).cpu().numpy(), "hgf": demosaic(h, ct).cpu().numpy()}
            if a.amaze and not na: out["amaze"] = amaze(a.amaze, c)
            for k, o in out.items():
                R[k].append(metrics(o, g))
                if not na: B[k].append(bands(o, g))
        base = np.array(R["hgf"])
        for k, v in R.items():
            if not v: continue
            v = np.array(v); line = " ".join(f"{n} {x:.2f}" for n, x in zip(NAMES, v.mean(0)))
            if k != "hgf": line += " | vs hgf " + " ".join(f"{x:+.2f}" for x in (v - base).mean(0)) + f" | srgb wins {(v[:, 1] > base[:, 1]).sum()}/{len(v)}"
            if B[k]:
                kb = np.array(B[k]); line += " | kept " + "/".join(f"{x:.2f}" for x in kb[:, 0].mean(0)) + " err " + "/".join(f"{x:.3f}" for x in kb[:, 1].mean(0))
            print(f"{s:5s} noise {na:<6g} {k:6s} {line}", flush=True)
