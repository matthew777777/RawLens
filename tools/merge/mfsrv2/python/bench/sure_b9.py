# SPDX-License-Identifier: Apache-2.0
"""B9 (M1.9, time-boxed): SURE choice of the kernel scale per tile, against Wronski's heuristic law.

At s = 1 every output pixel sits on a reference raw sample y (one colour). With the kernel held fixed, the output's
derivative in y is the reference sample's own weight over the accumulated weight, 1 / den_c (r = 1, w(0) = 1), so

    SURE(tile) = sum (out_c - y)^2 - sigma^2(y) + 2 sigma^2(y) / den_c            (c = the colour sampled there)

is an unbiased estimate of the tile's MSE on that colour (ignoring that the kernel and robustness depend on the
data). Candidates: the heuristic k_detail times M. Scores per class and noise: PSNR of the heuristic (M = 1), of the
best single M (oracle on truth), of the per-tile SURE choice, and of the per-tile oracle choice (truth).

  python bench/sure_b9.py [--classes ...] [--noise ...]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bench import honest_baseline as HB  # noqa: E402
from mfsrv2 import metrics, noise, pipeline  # noqa: E402

MULTS = (0.6, 0.8, 1.0, 1.25, 1.6)
TILE = 32


def tile_sum(a, T=TILE):
    H, W = a.shape[:2]
    a = a[:H // T * T, :W // T * T]
    return a.reshape(H // T, T, W // T, T, *a.shape[2:]).sum((1, 3))


def compose(outs, choice, T=TILE):
    o = outs[0].copy()
    for k, x in enumerate(outs):
        m = np.kron(choice == k, np.ones((T, T), bool)).astype(bool)
        h, w = m.shape
        o[:h, :w][m] = x[:h, :w][m]
    return o


def one(cls, nz, seed=41):
    b = HB.burst(cls, nz, 1, seed)
    J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
    M = [(r > 0) & (r < 1023) for r in b["raw"]]
    model = pipeline.estimate_noise(J, M, noise.quantisation_floor(1023, 64))
    gt = b["gt"].astype(np.float64)
    base, info = pipeline.merge_burst(J, model, s=1)
    kd = noise.schedule(info["snr"])["k_detail"]
    H, W = J[0].shape
    yy, xx = np.mgrid[0:H, 0:W]
    c = (xx & 1) + (yy & 1)                                    # 0 R, 1 G, 2 B on the normalised RGGB mosaic
    y = J[0]
    a = np.asarray(model.a)[c]
    s2 = np.maximum(a * np.clip(y, 0, 1) + np.asarray(model.b)[c], 0)
    outs, sure, true = [], [], []
    for m in MULTS:
        o, inf = (base, info) if m == 1.0 else pipeline.merge_burst(J, model, s=1, k={"k_detail": kd * m})
        oc = np.take_along_axis(o, c[..., None], -1)[..., 0]
        den = np.take_along_axis(inf["den"], c[..., None], -1)[..., 0]
        sure.append(tile_sum((oc - y) ** 2 - s2 + 2 * s2 / den))
        true.append(tile_sum(((np.clip(o, 0, 1) - gt) ** 2).sum(-1)))
        outs.append(o)
    sure, true = np.stack(sure), np.stack(true)
    pick, best = sure.argmin(0), true.argmin(0)
    glob = int(true.sum((1, 2)).argmin())
    P = lambda o: metrics.psnr(o, gt, border=16)
    r = {"heuristic": P(base), "best_global": P(outs[glob]), "global_M": MULTS[glob],
         "sure_tiles": P(compose(outs, pick)), "oracle_tiles": P(compose(outs, best)),
         "agree": float((pick == best).mean()), "sure_M_mean": float(np.mean(np.array(MULTS)[pick]))}
    print(f"{cls:10s} {nz:5s} heur {r['heuristic']:.2f} | global {r['best_global']:.2f} (M {r['global_M']}) | "
          f"SURE {r['sure_tiles']:.2f} (mean M {r['sure_M_mean']:.2f}) | oracle {r['oracle_tiles']:.2f} | "
          f"agree {r['agree']:.0%}", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default=",".join(HB.CLASSES))
    ap.add_argument("--noise", default="day,dusk,night")
    a = ap.parse_args()
    for cls in a.classes.split(","):
        for nz in a.noise.split(","):
            one(cls, nz)


if __name__ == "__main__":
    main()
