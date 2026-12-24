# SPDX-License-Identifier: Apache-2.0
"""Table-1 parity (Wronski'19 section 6.1, ledger P1-P6): PSNR/SSIM of the composed draft on Kodak 24 + McMaster 18.

  python bench/table1_parity.py [--modes pure-fft,mfsrv2] [--seeds 1] [--out bench/out/table1.csv]

Modes: pure-fft / pure-quad = IPOL defaults with that alignment grey; mfsrv2 = our defaults. Suffixes, any
number, e.g. pure-fft+mask+dual:
  true      exact flow instead of registration (what is lost without any alignment error)
  lin       protocol variant: mosaic and merge in linear light, score after sRGB encoding
  mask / dual / gain / perch / rmax / fir   switch one MFSRv2 choice on (D29 / D35 / D34 / D24 / D40 / D28)
  nor       robustness and the Rc rule off
  linear / units / iso   kernel law Eq.14 / the paper's raw-grey D_th, D_tr / no stretch or shrink
  q8 / sd005   assumed noise std: 8-bit quantisation / 0.005 (P4: the protocol itself has no noise)
The registered headline is the plain mode at border 0 (ledger P5); everything else is diagnosis.
"""
import argparse
import csv
import os
import sys
import time
from dataclasses import replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from gen import table1  # noqa: E402
from mfsrv2 import align, cfa, metrics, noise, pipeline  # noqa: E402

PAPER = {"kodak": (42.86, 0.996), "mcmaster": (41.26, 0.993)}
FLOOR = (1e-6, 1e-7)         # P4: the protocol has no noise; a tiny model keeps the SNR clipped at 30


FLAGS = {"mask": {"edge": "mask"}, "dual": {"dual": True}, "gain": {"exposure": True}, "perch": {"per_channel": True},
         "rmax": {"rmax_scaled": True}, "fir": {"grey": "fir"}, "nor": {"robustness": False, "rc_rule": False}, "linear": {"law": "linear"}, "units": {"paper_units": True},
         "iso": {"k": {"k_stretch": 1.0, "k_shrink": 1.0}}}
FLOORS = {"q8": (1e-6, 1 / (12 * 255 ** 2)), "sd005": (1e-6, 0.005 ** 2)}      # P4 sensitivity


def options(mode):
    mc = {"L": 100, "trials": 1000}
    base, *extra = mode.split("+")
    if base == "mfsrv2":
        o = pipeline.Options(mc=mc)
    elif base.startswith("pure-"):
        o = replace(pipeline.pure(grey=base[5:]), mc=mc)
    else:
        raise ValueError(f"unknown mode {mode!r}")
    for e in extra:
        if e not in ("true", "lin") and e not in FLOORS:
            o = replace(o, **FLAGS[e])
    return o


def to_linear(v):
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)


def to_srgb(v):
    v = np.clip(v, 0.0, 1.0)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)


def true_flows(b, h, w, T=16):
    shape = (-(-h // T), -(-w // T), 2)
    return [align.TileFlow(np.broadcast_to(np.asarray(v, float), shape).copy(), T, 1, None, [], None)
            for v in b["flows"][1:]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="pure-fft,mfsrv2,mfsrv2+true")
    ap.add_argument("--ref-random", action="store_true", help="P2 variant: the reference frame is shifted too")
    ap.add_argument("--resample", default="nn", choices=("nn", "bilinear"), help="P3: bilinear is not the paper's protocol")
    ap.add_argument("--every", type=int, default=1, help="use every k-th image (ablations)")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "table1.csv"))
    a = ap.parse_args()
    tot = {}
    with open(a.out, "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["dataset", "image", "seed", "mode", "psnr_b0", "psnr_b8", "psnr_b16", "ssim", "mean_r", "fallback", "seconds"])
        for ds in ("kodak", "mcmaster"):
            for i, f in enumerate(table1.dataset(ds)):
                if i % a.every:
                    continue
                gt = table1.load_rgb(f[0])
                h, w = gt.shape[0] // 2 * 2, gt.shape[1] // 2 * 2
                for seed in map(int, a.seeds.split(",")):
                    b = table1.make_burst(gt, seed, i, a.resample)
                    target = gt
                    if a.ref_random:                      # shifted scene as reference: score against that scene
                        t0 = np.random.default_rng([seed, i, 99]).normal(0, table1.SIGMA_PX, 2)
                        target, v0 = table1.shift_nn(gt, t0)
                        b["frames"][0] = cfa.mosaic(target, "RGGB")
                        b["flows"] = b["flows"] - v0
                    for mode in a.modes.split(","):
                        t0 = time.time()
                        extra = mode.split("+")[1:]
                        fl = true_flows(b, h, w) if "true" in extra else None
                        J = [x[:h, :w] for x in b["frames"]]
                        fa, fb = next((FLOORS[e] for e in extra if e in FLOORS), FLOOR)
                        model = noise.NoiseModel([fa] * 3, [fb] * 3, floor=min(fb, 1e-7))
                        out, info = pipeline.merge_burst([to_linear(x) for x in J] if "lin" in extra else J, model,
                                                         options(mode), flows=fl)
                        out = to_srgb(out) if "lin" in extra else out
                        q = [metrics.psnr(out, target[:h, :w], border=k) for k in (0, 8, 16)]
                        s = metrics.ssim(out, target[:h, :w])
                        tot.setdefault((ds, mode), []).append(q + [s])
                        wr.writerow([ds, i, seed, mode] + [round(v, 4) for v in q] + [round(s, 5), round(float(np.mean(info["r_mean"])), 4),
                                    round(float(info["fallback"].mean()), 4), round(time.time() - t0, 1)])
                        fh.flush()
                        print(f"{ds} {i} s{seed} {mode}: {q[0]:.2f} / {q[1]:.2f} / {q[2]:.2f} dB, SSIM {s:.4f}", flush=True)
    for (ds, mode), v in tot.items():
        m = np.mean(v, 0)
        print(f"MEAN {ds:9} {mode:15} n={len(v):3} PSNR {m[0]:.2f} (border 8: {m[1]:.2f}, 16: {m[2]:.2f}) SSIM {m[3]:.4f} "
              f"| paper {PAPER[ds][0]} {PAPER[ds][1]} | diff {m[0] - PAPER[ds][0]:+.2f} dB")


if __name__ == "__main__":
    main()
