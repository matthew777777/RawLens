# SPDX-License-Identifier: Apache-2.0
"""B7 (M1.9, time-boxed): order-1 local-linear gather (mfsrv2/gather1.py) against the order-0 merge, same inputs.

Honest-synthetic bursts of bench/honest_baseline.py (cached), seed 41. Modes: mfsrv2 defaults (order 0), order 1 with
slope ridge kappa 0.1 and 0.02. Scores as honest_baseline.scores (PSNR, detail SNR, flat noise ratio, fringe).

  python bench/order1_b7.py [--classes ...] [--noise ...] [--scales 1,2]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bench import honest_baseline as HB  # noqa: E402
from mfsrv2 import noise, pipeline  # noqa: E402

MODES = {"order0": {}, "order1_k0.1": {"gather_order": 1, "kappa": 0.1}, "order1_k0.02": {"gather_order": 1, "kappa": 0.02}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", default=",".join(HB.CLASSES))
    ap.add_argument("--noise", default="day,night")
    ap.add_argument("--scales", default="1,2")
    a = ap.parse_args()
    for cls in a.classes.split(","):
        for nz in a.noise.split(","):
            for s in map(int, a.scales.split(",")):
                b = HB.burst(cls, nz, s, 41)
                J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
                M = [(r > 0) & (r < 1023) for r in b["raw"]]
                model = pipeline.estimate_noise(J, M, noise.quantisation_floor(1023, 64))
                gt = b["gt"].astype(np.float64)
                one, _ = pipeline.merge_burst(J[:1], model, s=s, rc_rule=False)
                parts = []
                for name, kw in MODES.items():
                    o, info = pipeline.merge_burst(J, model, s=s, **kw)
                    r = HB.scores(o, gt, one, s)
                    parts.append(f"{name} {r['psnr']:.2f} dB det {r['detail']:.2f} flat {r['flat']:.3f} fr {r['fringe']:.1f}"
                                 + (f" ({info['order1_share']:.0%})" if "order1_share" in info else ""))
                print(f"{cls:10s} {nz:5s} {s}x | " + " | ".join(parts), flush=True)


if __name__ == "__main__":
    main()
