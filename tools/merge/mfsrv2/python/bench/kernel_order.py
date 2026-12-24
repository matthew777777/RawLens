# SPDX-License-Identifier: Apache-2.0
"""B7 x B9 (M1.9): merge order (0 = weighted mean, 1 = local linear fit) against the kernel scale M on k_detail.

Honest bursts of bench/honest_baseline.py (seed 41), scored like it, with few (5) and many (12) frames. "d" variants
keep the flat-area kernel k_detail * k_denoise at its original size, so only the detail kernel narrows.

  python bench/kernel_order.py [--out file.csv] [--workers 3]
"""
import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bench import honest_baseline as HB  # noqa: E402
from mfsrv2 import noise, pipeline  # noqa: E402

SCENES = [("texture", "day"), ("texture", "night"), ("photo", "day"), ("photo", "night"), ("photo2", "dusk"),
          ("star", "day"), ("edge", "day"), ("flat", "night"), ("motion", "dusk"), ("text", "night")]
VARIANTS = [(o, m, False) for o in (0, 1) for m in (1.0, 0.8, 0.6, 0.45)] + [(o, 0.6, True) for o in (0, 1)]


def job(a):
    (c, nz), s, n = a
    b = HB.burst(c, nz, s, 41)
    J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
    model = pipeline.estimate_noise(J, [(r > 0) & (r < 1023) for r in b["raw"]], noise.quantisation_floor(1023, 64))
    gt, J = b["gt"].astype(np.float64), J[:n]
    one, i1 = pipeline.merge_burst(J[:1], model, s=s, rc_rule=False)
    p = noise.schedule(i1["snr"])
    rows = []
    for o, m, keep in VARIANTS:
        k = {"k_detail": p["k_detail"] * m}
        if keep:
            k["k_denoise"] = p["k_denoise"] / m
        im, info = pipeline.merge_burst(J, model, s=s, gather_order=o, kappa=0.02, k=k)
        rows.append({"class": c, "noise": nz, "s": s, "n": n, "order": o, "M": m, "keep_flat": int(keep),
                     **{q: round(v, 4) for q, v in HB.scores(im, gt, one, s).items()}})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "kernel_order.csv"))
    a = ap.parse_args()
    jobs = [(c, s, n) for c in SCENES for s in (1, 2) for n in (5, 12)]
    bad = 0
    with open(a.out, "w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        wr = None
        for f in as_completed({ex.submit(job, j): j for j in jobs}):
            try:
                rows = f.result()
            except Exception as e:  # noqa: BLE001
                bad += 1
                print("FAILED", type(e).__name__, e, flush=True)
                continue
            wr = wr or csv.DictWriter(fh, rows[0])
            if fh.tell() == 0:
                wr.writeheader()
            wr.writerows(rows)
            fh.flush()
            print(rows[0]["class"], rows[0]["noise"], rows[0]["s"], rows[0]["n"], " ".join(f"o{r['order']}M{r['M']}{'d' * r['keep_flat']}:{r['psnr']:.2f}/{r['flat']:.2f}" for r in rows), flush=True)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
