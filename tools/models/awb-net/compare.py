# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Score camera AWB, the app's RawWhiteBalanceFallback and the AWB net against
darktable labels, all in canonical RGB (angular error, degrees).

usage: compare.py DATA.pkl RATIOS.tsv FALLBACK.tsv CV.tsv
"""
import math
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dng_io  # noqa: E402
from features import angular_deg  # noqa: E402


def main():
    rows = {r["path"]: r for r in pickle.load(open(sys.argv[1], "rb"))}
    ratios = {l.split("\t")[0]: np.array(list(map(float, l.split("\t")[1:4]))) for l in open(sys.argv[2])}
    fb = {}
    for l in open(sys.argv[3]):
        p, n, conf, ms = l.rstrip("\n").split("\t")[:4]
        fb[p] = (np.array(list(map(float, n.split(",")))), float(ms))
    cv = {}
    for l in open(sys.argv[4]):
        f = l.rstrip("\n").split("\t")
        cv[f[0]] = [np.array(list(map(float, x.split(",")))) for x in f[1:]]
    errs = {k: [] for k in ("camera", "fallback", "net_full", "net_nohal", "net_image")}
    flags = []
    times = []
    for p, (n, ms) in fb.items():
        r = rows.get(p)
        if r is None or p not in cv or p not in ratios or r["as_shot"] is None:
            continue
        label = r["as_shot"] / ratios[p]
        m = dng_io.cam_to_canonical(r["cm"])
        fbc = m @ n if np.all(np.isfinite(n)) else np.array([1.0, 1.0, 1.0])
        errs["camera"].append(angular_deg(r["as_shot"], label))
        errs["fallback"].append(angular_deg(fbc, label))
        for k, v in zip(("net_full", "net_nohal", "net_image"), cv[p]):
            errs[k].append(angular_deg(v, label))
        corrected = np.abs(np.log(ratios[p])).max() > 0.02
        night = r["ev"] is not None and math.isfinite(r["ev"]) and r["ev"] < 6
        flags.append((corrected, night))
        times.append(ms)
    flags = np.array(flags)
    for name, sel in (("all", np.ones(len(flags), bool)), ("corrected", flags[:, 0]), ("night", flags[:, 1])):
        print(f"[{name} n={sel.sum()}]")
        for k, v in errs.items():
            v = np.array(v)[sel]
            print(f"   {k:10s} mean {v.mean():5.2f} med {np.median(v):5.2f} p90 {np.percentile(v, 90):5.2f} "
                  f"under3deg {np.mean(v < 3) * 100:4.0f}%")
    print(f"fallback JVM time median {np.median(times):.1f} ms (half-size mosaic)")


if __name__ == "__main__":
    main()
