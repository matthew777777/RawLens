# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Exposure-shifted copies of the labelled real captures.

A user label says how bright the final picture should be, not how the frame
was exposed. Training on labels alone lets the net learn to ignore the
capture level. Each labelled capture is re-measured as if exposed s stops
brighter (values x 2^s, clipped at white; EV100 - s; label - s), which
restores "a darker capture of the same scene needs more lift".

usage: python -I real_aug.py LABELS.tsv OUT.npz [--shifts -2,-1,1] [--workers 4]
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np
import rawpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_real import exif  # noqa: E402
from features import features  # noqa: E402

SHIFTS = (0.0,)


def one(args):
    path, label, shifts = args
    try:
        with rawpy.imread(path) as r:
            raw = r.raw_image_visible.astype(np.float32)
            pattern = r.raw_pattern
            blacks = np.array(r.black_level_per_channel, np.float32)
            white = float(r.white_level)
    except Exception:  # noqa: BLE001
        return []
    if raw.ndim != 2 or pattern is None:
        return []
    h, w = raw.shape
    h -= h % 2
    w -= w % 2
    raw = raw[:h, :w]
    chan = np.empty((h, w), np.int64)
    for dy in range(2):
        for dx in range(2):
            chan[dy::2, dx::2] = pattern[dy, dx]
    norm = (raw - blacks[chan]) / (white - blacks[chan])
    e = exif(path)
    if not (e.get("t") and e.get("iso")):
        return []
    ev100 = math.log2((e.get("f") or 1.8) ** 2 / e["t"]) - math.log2(e["iso"] / 100.0)
    stride = max(1, norm.size // 65536) | 1
    flat = norm.reshape(-1)
    idx = np.arange(0, flat.size, stride)
    vals = flat[idx].astype(np.float32)
    xs = ((idx % w + 0.5) / w).astype(np.float32)
    ys = ((idx // w + 0.5) / h).astype(np.float32)
    out = []
    for s in shifts:
        v = np.minimum(vals * np.float32(2.0 ** s), 1.0) if s > 0 else vals * np.float32(2.0 ** s)
        out.append((features(v, xs, ys, ev100=ev100 - s, focus=None), label - s, path, s))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("labels")
    ap.add_argument("out")
    ap.add_argument("--shifts", default="-2,-1,1")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    shifts = [float(s) for s in a.shifts.split(",")]
    jobs = []
    for line in open(a.labels):
        p, ev = line.rstrip("\n").split("\t")[:2]
        jobs.append((p, float(ev), shifts))
    rows = []
    with Pool(a.workers) as pool:
        for r in pool.imap(one, jobs, chunksize=2):
            rows += r
    np.savez_compressed(a.out, x=np.stack([r[0] for r in rows]), y=np.array([r[1] for r in rows]),
                        path=np.array([r[2] for r in rows]), shift=np.array([r[3] for r in rows]))
    print("wrote", a.out, len(rows))


if __name__ == "__main__":
    main()
