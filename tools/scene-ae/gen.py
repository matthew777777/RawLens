# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate (features, oracle EV, old-meter EV) for N synthetic captures.

usage: python -I gen.py OUT.npz N SEED [--dng DIR --dng-count K]
"""
import argparse
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera import capture, ev100, oracle_ev  # noqa: E402
from features import cfa_samples, features  # noqa: E402
from old_meter import analyze, analyze_hdr  # noqa: E402
from scenes import SCENE_TYPES, make_scene  # noqa: E402


WHITE_ALTS = (1.5, 2.0)  # extra oracle label columns (highlight-cost threshold sweep)

def one(args):
    seed, want_scene = args[0], args[1]
    h, w = (args[2], args[3]) if len(args) > 2 else (288, 384)
    rng = np.random.default_rng(seed)
    kinds = args[4] if len(args) > 4 and args[4] else SCENE_TYPES
    kind = kinds[int(rng.integers(len(kinds)))]
    sc = make_scene(kind, rng, h, w)
    cap = capture(sc, rng)
    focus = None
    if rng.random() < 0.4:
        if sc.subject.any() and rng.random() < 0.5:
            ys, xs = np.nonzero(sc.subject)
            h, w = sc.subject.shape
            focus = (float((np.median(xs) + 0.5) / w), float((np.median(ys) + 0.5) / h))
        elif rng.random() < 0.3:
            focus = (0.5, 0.5)  # centre weighting without a tap
        else:
            focus = (float(rng.uniform(0.08, 0.92)), float(rng.uniform(0.08, 0.92)))
    sky = 0.85 if rng.random() < 0.4 else float(rng.uniform(0.6, 1.0))
    label, info = oracle_ev(sc, cap, focus, sky)
    alts = tuple(oracle_ev(sc, cap, focus, sky, white_mult=m)[0] for m in WHITE_ALTS)
    stride = int(rng.choice([1, 3, 5]))
    vals, xs, ys = cfa_samples(cap.cfa, stride)
    cap_ev = ev100(cap.f_number, cap.exposure_s, cap.iso)
    known_ev = rng.random() > 0.15  # some paths cannot supply capture metadata
    f = features(vals, xs, ys, ev100=cap_ev if known_ev else None, focus=focus, sky=sky)
    a = (cap.iso / 100.0) / 3500.0
    b = (1.2e-4 * cap.iso / 100.0) ** 2 + 5e-4 ** 2
    sig = lambda m: math.sqrt((a * m + b) / cap.merged_frames)  # noqa: E731
    old = analyze_hdr(vals) if cap.ceiling > 1.0 else analyze(vals, sig, cap.merged_frames == 1)
    meta = (SCENE_TYPES.index(kind), sc.key_ev, cap_ev, cap.iso, cap.merged_frames,
            cap.ceiling, float(focus is not None), info["ev_key"], cap.device_ev)
    extra = (sc, cap) if want_scene else None
    return f, label, old, meta, extra, alts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("n", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--h", type=int, default=288)
    ap.add_argument("--w", type=int, default=384)
    ap.add_argument("--kinds", default="", help="comma list; default all types")
    args = ap.parse_args()
    kinds = tuple(k for k in args.kinds.split(",") if k)
    jobs = [(args.seed * 1_000_003 + i, False, args.h, args.w, kinds) for i in range(args.n)]
    with Pool(args.workers) as pool:
        rows = pool.map(one, jobs, chunksize=16)
    np.savez_compressed(
        args.out,
        x=np.stack([r[0] for r in rows]).astype(np.float32),
        y=np.array([r[1] for r in rows], np.float32),
        old=np.array([r[2] for r in rows], np.float32),
        meta=np.array([r[3] for r in rows], np.float32),
        # labels with broad highlights costing only above WHITE_ALTS x white
        yw=np.array([r[5] for r in rows], np.float32).reshape(len(rows), len(WHITE_ALTS)),
        white_alts=np.array(WHITE_ALTS, np.float32),
        kinds=np.array(SCENE_TYPES))
    print("wrote", args.out, len(rows))


if __name__ == "__main__":
    main()
