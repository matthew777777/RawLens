# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Write synthetic test scenes as real DNGs (+ labels.csv) and the Kotlin parity fixture.

usage: python -I make_dngs.py OUT_DIR COUNT SEED [--parity app/src/test/resources/scene-ae/parity.bin]

Single-frame LDR captures only (what a phone DNG is).  labels.csv carries the
oracle EV, scene type and capture exposure so any develop (the app's DNG
import, darktable, the Kotlin test) can be scored against the oracle.
"""
import argparse
import csv
import os
import struct
import sys
from fractions import Fraction

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from camera import capture, ev100, oracle_ev  # noqa: E402
from features import cfa_samples, features  # noqa: E402
from scenes import SCENE_TYPES, make_scene  # noqa: E402

# generic phone XYZ(D65) -> camera matrix (not any real device)
COLOR_MATRIX = [0.95, -0.30, -0.08, -0.42, 1.25, 0.18, -0.08, 0.20, 0.62]


def rational(x, den=10000):
    f = Fraction(x).limit_denominator(den)
    return f.numerator, f.denominator


def write_dng(path, cap, neutral):
    codes = np.clip(np.round(cap.cfa * (cap.white_level - cap.black_level) + cap.black_level),
                    0, cap.white_level).astype(np.uint16)
    srat = []
    for v in COLOR_MATRIX:
        n, d = rational(v)
        srat += [n, d]
    nrat = []
    for v in neutral:
        n, d = rational(float(v))
        nrat += [n, d]
    et = rational(cap.exposure_s, 1_000_000)
    fn = rational(cap.f_number, 100)
    extratags = [
        (50706, "B", 4, (1, 4, 0, 0), True),          # DNGVersion
        (50707, "B", 4, (1, 1, 0, 0), True),          # DNGBackwardVersion
        (50708, "s", 0, "RawLens synthetic", True),   # UniqueCameraModel
        (33421, "H", 2, (2, 2), True),                # CFARepeatPatternDim
        (33422, "B", 4, (0, 1, 1, 2), True),          # CFAPattern RGGB
        (50710, "B", 3, (0, 1, 2), True),             # CFAPlaneColor
        (50714, "H", 1, (cap.black_level,), True),    # BlackLevel
        (50717, "H", 1, (cap.white_level,), True),    # WhiteLevel
        (50721, "2i", 9, srat, True),                 # ColorMatrix1
        (50778, "H", 1, (21,), True),                 # CalibrationIlluminant1 D65
        (50728, "2I", 3, nrat, True),                 # AsShotNeutral
        (33434, "2I", 1, et, True),                   # ExposureTime
        (33437, "2I", 1, fn, True),                   # FNumber
        (34855, "H", 1, (int(round(cap.iso)),), True),  # ISOSpeedRatings
    ]
    tifffile.imwrite(path, codes, photometric=32803, compression=None,
                     subfiletype=0, extratags=extratags, metadata=None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("count", type=int)
    ap.add_argument("seed", type=int)
    ap.add_argument("--parity")
    ap.add_argument("--weights", help="SAE1 blob; its prediction goes into the parity fixture")
    ap.add_argument("--h", type=int, default=768)
    ap.add_argument("--w", type=int, default=1024)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rows = []
    parity = []
    i = 0
    seed = args.seed * 7919
    while len(rows) < args.count:
        rng = np.random.default_rng(seed + i)
        i += 1
        kind = SCENE_TYPES[len(rows) % len(SCENE_TYPES)]
        sc = make_scene(kind, rng, args.h, args.w)
        cap = capture(sc, rng)
        if cap.ceiling > 1.0 or cap.merged_frames > 1:
            continue
        label, info = oracle_ev(sc, cap, None)
        from camera import illuminant_rgb
        name = f"sae_{len(rows):03d}_{kind}.dng"
        write_dng(os.path.join(args.out, name), cap, illuminant_rgb(sc.cct))
        cev = ev100(cap.f_number, cap.exposure_s, cap.iso)
        rows.append(dict(file=name, kind=kind, oracle_ev=f"{label:.3f}", key_ev100=f"{sc.key_ev:.2f}",
                         capture_ev100=f"{cev:.3f}", iso=f"{cap.iso:.0f}", exposure_s=f"{cap.exposure_s:.6g}",
                         f_number=cap.f_number, ae_mode=cap.ae_mode))
        if args.parity and len(parity) < 6:
            # quantised exactly like the DNG, sampled sparsely to keep the fixture small
            q = (np.round(cap.cfa * (cap.white_level - cap.black_level)) / (cap.white_level - cap.black_level))
            vals, xs, ys = cfa_samples(q.astype(np.float32), 193)
            focus = (0.5, 0.5) if len(parity) % 2 else None
            sky = (0.85, 0.6, 1.0, 0.85, 0.72, 0.93)[len(parity)]
            f = features(vals, xs, ys, ev100=cev if len(parity) != 3 else None, focus=focus, sky=sky)
            parity.append((vals, xs.astype(np.float32), ys.astype(np.float32), cev if len(parity) != 3 else float("nan"),
                           focus, f, sky))
    with open(os.path.join(args.out, "labels.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print("wrote", len(rows), "DNGs to", args.out)
    if args.parity:
        from model_np import load, predict
        layers = load(args.weights)
        os.makedirs(os.path.dirname(args.parity), exist_ok=True)
        with open(args.parity, "wb") as fh:
            fh.write(b"SAEP")
            fh.write(struct.pack("<ii", len(parity), len(parity[0][5])))
            for vals, xs, ys, cev, focus, f, sky in parity:
                fh.write(struct.pack("<i", len(vals)))
                fh.write(vals.astype("<f4").tobytes())
                fh.write(xs.astype("<f4").tobytes())
                fh.write(ys.astype("<f4").tobytes())
                fh.write(struct.pack("<d", cev))
                fh.write(struct.pack("<f", sky))
                fh.write(struct.pack("<iff", 1 if focus else 0, *(focus or (0.0, 0.0))))
                fh.write(f.astype("<f8").tobytes())
                fh.write(struct.pack("<d", float(predict(layers, f))))
        print("wrote parity fixture", args.parity)


if __name__ == "__main__":
    main()
