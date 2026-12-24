# SPDX-License-Identifier: Apache-2.0
"""M0 spike S1: fixture buffers + float64 NumPy reference for the six-node stub graph.

The stubs are generic contract exercisers (frame loops, tile-local shared reductions,
tile-constant field lookups, a frames x 3x3 gather with FP32 num/den, divide). They are NOT
Wronski 2019 math; the real per-node references are the M1 drafts.

  python s1_fixtures.py make  OUT_DIR [--frames 8 --width 256 --height 192 --seed 1]
  python s1_fixtures.py check FIXTURE_DIR GPU_DUMP_DIR [--rtol 2e-5]
"""
import argparse
import json
import os
import sys

import numpy as np


def reference(raw, p):
    F, H, W = raw.shape
    T = p["T"]
    norm = np.clip((raw.astype(np.float64) - p["black"]) / (p["white"] - p["black"]), 0.0, 1.0)
    TX, TY = -(-W // T), -(-H // T)
    tmean = np.zeros((F, TY, TX))
    for ty in range(TY):
        for tx in range(TX):
            ys = np.clip(np.arange(ty * T, ty * T + T), 0, H - 1)
            xs = np.clip(np.arange(tx * T, tx * T + T), 0, W - 1)
            tmean[:, ty, tx] = norm[:, ys][:, :, xs].sum(axis=(1, 2)) / (T * T)
    ref = np.pad(norm[0], 1, mode="edge")
    gx = 0.5 * (ref[1:-1, 2:] - ref[1:-1, :-2])
    gy = 0.5 * (ref[2:, 1:-1] - ref[:-2, 1:-1])
    kmap = gx * gx + gy * gy
    ty = np.minimum(np.arange(H) // T, TY - 1)
    tx = np.minimum(np.arange(W) // T, TX - 1)
    tm_px = tmean[:, ty][:, :, tx]
    d = tm_px - tm_px[0:1]
    wgt = np.exp(-d * d * p["invSigma2"])
    wgt[0] = 1.0
    inv2s = 1.0 / (2.0 * (0.5 + 50.0 * kmap))
    num = np.zeros((H, W))
    den = np.zeros((H, W))
    padded = np.pad(norm, ((0, 0), (1, 1), (1, 1)), mode="edge")
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            g = np.exp(-(ox * ox + oy * oy) * inv2s)
            shifted = padded[:, 1 + oy:1 + oy + H, 1 + ox:1 + ox + W]
            num += (g[None] * wgt * shifted).sum(axis=0)
            den += (g[None] * wgt).sum(axis=0)
    out = np.where(den > 0, num / den, 0.0)
    return dict(norm=norm, tmean=tmean, kmap=kmap, wgt=wgt, num=num, den=den, out=out)


def make(args):
    rng = np.random.default_rng(args.seed)
    F, H, W = args.frames, args.height, args.width
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    base = 0.45 + 0.25 * np.sin(xx / 7.0) * np.cos(yy / 11.0) + 0.1 * (xx > W / 2)
    frames = []
    for f in range(F):
        # integer-shifted copies + per-frame brightness wobble + noise; one occluder in frame 3
        sh = np.roll(base, (f % 3 - 1, f % 2), axis=(0, 1)) * (1.0 + 0.01 * f)
        if f == 3:
            sh[40:90, 60:140] = 0.95
        dn = 64.0 + sh * (1023.0 - 64.0) + rng.normal(0, 4.0, sh.shape)
        frames.append(dn)
    raw = np.clip(np.stack(frames), 0, 1100).astype(np.float32)
    p = dict(F=F, W=W, H=H, T=16, black=64.0, white=1023.0, invSigma2=400.0)
    os.makedirs(args.out, exist_ok=True)
    np.save(os.path.join(args.out, "raw.npy"), raw)
    with open(os.path.join(args.out, "params.txt"), "w") as fh:
        for k, v in p.items():
            fh.write(f"{k} {v}\n")
    ref = reference(raw, p)
    for k, v in ref.items():
        np.save(os.path.join(args.out, f"ref_{k}.npy"), v.astype(np.float32))
    print(f"fixtures: {args.out} F={F} {W}x{H}")


def check(args):
    p = {}
    with open(os.path.join(args.fixtures, "params.txt")) as fh:
        for line in fh:
            k, v = line.split()
            p[k] = float(v) if "." in v else int(v)
    raw = np.load(os.path.join(args.fixtures, "raw.npy"))
    ref = reference(raw, p)
    ok = True
    rows = {}
    for k, r in ref.items():
        g = np.load(os.path.join(args.gpu, f"{k}.npy")).astype(np.float64)
        if g.shape != r.shape:
            print(f"{k}: shape {g.shape} != {r.shape}")
            ok = False
            continue
        scale = max(np.abs(r).max(), 1e-12)
        err = np.abs(g - r).max() / scale
        rows[k] = err
        flag = "OK" if err <= args.rtol else "FAIL"
        ok &= err <= args.rtol
        print(f"  {k:6s} max|gpu-ref|/max|ref| = {err:.3e}  {flag}")
    print(json.dumps({"pass": bool(ok), "rtol": args.rtol, "max_rel_err": rows}))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out")
    m.add_argument("--frames", type=int, default=8)
    m.add_argument("--width", type=int, default=256)
    m.add_argument("--height", type=int, default=192)
    m.add_argument("--seed", type=int, default=1)
    c = sub.add_parser("check")
    c.add_argument("fixtures")
    c.add_argument("gpu")
    c.add_argument("--rtol", type=float, default=2e-5)
    a = ap.parse_args()
    if a.cmd == "make":
        make(a)
        return 0
    return check(a)


if __name__ == "__main__":
    sys.exit(main())
