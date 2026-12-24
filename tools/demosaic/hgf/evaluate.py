# SPDX-License-Identifier: Apache-2.0
"""Held-out comparison. AMaZE is an external program (never linked): stdin <II4If w h cfa gain + f32 mosaic, stdout f32 RGB.
It receives gamma-coded data, where it scores best; linear input costs it several dB.
  evaluate.py CKPT... --sets oi kodak mcm --amaze /path/to/amaze"""
import argparse, json, os, struct, subprocess
import numpy as np, torch
from common import NAMES, metrics, mosaic, test_set, to_linear, to_srgb
from model import demosaic, load_net


def amaze(exe, c):
    e = to_srgb(np.maximum(c, 0)); h, w = e.shape
    b = struct.pack("<II4If", w, h, 0, 1, 1, 2, 1.) + (e * 65535).astype("<f4").tobytes()
    r = subprocess.run([exe], input=b, capture_output=True, check=True)
    return to_linear(np.clip(np.frombuffer(r.stdout, "<f4").reshape(h, w, 3) / 65535, 0, 1))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("ckpt", nargs="*"); a.add_argument("--sets", nargs="+", default=["oi", "kodak", "mcm"])
    a.add_argument("--amaze"); a.add_argument("--noise", type=float, default=0, help="shot-noise gain k: var = k*x + .02k"); a.add_argument("--json"); a = a.parse_args()
    nets = {os.path.basename(f)[:-3]: load_net(f) for f in a.ckpt}; res = {}
    for s in a.sets:
        R = {k: [] for k in (["amaze"] if a.amaze else []) + list(nets)}; rng = np.random.default_rng(5)
        for f, ld in test_set(s):
            g = ld(f); c = mosaic(g)
            if a.noise: c = (c + rng.standard_normal(c.shape) * np.sqrt(a.noise * (c + .02))).astype(np.float32)
            if a.amaze: R["amaze"].append(metrics(amaze(a.amaze, c), g))
            with torch.no_grad():
                for k, n in nets.items(): R[k].append(metrics(demosaic(n, torch.from_numpy(c)).numpy(), g))
        base = np.array(R["amaze"]) if a.amaze else None
        for k, v in R.items():
            v = np.array(v); line = " ".join(f"{n} {x:.2f}" for n, x in zip(NAMES, v.mean(0)))
            if base is not None and k != "amaze": line += " | vs AMaZE " + " ".join(f"{x:+.2f}" for x in (v - base).mean(0)) + f" | srgb wins {(v[:,1] > base[:,1]).sum()}/{len(v)} hard wins {(v[:,4] > base[:,4]).sum()}"
            print(f"{s:6s}{k:12s}{line}", flush=True); res[f"{s}/{k}"] = v.tolist()
    if a.json: json.dump(res, open(a.json, "w"))
