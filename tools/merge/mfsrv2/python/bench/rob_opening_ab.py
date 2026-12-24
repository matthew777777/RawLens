# SPDX-License-Identifier: Apache-2.0
"""rob_open A/B (native fast path): 5x5 minimum (fm_rfinal pc.opening=0) vs openings 1 (max3+min7) and 2 (max5+min13).

Inputs are mfsrv2_nodes --native --fast --rgb-only output dirs named <burst>_o<mode> under --root, fixtures under
<root>/<burst>/ (params.txt carries T and r_max). No ground truth on real bursts: reported are the change vs the
5x5 minimum, the tile-seam score, flat-area noise (high-pass std where the scene is flat), Rc, and companion PNGs.

  python bench/rob_opening_ab.py --root DIR --bursts night_s1,water_s1 [--png water_s2]
"""
import argparse
import csv
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = os.path.dirname(os.path.abspath(__file__))


def seam(img, T):
    """Mean |step| of the green channel across tile borders / across all other pixel borders (bench/tile_seams.py)."""
    g, b = img[..., 1], T
    on, off = [], []
    for a in (g, g.T):
        d = np.abs(np.diff(a, axis=1))[b:-b]
        c = np.arange(1, a.shape[1])
        ins = (c > b) & (c < a.shape[1] - b)
        on.append(d[:, ins & (c % b == 0)].ravel())
        off.append(d[:, ins & (c % b != 0)].ravel())
    return float(np.concatenate(on).mean() / np.concatenate(off).mean())


def flat_noise(img):
    """High-pass std of the green channel on the flattest quintile (scene gradient of the smoothed green)."""
    g = img[..., 1].astype(np.float64)
    sm = gaussian_filter(g, 2.0)
    gy, gx = np.gradient(sm)
    flat = np.hypot(gx, gy) <= np.quantile(np.hypot(gx, gy), 0.2)
    hp = (g - gaussian_filter(g, 1.0))[flat]
    return float(hp.std())


def params(root, burst):
    kv = {}
    for line in open(os.path.join(root, burst, "params.txt")):
        k, _, v = line.partition(" ")
        try:
            kv[k.strip()] = float(v)
        except ValueError:
            pass
    return kv


def preview(img, path):
    hi = np.quantile(img, 0.999)
    p = np.clip(img / max(hi, 1e-9), 0, 1) ** 0.45
    Image.fromarray((p * 255).astype(np.uint8)).save(path)


MODES = {"min5": None, "open37": (3, 7), "open513": (5, 13)}


def _synth_job(args):
    sys.path.insert(0, HERE)
    import honest_baseline as hb
    from mfsrv2 import noise, pipeline

    cls, nz, s, seed = args
    b = hb.burst(cls, nz, s, seed)
    J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
    M = [(r > 0) & (r < 1023) for r in b["raw"]]
    model = pipeline.estimate_noise(J, M, noise.quantisation_floor(1023, 64))
    gt = b["gt"].astype(np.float64)
    one, _ = pipeline.merge_burst(J[:1], model, s=s, rc_rule=False)
    rows = []
    for name, op in MODES.items():
        out, info = pipeline.merge_burst(J, model, pipeline.mfsrv2(s=s, rob_opening=op))
        rows.append({"class": cls, "noise": nz, "s": s, "seed": seed, "mode": name,
                     **hb.scores(out, gt, one, s), "refonly": float(info["fallback"].mean())})
    return rows


def synthetic():
    """Ground-truth check on honest synthetic scenes (gen/honest via honest_baseline.burst/scores), Python reference."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    jobs = [(c, nz, s, 41) for c in ("motion", "texture", "photo") for nz in ("day", "night") for s in (1, 2)]
    all_rows = []
    with ProcessPoolExecutor(4) as ex:
        for fut in as_completed([ex.submit(_synth_job, j) for j in jobs]):
            for r in fut.result():
                all_rows.append(r)
                print(f"{r['class']} {r['noise']} {r['s']}x {r['mode']}: psnr {r['psnr']:.2f} detail {r['detail']:.2f} "
                      f"flat {r['flat']:.3f} refonly {r['refonly']:.3f}", flush=True)
    with open(os.path.join(HERE, "out", "rob_opening_synth.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(all_rows[0]))
        wr.writeheader()
        wr.writerows(all_rows)
    print("wrote rob_opening_synth.csv")


def main():
    if "--synthetic" in sys.argv:
        return synthetic()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--bursts", required=True)
    ap.add_argument("--png", default="", help="comma list of bursts to also dump previews for")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "rob_opening_ab.csv"))
    a = ap.parse_args()
    rows = []
    for burst in a.bursts.split(","):
        kv = params(a.root, burst)
        T, rmax = int(kv["T"]), kv["r_max"]
        s = int(round(float(burst.rsplit("_s", 1)[1]))) if "_s" in burst else 1
        imgs = {m: np.load(os.path.join(a.root, f"{burst}_o{m}", "rgb.npy")) for m in (0, 1, 2)}
        base = imgs[0]
        for m, img in imgs.items():
            d = np.abs(img - base)
            rc = np.load(os.path.join(a.root, f"{burst}_o{m}", "Rc.npy"))
            r = {"burst": burst, "mode": m, "seam": seam(img, T * s), "flat": flat_noise(img),
                 "rc_mean": float(rc.mean()), "rc_below_rmax": float((rc < rmax).mean()),
                 "diff_frac": float((d.max(-1) > 1 / 255).mean()), "diff_mean": float(d.mean()),
                 "diff_p999": float(np.quantile(d, 0.999))}
            rows.append(r)
            print(f"{burst} o{m}: seam {r['seam']:.3f} flat {r['flat']:.2e} Rc {r['rc_mean']:.3f} "
                  f"belowRmax {r['rc_below_rmax']:.4f} diff>1/255 {r['diff_frac']:.4f} mean|d| {r['diff_mean']:.2e}", flush=True)
            if burst in a.png.split(","):
                preview(img, os.path.join(a.root, f"{burst}_o{m}.png"))
        if burst in a.png.split(","):
            for m in (1, 2):
                preview(np.abs(imgs[m] - base) * 30, os.path.join(a.root, f"{burst}_diff{m}.png"))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})
    print("wrote", a.out)


if __name__ == "__main__":
    main()
