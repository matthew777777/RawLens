# SPDX-License-Identifier: Apache-2.0
"""M1.9 honest-synthetic baselines: aperture-integrated bursts with known truth, by scene class, noise and scale.

Modes (noise always estimated from the burst, D42):
  one      the reference frame alone (same kernel regression, no fallback rule)
  pure     --analytic-wronski (paper / IPOL)
  mfsrv2   defaults
  noD44    defaults without the border robustness check (D44 night-noise check)

Metrics (output grid, border of 16 output px left out):
  PSNR, SSIM; detail = SNR of the high-pass band (x - Gaussian of one raw pixel), dB;
  flat = noise std on flat regions (truth gradient below its 20 % quantile), relative to one frame;
  fringe = mean chroma error |(e_R - e_G)| + |(e_B - e_G)| on strong colour edges, x 1000 (F10).

  python bench/honest_baseline.py [--classes a,b] [--noise day,dusk,night] [--scales 1,2] [--seeds 41,42]
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy.ndimage import gaussian_filter, sobel

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from gen import honest, table1  # noqa: E402
from mfsrv2 import metrics, noise, pipeline  # noqa: E402

N_FRAMES = 12          # more than 9, so the literal IPOL few-frames rule (Rmax 8) does not void pure mode (D40)
NOISE = {"day": "lapis_day", "dusk": "lapis_dusk", "night": "lapis_night"}
# class: (content, K, raw size, extra make_burst arguments)
CLASSES = {
    "flat": ("colour_patches", 4, 192, {}),
    "edge": ("slanted_edge", 4, 192, {"roll_deg": 0.3}),
    "texture": ("noise_texture", 4, 192, {"roll_deg": 0.3}),
    "repetitive": ("zoneplate", 4, 192, {}),
    "star": ("siemens", 4, 192, {}),
    "text": ("text", 4, 192, {"roll_deg": 0.3}),
    "photo": (18, 2, 192, {"roll_deg": 0.3, "sigma_px": 1.0}),
    "photo2": (3, 2, 192, {"roll_deg": 0.3, "sigma_px": 1.0}),
    "motion": ("noise_texture", 4, 192, {"object": 2.5}),
}
MODES = ("one", "pure", "mfsrv2", "noD44")
CACHE = os.path.join(HERE, "out", "cache_honest")


def burst(cls, nz, s, seed):
    path = os.path.join(CACHE, f"{cls}_{nz}_{s}_{seed}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    kind, K, n, ex = CLASSES[cls]
    ex = dict(ex)
    if isinstance(kind, int):
        hr = honest.srgb_to_linear(table1.load_rgb(table1.dataset("kodak")[kind][0]))
        hr = hr.transpose(1, 0, 2) if hr.shape[0] > hr.shape[1] else hr
    else:
        m = 2 * honest.required_margin(n, n, K, 12 + 4 * np.deg2rad(0.3) * n + 2.5 * N_FRAMES)
        hr = honest.chart(kind, n * K + m, n * K + m, seed=seed)
    v = ex.pop("object", None)
    if v:
        ex["objects"] = [{"centre": (n * 0.5, n * 0.5), "radius": 45.0, "content": hr[::-1, ::-1]}]
        ex["obj_velocity"] = [(v, 0.3 * v)]
    b = honest.make_burst(hr, n, n, N_FRAMES, seed, K=K, s=s, noise=NOISE[nz], S=4, **ex)
    out = {"raw": b["raw"], "gt": b["gt"].astype(np.float32)}
    os.makedirs(CACHE, exist_ok=True)
    np.savez_compressed(path, **out)
    return out


def scores(out, gt, one, s):
    m = 16
    e = (np.clip(out, 0, 1) - gt)[m:-m, m:-m]
    hp = lambda a: (a - gaussian_filter(a, (s, s, 0)))[m:-m, m:-m]
    g = np.hypot(sobel(gt[..., 1], 0), sobel(gt[..., 1], 1))[m:-m, m:-m]
    flat = g <= np.quantile(g, 0.2)
    c = np.hypot(*[sobel(gt[..., 0] - gt[..., 2], a) for a in (0, 1)])[m:-m, m:-m]
    edge = c >= np.quantile(c, 0.98)
    eo = (np.clip(one, 0, 1) - gt)[m:-m, m:-m]
    fl = lambda x: float(np.sqrt(np.mean((x[flat] - x[flat].mean(0)) ** 2)))
    return {"psnr": metrics.psnr(out, gt, border=m), "ssim": metrics.ssim(out, gt, border=m),
            "detail": float(10 * np.log10((hp(gt) ** 2).sum() / (hp(out - gt) ** 2).sum())),
            "flat": fl(e) / max(fl(eo), 1e-12),
            "fringe": 1000 * float(np.mean(np.abs(e[..., 0] - e[..., 1])[edge] + np.abs(e[..., 2] - e[..., 1])[edge]))}


def job(args):
    cls, nz, s, seed = args
    t0 = time.time()
    b = burst(cls, nz, s, seed)
    J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
    M = [(r > 0) & (r < 1023) for r in b["raw"]]
    floor = noise.quantisation_floor(1023, 64)
    model = pipeline.estimate_noise(J, M, floor)
    gt = b["gt"].astype(np.float64)
    res = {}
    res["one"] = pipeline.merge_burst(J[:1], model, s=s, rc_rule=False)
    res["pure"] = pipeline.merge_burst(J, model, pipeline.pure(s=s))
    res["mfsrv2"] = pipeline.merge_burst(J, model, s=s)
    res["noD44"] = pipeline.merge_burst(J, model, s=s, cross_check=False)
    rows = []
    for mode, (out, info) in res.items():
        r = {"class": cls, "noise": nz, "s": s, "seed": seed, "mode": mode, **scores(out, gt, res["one"][0], s),
             "refonly": float(info["fallback"].mean()), "T": info["T"], "snr": info["snr"]}
        rows.append(r)
    print(f"{cls} {nz} {s}x seed {seed}: " + " | ".join(f"{r['mode']} {r['psnr']:.2f}" for r in rows)
          + f" ({time.time() - t0:.0f} s)", flush=True)
    return rows


def safe_job(args):
    """One failing scene must not stop the run: it is reported and the caller exits non-zero."""
    try:
        return args, job(args), None
    except Exception as e:  # noqa: BLE001
        print(f"FAILED {args}: {type(e).__name__}: {e}", flush=True)
        return args, [], f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", default=",".join(CLASSES))
    ap.add_argument("--noise", default="day,dusk,night")
    ap.add_argument("--scales", default="1,2")
    ap.add_argument("--seeds", default="41,42")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(HERE, "out", "honest_baseline.csv"))
    ap.add_argument("--resume", action="store_true", help="keep finished scenes of --out (same code only)")
    a = ap.parse_args()
    jobs = [(c, nz, int(s), int(sd)) for c in a.classes.split(",") for nz in a.noise.split(",")
            for s in a.scales.split(",") for sd in a.seeds.split(",")]
    cols = ["class", "noise", "s", "seed", "mode", "psnr", "ssim", "detail", "flat", "fringe", "refonly", "T", "snr"]
    done = set()
    if a.resume and os.path.exists(a.out):
        done = {(r["class"], r["noise"], int(r["s"]), int(r["seed"])) for r in csv.DictReader(open(a.out))}
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} scenes to run, {len(done)} already done", flush=True)
    failed = []
    with open(a.out, "a" if done else "w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(fh, cols)
        if not done:
            wr.writeheader()
        for fut in as_completed([ex.submit(safe_job, j) for j in jobs]):
            args, rows, err = fut.result()
            if err:
                failed.append((args, err))
            for r in rows:
                wr.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
            fh.flush()
    print(f"finished: {len(jobs) - len(failed)} ok, {len(failed)} failed", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
