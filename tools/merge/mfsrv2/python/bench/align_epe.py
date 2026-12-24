# SPDX-License-Identifier: Apache-2.0
"""M1.4 alignment accuracy harness: tile-flow end-point error (EPE) by scene class, noise and grey variant.

Ground truth per tile = mean of the honest generator's per-pixel flow over the tile (sampling convention,
raw px). Tiles fully on a moving object are scored as "object", tiles on its rim or occlusion as "rim":
one translation per tile cannot be right on the rim, the robustness stage handles it.

"across" = error along the tile's strongest gradient direction. On straight edges the other component is
unobservable (aperture problem) and sliding along the edge does not change the merged image, so judge
edge-like scenes by the across columns.

Pixel locking: signed x error binned by the true sub-pixel phase frac(v_true). A locked estimator pulls
toward integers, so the binned mean error swings with the phase; reported as peak-to-peak (px).

  python bench/align_epe.py [--quick] [--out bench/out/align_epe.csv]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from gen import honest, table1  # noqa: E402
from mfsrv2 import align, grey  # noqa: E402

# scene classes: (name, content builder, K, raw size, extra make_burst args)
NOISE_PRESET_VALUES = {k: honest.NOISE_PRESETS[k] for k in ("lapis_day", "lapis_dusk", "lapis_night")}
IPOL = False                 # --ipol: single BM chain, no exposure gain (D34/D35 off)
SUPER = 4                    # aperture supersampling per raw pixel and axis (render cost ~ SUPER^2)
NOISE_T = {None: 16, "lapis_day": 16, "lapis_dusk": 32, "lapis_night": 64}   # T_raw from the SNR schedule


def _chart(kind):
    return lambda H, W, seed: honest.chart(kind, H, W, seed=seed)


def _kodak(idx):
    def f(H, W, seed):
        files = table1.dataset("kodak")
        img = honest.srgb_to_linear(table1.load_rgb(files[idx][0]))
        if img.shape[0] > img.shape[1]:
            img = img.transpose(1, 0, 2)
        return img[:H, :W]
    return f


SCENES = [
    ("texture", _chart("noise_texture"), 4, 512, {}),
    ("zoneplate", _chart("zoneplate"), 4, 512, {}),
    ("siemens", _chart("siemens"), 4, 512, {}),
    ("edge", _chart("slanted_edge"), 4, 512, {}),
    ("text", _chart("text"), 4, 512, {}),
    ("flat_patches", _chart("colour_patches"), 4, 512, {}),
    ("photo_kodak", None, 1, None, {}),           # Kodak at K=1: real content, raw size from the image
    ("roll", _chart("noise_texture"), 4, 512, {"roll_deg": 0.3}),
]


def kodak_sizes(K, margin):
    return 512 - 2 * margin, 768 - 2 * margin


CACHE = os.path.join(HERE, "out", "cache")
KEEP = ("raw", "clean", "flows", "occlusion", "on_object", "black", "white", "gains")


def cached_burst(key, make):
    """Rendered bursts are deterministic in their arguments: keep them as .npz for reruns."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, key + ".npz")
    if os.path.exists(path):
        z = np.load(path)
        return {k: z[k] for k in z.files}
    t0 = time.time()
    b = make()
    b["clean"] = b["clean"][:1]                                  # only the reference is used
    small = {k: np.asarray(b[k]) for k in KEEP}
    small = {k: (v.astype(np.float32) if v.dtype == np.float64 and v.ndim > 1 else v) for k, v in small.items()}
    np.savez_compressed(path, **small)
    print(f"  rendered {key} in {time.time() - t0:.0f} s", flush=True)
    return {k: np.asarray(b[k]) for k in KEEP}


def observable(clean0, T_raw, noise):
    """Per tile: does the signal's structure tensor exceed what noise alone puts there?

    Weakest eigenvalue of sum(grad grad^T) on the clean reference (FIR grey, central differences) vs the
    noise-only expectation n * sigma^2 / 2 per axis (central difference of two samples, halved).
    """
    from mfsrv2 import grey as _g
    G = _g.fir_lowpass(clean0)
    gy, gx = np.gradient(G)
    H, W = G.shape
    ny, nx = H // T_raw, W // T_raw
    def tiles(x):
        return x[:ny * T_raw, :nx * T_raw].reshape(ny, T_raw, nx, T_raw).sum(axis=(1, 3))
    sxx, sxy, syy = tiles(gx * gx), tiles(gx * gy), tiles(gy * gy)
    lmin = 0.5 * (sxx + syy) - np.sqrt(0.25 * (sxx - syy) ** 2 + sxy ** 2)
    mu = G[:ny * T_raw, :nx * T_raw].reshape(ny, T_raw, nx, T_raw).mean(axis=(1, 3))
    a, b = noise if noise is not None else (0.0, 1.0 / (12 * 959.0 ** 2))
    S = np.stack([np.stack([sxx, sxy], -1), np.stack([sxy, syy], -1)], -2)
    strong = np.linalg.eigh(S)[1][..., :, 1]                     # unit vector (x, y) of the strongest gradient
    return lmin > T_raw * T_raw * (a * mu + b) / 2.0, strong


def run_one(raw, flows, occl, on_obj, black, white, variant, T_raw, edge="mask", obs=None):
    J = [(r.astype(np.float64) - black) / (white - black) for r in raw]
    G = [grey.grey(j, variant) for j in J]
    st = G[0][1]
    T = align.grey_tile(T_raw, st)
    rp = align.pyramid(G[0][0])
    rows = []
    for k in range(1, len(J)):
        tf = align.register(G[0][0], G[k][0], T, st, ref_pyr=rp, edge=edge, dual=not IPOL, exposure=not IPOL)
        ny, nx = tf.flow.shape[:2]
        Hc, Wc = min(ny * T_raw, raw.shape[1]), min(nx * T_raw, raw.shape[2])
        gt = np.zeros((ny, nx, 2))
        obj = np.zeros((ny, nx), int)                            # 0 static, 1 object interior, 2 rim/occluded
        for ty in range(ny):
            for tx in range(nx):
                sl = (slice(ty * T_raw, min((ty + 1) * T_raw, Hc)), slice(tx * T_raw, min((tx + 1) * T_raw, Wc)))
                gt[ty, tx] = flows[k][sl].reshape(-1, 2).mean(0)
                obj[ty, tx] = 0 if not occl[k][sl].any() else (1 if on_obj[sl].all() else 2)
        rows.append((tf, gt, obj, obs))
    return rows


SUBSETS = {"static": 0, "object": 1, "rim": 2}


def summarise(rows, subset="static"):
    e_bm, e_it, ex, ph, ac = [], [[], [], []], [], [], []
    n_all = n_obs = 0
    for tf, gt, obj, obs in rows:
        m = obj == SUBSETS[subset]
        if obs is not None and subset != "rim":
            n_all += int(m.sum())
            full = np.zeros(m.shape, bool)                # partial edge tiles are not scored
            o, strong = obs
            full[:o.shape[0], :o.shape[1]] = o
            m = m & full
            n_obs += int(m.sum())
        if not m.any():
            continue
        e_bm.append(np.hypot(*(tf.bm_flow - gt)[m].T))
        for i, s in enumerate(tf.ica_steps[:3]):
            e_it[i].append(np.hypot(*(s - gt)[m].T))
        ex.append((tf.flow - gt)[m][:, 0])
        if obs is not None:
            o, strong = obs
            mi = m[:o.shape[0], :o.shape[1]]
            ac.append(np.abs(((tf.flow - gt)[:o.shape[0], :o.shape[1]] * strong).sum(-1))[mi])
        ph.append(np.mod(gt[m][:, 0], 1.0))
    if not e_bm:
        return None
    e_bm = np.concatenate(e_bm)
    e3 = np.concatenate(e_it[2]) if e_it[2] else e_bm
    ex, ph = np.concatenate(ex), np.concatenate(ph)
    ac = np.concatenate(ac) if ac else np.full(1, np.nan)
    bins = np.minimum((ph * 8).astype(int), 7)
    means = [ex[bins == b].mean() for b in range(8) if (bins == b).sum() >= 5]
    lock = float(np.ptp(means)) if len(means) >= 4 else float("nan")
    return {
        "tiles": int(e3.size), "bm_mean": float(e_bm.mean()),
        "it1": float(np.concatenate(e_it[0]).mean()) if e_it[0] else float("nan"),
        "it2": float(np.concatenate(e_it[1]).mean()) if e_it[1] else float("nan"),
        "mean": float(e3.mean()), "median": float(np.median(e3)), "p95": float(np.quantile(e3, 0.95)),
        "gt1px": float((e3 > 1.0).mean()), "across_med": float(np.median(ac)), "across_p95": float(np.quantile(ac, 0.95)),
        "across_gt1px": float((ac > 1.0).mean()), "lock_pp": lock,
        "unobs": (1.0 - n_obs / n_all) if n_all else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 seeds, 4 frames, day noise only")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "align_epe.csv"))
    ap.add_argument("--variants", default=",".join(grey.VARIANTS))
    ap.add_argument("--edge", default="mask")
    ap.add_argument("--ipol", action="store_true", help="paper/IPOL alignment: D34 and D35 off")
    a = ap.parse_args()
    global IPOL
    IPOL = a.ipol
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    seeds = (21, 22) if a.quick else (21, 22, 23)
    n = 4 if a.quick else 6
    noises = ("lapis_day",) if a.quick else (None, "lapis_day", "lapis_dusk", "lapis_night")
    variants = a.variants.split(",")
    fields = ["scene", "noise", "variant", "T_raw", "subset", "tiles", "bm_mean", "it1", "it2", "mean",
              "median", "p95", "gt1px", "across_med", "across_p95", "across_gt1px", "lock_pp", "unobs", "seconds"]
    with open(a.out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=fields)
        wr.writeheader()
        # disc radius and speed (raw px, raw px/frame): slow, and fast = beyond what the coarsest tile resolves
        scenes = SCENES + [("objtex_r60_v2.5", _chart("noise_texture"), 4, 512, (60.0, (2.5, -1.5))),
                           ("objtex_r60_v8.0", _chart("noise_texture"), 4, 512, (60.0, (8.0, -5.0)))]
        for name, build, K, size, extra in scenes:
            for noise in noises:
                T_raw = NOISE_T[noise]
                bursts = []
                for si, seed in enumerate(seeds):
                    kw = dict(extra) if isinstance(extra, dict) else {}
                    if name == "photo_kodak":
                        margin = honest.required_margin(400, 700, 1, 8.0)
                        h, w = kodak_sizes(1, margin)
                        h, w = h // 32 * 32, w // 32 * 32
                        hr = _kodak(si * 7 + 2)(512, 768, seed)
                        key = f"{name}_{noise}_{seed}_{n}_S{SUPER}"
                        b = cached_burst(key, lambda: honest.make_burst(hr, h, w, n, seed, K=1, noise=noise,
                                                                        margin=margin, S=SUPER, **kw))
                    else:
                        h = w = size
                        mrg = 600 if isinstance(extra, tuple) else 400
                        hr = build(h * K + mrg, w * K + mrg, seed)
                        if isinstance(extra, tuple):
                            tex = honest.chart("noise_texture", h * K + mrg, w * K + mrg, seed=seed + 100)
                            kw = {"objects": [{"centre": (200.0, 240.0), "radius": extra[0], "content": tex}],
                                  "obj_velocity": [extra[1]]}
                        key = f"{name}_{noise}_{seed}_{n}_S{SUPER}"
                        b = cached_burst(key, lambda: honest.make_burst(hr, h, w, n, seed, K=K, noise=noise,
                                                                        S=SUPER, **kw))
                    occl = [b["occlusion"][k] | b["on_object"] for k in range(n)]
                    bursts.append((b, occl))
                for variant in variants:
                    t0 = time.time()
                    rows = []
                    pre = NOISE_PRESET_VALUES.get(noise)
                    for b, occl in bursts:
                        clean0 = b["clean"][0]
                        obs = observable(clean0, T_raw, pre)
                        rows += run_one(b["raw"], b["flows"], occl, b["on_object"], b["black"][0], b["white"], variant, T_raw,
                                        a.edge, obs)
                    secs = time.time() - t0
                    for subset in SUBSETS:
                        s = summarise(rows, subset)
                        if s is None:
                            continue
                        r = {"scene": name, "noise": noise or "none", "variant": variant, "T_raw": T_raw,
                             "subset": subset, "seconds": round(secs, 1), **{k: round(v, 4) for k, v in s.items()}}
                        wr.writerow(r)
                        fh.flush()
                        print(f"{name:12s} {r['noise']:11s} {variant:9s} T{T_raw:<3d} {subset:6s} "
                              f"n={s['tiles']:5d} BM {s['bm_mean']:.3f} ICA {s['it1']:.3f}/{s['it2']:.3f}/"
                              f"{s['mean']:.3f} med {s['median']:.3f} p95 {s['p95']:.3f} >1px {s['gt1px']:.3f} "
                              f"across {s['across_med']:.3f}/{s['across_p95']:.3f}/{s['across_gt1px']:.3f} "
                              f"lock {s['lock_pp']:.3f} unobs {s['unobs']:.2f}", flush=True)


if __name__ == "__main__":
    main()
