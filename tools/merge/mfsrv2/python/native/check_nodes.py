# SPDX-License-Identifier: Apache-2.0
"""M2.3: native nodes (C++ twins, Vulkan) against the golden fixtures of M1.10, with the tolerances of the manifest.

align64 / align32 / alignvk: the alignment alone (N8, N9, D35, D43, D45, D47), from the RAW. The other backends take the fixture's
flow, gain, noise model and Monte-Carlo tables and chain everything after them natively (an early error therefore also
shows in every later node).

  python native/check_nodes.py [--backends noisefit,noise,align64,align32,alignvk,cpu64,cpu32,vk] [--drivers kosmickrisp,android] [--only edge_pure] [--validation]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from mfsrv2 import align, coords, grey, kernel, merge, noise, pipeline  # noqa: E402

BUILD = os.path.join(os.path.dirname(ROOT), "host", "build")
ICD = {"kosmickrisp": "/usr/local/share/vulkan/icd.d/libkosmickrisp_icd.json", "moltenvk": "/usr/local/share/vulkan/icd.d/MoltenVK_icd.json"}
MC = pipeline.Options().mc
PHONE = "/data/local/tmp/mfsrv2-nodes"
A_TIE = 1e-4          # |A - 1.9| of the Python draft below which FP32 may decide the edge threshold (Eq.15) the other way
MAX_FAR = 1e-4
MAX_BM_TIES = 5e-3
NOISE_REL = 1e-9       # double, compensated sums against numpy's pairwise ones and LAPACK solves
MAX_TIES = 1e-3       # share of output pixels allowed to be touched by such ties
# How errors are measured where "relative to the value" has no meaning (ledger D49):
#   omega: relative to the smaller eigenvalue of the matrix (the relative error of the weight's exponent), not to each entry,
#          whose off-diagonal one is ~0 on axis-aligned edges
#   gat:   absolute, in noise standard deviations (its unit); only its differences are used
#   num:   relative to max(|num|, 1 % of den): num crosses zero where the signal does
#   num, den: up to MAX_FAR of the values may exceed 1e-4. A weight exp(-q) turns an allowed kernel error of 1e-3 into q * 1e-3,
#          so sums made of far samples only cannot hold 1e-4. The RGB has no such allowance.
# and floors below which the other relative tolerances turn absolute:
NEAR0 = {"mu_": 1e-3, "sigma_": 1e-3, "guide_": 1e-3, "grey_": 1e-3}
PARAMS = ("D_th", "D_tr", "M_th", "T", "k_denoise", "k_detail", "k_shrink", "k_stretch", "s_moving", "s_static", "t")   # sorted


def export(z, entry, d):
    o = entry["options"]
    np.save(f"{d}/raw.npy", z["raw"].astype("<u2"))
    if "raw_noise_area" in z:
        np.save(f"{d}/noise_area.npy", z["raw_noise_area"].astype("<u2"))
    for k in ("flow", "gain", "mc_guide"):
        np.save(f"{d}/{k}.npy", z[k].astype("<f8"))
    kv = dict(zip(PARAMS, z["params"]))
    kv.update({f"a{i}": v for i, v in enumerate(z["noise_a"])})
    kv.update({f"b{i}": v for i, v in enumerate(z["noise_b"])})
    kv.update({f"black{i}": entry["black"] for i in range(4)})
    kv.update(white=entry["white"], s=o["s"], cross_check=int(o["cross_check"]),
              r_max=merge.r_max(len(z["raw"]), o["rmax_scaled"]) if o["rc_rule"] else -1)
    model = noise.NoiseModel(z["noise_a"], z["noise_b"], floor=float(z["noise_floor"]))
    G1, step = grey.grey(z["J"][0], o["grey"])
    nv = grey.noise_var(G1, model, o["grey"])
    ma, mb = model.mosaic()
    kv.update(grey_T=align.grey_tile(int(z["T"]), step), zero_edge=o["edge"] == "zero", grey_gain=grey._GAIN[o["grey"]], mosaic_a=ma, mosaic_b=mb,
              floor=model.floor, **{k: o[k] for k in ("dual", "exposure", "noise_gate", "camera_prior", "consensus")})
    one = align.pyramid_noise(np.ones_like(nv), lambda m: grey.grey(m, o["grey"])[0], o["grey"])
    for i, (v, corr) in enumerate(one):
        kv[f"pyr_gain{i}"], kv[f"pyr_corr{i}"] = v.mean(), corr
    assert o["grey"] in ("fir", "fft"), o["grey"]
    kv["grey_fft"] = o["grey"] == "fft"
    kv.update(per_channel=o["per_channel"], mc_L=MC["L"], mc_trials=MC["trials"])
    with open(f"{d}/params.txt", "w") as fh:
        fh.writelines(f"{k} {float(v)!r}\n" for k, v in kv.items())


def run_android(fx, out, backend, extra=()):
    """The same binary and shaders on the connected phone (host/build_android.sh first; ADB_SERIAL picks one of several)."""
    adb = ["adb"] + (["-s", os.environ["ADB_SERIAL"]] if "ADB_SERIAL" in os.environ else [])
    sh = lambda *c: subprocess.run([*adb, *c], capture_output=True, text=True)
    files = [os.path.join(fx, f) for f in os.listdir(fx) if f.endswith((".npy", ".txt"))]
    for c in (("shell", f"rm -rf {PHONE} && mkdir -p {PHONE}/fx {PHONE}/out"), ("push", os.path.join(BUILD + "-android", "mfsrv2_nodes"), PHONE),
              ("push", os.path.join(BUILD + "-android", "spv"), PHONE), ("push", *files, f"{PHONE}/fx/")):
        r = sh(*c)
        if r.returncode:
            return r
    r = sh("shell", f"cd {PHONE} && chmod +x mfsrv2_nodes && ./mfsrv2_nodes --fixture fx --out out --backend {backend} --spv spv {' '.join(extra)}")
    if r.returncode == 0:
        p = sh("pull", f"{PHONE}/out/.", out)
        r = p if p.returncode else r
    sh("shell", f"rm -rf {PHONE}")
    return r


def compare(name, ref, got, tol, near0):
    """(worst error in units of the tolerance, share of values over it)."""
    kind, t = tol
    if kind == "share":
        s = float((ref != got).mean())
        return s / t, s
    e = np.abs(got - ref)
    if kind == "rel":
        e = e / np.maximum(np.abs(ref), near0)
    t = max(t, 1e-15)
    return float(e.max() / t), float((e > t).mean())


def check(z, entry, d, backend):
    rows = []
    tol = {k: v["tol"] for k, v in entry["arrays"].items()}
    def add(name, ref, got, t=None):
        n0 = next((v for k, v in NEAR0.items() if name.startswith(k)), 1e-30)
        rows.append((name, *compare(name, ref, got.astype(np.float64), t or tol[name], n0)))
    load = lambda n: np.load(f"{d}/{n}.npy")
    a, b = z["noise_a"], z["noise_b"]
    zero = np.where(a > 0, 2 / np.maximum(a, 1e-300) * np.sqrt(np.maximum(0.375 * a * a + b, 0)), 0.0)  # native: minus a constant
    def gat0(g):
        g = g.copy()
        for c, (i, j) in enumerate(((0, 0), (0, 1), (1, 1))):
            g[i::2, j::2] -= zero[c]
        g[1::2, 0::2] -= zero[1]
        return g
    add("J", z["J"][0], load("J_0"), ("abs", 1e-12 if backend == "cpu64" else 1.2e-7))
    saved = [0, 1, 4, 7]
    def omega(k):
        """Compares one kernel map and returns the quads where FP32 decided a threshold tie the other way."""
        S = kernel.structure_tensor(grey.quad(z[f"gat_{k}"])) if f"gat_{k}" in z else None
        if S is None:
            S = kernel.structure_tensor(grey.quad(noise.gat_rggb(z["J"][k], noise.NoiseModel(a, b, floor=float(z["noise_floor"])))))
        ref = z.get(f"omega_{k}")
        if ref is None:
            ref = kernel.covariance(S, dict(zip(PARAMS, z["params"])))
        e = np.abs(load(f"omega_{k}").astype(np.float64) - ref).max(-1)
        half = 0.5 * np.hypot(ref[..., 0] - ref[..., 2], 2 * ref[..., 1])
        e /= 0.5 * (ref[..., 0] + ref[..., 2]) - half
        tie = (e > 1e-3) & (np.abs(kernel.anisotropy(S) - kernel.A_EDGE) < A_TIE)
        rows.append((f"omega_{k}", float(e[~tie].max() / 1e-3), float((e[~tie] > 1e-3).mean())))
        return tie
    touched = np.zeros(z["rgb"].shape[:2], bool)            # output pixels that read a tied quad
    H, W = z["J"].shape[1:]
    s, T = entry["options"]["s"], int(z["T"])
    x, y = coords.out_grid(H, W, s)
    for k in range(len(z["J"])):
        tie = omega(k)
        if tie.any():
            v = z["flow"][k - 1][(coords.nearest_index(y).clip(0, H - 1) // T), (coords.nearest_index(x).clip(0, W - 1) // T)] if k else np.zeros((1, 1, 2))
            qx, qy = (np.clip(np.floor(coords.raw_to_quad(c)), 0, n // 2 - 2).astype(int) for c, n in ((x + v[..., 0], W), (y + v[..., 1], H)))
            touched |= tie[qy, qx] | tie[qy, qx + 1] | tie[qy + 1, qx] | tie[qy + 1, qx + 1]
    for k in saved:
        if entry["options"]["grey"] == "fir":
            add(f"grey_{k}", z[f"grey_{k}"], load(f"grey_{k}"))
    add("mu_0", z["mu_0"], load("mu_0"))
    add("sigma_0", z["sigma_0"], load("sigma_0"))
    for k in saved[1:]:
        add(f"guide_{k}", z[f"guide_{k}"], load(f"guide_{k}"))
        if os.path.exists(f"{d}/gat_{k}.npy"):
            add(f"gat_{k}", gat0(z[f"gat_{k}"]), load(f"gat_{k}"), ("abs", 1e-3))
        else:
            add(f"gat_{k}", grey.quad(gat0(z[f"gat_{k}"])), load(f"gatq_{k}"), ("abs", 1e-3))
        add(f"span_{k}", z[f"span_{k}"], load(f"span_{k}"))
        R = load(f"R_{k}")
        out = R < 0                                         # match outside the frame: r must be 0 there
        if z[f"r_{k}"][out].any():
            rows.append((f"R_{k} outside", np.inf, float(out.mean())))
        add(f"R_{k}", np.where(out, 0, z[f"R_{k}"]), np.where(out, 0, R))
        add(f"r_{k}", z[f"r_{k}"], load(f"r_{k}_final"))
    for k in ("Rc", "fallback"):
        add(k, z[k], load(k))
    for k in ("num_moving", "den_moving", "num", "den", "rgb"):
        if k in z:
            ref, got = z[k][~touched], load(k).astype(np.float64)[~touched]
            if k.startswith("num"):
                d_ = np.abs(got - ref) / np.maximum(np.abs(ref), 0.01 * z[k.replace("num", "den")][~touched]).clip(1e-30)
            elif k.startswith("den"):
                d_ = np.abs(got - ref) / np.maximum(ref, 1e-3)
            else:
                add(k, ref, got)
                continue
            far = float((d_ > 1e-4).mean())
            rows.append((k, max(far / MAX_FAR, float(np.quantile(d_, 1 - MAX_FAR)) / 1e-4), far))
    if touched.any():
        rows.append(("threshold ties", float(touched.mean() / MAX_TIES), float(touched.mean())))
    e = load("rgb").astype(np.float64) - z["rgb"]
    return rows, 10 * np.log10(1 / max(np.mean(e * e), 1e-300))


def check_noisefit(z, d):
    """The noise model (N3) against the Python fit of today (fixtures/noise_d121.json); the fixture's is per channel, or the mosaic model in pure mode."""
    load = lambda n: np.load(f"{d}/{n}.npy")
    return [(k, *compare("", z[k], load(k), ("rel", NOISE_REL), 1e-30)) for k in ("noise_a", "noise_b")]


def check_noise(z, d):
    """Monte-Carlo tables against the draft's within their Monte-Carlo error (two independent estimates: sqrt(2) se), 5 se."""
    load = lambda n: np.load(f"{d}/{n}.npy")
    rows = []
    for k in ("mc_mosaic", "mc_guide"):
        e = np.abs(load(k) - z[k]) / (5 * np.sqrt(2) * load(k + "_se") + 1e-9)
        rows.append((k, float(e.max()), float((e > 1).mean())))
    rows.append(("snr", *compare("", z["snr"].reshape(1), load("snr"), ("rel", 1e-2), 1e-30)))
    rows.append(("params", *compare("", z["params"], load("params"), ("rel", 1e-2), 1e-30)))
    return rows


def check_align(z, entry, d):
    """Alignment outputs; returns the rows and the share of tiles whose final vector is more than 0.01 px off."""
    load = lambda n: np.load(f"{d}/{n}.npy")
    rows = [(f"grey_{k}", *compare("", z[f"grey_{k}"], load(f"align_grey_{k}"), ("rel", 1e-4), 1e-3)) for k in (0, 1)]
    rows.append(("gain", *compare("gain", z["gain"], load("gain"), ("rel", 1e-4), 1e-30)))
    n = (z["bm_flow"] != load("bm_flow")).any(-1)
    moved = np.abs(z["flow"] - load("flow")).max(-1) > 0.01
    # whole-pixel vectors must be equal. A tile may differ only where two matches cost the same within FP32 (night_building
    # frame 2: 9e-8 relative) and refinement brings both to the same vector; at most MAX_BM_TIES of the tiles
    rows.append(("bm_flow", float("inf") if (n & moved).any() else float(n.mean()) / MAX_BM_TIES, float(n.mean())))
    for k in [1, 4, 7]:
        if f"ica_flow_{k}" in z:
            rows.append((f"ica_flow_{k}", *compare("", z[f"ica_flow_{k}"], load("ica_flow")[k - 1], ("abs", 0.01), 0)))
    rows.append(("flow", *compare("", z["flow"], load("flow"), ("abs", 0.01), 0)))
    return rows, float((np.abs(z["flow"] - load("flow")).max(-1) > 0.01).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backends", default="noisefit,noise,align64,align32,alignvk,cpu64,cpu32,vk")
    ap.add_argument("--drivers", default="kosmickrisp")
    ap.add_argument("--only")
    ap.add_argument("--validation", action="store_true")
    ap.add_argument("--pulled", help="check outputs pulled from a phone (android/run.sh layout) instead of running")
    ap.add_argument("--native", action="store_true", help="with --compose: tables, SNR and parameters native too")
    ap.add_argument("--compose", action="store_true", help="native alignment feeds the native merge; only the RGB is compared")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    man = json.load(open(os.path.join(ROOT, "fixtures/manifest.json")))["fixtures"]
    runs = [(b, d) for b in a.backends.split(",") for d in (a.drivers.split(",") if b.endswith("vk") else [None])]
    bad = 0
    for key, entry in man.items():
        if a.only and a.only not in key:
            continue
        z = np.load(os.path.join(ROOT, "fixtures/data", key + ".npz"))
        z = {k: z[k] for k in z.files}
        if "num_moving" not in z:
            print(f"{key}: no num_moving / den_moving stored: the multi-frame sums are NOT checked")
        with tempfile.TemporaryDirectory() as fx:
            export(z, entry, fx)
            for backend, drv in runs:
                out = os.path.join(fx, "out")
                shutil.rmtree(out, ignore_errors=True)
                os.makedirs(out)
                if a.pulled:                       # outputs of android/run.sh, pulled from a phone (Test Lab)
                    src = os.path.join(a.pulled, key, ("native" if a.native else "own") if a.compose else backend)
                    if not os.path.isdir(src):
                        bad += 1
                        print(f"{key:32s} {backend:20s} MISSING {src}")
                        continue
                    shutil.rmtree(out)
                    shutil.copytree(src, out)
                    log = open(os.path.join(out, "log.txt")).read()
                    r = subprocess.CompletedProcess([], 0, log, "")
                    drv = os.path.basename(os.path.normpath(a.pulled))
                elif drv == "android":
                    r = run_android(fx, out, backend, ["--native" if a.native else "--own-flow"] * a.compose)
                else:
                    env = dict(os.environ, **({"VK_DRIVER_FILES": ICD[drv]} if drv else {}))
                    r = subprocess.run([os.path.join(BUILD, "mfsrv2_nodes"), "--fixture", fx, "--out", out, "--backend", backend, "--spv",
                                        os.path.join(BUILD, "spv")] + (["--validation"] if a.validation and drv else []) + ["--native" if a.native else "--own-flow"] * a.compose,
                                       env=env, capture_output=True, text=True)
                log = r.stdout + r.stderr
                if r.returncode or "VUID" in log or "Validation Error" in log:
                    bad += 1
                    print(f"{key:32s} {drv or backend:12s} RUN FAILED\n{log[-3000:]}")
                    continue
                if a.compose:
                    e = np.abs(np.load(f"{out}/rgb.npy").astype(np.float64) - z["rgb"])
                    psnr, far = 10 * np.log10(1 / max((e * e).mean(), 1e-300)), float((e > 1 / 1023).mean())
                    bad += psnr < 80
                    print(f"{key:32s} {backend + ' ' + (drv or ''):20s} {'OK  ' if psnr >= 80 else 'FAIL'} RAW to RGB {psnr:.1f} dB, largest difference {e.max():.2e}, "
                          f"{far:.1e} of values off by more than one 10-bit step", flush=True)
                    continue
                if backend in ("noise", "noisefit", "noisefitvk"):
                    rows = check_noise(z, out) if backend == "noise" else check_noisefit({k: np.array(v) for k, v in json.load(open(os.path.join(ROOT, "fixtures/noise_d121.json")))[key].items()}, out)
                    over = [x for x in rows if not x[1] <= 1]
                    bad += bool(over)
                    print(f"{key:32s} {backend + " " + (drv or ""):20s} {"OK  " if not over else "FAIL"} " + ", ".join(f"{n} {w:.2g}" for n, w, _ in rows)
                          + f" x tolerance; {r.stdout.strip()}", flush=True)
                    continue
                if backend.startswith("align"):
                    rows, share = check_align(z, entry, out)
                    over = [x for x in rows if not x[1] <= 1]
                    bad += bool(over)
                    print(f"{key:32s} {backend + ' ' + (drv or ''):20s} {'OK  ' if not over else 'FAIL'} " + ", ".join(f"{n} {w:.2g}" for n, w, _ in rows)
                          + f" x tolerance; {r.stdout.strip()}" + "".join(f"\n      {n}: {w:.3g} x, {s:.2e} of values" for n, w, s in over), flush=True)
                    continue
                rows, psnr = check(z, entry, out, backend)
                over = [x for x in rows if not x[1] <= 1]
                bad += bool(over) or psnr < 80
                worst = max(rows, key=lambda x: x[1])
                print(f"{key:32s} {drv or backend:12s} {'OK  ' if not over and psnr >= 80 else 'FAIL'} {len(rows)} arrays, worst {worst[0]} "
                      f"{worst[1]:.3g} x tolerance, RGB {psnr:.1f} dB" + "".join(f"\n      {n}: {w:.3g} x, {s:.2e} of values" for n, w, s in over), flush=True)
                if a.verbose:
                    print("     ", "  ".join(f"{n} {w:.2g}" for n, w, _ in rows))
                    print("     ", " | ".join(x for x in log.splitlines() if x.startswith("gpu ms")))
    print("all within tolerance" if not bad else f"{bad} runs NOT within tolerance")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
