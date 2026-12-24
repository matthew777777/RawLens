# SPDX-License-Identifier: Apache-2.0
"""M1.10 golden per-node fixtures: the behaviour spec the native (C++ / Vulkan) pipeline must reproduce (M2).

Five bursts (M1 manifest section 3): three synthetic 256^2 RAW (edge chart, textured planar, local motion) and two
real 512^2 centre crops (wall_buildings_133623, night_building_033221; noise measured on the centre 2048^2 of the first
6 frames, stored as raw_noise_area), 8 frames each, two modes (pure = the
paper / IPOL with every MFSRv2 choice off, mfsrv2 = defaults). The pipeline is replayed node by node exactly as
`pipeline.merge_burst` runs it; the final image must equal that function's output bit for bit, or nothing is written.

Per fixture and mode one `.npz` with every node output (float64). Per-frame nodes are stored for frames 1, 4 and
7 (SAVED_FRAMES); flows, robustness means and the merge itself use all frames. `manifest.json` lists every array
with its shape, SHA-256 and native tolerance (M1 manifest section 3).

  python fixtures/make_fixtures.py [--only name] [--check]     # --check: recompute and compare against the hashes
"""
import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gen import honest  # noqa: E402
from mfsrv2 import align, cfa, grey, kernel, merge, noise, pipeline, robust  # noqa: E402

N_FRAMES, SAVED_FRAMES = 8, (1, 4, 7)
OUT = os.path.join(HERE, "data")
# tolerances of the native pipeline against these arrays (M1 manifest section 3); key = array name prefix
TOL = {"J": ("abs", 0.0), "noise_": ("rel", 1e-12), "mc_": ("rel", 1e-3), "pyr_noise": ("rel", 1e-3), "snr": ("rel", 1e-6), "T": ("abs", 0.0),
       "grey_": ("rel", 1e-4), "bm_flow": ("abs", 0.0), "ica_flow": ("abs", 0.01), "flow": ("abs", 0.01),
       "gain": ("rel", 1e-4), "gat_": ("rel", 1e-4), "omega_": ("rel", 1e-3), "guide_": ("rel", 1e-4),
       "mu_": ("rel", 1e-4), "sigma_": ("rel", 1e-4), "R_": ("abs", 1e-3), "r_": ("abs", 1e-3),
       "span_": ("abs", 0.01), "num": ("rel", 1e-4), "den": ("rel", 1e-4), "Rc": ("abs", 1e-3),
       "fallback": ("share", 1e-3), "rgb": ("abs", 1e-4), "raw": ("abs", 0.0)}


def _synthetic(kind, seed, objects=False):
    n, K = 256, 4
    m = 2 * honest.required_margin(n, n, K, 12 + 4 * np.deg2rad(0.3) * n + 2.5 * N_FRAMES)
    hr = honest.chart(kind, n * K + m, n * K + m, seed=seed)
    ex = {"roll_deg": 0.3}
    if objects:
        ex = {"objects": [{"centre": (128.0, 128.0), "radius": 50.0, "content": hr[::-1, ::-1]}],
              "obj_velocity": [(2.5, 0.75)]}
    b = honest.make_burst(hr, n, n, N_FRAMES, seed, K=K, s=2, noise="lapis_day", S=4, **ex)
    return b["raw"], 64.0, 1023.0, None


def _real(name, half=256, noise_half=1024):
    from mfsrv2 import rawio
    m = json.load(open(os.path.join(os.path.dirname(ROOT), "gate-set/manifest.json")))
    root = os.path.expanduser(m["roots"]["bursts"])
    burst = next(z for z in m["real_bursts"] if z["name"] == name)
    raws, wide, black, white = [], [], None, None
    for f in burst["files"][:N_FRAMES]:
        fr = rawio.read_raw(os.path.join(root, f["path"]))
        img, _ = rawio.cfa.to_rggb(fr.raw, fr.pattern)
        cy, cx = img.shape[0] // 4 * 2, img.shape[1] // 4 * 2
        raws.append(img[cy - half:cy + half, cx - half:cx + half].astype(np.uint16))
        if len(wide) < 6:                              # the noise fit's frames (pipeline.estimate_noise max_frames)
            wide.append(img[cy - noise_half:cy + noise_half, cx - noise_half:cx + noise_half].astype(np.uint16))
        black, white = float(np.mean(fr.black)), fr.white
    return np.stack(raws), black, white, np.stack(wide)


FIXTURES = {
    "edge": lambda: _synthetic("slanted_edge", 51),
    "texture": lambda: _synthetic("noise_texture", 52),
    "motion": lambda: _synthetic("noise_texture", 53, objects=True),
    "wall_buildings_133623": lambda: _real("wall_buildings_133623"),
    "night_building_033221": lambda: _real("night_building_033221"),
}


def replay(J, model, opt):
    """pipeline.merge_burst, node by node, keeping the outputs. Must stay in step with pipeline.py."""
    d = {}
    a, b = model.mosaic()
    if not opt.per_channel:
        model = noise.NoiseModel([a] * 3, [b] * 3, floor=model.floor)
    d["noise_a"], d["noise_b"], d["noise_floor"] = model.a, model.b, np.array(model.floor)
    mcm = noise.monte_carlo(a, b, floor=model.floor, **opt.mc)
    snr, _ = noise.snr(J[0], mcm)
    p = {**noise.schedule(snr), **opt.k}
    T = p["T"]
    d["snr"], d["T"] = np.array(snr), np.array(T)
    d["params"] = np.array([p[k] for k in sorted(p)])
    tables = noise.monte_carlo_guide(model, green_two_samples=opt.per_channel, **opt.mc)
    d["mc_mosaic"] = np.stack([mcm.sigma, mcm.d])
    d["mc_guide"] = np.stack([np.stack([t.sigma, t.d]) for t in tables])
    G1, step = grey.grey(J[0], opt.grey)
    rp, ref = align.pyramid(G1), robust.reference_stats(J[0])
    d["grey_0"], d["mu_0"], d["sigma_0"] = G1, ref.mu, ref.sigma
    acc = merge.Accumulator.empty(J[0].shape, opt.s)
    nv = grey.noise_var(G1, model, opt.grey)
    pn = align.pyramid_noise(nv, lambda z: grey.grey(z, opt.grey)[0], opt.grey) if opt.noise_gate else None
    if pn is not None:
        d["pyr_noise_gain"] = np.array([v.mean() for v, _ in pn])
        d["pyr_noise_corr"] = np.array([c for _, c in pn])
    hess = align.tile_hessian(G1, align.grey_tile(T, step), nv) if (opt.consensus or opt.camera_prior) else None
    flows, bm, gains, rmean = [], [], [], []
    for k, Jn in enumerate(J[1:], start=1):
        Gn = grey.grey(Jn, opt.grey)[0]
        tf = align.register(G1, Gn, align.grey_tile(T, step), step, ref_pyr=rp, edge=opt.edge, exposure=opt.exposure,
                            dual=opt.dual, noise=pn)
        bm.append(tf.bm_flow)
        ica = tf.flow.copy()
        if opt.consensus or opt.camera_prior:
            f = tf.flow / step
            if opt.camera_prior:
                f, _ = align.camera_prior(G1, Gn / tf.gain, align.grey_tile(T, step), f, align.precision(hess, float(nv.mean())))
            if opt.consensus:
                f = align.consensus(f, hess, float(nv.mean()))
            tf = replace(tf, flow=f * step)
        flows.append(tf.flow)
        gains.append(tf.gain)
        if opt.robustness:
            res = robust.robustness(ref, Jn, tf, tables, gain=tf.gain, prior=opt.prior)
            r = res.r
            if opt.cross_check:
                r = robust.cross_tile(r, tf, res.M, lambda t, sp: robust.robustness(
                    ref, Jn, t, tables, gain=tf.gain, prior=opt.prior, span=sp).r)
        else:
            res, r = None, np.ones(J[0].shape)
        om = kernel.kernel_map(Jn, model, p, opt.law, opt.per_channel)
        if k in SAVED_FRAMES:
            d[f"grey_{k}"], d[f"ica_flow_{k}"] = Gn, ica
            d[f"gat_{k}"] = noise.gat_rggb(Jn, model, opt.per_channel)
            d[f"omega_{k}"] = om
            d[f"guide_{k}"] = robust.guide(Jn / tf.gain)
            d[f"r_{k}"] = r
            if res is not None:
                d[f"R_{k}"], d[f"span_{k}"] = res.R, res.M
        merge.accumulate(acc, Jn / tf.gain, tf, om, r)
        rmean.append(float(r.mean()))
    om1 = kernel.kernel_map(J[0], model, p, opt.law, opt.per_channel)
    d["omega_0"] = om1
    rmax = merge.r_max(len(J), opt.rmax_scaled) if opt.rc_rule else None
    d["Rc"] = acc.Rc.copy()
    # before the reference and the Rc rule: with 8 frames pure mode (literal Rmax 8) ends reference-only everywhere,
    # so num / den alone would not test its multi-frame merge
    d["num_moving"], d["den_moving"] = acc.num.copy(), acc.den.copy()
    fb = merge.accumulate_reference(acc, J[0], om1, rmax)
    d["num"], d["den"], d["fallback"] = acc.num, acc.den, fb.astype(np.float64)
    d["rgb"] = merge.divide(acc)
    d["bm_flow"], d["flow"], d["gain"], d["r_mean"] = np.stack(bm), np.stack(flows), np.array(gains), np.array(rmean)
    return d


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def tol_for(name):
    return next((v for k, v in TOL.items() if name.startswith(k)), ("rel", 1e-3))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(HERE, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {"fixtures": {}}
    for name, make in FIXTURES.items():
        if a.only and name != a.only:
            continue
        raw, black, white, wide = make()
        def norm(rs):                                  # masks as the CLI: values below black are valid noise (D16)
            n = [cfa.normalize(r, black, white) for r in rs]
            return [x[0] for x in n], [~(x[1] | x[2]) for x in n]
        J, M = norm(raw)
        # real crops: noise measured on a 2048^2 area around the crop, as the CLI does (too few flat patches inside)
        model = pipeline.estimate_noise(*(norm(wide) if wide is not None else (J, M)),
                                        noise.quantisation_floor(white, black))
        for mode, opt in (("pure", pipeline.pure(s=2)), ("mfsrv2", pipeline.Options(s=2))):
            key = f"{name}_{mode}"
            d = replay(J, model, opt)
            ref, _ = pipeline.merge_burst(J, model, opt)
            if not np.array_equal(ref, d["rgb"]):
                raise SystemExit(f"{key}: replay differs from pipeline.merge_burst by {np.abs(ref - d['rgb']).max():.3g}")
            d["raw"], d["J"] = raw, np.stack(J)
            if wide is not None:
                d["raw_noise_area"] = wide
            entry = {"options": {k: v for k, v in asdict(opt).items() if k != "mc"}, "black": black, "white": white,
                     "arrays": {k: {"shape": list(np.shape(v)), "dtype": str(np.asarray(v).dtype), "sha256": sha(v),
                                    "tol": tol_for(k)} for k, v in d.items()}}
            if a.check:
                old = man["fixtures"].get(key, {}).get("arrays", {})
                bad = [k for k, v in entry["arrays"].items() if old.get(k, {}).get("sha256") != v["sha256"]]
                print(f"{key}: {'OK' if not bad else 'CHANGED ' + ', '.join(bad)}")
                continue
            np.savez(os.path.join(OUT, key + ".npz"), **d)
            man["fixtures"][key] = entry
            print(f"{key}: {len(d)} arrays, SNR {float(d['snr']):.1f}, T {int(d['T'])}, "
                  f"{os.path.getsize(os.path.join(OUT, key + '.npz')) / 2 ** 20:.0f} MiB", flush=True)
    if not a.check:
        man["saved_frames"], man["n_frames"] = list(SAVED_FRAMES), N_FRAMES
        json.dump(man, open(mpath, "w"), indent=1)


if __name__ == "__main__":
    main()
