# SPDX-License-Identifier: Apache-2.0
"""P0 step 1: with the alignment error delta KNOWN, which use of it helps today's MFSRv2 merge?

  base       MFSRv2 robustness r
  trueflow   merge with the true flow (upper bound of any flow fix)
  reject     r = 0 where |delta| > 0.35 px (oracle yes/no)
  prop       r * s2 / (s2 + (g.delta)^2), point delta (oracle propagated weight, noise-only form)
  prop_loc   same with the local expected Sigma = gauss3(delta delta^T): g^T Sigma g
  splat_pt   kernel covariance + delta delta^T (covariance splat, point)
  splat_loc  kernel covariance + gauss3(delta delta^T) (covariance splat, local expected Sigma)
usage: oracle.py scenes noises scales amps corrs [variants]   (comma lists)
"""
import sys, time
import numpy as np
from scipy.ndimage import gaussian_filter
from common import Hook, normalised, noise_model, scene_burst, scores

ALL = "base,trueflow,reject,prop,prop_loc,splat_pt,splat_loc"


def local(d, sig=3.0):
    return np.stack([gaussian_filter(q, sig, mode="nearest") for q in (d[..., 0] ** 2, d[..., 0] * d[..., 1], d[..., 1] ** 2)], -1)


def point(d):
    return np.stack([d[..., 0] ** 2, d[..., 0] * d[..., 1], d[..., 1] ** 2], -1)


def variant(z, kind):
    clean = z["clean0"].astype(float); a, b = z["noise"]; tf = z["flows"].astype(float)
    g = [np.gradient(clean[..., c]) for c in range(3)]
    s2 = [a * np.clip(clean[..., c], 0, None) + b for c in range(3)]

    def wprop(S):
        return np.mean([s2[c] / (s2[c] + g[c][1] ** 2 * S[..., 0] + 2 * g[c][1] * g[c][0] * S[..., 1] + g[c][0] ** 2 * S[..., 2]) for c in range(3)], 0)
    if kind == "base":
        return {}
    if kind == "trueflow":
        return dict(flow=tf)
    if kind == "reject":
        return dict(fn=lambda k, v, r: (np.hypot(*(v - tf[k]).transpose(2, 0, 1)) <= 0.35).astype(float))
    if kind == "prop":
        return dict(fn=lambda k, v, r: wprop(point(v - tf[k])))
    if kind == "prop_loc":
        return dict(fn=lambda k, v, r: wprop(local(v - tf[k])))
    if kind == "splat_pt":
        return dict(sig=lambda k, v: point(v - tf[k]))
    if kind == "splat_loc":
        return dict(sig=lambda k, v: local(v - tf[k]))
    raise ValueError(kind)


def main():
    scenes, noises, scales, amps, corrs = (a.split(",") for a in sys.argv[1:6])
    kinds = (sys.argv[6] if len(sys.argv) > 6 else ALL).split(",")
    for sc in scenes:
        for nz in noises:
            for s in map(int, scales):
                for amp in map(float, amps):
                    for corr in map(float, corrs):
                        t = time.time(); z = scene_burst(sc, nz, s, amp, corr)
                        J = normalised(z["raw"]); m = noise_model(J, z["raw"]); gt = z["gt"].astype(float)
                        print(f"{sc:8s} {nz:5s} s{s} amp {amp:.2f} corr {corr:g}", flush=True)
                        with Hook() as h:
                            b = None
                            for kind in kinds:
                                o, _, kept = h.run(J, m, s, **variant(z, kind))
                                q = scores(o, gt, split=gt.shape[0] // 2); b = b or q
                                print(f"   {kind:9s} psnr {q['psnr']:6.2f} ({q['psnr'] - b['psnr']:+.2f})  static {q['static'] - b['static']:+.2f}  "
                                      f"wind {q['wind']:6.2f} ({q['wind'] - b['wind']:+.2f})  chk_wind {q['chk_wind']:.3f} zip_wind {q['zip_wind']:.3f}  "
                                      f"kept {kept:.2f}  ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
