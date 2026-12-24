# SPDX-License-Identifier: Apache-2.0
"""P0c: can we ESTIMATE the non-rigid flow that gave +1.7..+5 dB as an oracle (oracle.py, true flow)?

Per moving frame, dense Lucas-Kanade correction of today's MFSRv2 flow (tile vector at each raw pixel):
grey = 2x2 box of the mosaic (the same (R + 2G + B) / 4 mix at every position, so no CFA phase), Gaussian window,
Tikhonov prior toward the tile vector, step clipped to 1 px, then a significance gate: a correction is kept only
where the drop of the window's squared error it buys, dv^T H dv, is large against the noise of that error.

Targets:
  d_ref   align to the reference frame (the MFSRv2 ledger's -1.6 dB case, here with the gate)
  d_mrg   align to today's merged image (cleaner and less aliased: LK-R / EM idea), one round
  d_val   d_ref candidates (loose gate) kept only where the merge predicts the frame's raw samples better
  d_mrg2  two rounds: merge with the d_mrg flows, align again to that merge, merge
  trueflow  the oracle (upper bound)
usage: p0c.py scenes noises scales amps corrs [variants] [sigma_w] [gate_k]
"""
import os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
from common import Hook, normalised, noise_model, scene_burst, scores


def box2(J):
    """2x2 box of the mosaic at every raw pixel (centre at +1/2, +1/2), shifted back to the pixel centre by
    averaging the 4 boxes that contain it: a 3x3 [1 2 1]^2 / 16 filter, CFA-neutral."""
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    from scipy.ndimage import convolve1d
    return convolve1d(convolve1d(J, k, 0, mode="mirror"), k, 1, mode="mirror")


def luma_of(rgb):
    """Mosaic-equivalent grey of an RGB image (what box2 of its own RGGB mosaic would give)."""
    H, W, _ = rgb.shape
    m = np.empty((H, W))
    m[0::2, 0::2] = rgb[0::2, 0::2, 0]; m[0::2, 1::2] = rgb[0::2, 1::2, 1]
    m[1::2, 0::2] = rgb[1::2, 0::2, 1]; m[1::2, 1::2] = rgb[1::2, 1::2, 2]
    return box2(m)


def prefilter(sigma_pre):
    """1D taps of box2 ([1 2 1] / 4) followed by a Gaussian pre-blur (anti-alias), and its 2D sum of squared taps."""
    k = np.array([1.0, 2.0, 1.0]) / 4.0
    if sigma_pre > 0:
        r = int(np.ceil(3 * sigma_pre)); t = np.arange(-r, r + 1); gk = np.exp(-0.5 * (t / sigma_pre) ** 2); gk /= gk.sum()
        k = np.convolve(k, gk)
    return k, float(np.sum(k ** 2) ** 2)


def lk_refine(Gn, T, v0, nvar, sigma_w=2.0, iters=4, lam=1.0, gate_k=4.0, sigma_pre=0.0, sw2=(6.0 / 16.0) ** 2):
    """Dense LK of frame grey Gn onto target T starting at v0 (H, W, 2), raw px. nvar: per-pixel noise variance of
    one RAW sample of the frame difference (before any filter). sigma_pre: Gaussian anti-alias blur on both greys.
    sw2: 2D sum of squared taps of the whole grey filter = 1 / its noise correlation area.
    Returns the gated flow and the kept fraction."""
    if sigma_pre > 0:
        Gn, T = gaussian_filter(Gn, sigma_pre, mode="nearest"), gaussian_filter(T, sigma_pre, mode="nearest")
    nvar = nvar * sw2                                         # variance of one filtered grey sample
    H, W = T.shape
    y, x = np.mgrid[:H, :W].astype(float)
    f = lambda z: gaussian_filter(z, sigma_w, mode="nearest")
    n_eff = 4 * np.pi * sigma_w ** 2                          # samples in a Gaussian window
    v = v0.copy()
    for _ in range(iters):
        Gw = map_coordinates(Gn, [y + v[..., 1], x + v[..., 0]], order=3, mode="nearest")
        gy, gx = np.gradient(0.5 * (Gw + T)); e = Gw - T
        a, b, d = f(gx * gx), f(gx * gy), f(gy * gy)
        p, q = f(gx * e), f(gy * e)
        reg = lam * nvar / n_eff                              # prior: one window's worth of noise toward v0
        a2, d2 = a + reg, d + reg
        det = a2 * d2 - b * b
        dv = -np.stack([d2 * p - b * q, a2 * q - b * p], -1) / det[..., None]
        v = v0 + np.clip(np.nan_to_num(v + dv - v0), -1.0, 1.0)
    dv = v - v0
    gain = (a * dv[..., 0] ** 2 + 2 * b * dv[..., 0] * dv[..., 1] + d * dv[..., 1] ** 2) * n_eff   # window SSE drop
    # noise of that drop: 2 sqrt(nvar gain) for independent pixels; the filtered grey is correlated over 1 / sw2 pixels
    sd = 2.0 * np.sqrt(nvar * gain / sw2 + 1e-30)
    keep = np.clip((gain - gate_k * sd) / (gate_k * sd + 1e-30), 0.0, 1.0)
    keep = gaussian_filter(keep, 1.0, mode="nearest")
    return v0 + keep[..., None] * dv, float(keep.mean())


SIGMA_PRE = float(os.environ.get("SIGMA_PRE", "0"))
VAL_K = float(os.environ.get("VAL_K", "2"))


def cfa_predict(rgb, v):
    """Predict an RGGB mosaic from a full-band RGB image (raw grid, s=1) whose content sits at q - v(q) in it."""
    H, W, _ = rgb.shape
    y, x = np.mgrid[:H, :W].astype(float)
    ch = np.empty((H, W), int); ch[0::2, 0::2] = 0; ch[0::2, 1::2] = 1; ch[1::2, 0::2] = 1; ch[1::2, 1::2] = 2
    out = np.empty((H, W))
    for c in range(3):
        m = ch == c
        out[m] = map_coordinates(rgb[..., c], [(y - v[..., 1])[m], (x - v[..., 0])[m]], order=3, mode="nearest")
    return out


def validate(Jk, merged, vt, v, nvar, sigma_w=2.0, k=2.0):
    """Model selection on the frame's own raw samples: keep the correction where the merged image (full band, so
    aliasing is part of the prediction, not a disguise for motion) predicts the samples better at v than at vt.
    D = window sum (r_t^2 - r_c^2); under 'tile is right' D ~ N(-S, 4 nvar S), S = window sum (P_c - P_t)^2."""
    Pt, Pc = cfa_predict(merged, vt), cfa_predict(merged, v)
    rt, rc, dl = Jk - Pt, Jk - Pc, Pc - Pt
    g = lambda z, s: gaussian_filter(z, s, mode="nearest")
    D = g(rt * rt - rc * rc, sigma_w)
    emp = os.environ.get("VAL_EMP", "")
    if emp == "1":                         # model error of the merge as predictor counts too: local mean of r_t^2
        nvar = np.maximum(nvar, g(rt * rt, sigma_w))     # (includes the misalignment under test: too strict)
    elif emp == "2":                       # error left after the correction: right size if it is true, larger if false
        nvar = np.maximum(nvar, g(rc * rc, sigma_w))
    var = 4 * g(nvar * dl * dl, sigma_w / np.sqrt(2)) / (4 * np.pi * sigma_w ** 2)   # sum w^2 (.) for Gaussian w
    sd = np.sqrt(var + 1e-30)
    keep = np.clip((D - k * sd) / (k * sd + 1e-30), 0.0, 1.0)
    keep = gaussian_filter(keep, 1.0, mode="nearest")
    return vt + keep[..., None] * (v - vt), float(keep.mean())


def run_variant(h, J, m, s, kind, z, sigma_w, gate_k, base_out):
    a1, b1 = float(np.asarray(m.a).ravel().mean()), float(np.asarray(m.b).ravel().mean())
    G0 = box2(J[0])
    # [1 2 1]^2 / 16 filter: sum of w^2 = (6/16)^2. Floor: burst fits can return b < 0 (MFSRv2 D72), which made the
    # prior negative and the 2x2 solve singular on dark pixels (NaN flow -> empty accumulator).
    nvar0 = np.maximum(a1 * np.clip(G0, 0, None) + b1, max(a1 * 1e-3, 1e-8))          # one raw sample
    _, sw2 = prefilter(SIGMA_PRE)
    kept = []

    def target_from(out):
        return luma_of(out) if out is not None else G0

    def make(target, nv):
        def fn(k, vt, tf, Jm):
            Gn = box2(J[k] / tf.gain)
            v, kp = lk_refine(Gn, target, vt, nv, sigma_w=sigma_w, gate_k=gate_k, sigma_pre=SIGMA_PRE, sw2=sw2)
            kept.append(kp)
            return v
        return fn
    if kind == "d_val":                                   # LK to the reference (loose gate), validated against the merge
        def fv(k, vt, tf, Jm):
            Jk = J[k] / tf.gain
            v, _ = lk_refine(box2(Jk), G0, vt, 2 * nvar0, sigma_w=sigma_w, gate_k=gate_k, sigma_pre=SIGMA_PRE, sw2=sw2)
            nvk = np.maximum(a1 * np.clip(Jk, 0, None) + b1, max(a1 * 1e-3, 1e-8))
            v2, kp = validate(Jk, base_out, vt, v, nvk, sigma_w=sigma_w, k=VAL_K)
            kept.append(kp)
            return v2
        return h.run(J, m, s, flow=fv)[0], float(np.mean(kept))
    if kind == "trueflow":
        return h.run(J, m, s, flow=z["flows"].astype(float))[0], 1.0
    if kind == "d_ref":
        o = h.run(J, m, s, flow=make(G0, 2 * nvar0))[0]
    elif kind in ("d_mrg", "d_mrg2"):
        o = h.run(J, m, s, flow=make(target_from(base_out), nvar0))[0]
        if kind == "d_mrg2":
            o = h.run(J, m, s, flow=make(target_from(o), nvar0))[0]
    else:
        raise ValueError(kind)
    return o, float(np.mean(kept))


def main():
    scenes, noises, scales, amps, corrs = (a.split(",") for a in sys.argv[1:6])
    kinds = (sys.argv[6] if len(sys.argv) > 6 else "trueflow,d_ref,d_mrg,d_mrg2").split(",")
    sigma_w = float(sys.argv[7]) if len(sys.argv) > 7 else 2.0
    gate_k = float(sys.argv[8]) if len(sys.argv) > 8 else 4.0
    for sc in scenes:
        for nz in noises:
            for s in map(int, scales):
                for amp in map(float, amps):
                    for corr in map(float, corrs):
                        t = time.time(); z = scene_burst(sc, nz, s, amp, corr)
                        J = normalised(z["raw"]); gt = z["gt"].astype(float)
                        if os.environ.get("TRUE_NOISE"):          # the generator's (a, b): isolates noise-fit errors
                            from mfsrv2 import noise as nmod
                            fl = nmod.quantisation_floor(1023, 64)
                            m = nmod.NoiseModel(np.full(3, float(z["noise"][0])), np.full(3, float(z["noise"][1]) + fl), source="synthetic", floor=fl)
                        else:
                            m = noise_model(J, z["raw"])
                        print(f"{sc:8s} {nz:5s} s{s} amp {amp:.2f} corr {corr:g}  sigma_w {sigma_w} gate {gate_k} pre {SIGMA_PRE}  noise {'true' if os.environ.get('TRUE_NOISE') else 'fit'}", flush=True)
                        with Hook() as h:
                            base, _, _ = h.run(J, m, s, flow=lambda k, vt, tf, Jm: vt)    # tile flow through the same gather (also records it)
                            tf_ = z["flows"]; hh = gt.shape[0] // (2 * s)
                            print("   tile flow epe wind %.3f static %.3f" % (np.median(np.concatenate([np.hypot(*(h.used[k] - tf_[k]).transpose(2, 0, 1))[hh + 16:-16, 16:-16].ravel() for k in h.used])),
                                  np.median(np.concatenate([np.hypot(*(h.used[k] - tf_[k]).transpose(2, 0, 1))[16:hh - 16, 16:-16].ravel() for k in h.used]))), flush=True)
                            b = scores(base, gt, split=gt.shape[0] // 2)
                            print(f"   {'base':9s} psnr {b['psnr']:6.2f}  static {b['static']:6.2f}  wind {b['wind']:6.2f}  chk_wind {b['chk_wind']:.3f}", flush=True)
                            for kind in kinds:
                                o, kept = run_variant(h, J, m, s, kind, z, sigma_w, gate_k, base)
                                q = scores(o, gt, split=gt.shape[0] // 2)
                                tf_ = z["flows"]; hh = gt.shape[0] // (2 * s)
                                epe = [np.hypot(*(h.used[k] - tf_[k]).transpose(2, 0, 1))[hh + 16:-16, 16:-16] for k in h.used] if kind != "trueflow" else [np.zeros(1)]
                                epe_s = [np.hypot(*(h.used[k] - tf_[k]).transpose(2, 0, 1))[16:hh - 16, 16:-16] for k in h.used] if kind != "trueflow" else [np.zeros(1)]
                                print(f"   {kind:9s} epe wind {np.median(np.concatenate([e.ravel() for e in epe])):.3f} static {np.median(np.concatenate([e.ravel() for e in epe_s])):.3f}  psnr {q['psnr'] - b['psnr']:+.2f}  static {q['static'] - b['static']:+.2f}  "
                                      f"wind {q['wind'] - b['wind']:+.2f}  chk_wind {q['chk_wind']:.3f} zip_wind {q['zip_wind']:.3f}  "
                                      f"kept {kept:.2f}  ({time.time() - t:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
