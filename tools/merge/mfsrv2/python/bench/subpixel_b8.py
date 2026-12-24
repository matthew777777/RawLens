# SPDX-License-Identifier: Apache-2.0
"""B8 (M1.9, time-boxed): sub-pixel alignment variants on the same block-matching result.

  ica      IPOL: 3 inverse-compositional Lucas-Kanade iterations (current)
  ica10    the same, 10 iterations (convergence check)
  parab    separable parabola through the L2 cost at the integer vector and its +-1 neighbours (the quadratic peak
           fit the paper rejected), no ICA
  parab+ica  parabola as the start of 3 ICA iterations
  dft      upsampled DFT cross-correlation per tile (1/16 px, Guizar-Sicairos 2008 idea), no ICA: an oracle-like seed
  dft+ica  DFT peak as the start of 3 ICA iterations

Scored like align_epe.py (static tiles, observable ones only): EPE median / p95, share > 1 px, pixel locking
(peak-to-peak of the mean x error binned by the true sub-pixel phase), time per frame pair.

  python bench/subpixel_b8.py
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from bench import align_epe as A  # noqa: E402
from mfsrv2 import align, grey, noise  # noqa: E402

VARIANTS = ("ica", "ica10", "parab", "parab+ica", "dft", "dft+ica")
SCENES = ("texture", "photo_kodak", "text", "edge", "roll", "siemens")
NOISES = ("lapis_day", "lapis_dusk")


def parabola(G1, Gn, T, u):
    """Integer tile vectors u (grey px) -> u + separable parabola vertex of the L2 cost, clamped to +-0.5."""
    ny, nx, ys, xs, mask = align._tile_grid(*G1.shape, T)
    ref = G1[ys, xs]
    valid = align._common(Gn, ys, xs, mask, [u - 1, u + 1], "mask")
    c = {}
    for d in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        c[d] = align._dist(ref, Gn, ys, xs, u + np.array(d), valid, 2, "mask")
    out = u.astype(np.float64).copy()
    for ax, (lo, hi) in enumerate((((-1, 0), (1, 0)), ((0, -1), (0, 1)))):
        den = c[lo] - 2 * c[(0, 0)] + c[hi]
        off = np.where(den > 0, 0.5 * (c[lo] - c[hi]) / np.maximum(den, 1e-30), 0.0)
        out[..., ax] += np.clip(off, -0.5, 0.5)
    return out


def _dft_up(F, up, cy, cx, n):
    """Upsampled inverse DFT of F (T x T) on a (n x n) grid of step 1/up around (cy, cx) (matrix-multiply DFT)."""
    T = F.shape[0]
    k = np.fft.fftfreq(T)
    py = cy + (np.arange(n) - n // 2) / up
    px = cx + (np.arange(n) - n // 2) / up
    Ey = np.exp(2j * np.pi * np.outer(py, k))
    Ex = np.exp(2j * np.pi * np.outer(k, px))
    return np.real(Ey @ F @ Ex), py, px


def dft(G1, Gn, T, u, up=16):
    """Per tile: cross-power spectrum of the reference tile and the frame tile at the integer vector u (Hann
    window), peak refined on a 1/up grid within +-1 px. Returns u + sub-pixel peak (grey px)."""
    ny, nx, ys, xs, mask = align._tile_grid(*G1.shape, T)
    w = np.outer(np.hanning(T), np.hanning(T))
    out = u.astype(np.float64).copy()
    H, W = Gn.shape
    for j in range(ny):
        for i in range(nx):
            if not mask[j, i].all():
                continue
            yy, xx = ys[j, i] + u[j, i, 1], xs[j, i] + u[j, i, 0]
            if yy.min() < 0 or xx.min() < 0 or yy.max() >= H or xx.max() >= W:
                continue
            a, b = G1[ys[j, i], xs[j, i]], Gn[yy, xx]
            Fa, Fb = np.fft.fft2((a - a.mean()) * w), np.fft.fft2((b - b.mean()) * w)
            R = Fb * np.conj(Fa)
            R /= np.maximum(np.abs(R), 1e-12)                     # phase correlation
            cc, py, px = _dft_up(R, up, 0.0, 0.0, 2 * up + 1)
            yi, xi = np.unravel_index(np.argmax(cc), cc.shape)
            out[j, i] += (px[xi], py[yi])
    return out


def run(variant, G1, Gn, T, pn=None):
    gain = align.exposure_gain(G1, Gn, max(T, 16))
    Gn = Gn / gain
    rp, mp = align.pyramid(G1), align.pyramid(Gn)
    u = align.block_match(rp, mp, T, radius=align.RADII_NEAR, noise=pn)   # the near chain (D35) with D47; same for all
    if variant.startswith("ica"):
        return align.ica(G1, Gn, T, u, 10 if variant == "ica10" else 3)[0]
    seed = parabola(G1, Gn, T, u) if variant.startswith("parab") else dft(G1, Gn, T, u)
    return align.ica(G1, Gn, T, seed, 3)[0] if variant.endswith("+ica") else seed


def main():
    rows = []
    scenes = sys.argv[1].split(",") if len(sys.argv) > 1 else SCENES
    for scene in scenes:
        for nz in NOISES:
            T = A.NOISE_T[nz]
            res = {v: [[], [], [], 0.0] for v in VARIANTS}
            for seed in (21, 22):
                try:
                    b = A.cached_burst(f"{scene}_{nz}_{seed}_6_S4", None)
                except TypeError:
                    print(f"  no cached burst {scene} {nz} {seed} (run align_epe.py first)")
                    continue
                J = [(r.astype(np.float64) - 64) / 959 for r in b["raw"]]
                G = [grey.fir_lowpass(j) for j in J]
                nv = grey.noise_var(G[0], noise.NoiseModel(*([c] * 3 for c in A.NOISE_PRESET_VALUES[nz])), "fir")
                pn = align.pyramid_noise(nv, lambda z: grey.grey(z, "fir")[0], "fir")
                obs, _ = A.observable(b["clean"][0], T, A.NOISE_PRESET_VALUES[nz])
                for k in range(1, len(J)):
                    gt = np.array([[b["flows"][k][y * T:(y + 1) * T, x * T:(x + 1) * T].reshape(-1, 2).mean(0)
                                    for x in range(-(-J[0].shape[1] // T))] for y in range(-(-J[0].shape[0] // T))])
                    occ = b["occlusion"][k] | b["on_object"]
                    stat = np.array([[not occ[y * T:(y + 1) * T, x * T:(x + 1) * T].any() for x in range(gt.shape[1])]
                                     for y in range(gt.shape[0])])
                    m = stat.copy()
                    m[:obs.shape[0], :obs.shape[1]] &= obs
                    m[obs.shape[0]:, :] = m[:, obs.shape[1]:] = False
                    for v in VARIANTS:
                        t0 = time.time()
                        f = run(v, G[0], G[k], T, pn)
                        res[v][3] += time.time() - t0
                        e = f - gt
                        res[v][0].append(np.hypot(*e[m].T))
                        res[v][1].append(e[m][:, 0])
                        res[v][2].append(np.mod(gt[m][:, 0], 1.0))
            for v, (es, ex, ph, secs) in res.items():
                if not es or not sum(e.size for e in es):
                    continue
                e, ex, ph = np.concatenate(es), np.concatenate(ex), np.concatenate(ph)
                bins = np.minimum((ph * 8).astype(int), 7)
                by_phase = [ex[bins == q].mean() for q in range(8) if (bins == q).sum() >= 5]
                lock = np.ptp(by_phase) if len(by_phase) > 1 else np.nan
                r = (scene, nz, v, e.size, np.median(e), np.quantile(e, 0.95), (e > 1).mean(), lock, secs / max(len(es), 1))
                rows.append(r)
                print(f"{scene:12s} {nz:10s} {v:10s} n={r[3]:5d} med {r[4]:.3f} p95 {r[5]:.3f} >1px {r[6]:.3f} "
                      f"lock {r[7]:.3f} {r[8]:.2f} s/pair", flush=True)
    import csv
    with open(os.path.join(HERE, "out", f"subpixel_b8{'_' + sys.argv[1].replace(',', '_') if len(sys.argv) > 1 else ''}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "noise", "variant", "tiles", "median", "p95", "gt1px", "lock_pp", "s_per_pair"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
