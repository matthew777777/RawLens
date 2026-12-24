# SPDX-License-Identifier: Apache-2.0
"""Independent baselines, written from scratch (no MFSRv2 merge code), scored against GROUND TRUTH, to check
whether MFSRv2 itself is a sound reference (owner, 2026-12-20: "mfsrv2 may be wrong, check against ground truth").

  bilinear    bilinear demosaic of the reference frame alone
  sa_true     plain shift-and-add: every sample of every frame splatted at its TRUE position with a fixed isotropic
              Gaussian (sigma_k raw px, best of a small sweep reported), per channel, normalised (order 0)
  sa_tile     the same with MFSRv2's estimated tile flow (recorded through the hook)
  mfsrv2      today's MFSRv2 Python merge
  mfsrv2_true MFSRv2 merge with the true flow
usage: baselines.py scenes noises amps corrs   (1x only)
"""
import sys
import numpy as np
from scipy.ndimage import convolve
from common import Hook, normalised, noise_model, scene_burst, scores


def bilinear(J):
    H, W = J.shape
    y, x = np.mgrid[:H, :W]
    masks = [(y % 2 == 0) & (x % 2 == 0), (y + x) % 2 == 1, (y % 2 == 1) & (x % 2 == 1)]
    kg = np.array([[0, 1, 0], [1, 4, 1], [0, 1, 0]]) / 4.0
    krb = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]]) / 4.0
    return np.stack([convolve(J * m, k, mode="mirror") for m, k in zip(masks, (krb, kg, krb))], -1)


def shift_add(J, flows, gains, sigma_k, radius=2):
    """Order-0 splat on the reference raw grid. Sample (i, j) of frame k sits at reference position p with
    p + flow_k(p) = (j, i); flow_k is given at reference pixels, so invert it locally: p ~ q - flow_k(q) at q = (j, i)."""
    H, W = J[0].shape
    num, den = np.zeros((H, W, 3)), np.zeros((H, W, 3))
    yy, xx = np.mgrid[:H, :W].astype(float)
    ch = ((yy % 2) + (xx % 2)).astype(int)                  # RGGB: 0 R, 1 G, 2 B
    for Jk, fk, g in zip(J, flows, gains):
        px, py = xx.copy(), yy.copy()
        for _ in range(3):                                  # p + f(p) = q, fixed point with bilinear lookup of f
            from scipy.ndimage import map_coordinates
            fx = map_coordinates(fk[..., 0], [py, px], order=1, mode="nearest")
            fy = map_coordinates(fk[..., 1], [py, px], order=1, mode="nearest")
            px, py = xx - fx, yy - fy
        v = Jk / g
        cx, cy = np.floor(px + 0.5).astype(int), np.floor(py + 0.5).astype(int)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                tx, ty = cx + dx, cy + dy
                ok = (tx >= 0) & (ty >= 0) & (tx < W) & (ty < H)
                w = np.exp(-0.5 * ((tx - px) ** 2 + (ty - py) ** 2) / sigma_k ** 2) * ok
                for c in range(3):
                    m = ok & (ch == c)
                    np.add.at(num[..., c], (ty[m], tx[m]), (w * v)[m])
                    np.add.at(den[..., c], (ty[m], tx[m]), w[m])
    return num / np.maximum(den, 1e-12)


def main():
    scenes, noises, amps, corrs = (a.split(",") for a in sys.argv[1:5])
    for sc in scenes:
        for nz in noises:
            for amp in map(float, amps):
                for corr in map(float, corrs):
                    z = scene_burst(sc, nz, 1, amp, corr)
                    J = normalised(z["raw"]); m = noise_model(J, z["raw"]); gt = z["gt"].astype(float); sp = gt.shape[0] // 2
                    rows = {}
                    rows["bilinear"] = scores(bilinear(J[0]), gt, split=sp)
                    with Hook() as h:
                        o, info, _ = h.run(J, m, 1, flow=lambda k, vt, tf, Jm: vt)
                        rows["mfsrv2"] = scores(o, gt, split=sp)
                        tile = [np.zeros(J[0].shape + (2,))] + [h.used[k] for k in sorted(h.used)]
                        gains = [1.0] + [tf.gain for tf in info["flows"]]
                        rows["mfsrv2_true"] = scores(h.run(J, m, 1, flow=z["flows"].astype(float))[0], gt, split=sp)
                    for name, fl in (("sa_true", z["flows"].astype(float)), ("sa_tile", tile)):
                        best = None
                        for sk in (0.5, 0.7, 1.0):
                            q = scores(shift_add(J, fl, gains, sk), gt, split=sp)
                            if best is None or q["psnr"] > best[1]["psnr"]:
                                best = (sk, q)
                        rows[f"{name}(s{best[0]})"] = best[1]
                    print(f"{sc:8s} {nz:5s} amp {amp:.2f} corr {corr:g}   (absolute dB vs ground truth)", flush=True)
                    for k, q in rows.items():
                        print(f"   {k:14s} psnr {q['psnr']:6.2f}  static {q['static']:6.2f}  wind {q['wind']:6.2f}  chk_wind {q['chk_wind']:.3f} zip_wind {q['zip_wind']:.3f}", flush=True)


if __name__ == "__main__":
    main()
