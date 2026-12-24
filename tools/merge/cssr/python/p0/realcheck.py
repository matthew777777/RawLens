# SPDX-License-Identifier: Apache-2.0
"""P0d real-burst check of the learned motion head (no ground truth): MFSRv2 tile flow vs head flow vs the
single-frame fallback, on the grass / sea / water-bay crops where MFSRv2 shows the wind checker.
Prints the checker level (bench_util.chk: (pi,pi) and (pi,0)/(0,pi) amplitude, lower = cleaner) and the detail kept
(high-band energy off the pattern carriers, % of MFSRv2); saves an eye-check sheet per crop.
usage: realcheck.py [HEAD file]   (env HEAD_SHRINK, default 0.03)
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
from common import Dense, Hook, pipeline, noise
from mhead import DIR, box2, features, predict_fn, _nvar

PROTO = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../mfsrv2/python/bench/out/m2a-prototypes"))
sys.path.insert(0, PROTO)
from real import load, full_noise          # noqa: E402  (MFSRv2 gate-set loader + cached full-frame noise fits)
import bench_util as bu                    # noqa: E402

CROPS = [("foliage_field_153213", 3200, 2304, 256, 16), ("sea_rocks_sea", 1800, 1250, 256, 30), ("water_bay_115802", 1048, 2480, 256, 16)]
PAD = 32


def detail(x):
    y = x.mean(-1); f = np.abs(np.fft.fftshift(np.fft.fft2(y - y.mean()))) ** 2; H, W = y.shape
    v, u = np.meshgrid(np.fft.fftshift(np.fft.fftfreq(H)), np.fft.fftshift(np.fft.fftfreq(W)), indexing="ij"); r = np.hypot(u, v)
    car = lambda a, b: np.hypot(np.abs(u) - a, np.abs(v) - b) < 0.06
    return f[(r > 0.2) & (r < 0.5) & ~car(.5, .5) & ~car(.5, 0) & ~car(0, .5)].sum()


def main():
    import torch
    head = sys.argv[1] if len(sys.argv) > 1 else "head_v2.pt"
    run = predict_fn(torch.load(f"{DIR}/{head}", weights_only=False))
    shrink = float(os.environ.get("HEAD_SHRINK", "0.03"))
    os.makedirs(os.path.join(os.path.dirname(__file__), "out/real"), exist_ok=True)
    only = os.environ.get("CROP"); nf = os.environ.get("FRAMES")
    for name, X, Y, N, F in CROPS:
        if only and only not in name:
            continue
        F = int(nf) if nf else F
        raw, bl, wh, off = load(name, X - PAD, Y - PAD, N + 2 * PAD, F)
        J = [(q.astype(float) - bl) / (wh - bl) for q in raw]
        m = full_noise(name, pipeline.estimate_noise(J, [(q > bl) & (q < wh) for q in raw], noise.quantisation_floor(wh, bl)))
        nv = _nvar(m, J); G0 = box2(J[0]); nvar0 = nv(G0)
        crop = lambda x: x[PAD:-PAD, PAD:-PAD]
        with Hook() as h:
            base, info, _ = h.run(J, m, 1, flow=lambda k, vt, tf, Jm: vt)

            def fn(k, vt, tf, Jm):
                Jk = J[k] / tf.gain
                v = run(features(Jk, G0, base, vt, nv(Jk), nvar0), vt)
                d = v - vt; r = np.hypot(d[..., 0], d[..., 1])[..., None]
                v = vt + d * np.clip(r - shrink, 0, None) / (r + 1e-9)
                mags.append(np.hypot(*(v - vt).transpose(2, 0, 1))[PAD:-PAD, PAD:-PAD].ravel())
                return v
            mags = []
            if os.environ.get("DENSE"):                # our flow drives MFSRv2's rejection too
                h.fn = h.flow = h.sig = None
                with Dense(lambda k, vt, tf, Gn: fn(k, vt, tf, None)) as dn:
                    o, io = dn.run(J, m, 1)
                print(f"   r_mean MFSRv2 {np.mean(info['r_mean']):.3f}  ours {np.mean(io['r_mean']):.3f}", flush=True)
            else:
                o = h.run(J, m, 1, flow=fn)[0]
            mg = np.concatenate(mags)
        im = {"single": crop(info["pre_single"]), "MFSRv2": crop(base), "head": crop(o)}
        c = {k: bu.chk(v)[:2] for k, v in im.items()}
        dt = {k: 100 * detail(v) / detail(im["MFSRv2"]) for k, v in im.items()}
        print(f"{name:22s} " + "  ".join(f"{k} chk {c[k][0]:.4f}/{c[k][1]:.4f} det {dt[k]:.0f}%" for k in im)
              + f"  | correction px p50 {np.median(mg):.3f} p90 {np.percentile(mg, 90):.3f}", flush=True)
        ev = 0.8 / max(np.quantile(im["MFSRv2"][..., 1], 0.97), 1e-4); z = 2; w = 128; y0 = x0 = (N - w) // 2
        sheet = Image.new("RGB", (3 * (w * z + 6), w * z + 18)); dr = ImageDraw.Draw(sheet)
        for i, (k, a) in enumerate(im.items()):
            g = (np.clip(a[y0:y0 + w, x0:x0 + w] * ev, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
            sheet.paste(Image.fromarray(g).resize((w * z, w * z), Image.NEAREST), (i * (w * z + 6), 18)); dr.text((i * (w * z + 6) + 4, 3), k, fill=(255, 255, 255))
        sheet.save(os.path.join(os.path.dirname(__file__), f"out/real/{name}_{head[:-3]}.png"))


if __name__ == "__main__":
    main()
