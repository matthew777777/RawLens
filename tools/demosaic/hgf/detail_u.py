# SPDX-License-Identifier: Apache-2.0
"""Does a network smear? Share of the TRUE luma detail that survives, per frequency band, next to AMaZE.
gain[b] = <out, truth> / <truth, truth> in band b: 1 = detail at full contrast, < 1 = smeared. Unlike band energy it is
blind to noise and false detail; those are listed as rest[b] = rms(out - gain * truth) / rms(truth). faint = the same
gain at .2-.4 c/px on the 50 % least contrasty 32x32 tiles that still hold detail: grass, bark, fabric.
Quad / 4x4: AMaZE runs on the network's remosaic (measured photosites kept), as the app's Bayer route.
  detail_u.py NAME=CKPT[@NOISE_SCALE] ... --kind bayer|quad|hexa [--sets real kodak] [--noise 0 1e-4 1e-3] [--limit 8]"""
import argparse, os
import numpy as np, torch
from common import metrics, test_set
from evaluate import amaze
from unified import KINDS, cfa_index, demosaic_u, load_u, masks

BANDS = ((.05, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5)); W = np.array([.25, .6, .15], np.float32)
luma = lambda v: np.sqrt(np.clip(v, 0, 1)) @ W


def band(y, lo, hi):
    Y = np.fft.rfft2(y); fy = np.fft.fftfreq(y.shape[0])[:, None]; fx = np.fft.rfftfreq(y.shape[1])[None]; r = np.hypot(fy, fx)
    return np.fft.irfft2(Y * ((r >= lo) & (r < hi)), y.shape).astype(np.float32)


def detail(x, g):
    x, g = luma(x)[16:-16, 16:-16], luma(g)[16:-16, 16:-16]; G, R = [], []
    for lo, hi in BANDS:
        a, b = band(x, lo, hi), band(g, lo, hi); e = (b * b).sum() + 1e-9; k = (a * b).sum() / e; G.append(k); R.append(np.sqrt(((a - k * b) ** 2).sum() / e))
    a, b = band(x, .2, .4), band(g, .2, .4); h, w = [n // 32 * 32 for n in a.shape]; t = lambda v: v[:h, :w].reshape(h // 32, 32, w // 32, 32).swapaxes(1, 2).reshape(-1, 1024)
    a, b = t(a), t(b); e = (b * b).mean(1); ok = e > 1e-6  # above an 8-bit truth's own rounding
    sel = ok & (e <= np.median(e[ok])) if ok.any() else ok
    return G + [(a[sel] * b[sel]).sum() / max((b[sel] ** 2).sum(), 1e-9)], R


if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("nets", nargs="+"); p.add_argument("--kind", default="bayer"); p.add_argument("--sets", nargs="+", default=["real", "kodak"])
    p.add_argument("--noise", nargs="+", type=float, default=[0, 1e-4, 1e-3]); p.add_argument("--limit", type=int, default=8); p = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"; torch.set_grad_enabled(False); blk = KINDS[p.kind]; nets = []
    for n in p.nets:
        k, f = n.split("="); f, _, s = f.partition("@"); nets.append((k, load_u(f, dev), float(s or 1)))
    print(f"{p.kind}: true detail kept at .05/.1/.2/.3/.4 c/px and faint | noise+false detail | dB lin srgb luma chroma hard")
    for s in p.sets:
        it = test_set(s); it = it[::max(1, len(it) // p.limit)][:p.limit]
        for na in p.noise:
            R = {}; rng = np.random.default_rng(5)
            for f, ld in it:
                g = ld(f)[:768, :768]; g = g[:g.shape[0] // 24 * 24, :g.shape[1] // 24 * 24]; idx = cfa_index(*g.shape[:2], blk); c = np.take_along_axis(g, idx[..., None], 2)[..., 0]
                if na: c = (c + rng.standard_normal(c.shape) * np.sqrt(na * c + na * .01)).astype(np.float32)
                ct = torch.from_numpy(c).to(dev); O = {k: demosaic_u(n, ct, blk, a=na * q, b=na * .01 * q).cpu().numpy() for k, n, q in nets}
                b = c
                if blk > 1:
                    bi = cfa_index(*c.shape, 1); b = np.where(bi == idx, c, np.take_along_axis(O[nets[0][0]], bi[..., None], 2)[..., 0]).astype(np.float32)
                O["AMaZE"] = amaze(os.path.expanduser("~/RawLens-prior/data/hgf/amaze"), b)
                for k, o in O.items(): R.setdefault(k, []).append((*detail(o, g), metrics(o, g)))
            for k, v in R.items():
                m = [np.mean([q[i] for q in v], 0) for i in range(3)]
                print(f"{s:5s} noise {na:<6g} {k:10s} " + " ".join(f"{q:.2f}" for q in m[0][:5]) + f"  faint {m[0][5]:.2f} | " + " ".join(f"{q:.2f}" for q in m[1]) + " | " + " ".join(f"{q:.2f}" for q in m[2]), flush=True)
