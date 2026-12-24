# SPDX-License-Identifier: Apache-2.0
"""Whole-chain comparison on known pictures: block CFA -> RGB through the app's previous remosaic (rawr) + Bayer
demosaic, through the HGF-U network used as a remosaic, and through the network directly.
  eval_remosaic.py REF_BINARY OUT_DIR [--sets kodak mcm real] [--limit N] [--noise 0 1e-3]"""
import argparse, os, subprocess
import numpy as np, torch
from common import test_set, metrics, NAMES
from unified import load_u, demosaic_u, cfa_index, masks
a = argparse.ArgumentParser(); a.add_argument("ref"); a.add_argument("tmp"); a.add_argument("--sets", nargs="+", default=["kodak", "mcm", "real"])
a.add_argument("--limit", type=int, default=12); a.add_argument("--noise", nargs="+", type=float, default=[0, 1e-3]); a.add_argument("--quad", default=""); a.add_argument("--hexa", default=""); a.add_argument("--dir", default=os.path.expanduser("~/RawLens-prior/data/hgf")); a = a.parse_args()
torch.set_grad_enabled(False); dev = "mps" if torch.backends.mps.is_available() else "cpu"
quad = load_u(a.quad or f"{a.dir}/u10_quad.pt", dev); hexa = load_u(a.hexa or f"{a.dir}/u10_hexa.pt", dev)
clean, noisy = load_u(f"{a.dir}/u8_w28c.pt", dev), load_u(f"{a.dir}/u7_w28.pt", dev)
net = lambda n, m, blk, na, k=1.: demosaic_u(n, torch.from_numpy(m.astype(np.float32)).to(dev), blk, a=na * k, b=na * .01 * k).cpu().numpy()
bayer = lambda m, na, k=1.: net(noisy if na * k > 2e-5 else clean, m, 1, na, k)
pick = lambda rgb, blk=1: (rgb.transpose(2, 0, 1) * masks(cfa_index(*rgb.shape[:2], blk)).numpy()).sum(0)
half = lambda x: x.reshape(x.shape[0] // 2, 2, x.shape[1] // 2, 2, *x.shape[2:]).mean((1, 3))
BL, WH = 1024, 61440  # fine codes: the comparison is about the method, not about 10-bit rounding


def rawr(m, blk, q):
    f = f"{a.tmp}/m.u16"; np.clip(np.rint(m * (WH - BL) + BL), 0, 65535).astype(np.uint16).tofile(f)
    subprocess.check_call([a.ref, f, str(m.shape[1]), str(m.shape[0]), str(blk), "0", str(q)])
    return (np.fromfile(f, np.uint16).reshape(m.shape).astype(np.float32) - BL) / (WH - BL)


def keep(rgb, m, blk):  # network remosaic that leaves the photosites already carrying the wanted colour as measured
    same = cfa_index(*m.shape, blk) == cfa_index(*m.shape, 1); return np.where(same, m, pick(rgb))


for name in a.sets:
    items = test_set(name)[:a.limit or None]
    for na in a.noise:
        R = {}
        for i, (f, l) in enumerate(items):
            g = l(f); H, W = g.shape[0] // 16 * 16, g.shape[1] // 16 * 16; g = g[:H, :W]
            add = lambda k, x, t: R.setdefault(k, []).append(metrics(x, t))
            for blk, n in ((2, quad), (4, hexa)):
                m = pick(g, blk)
                if na: m = m + np.random.default_rng(i).normal(size=m.shape).astype(np.float32) * np.sqrt(na * np.maximum(m, 0) + na * .01)
                o = net(n, m, blk, na); k = {2: "quad", 4: "4x4 "}[blk]
                add(f"{k} full: rawr+bayer", bayer(rawr(m, blk, 2 if blk == 4 else 1), na), g)
                add(f"{k} full: net remosaic+bayer", bayer(pick(o), 0 if na else 0), g)
                add(f"{k} full: net remosaic keep+bayer", bayer(keep(o, m, blk), na), g)
                add(f"{k} full: net direct", o, g)
                if blk == 4:  # 200 -> 50 MP: truth is the 2x2 area mean
                    t = half(g); s = half(m); q = net(quad, s, 2, na, .25); d = half(o)
                    add("4x4 half: sums+rawr+bayer", bayer(rawr(s, 2, 1), na, .25), t)
                    add("4x4 half: sums+quad net direct", q, t)
                    add("4x4 half: sums+quad net remosaic+bayer", bayer(pick(q), 0), t)
                    add("4x4 half: 4x4 net, area", d, t)
                    add("4x4 half: 4x4 net, area, remosaic+bayer", bayer(pick(d), 0), t)
        print(f"== {name} ({len(items)}) noise {na:g}")
        for k, v in R.items(): print(f"  {k:42s}", " ".join(f"{n} {x:6.2f}" for n, x in zip(NAMES[1:], np.mean(v, 0)[1:])), flush=True)
