# SPDX-License-Identifier: Apache-2.0
"""Kernel view after Fig. 6 of Wronski et al. 2019: every sample of the burst is drawn as a small stroke in the shape of its merge kernel, whole RGB sites instead of
separate colours, kernels made narrow on purpose. Round dabs = no direction, strokes = the merge believes in an edge there.

  python bench/kernel_view.py --net WORK/kernel_1x.pt --out DIR [--wide 1.25] [--stats] BURST_DIR[:y,x] ...     y, x: centre of the crop as a share of the image
"""
import argparse, glob, math, os, sys
import numpy as np, torch
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [R + "/train", R]
import pkn                                                                   # noqa: E402
from pkn import analytic, features, gat, pipeline, quad_mean                 # noqa: E402


def kernels(z, net, wide):
    """Kernels of every frame (N, 3, h, w) today and with the network (its kernel change is one map for all frames)."""
    a, b, J = z["a"], z["b"], z["J"]
    G = quad_mean(gat(J, a[:, None], b[:, None]))
    Om, feat = analytic(G, {k: v.view(-1, 1, 1, 1) for k, v in z["p"].items()})
    Rc = torch.nn.functional.avg_pool2d(z["r"][:, 1:].sum(1, keepdim=True), 2)[:, 0]
    with torch.no_grad():
        M = net(features(G[:, 0], quad_mean(J[:, 0]), a, b, feat[:, 0], Rc))[0][0]
    L = math.log(wide); m1, m2, m3 = torch.exp(M[0].clamp_max(L)), M[1], torch.exp(M[2].clamp_max(L)); xx, xy, yy = Om[0].unbind(1)
    return Om[0].numpy(), torch.stack([m1 * m1 * xx, m1 * (m2 * xx + m3 * xy), m2 * m2 * xx + 2 * m2 * m3 * xy + m3 * m3 * yy], 1).numpy()


def shape(o):
    """Elongation (long / short axis) and direction of the long axis, radians."""
    xx, xy, yy = o; r = np.sqrt((xx - yy) ** 2 + 4 * xy ** 2); s = xx + yy
    return np.sqrt((s + r) / np.maximum(s - r, 1e-9)), 0.5 * np.arctan2(2 * xy, xx - yy)


def draw(z, Om, y0, x0, n, up=10, narrow=0.45):
    """n x n raw px from (y0, x0), up x: normalised convolution of the RGB sites with narrow kernels, nearest stroke wins where nothing reaches."""
    J, fl, r = z["J"][0].numpy(), z["flow"][0].numpy(), z["r"][0].numpy(); N, H, W = J.shape
    y, x = np.mgrid[:n * up, :n * up]; y, x = y0 + (y + .5) / up - .5, x0 + (x + .5) / up - .5
    qh, qw = H // 2, W // 2; Q = []; V = []
    for k in range(N):
        rgb = np.stack([J[k, ::2, ::2], (J[k, ::2, 1::2] + J[k, 1::2, ::2]) / 2, J[k, 1::2, 1::2]], -1)
        iy, ix = np.clip(np.rint(y).astype(int), 0, H - 1), np.clip(np.rint(x).astype(int), 0, W - 1)
        yn, xn, w = (y + fl[k, 1, iy, ix] - .5) / 2, (x + fl[k, 0, iy, ix] - .5) / 2, r[k, iy, ix]
        cy, cx = np.rint(yn).astype(int), np.rint(xn).astype(int)
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                jy, jx = np.clip(cy + dy, 0, qh - 1), np.clip(cx + dx, 0, qw - 1); o = Om[k][:, jy, jx]        # the stroke has the sample's own kernel
                ey, ex = 2 * (cy + dy - yn), 2 * (cx + dx - xn); d = (o[0] * o[2] - o[1] ** 2)
                Q.append(np.log(np.maximum(w, 1e-6)) - .5 * (o[2] * ex * ex - 2 * o[1] * ex * ey + o[0] * ey * ey) / np.maximum(d, 1e-9) / narrow ** 2); V.append(rgb[jy, jx])
    Q = np.array(Q); Q = np.exp(Q - Q.max(0)); num = sum(q[..., None] * v for q, v in zip(Q, V))
    return num / Q.sum(0)[..., None]


def stats(net, wide):
    """Against the kernels of the same scene without noise: false direction where the scene varies less than the noise, wrong direction on edges."""
    import bench.honest_baseline as hb
    out = {}
    for cls in ("photo", "photo2", "flat", "edge"):
        for nz in ("day", "dusk", "night"):
            kind, K, n, ex = hb.CLASSES[cls]; b = hb.burst(cls, nz, 1, 41); J = [(v.astype(float) - 64) / 959 for v in b["raw"][:8]]
            model = pipeline.estimate_noise(J, [(v > 0) & (v < 1023) for v in b["raw"][:8]], pkn.noise.quantisation_floor(1023, 64)); _, z, _ = pkn.prepare(J, model, 1)
            t, l = kernels(z, net, wide); g = b["gt"].astype(np.float32); c = np.empty(g.shape[:2], np.float32)
            c[::2, ::2], c[::2, 1::2], c[1::2, ::2], c[1::2, 1::2] = g[::2, ::2, 0], g[::2, 1::2, 1], g[1::2, ::2, 1], g[1::2, 1::2, 2]
            Gc = quad_mean(gat(torch.from_numpy(c)[None, None], z["a"][:, None], z["b"][:, None])); C, _ = analytic(Gc, {k: v.view(-1, 1, 1, 1) for k, v in z["p"].items()})
            gy, gx = np.gradient(Gc[0, 0].numpy()); mag = np.sqrt(pkn.F.avg_pool2d(torch.from_numpy(gx ** 2 + gy ** 2)[None, None], 5, 1, 2)[0, 0].numpy())
            e0, a0 = shape(C[0, 0].numpy()); s = slice(8, -8); flat, edge = (mag < .3)[s, s], ((mag > 1.0) & (e0 > 1.8))[s, s]; row = [100 * flat.mean(), 100 * edge.mean()]
            for o in (t[0], l[0]):
                e, a = shape(o); d = np.abs((a - a0 + np.pi / 2) % np.pi - np.pi / 2)[s, s]; e = e[s, s]
                row += [100 * (e[flat] > 1.5).mean() if flat.any() else np.nan, 100 * ((d[edge] > np.deg2rad(25)) & (e[edge] > 1.3)).mean() if edge.any() else np.nan, 100 * (e[edge] < 1.3).mean() if edge.any() else np.nan]
            out[cls, nz] = row
            print(f"{cls:8s}{nz:6s} flat {row[0]:.0f}% of the image, edges {row[1]:.0f}% | false direction in flat: today {row[2]:.1f}% net {row[5]:.1f}% | edge direction wrong: {row[3]:.1f}% -> {row[6]:.1f}% | edge missed: {row[4]:.1f}% -> {row[7]:.1f}%", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bursts", nargs="*"); ap.add_argument("--net", required=True); ap.add_argument("--out", default="."); ap.add_argument("--wide", type=float, default=1.25)
    ap.add_argument("--px", type=int, default=56); ap.add_argument("--stats", action="store_true"); a = ap.parse_args()
    torch.set_num_threads(2); pkn.V3, pkn.CHROMA_SCALE = True, 0.5
    c = torch.load(a.net, map_location="cpu"); pkn.Net.CH = c.get("ch", 24); import types
    w = types.SimpleNamespace(path=lambda f: os.path.join(os.path.dirname(a.net), f)); net = pkn.load_net(w, os.path.basename(a.net)[:-3])
    if a.stats: stats(net, a.wide)
    from PIL import Image
    for q in a.bursts:
        d, _, at = q.partition(":"); at = tuple(float(v) for v in at.split(",")) if at else (.5, .5); f = sorted(glob.glob(d + "/*.dng"))[:8]
        J, m, fl = pkn.read_burst(f, 8, 1024, at); model = pipeline.estimate_noise(J, m, fl); s = slice(432, 592); _, z, fin = pkn.prepare([v[s, s] for v in J], model, 1)
        t, l = kernels(z, net, a.wide); y0 = x0 = 80 - a.px // 2; img = fin(pkn.infer(None, z, 1)); wb = 1 / z["white"][0, :, 0, 0].numpy()
        P = [img[y0:y0 + a.px, x0:x0 + a.px].repeat(10, 0).repeat(10, 1), draw(z, t, y0, x0, a.px), draw(z, l, y0, x0, a.px)]; k = np.quantile(P[0][..., 1], .99); name = os.path.basename(d.rstrip("/"))
        Image.fromarray((np.concatenate([np.clip(p * wb / k, 0, 1) ** (1 / 2.2) for p in P], 1) * 255).astype(np.uint8)).save(f"{a.out}/kernels_{name}.png"); print("written", name, flush=True)


if __name__ == "__main__":
    main()
