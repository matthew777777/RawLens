# SPDX-License-Identifier: Apache-2.0
"""Emit the GLES 3.1 compute passes of an HGF-U checkpoint for the app's Bayer path: gen_gles_u.py OUTDIR --ckpt U.pt

Drop-in for gen_gles.py (same passes, textures and window: cell p covers mosaic pixels u_origin + 2p .. + 1 and its
first pixel is red), so the app's canonical Bayer layout is HGF-U's canonical RGGB phase 0 and only four of the
twelve masked input channels are ever non-zero (R p0, G p1, G p2, B p3).  New: the 13th input, sqrt(noise std) with
std = sqrt(u_noise.x * cellmean + u_noise.y) in the balanced, white-normalised units (u_noise = 0: clean), the
per-colour 3x3-cell prior and the denoised measured samples in the tail.

--check runs the reduced arithmetic the shaders use (same matrices, in torch) against unified.demosaic_u.
"""
import argparse, os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gen_gles import HDR, num, vec, mat, SRC, DST, MAIN, gate
from unified import load_u

IN = [0, 5, 6, 11]  # masked channel c*4+p of the measured sample at cell position p (RGGB)
NOISE = "uniform highp vec2 u_noise;  // var = x * mean + y (balanced linear units); 0 = clean\n"
SN = """mediump float sn(V c) {  // sqrt(noise std) of a cell from its sqrt samples
 highp vec4 l = vec4(c) * abs(vec4(c));
 return sqrt(sqrt(max(u_noise.x * max(dot(l, vec4(.25)), 0.) + u_noise.y, 0.)));
}
"""


def reduce(net):
    """The matrices the shaders use (float64): head/skip input columns of the four measured channels, noise column."""
    n = lambda t: t.detach().double().numpy()
    hw, sw = n(net.head.weight), n(net.skip.weight)
    return dict(hc=hw[:, IN], hs=hw[:, 12], sc=sw[:, IN], ss=sw[:, 12], t=n(net.tail.weight)[:, :, 0, 0],
                body=[(n(b.f[0].weight), n(b.f[1].weight)[:, :, 0, 0], n(b.gate.s)) for b in net.body], g=n(net.gate.s))


def generate(net, name):
    W = net.cfg["width"]; G = W // 4; hdr = HDR.replace("gen_gles.py", "gen_gles_u.py") % name; R = reduce(net)
    assert net.cfg["kind"] == "g4" and net.cfg["prelu"] and net.cfg["depth"] % 2 == 0
    at = lambda l, x, y: f"f(p, {l})" if x == y == 0 else f"f(p + ivec2({x}, {y}), {l})"
    out = []
    raw = """uniform highp sampler2D u_raw;
uniform ivec2 u_raw_size;
uniform ivec2 u_origin;        // mosaic position of this window's first (red) pixel
uniform highp vec3 u_balance;  // per-channel gain, white point <= 1
int mirror(int p, int n) {     // keeps the Bayer phase on even sizes
 int t = 2 * (n - 1), q = ((p % t) + t) % t;
 return q < n ? q : t - q;
}
highp float r(ivec2 q) { return texelFetch(u_raw, ivec2(mirror(q.x, u_raw_size.x), mirror(q.y, u_raw_size.y)), 0).r; }
V cell(ivec2 c) {
 ivec2 q = u_origin + 2 * c;
 highp vec4 m = vec4(r(q), r(q + ivec2(1, 0)), r(q + ivec2(0, 1)), r(q + ivec2(1))) * u_balance.rggb;
 return sign(m) * sqrt(abs(m));
}
"""
    b = [f" V a{o} = vec4(0.);" for o in range(G)] + [" V c0 = cell(p);"]
    for y in range(3):
        for x in range(3):
            b.append(" v = c0;" if x == y == 1 else f" v = cell(p + ivec2({x-1}, {y-1}));")
            b.append(" s = sn(v);")
            b += [f" a{o} += {mat(R['hc'][o*4:o*4+4, :, y, x])} * v + {vec(R['hs'][o*4:o*4+4, y, x])} * s;" for o in range(G)]
    b.insert(0, " mediump float s;")
    b += [f" imageStore(u_dst, ivec3(p, {o}), {gate(net.gate, o)});" for o in range(G)] + [f" imageStore(u_dst, ivec3(p, {G}), c0);"]
    out.append(("head", hdr + raw + NOISE + SN + DST + MAIN + "\n".join(b) + "\n}\n"))
    for k, bl in enumerate(net.body):  # as gen_gles.py
        w, m, _ = R["body"][k]; b = []
        for o in range(G):
            b.append(f" V x{o} = {at(o, 0, 0)}, a{o} = {mat(w[o*4:o*4+4, :, 1, 1])} * x{o};")
            b += [f" a{o} += {mat(w[o*4:o*4+4, :, y, x])} * {at(o, x-1, y-1)};" for y in range(3) for x in range(3) if (x, y) != (1, 1)]
        b += [f" x{o} += " + " + ".join(f"{mat(m[o*4:o*4+4, i*4:i*4+4])} * a{i}" for i in range(G)) + ";" for o in range(G)]
        b += [f" imageStore(u_dst, ivec3(p, {o}), {gate(bl.gate, o).replace(f'a{o}', f'x{o}')});" for o in range(G)]
        out.append((f"block{k}", hdr + SRC + DST + MAIN + "\n".join(b) + "\n}\n"))
    # tail: a0/a1/a2 = R/G/B at cell positions p0..p3 (output channel c*4+p)
    b = [" V a0 = vec4(0.), a1 = vec4(0.), a2 = vec4(0.);", " mediump float s;", " highp vec4 ps = vec4(0.);  // prior sums: R, G (two per cell), B"]
    for i in range(G): b += [f" v = {at(i, 0, 0)};"] + [f" a{o} += {mat(R['t'][o*4:o*4+4, i*4:i*4+4])} * v;" for o in range(3)]
    b.append(f" V c = {at(G, 0, 0)};")
    for y in range(3):
        for x in range(3):
            b.append(" v = c;" if x == y == 1 else f" v = {at(G, x-1, y-1)};")
            b.append(" s = sn(v); ps += vec4(v.x, v.y + v.z, v.w, 0.);")
            b += [f" a{o} += {mat(R['sc'][o*4:o*4+4, :, y, x])} * v + {vec(R['ss'][o*4:o*4+4, y, x])} * s;" for o in range(3)]
    b.append(""" highp vec3 pr = ps.xyz / vec3(9., 18., 9.);
 highp vec4 u = max(vec4(a0) + vec4(c.x, pr.x, pr.x, pr.x), vec4(0.));
 highp vec4 g = max(vec4(a1) + vec4(pr.y, c.y, c.z, pr.y), vec4(0.));
 highp vec4 w = max(vec4(a2) + vec4(pr.z, pr.z, pr.z, c.w), vec4(0.));
 u *= u; g *= g; w *= w;
 ivec2 q = 2 * p;
 imageStore(u_rgb, q, vec4(u.x, g.x, w.x, 1.));
 imageStore(u_rgb, q + ivec2(1, 0), vec4(u.y, g.y, w.y, 1.));
 imageStore(u_rgb, q + ivec2(0, 1), vec4(u.z, g.z, w.z, 1.));
 imageStore(u_rgb, q + ivec2(1), vec4(u.w, g.w, w.w, 1.));""")
    out.append(("tail", hdr + SRC + NOISE + SN + "layout(binding = 0, rgba16f) writeonly uniform highp image2D u_rgb;\n" + MAIN + "\n".join(b) + "\n}\n"))
    return out


def emulate(R, mos, na, nb):
    """The shaders' arithmetic in torch (float64, zero padding instead of the window's clamp): mos HW RGGB linear -> HW3."""
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
    m = torch.from_numpy(mos).double()
    c = F.pixel_unshuffle(m[None, None], 2)  # 1,4,h,w in p order
    c = torch.sign(c) * torch.sqrt(c.abs())
    s = torch.sqrt(torch.sqrt((na * (c * c.abs()).mean(1, keepdim=True).clamp(min=0) + nb).clamp(min=0)))
    h = F.conv2d(c, t(R["hc"]), padding=1) + F.conv2d(s, t(R["hs"])[:, None], padding=1)
    x = F.prelu(h, t(R["g"]))
    for w, mm, g in R["body"]:
        a = F.conv2d(x, t(w), padding=1, groups=x.shape[1] // 4)
        x = F.prelu(x + F.conv2d(a, t(mm)[:, :, None, None]), t(g))
    o = F.conv2d(x, t(R["t"])[:, :, None, None]) + F.conv2d(c, t(R["sc"]), padding=1) + F.conv2d(s, t(R["ss"])[:, None], padding=1)
    k = torch.ones(1, 1, 3, 3, dtype=torch.float64)
    pR, pG, pB = (F.conv2d(v, k, padding=1) for v in (c[:, 0:1], c[:, 1:2] + c[:, 2:3], c[:, 3:4]))
    pR, pG, pB = pR / 9, pG / 18, pB / 9
    base = torch.cat([c[:, 0:1], pR, pR, pR, pG, c[:, 1:2], c[:, 2:3], pG, pB, pB, pB, c[:, 3:4]], 1)
    return (F.pixel_shuffle(o + base, 2)[0].clamp(min=0) ** 2).permute(1, 2, 0).numpy()


def check(path):
    from unified import demosaic_u, cfa_index, masks
    from common import test_set
    torch.set_grad_enabled(False); net = load_u(path, "cpu"); R = reduce(net)
    gt = test_set("kodak")[3][1](test_set("kodak")[3][0])[:256, :256]
    M = masks(cfa_index(256, 256, 1)).numpy(); mos = (gt.transpose(2, 0, 1) * M).sum(0).astype(np.float32)
    for na in (0., 1e-3):
        nb = na * .01; mm = mos + (np.random.default_rng(0).normal(size=mos.shape) * np.sqrt(na * mos + nb)).astype(np.float32) if na else mos
        ref = demosaic_u(net, torch.from_numpy(mm), 1, a=na, b=nb).numpy(); em = emulate(R, mm.astype(np.float64), na, nb)
        d = np.abs(ref - em)[48:-48, 48:-48]
        print(f"noise {na:g}: interior max |torch - shader math| {d.max():.2e}, PSNR {10*np.log10(1/max((d**2).mean(),1e-30)):.1f} dB")


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out", nargs="?"); a.add_argument("--ckpt", required=True); a.add_argument("--check", action="store_true"); a = a.parse_args()
    if a.check: check(a.ckpt)
    if a.out:
        net = load_u(a.ckpt, "cpu"); os.makedirs(a.out, exist_ok=True)
        for name, src in generate(net, os.path.basename(a.ckpt)): open(f"{a.out}/{name}.glsl", "w").write(src)
