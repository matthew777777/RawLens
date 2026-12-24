# SPDX-License-Identifier: Apache-2.0
"""Emit the Vulkan compute passes for an HGF-U checkpoint (unified.py). One 2x2 cell = one invocation.

The colour layout is a push constant (blk = 1/2/3 for Bayer/Quad/Nona, off = oy*16+ox on an RGGB base), so one
shader set serves every pattern and phase. Masked inputs are formed per tap as three colour-masked copies of the
cell's four samples, so each 13-channel conv is three mat4 products per tap and output group.
Pass 0: RAW -> sqrt cell (stored for the tail), head 3x3.  Pass 1..depth: Blocks.  Last: prior + skip 3x3 + tail 1x1.
Runner: run.cpp with the extra arguments BLOCK OFFSET NOISE_A NOISE_B (OFFSET = canonical oy'*16+ox', unified.canon_offset);
cell images are (W/2+1) x (H/2+1) so odd offsets are covered.
"""
import argparse, os, subprocess, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unified import HGFU, load_u
from gen import mat, num, gate, images, conv

HDR = """#version 460
// SPDX-License-Identifier: Apache-2.0
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x=8, local_size_y=8) in;
layout(push_constant) uniform P { ivec2 size; float black; float scale; int blk; int off; float na; float nb; } pc;
#define V f16vec4
#define M f16mat4
// colours of the four samples of cell q, order (0,0) (1,0) (0,1) (1,1) in (x,y); RGGB base: colour = row parity + column parity
layout(constant_id=0) const int BLK=1;  // 1 Bayer, 2 Quad, 3 Nona (GLES: #define)
// canonical phase: cell q covers original pixels 2q - (off & 1) + {0,1}, whose canonical (RGGB, phase 0) row/col is 2q + (off & ~1)
ivec2 OFF(){ return ivec2(pc.off&15,pc.off>>4); }
ivec4 cols(ivec2 q){ ivec2 e=OFF()&ivec2(~1); ivec2 a=(2*q+e)/BLK, b=(2*q+ivec2(1)+e)/BLK;
 ivec2 lo=a&1, hi=b&1; return ivec4(lo.y+lo.x, lo.y+hi.x, hi.y+lo.x, hi.y+hi.x); }
// pixel index kept in range by whole colour periods (unified.phase_clamp)
ivec2 pclamp(ivec2 i, ivec2 n){ const int P=2*BLK; i=mix(i, i+P*((-i+P-1)/P), lessThan(i,ivec2(0))); return mix(i, i-P*((i-n+P)/P), greaterThanEqual(i,n)); }
V msk(ivec4 c, int k){ return V(equal(c,ivec4(k))); }
// sqrt(noise std) of a cell from its sqrt samples
float16_t sn(V v){ vec4 m=vec4(v)*abs(vec4(v)); return float16_t(sqrt(sqrt(pc.na*max(dot(m,vec4(.25)),0.)+pc.nb))); }
"""


def masked_conv(w, G, fetch, b, outs="a", prior=False):
    """w[o][13][3][3] on the masked input of the cell taps: per sample, the weight column of its colour is selected,
    so a tap costs four vec4 FMAs per output group. fetch(x,y) -> GLSL ivec2 cell expr. prior: also sum the
    measured samples per colour into ps/pm (fp32)."""
    for y in range(3):
        for x in range(3):
            b.append(f" {{ ivec2 t={fetch(x - 1, y - 1)}; v=c_at(t); ivec4 k=cols(t); bvec4 e0=equal(k,ivec4(0)), e1=equal(k,ivec4(1)); float16_t s=sn(v);")
            if prior:
                b.append("  vec4 m0=vec4(e0), m1=vec4(e1), m2=vec4(equal(k,ivec4(2))), f=vec4(v); ps+=vec3(dot(f,m0),dot(f,m1),dot(f,m2)); pm+=vec3(dot(m0,vec4(1)),dot(m1,vec4(1)),dot(m2,vec4(1)));")
            for o in range(G):
                col = lambda c, i: f"V({','.join(num(w[o*4+j, c*4+i, y, x]) for j in range(4))})"
                terms = "+".join(f"(e0.{'xyzw'[i]}?{col(0, i)}:e1.{'xyzw'[i]}?{col(1, i)}:{col(2, i)})*v.{'xyzw'[i]}" for i in range(4))
                b.append(f"  {outs}{o}+={terms}+V({','.join(num(w[o*4+j, 12, y, x]) for j in range(4))})*s;")
            b.append(" }")


def generate(net):
    W = net.cfg["width"]; G = W // 4; kind = net.cfg["kind"]; sh = []
    n = lambda t: t.detach().cpu().numpy().astype(np.float64)
    tf = lambda i, x, y: f"V(texelFetch(s{i},clamp(p+ivec2({x},{y}),ivec2(0),hi),0))"
    nb = lambda x, y: f"clamp(p+ivec2({x},{y}),ivec2(0),hi)"
    open_ = "void main(){ ivec2 p=ivec2(gl_GlobalInvocationID.xy), hi=pc.size-1; if(any(greaterThan(p,hi))) return; V v;\n"
    raw = ("layout(binding=0) uniform highp usampler2D raw;\n"
           "V c_at(ivec2 q){ ivec2 n=textureSize(raw,0), o=2*q-(OFF()&1); vec4 r=vec4(texelFetch(raw,pclamp(o,n),0).r,texelFetch(raw,pclamp(o+ivec2(1,0),n),0).r,\n"
           "  texelFetch(raw,pclamp(o+ivec2(0,1),n),0).r,texelFetch(raw,pclamp(o+ivec2(1),n),0).r);\n"
           " r=(r-pc.black)*pc.scale; return V(sign(r)*sqrt(abs(r))); }\n")
    b = [f" V a{o}=V(0);" for o in range(G)]
    masked_conv(n(net.head.weight), G, nb, b)
    b += [f" imageStore(d{o},p,{gate(net.gate, o)});" for o in range(G)] + [f" imageStore(d{G},p,c_at(p));"]
    sh.append(("head", HDR + raw + images(G + 1, 1, "out") + open_ + "\n".join(b) + "\n}\n"))
    for k, bl in enumerate(net.body):  # same as gen.py
        b = [f" V x{o}={tf(o,0,0)};" for o in range(G)] + [f" V a{o}=V(0);" for o in range(G)]
        if kind == "full":
            b += [f" a{o}=x{o};" for o in range(G)]; conv(n(bl.f[0].weight), "a", G, 1, b, tf)
        else:
            w = n(bl.f[0].weight); K = w.shape[2]
            for o in range(G):
                for y in range(K):
                    for x in range(K):
                        s = f"x{o}" if x == y == K // 2 else tf(o, x - K // 2, y - K // 2)
                        if kind == "g4": b.append(f" a{o}+={mat(w[o*4:o*4+4, :, y, x])}*{s};")
                        else: b.append(f" a{o}+=V({','.join(num(w[o*4+c, 0, y, x]) for c in range(4))})*{s};")
            m = n(bl.f[1].weight)[:, :, 0, 0]
            b += [f" V o{o}=x{o}" + "".join(f"+{mat(m[o*4:o*4+4, i*4:i*4+4])}*a{i}" for i in range(G)) + ";" for o in range(G)]
            b += [f" a{o}=o{o};" for o in range(G)]
        b += [f" imageStore(d{o},p,{gate(bl.gate, o)});" for o in range(G)]
        sh.append((f"block{k}", HDR + images(G, 0, "in") + images(G, G, "out") + open_ + "\n".join(b) + "\n}\n"))
    # tail: r<c> = 4 outputs of colour c (cell positions). base + skip(masked 13ch 3x3) + tail(1x1 on features)
    cat = f"V c_at(ivec2 q){{ return V(texelFetch(s{G},q,0)); }}\n"
    b = [" V a0=V(0),a1=V(0),a2=V(0); vec3 ps=vec3(0), pm=vec3(0);"]
    conv(n(net.tail.weight), "a", G, 0, b, tf)
    masked_conv(n(net.skip.weight), 3, nb, b, prior=True)
    b += [" V c=c_at(p); ivec4 k=cols(p); vec3 pr=ps/max(pm,vec3(1));"]
    b += [f" vec4 u{c}=vec4(a{c})+mix(vec4(pr[{c}]),vec4(c),vec4(equal(k,ivec4({c})))); u{c}=max(u{c},vec4(0)); u{c}*=u{c};" for c in range(3)]
    b += [" ivec2 q=p*2-(OFF()&1), n=imageSize(d0);"]
    b += [f" if(all(greaterThanEqual(q+ivec2({dx},{dy}),ivec2(0)))&&all(lessThan(q+ivec2({dx},{dy}),n))) imageStore(d0,q+ivec2({dx},{dy}),vec4(u0.{c},u1.{c},u2.{c},1));"
          for c, (dx, dy) in zip("xyzw", ((0, 0), (1, 0), (0, 1), (1, 1)))]
    sh.append(("tail", HDR + images(G + 1, 0, "in") + cat + images(1, G + 1, "out") + open_ + "\n".join(b) + "\n}\n"))
    return sh


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--ckpt"); a.add_argument("--cfg", help="width,depth,kind with random weights"); a = a.parse_args()
    if a.ckpt:
        net = load_u(a.ckpt)
    else:
        w, d, k = a.cfg.split(","); torch.manual_seed(0); net = HGFU(int(w), int(d), k, 0, True)
        for p in net.parameters(): p.data += .02 * torch.randn_like(p)
    os.makedirs(a.out, exist_ok=True); names = []
    if not a.ckpt: torch.save(dict(net=net.state_dict(), cfg=net.cfg), f"{a.out}/net.pt")  # for parity_u.py
    for name, src in generate(net):
        f = f"{a.out}/{name}.comp"; open(f, "w").write(src); names.append(name)
        subprocess.check_call(["glslc", "-O", "--target-env=vulkan1.1", f, "-o", f"{a.out}/{name}.spv"])
    open(f"{a.out}/passes.txt", "w").write(f"{net.cfg['width']} {len(names)}\n" + "\n".join(names) + "\n"); print(net.cfg, round(net.macs_per_pixel()), "MAC/px")
