# SPDX-License-Identifier: Apache-2.0
"""Emit the Vulkan compute passes for a checkpoint. One 2x2 Bayer cell = one invocation.

Feature maps: width/4 rgba16f images at cell resolution. Weights are fp16 constants in the shader.
Pass 0: RAW -> sqrt, head 3x3.   Pass 1..depth: one Block each.   Last: tail 1x1 + skip 3x3, square, write RGB.
"""
import argparse, os, subprocess, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model import HGF, load_net

HDR = """#version 460
// SPDX-License-Identifier: Apache-2.0
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
layout(local_size_x=8, local_size_y=8) in;
layout(push_constant) uniform P { ivec2 size; float black; float scale; } pc;
#define V f16vec4
#define M f16mat4
"""
num = lambda v: ("%.5g" % v) + ("" if any(ch in "%.5g" % v for ch in ".e") else ".") + "hf"


def mat(a):  # a[out4][in4] -> column-major constructor
    return "M(" + ",".join(num(a[o, i]) for i in range(4) for o in range(4)) + ")"


def conv(w, out, srcs, pad, body, fetch):
    """dense conv: w[o][i][k][k]; emits out<j> += M * src"""
    O, I, K, _ = w.shape
    for y in range(K):
        for x in range(K):
            for i in range(I // 4):
                body.append(f" v={fetch(i, x - pad, y - pad)};")
                for o in range(O // 4):
                    body.append(f" {out}{o}+={mat(w[o*4:o*4+4, i*4:i*4+4, y, x])}*v;")


def gate(g, o):
    if g.s is None: return f"max(a{o},V(0))"
    s = g.s.detach().cpu().numpy()[o * 4:o * 4 + 4]
    return f"(max(a{o},V(0))+min(a{o},V(0))*V({','.join(num(v) for v in s)}))"


def images(n, b0, kind):
    if kind == "in": return "".join(f"layout(binding={b0+i}) uniform mediump sampler2D s{i};\n" for i in range(n))
    return "".join(f"layout(binding={b0+i},rgba16f) uniform writeonly mediump image2D d{i};\n" for i in range(n))


def generate(net):
    W = net.cfg["width"]; G = W // 4; kind = net.cfg["kind"]; sh = []
    n = lambda t: t.detach().cpu().numpy().astype(np.float64)
    tf = lambda i, x, y: f"V(texelFetch(s{i},clamp(p+ivec2({x},{y}),ivec2(0),hi),0))"
    raw = ("layout(binding=0) uniform highp usampler2D raw;\n"
           "V cell(ivec2 q){ q*=2; vec4 r=vec4(texelFetch(raw,q,0).r,texelFetch(raw,q+ivec2(1,0),0).r,texelFetch(raw,q+ivec2(0,1),0).r,texelFetch(raw,q+ivec2(1),0).r);\n"
           " r=(r-pc.black)*pc.scale; return V(sign(r)*sqrt(abs(r))); }\n")
    open_ = "void main(){ ivec2 p=ivec2(gl_GlobalInvocationID.xy), hi=pc.size-1; if(any(greaterThan(p,hi))) return; V v;\n"
    # head: also stores the packed sqrt mosaic for the last pass
    b = [f" V a{o}=V(0);" for o in range(G)] + [" V c0=cell(p);"]
    w = n(net.head.weight)
    for y in range(3):
        for x in range(3):
            b.append(" v=c0;" if x == y == 1 else f" v=cell(clamp(p+ivec2({x-1},{y-1}),ivec2(0),hi));")
            b += [f" a{o}+={mat(w[o*4:o*4+4, :, y, x])}*v;" for o in range(G)]
    b += [f" imageStore(d{o},p,{gate(net.gate, o)});" for o in range(G)] + [f" imageStore(d{G},p,c0);"]
    sh.append(("head", HDR + raw + images(G + 1, 1, "out") + open_ + "\n".join(b) + "\n}\n"))
    for k, bl in enumerate(net.body):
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
    b = [" V a0=V(0),a1=V(0);"]
    conv(n(net.tail.weight), "a", G, net.tail.weight.shape[2] // 2, b, tf)
    w = n(net.skip.weight); K = w.shape[2]; b.append(" V c=V(texelFetch(s%d,p,0));" % G)
    for y in range(K):
        for x in range(K):
            b.append(f" v={'c' if x == y == K//2 else tf(G, x-K//2, y-K//2)};")
            b += [f" a{o}+={mat(w[o*4:o*4+4, :, y, x])}*v;" for o in range(2)]
    # missing order: (0,G)(0,B)(1,R)(1,B)(2,R)(2,B)(3,R)(3,G)
    b += [" vec4 u=vec4(max(a0,V(0))), w=vec4(max(a1,V(0))), m=vec4(c); u*=u; w*=w; m*=abs(m); ivec2 q=p*2;",
          " imageStore(d0,q,vec4(m.x,u.x,u.y,1)); imageStore(d0,q+ivec2(1,0),vec4(u.z,m.y,u.w,1));",
          " imageStore(d0,q+ivec2(0,1),vec4(w.x,m.z,w.y,1)); imageStore(d0,q+ivec2(1),vec4(w.z,w.w,m.w,1));"]
    sh.append(("tail", HDR + images(G + 1, 0, "in") + images(1, G + 1, "out") + open_ + "\n".join(b) + "\n}\n"))
    return sh


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--ckpt"); a.add_argument("--cfg", help="width,depth,kind with random weights"); a = a.parse_args()
    if a.ckpt:
        net = load_net(a.ckpt)
    else:
        w, d, k = a.cfg.split(","); torch.manual_seed(0); net = HGF(int(w), int(d), k, 0, True)
        for p in net.parameters(): p.data += .02 * torch.randn_like(p)
    os.makedirs(a.out, exist_ok=True); names = []
    for name, src in generate(net):
        f = f"{a.out}/{name}.comp"; open(f, "w").write(src); names.append(name)
        subprocess.check_call(["glslc", "-O", "--target-env=vulkan1.1", f, "-o", f"{a.out}/{name}.spv"])
    open(f"{a.out}/passes.txt", "w").write(f"{net.cfg['width']} {len(names)}\n" + "\n".join(names) + "\n"); print(net.cfg, round(net.macs_per_pixel()), "MAC/px")
