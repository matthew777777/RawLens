# SPDX-License-Identifier: Apache-2.0
"""Kernel + deblur network (train/pkn.py --v6, 24 channels) -> the GPU runtime (src/main/cpp/tools/pk_vk.hpp, shaders/nodes/pk_*.comp, dk_*.comp).

  python train/pkn_export.py WORK/both_1x.pt OUT.bin        writes OUT.bin (float32: 16 globals, then the weights) and OUT.json (the same globals, offsets)

The 1x1 deblur head is linear, so the trunk pass (before the merge) stores u = W_m m + bias and the deblur adds w_rc Rc / 8 later:
lam_k = LAM_MAX sigmoid(base_k + slope_k (mean snr feature - 1) + u_k + w_rc,k Rc / 8).
"""
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pkn  # noqa: E402

pkn.V3 = True
MAGIC = 122.0                                                               # D122
ORDER = ("inp", "down", "body.0", "body.1", "body.2", "body.3", "mid", "out", "head")


def load(path):
    c = torch.load(path, map_location="cpu")
    pkn.Net.CH = c.get("ch", 24)
    n = pkn.Net(c["kind"], c["s"]).requires_grad_(False)
    n.load_state_dict(c["net"])
    return n.eval()


def export(net, out):
    sd = net.state_dict()
    blob, off = [], {}
    pos = 0
    for name in ORDER:
        w, b = sd[name + ".weight"].numpy().astype(np.float32), sd[name + ".bias"].numpy().astype(np.float32)
        if name == "head":                                                  # the Rc column goes to the globals, the rest stays a 1x1 conv
            w = w.reshape(3, -1)
            rc, w = w[:, -1].copy(), w[:, :-1].copy()
        off[name] = {"w": pos, "b": pos + w.size, "shape": list(w.shape)}
        blob += [w.ravel(), b.ravel()]
        pos += w.size + b.size
    head = np.array([MAGIC, net.s, net.CH, float(torch.exp(net.sigma)), *net.base.tolist(), *net.slope.tolist(), pkn.LAM_MAX if net.kind != "kernel" else 0.0, *rc.tolist(), 0, 0], np.float32)
    assert head.size == 16
    np.concatenate([head, *blob]).astype("<f4").tofile(out)
    meta = {"kind": net.kind, "s": net.s, "ch": net.CH, "sigma": float(torch.exp(net.sigma)), "base": net.base.tolist(), "slope": net.slope.tolist(),
            "lam_max": pkn.LAM_MAX, "w_rc": rc.tolist(), "offsets": off, "floats": pos,
            "kernel_change": net.kind in ("kernel", "both"), "deblur": net.kind != "kernel"}
    json.dump(meta, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    return meta


def trunk(net, f6):
    """f6 (1, 6, h, w) features without Rc -> M (1, 3, h, w) as gather_burst uses it (log m11, m21, log m22) and u (1, 3, h, w)."""
    with torch.no_grad():
        a = F.relu(net.inp(f6))
        h = F.relu(net.down(a))
        for i in (0, 2):
            h = h + net.body[i + 1](F.relu(net.body[i](h)))
        h = F.interpolate(h, size=a.shape[-2:], mode="nearest")
        m = F.relu(net.mid(torch.cat([a, h], 1)))
        z = net.out(m)
        M = torch.cat([math.log(2.5) * torch.tanh(z[:, :1]), torch.tanh(z[:, 1:2]), math.log(2.5) * torch.tanh(z[:, 2:3])], 1)
        w = net.head.weight[:, :-1]
        u = F.conv2d(m, w, net.head.bias)
    return M, u


if __name__ == "__main__":
    m = export(load(sys.argv[1]), sys.argv[2])
    print(f"{sys.argv[2]}: {m['floats']} floats, sigma {m['sigma']:.3f}, kind {m['kind']}")
