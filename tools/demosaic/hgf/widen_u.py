# SPDX-License-Identifier: Apache-2.0
"""Widen an HGF-U checkpoint (g4 blocks, expanded training form) to more channels with the same function:
old weights are copied, weights from new channels into old ones are zero, new channels get small random inputs
(so they carry signal and learn).  widen_u.py IN.pt OUT.pt WIDTH"""
import sys
import torch
from unified import HGFU

src, out, W2 = sys.argv[1], sys.argv[2], int(sys.argv[3])
z = torch.load(src, map_location="cpu"); cfg = z["cfg"]; W1 = cfg["width"]; E = cfg["expand"]
assert cfg["kind"] == "g4" and E and W2 % 4 == 0 and W2 > W1
old = z["net"]; new = HGFU(**{**cfg, "width": W2}).state_dict(); g = torch.Generator().manual_seed(0)
rnd = lambda *s: torch.randn(*s, generator=g) * 1e-2


def place(k, w):
    """Copy old tensor w into the top-left block of new[k] (zeros/random elsewhere set below)."""
    n = new[k]; n.zero_(); n[tuple(slice(0, s) for s in w.shape)] = w


for k, w in old.items():
    n = new[k]
    if k.endswith(".s"):  # PReLU slopes
        n.fill_(.2); n[:w.shape[0]] = w; continue
    if n.shape == w.shape: n.copy_(w); continue
    if k == "head.a.weight":  # (E*max(13,W), 13, 3, 3): new hidden rows random, b maps them to new channels only
        place(k, w); n[w.shape[0]:] = rnd(n.shape[0] - w.shape[0], *n.shape[1:])
    elif k == "head.b.weight":  # (W, E*max(13,W), 1, 1)
        place(k, w); n[W1:, w.shape[1]:] = rnd(W2 - W1, n.shape[1] - w.shape[1], 1, 1)
    elif k == "tail.c.weight":  # (12, W): new channels start unused
        place(k, w)
    elif k.endswith("f.0.a.weight"):  # grouped 3x3, groups = W/4: (E*W, 4, 3, 3); new groups random
        place(k, w); n[w.shape[0]:] = rnd(n.shape[0] - w.shape[0], *n.shape[1:])
    elif k.endswith("f.0.b.weight"):  # grouped (W, 4E, 1, 1) per group; new groups' output zero so x_new stays its residual
        place(k, w)
    elif k.endswith("f.1.a.weight"):  # 1x1 mix (E*W, W): new hidden rows read new channels only
        place(k, w); n[w.shape[0]:, W1:] = rnd(n.shape[0] - w.shape[0], W2 - W1, 1, 1)
    elif k.endswith("f.1.b.weight"):  # (W, E*W): new outputs from new hidden only, zero at start
        place(k, w)
    else:
        raise SystemExit(f"unhandled {k} {tuple(w.shape)} -> {tuple(n.shape)}")
u = HGFU(**{**cfg, "width": W2}); u.load_state_dict(new)
torch.save(dict(net=u.state_dict(), cfg=u.cfg, step=0, init=src), out); print("saved", out, u.cfg)
