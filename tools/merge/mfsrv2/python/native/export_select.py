# SPDX-License-Identifier: Apache-2.0
"""Weights of the D112 selector (torch checkpoint with state, mu, sd, width 16; n = 23 inputs, 4 heads at 1x, 24 and 6 at 2x) as little-endian float32 for select_vk.hpp.
Layout: mu[n], 1 / sd[n], input W[16][n], b[16]; 4 x (W[16][16][3][3], b[16]); output W[heads][16], b[heads].  export_select.py GATE.pt OUT.bin"""
import sys

import numpy as np
import torch

ck = torch.load(sys.argv[1], weights_only=False)
s, f = ck["state"], lambda t: np.asarray(t, np.float32).ravel()
assert ck.get("width", 16) == 16 and len(ck["mu"]) in (23, 24)
v = [f(ck["mu"]), f(1.0 / np.asarray(ck["sd"])), f(s["inp.weight"]), f(s["inp.bias"])]
for k in range(4):
    v += [f(s[f"body.{k}.weight"]), f(s[f"body.{k}.bias"])]
v += [f(s["out.weight"]), f(s["out.bias"])]
np.concatenate(v).astype("<f4").tofile(sys.argv[2])
print(sum(map(len, v)), "values")
