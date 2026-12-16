# SPDX-License-Identifier: Apache-2.0
"""UNet2x .pt -> .bin for lkrl_unet.cpp (CPU network): 'UNT1', int32 c0 c1 c2, then per layer float32
torch weight + bias in the order e0.0 e0.2 d1.0 d1.2 d2.0 d2.2 d2.4 u2 m1.0 u1 m0.0 m0.2.
  unet_bin.py UNET.pt OUT.bin"""
import sys, numpy as np, torch
s = torch.load(sys.argv[1], map_location='cpu'); st = s['state']
c = [int(v) for v in s['c'].split(',')]
with open(sys.argv[2], 'wb') as f:
    f.write(b'UNT1'); f.write(np.int32(c).tobytes())
    for n in ['e0.0', 'e0.2', 'd1.0', 'd1.2', 'd2.0', 'd2.2', 'd2.4', 'u2', 'm1.0', 'u1', 'm0.0', 'm0.2']:
        f.write(st[n + '.weight'].numpy().astype(np.float32).tobytes()); f.write(st[n + '.bias'].numpy().astype(np.float32).tobytes())
