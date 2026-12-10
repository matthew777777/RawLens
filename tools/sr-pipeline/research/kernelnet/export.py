# SPDX-License-Identifier: Apache-2.0
"""KernelNet weights -> src/main/resources/kernelnet_v1.bin (f32 LE): c0, down, r0..r3, up, fine, head; each weight then bias."""
import sys, numpy as np, torch
sd = torch.load(sys.argv[1], map_location='cpu')
order = ['c0', 'down', 'r.0', 'r.1', 'r.2', 'r.3', 'up', 'fine', 'head'] + (['blend'] if 'blend.weight' in sd else [])   # blend: kn2x_green --blend
parts, off = [], {}
n = 0
for k in order:
    off[k] = n
    for t in (sd[k + '.weight'], sd[k + '.bias']):
        a = t.numpy().astype('<f4').ravel(); parts.append(a); n += a.size
np.concatenate(parts).tofile(sys.argv[2])
print(n, off)
