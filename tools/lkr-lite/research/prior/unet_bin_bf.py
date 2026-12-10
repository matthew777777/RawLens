# SPDX-License-Identifier: Apache-2.0
"""Bias-free UNetBF .pt (train_unet_bf.py) -> .bin for lkrl_unet.cpp: 'UNT2', int32 c0 c1 c2, then per layer float32
torch weight + a zero bias, same order as unet_bin.py. The runtime reads 'UNT2' as: input sqrt(z)*4 with no offset,
per-pixel noise scale in channel 12, sigma factor 1.
  unet_bin_bf.py UNETBF.pt OUT.bin [OUT.npz]   (.npz = export_tflite.py weights, zero biases)"""
import sys, numpy as np, torch
s = torch.load(sys.argv[1], map_location='cpu'); st = s['state']
c = [int(v) for v in s['c'].split(',')]
names = ['e0.0', 'e0.2', 'd1.0', 'd1.2', 'd2.0', 'd2.2', 'd2.4', 'u2', 'm1.0', 'u1', 'm0.0', 'm0.2']
with open(sys.argv[2], 'wb') as f:
    f.write(b'UNT2'); f.write(np.int32(c).tobytes())
    for n in names:
        w = st[n + '.weight'].numpy().astype(np.float32)
        nb = w.shape[1] if n in ('u2', 'u1') else w.shape[0]   # ConvTranspose weight is I x O x k x k
        f.write(w.tobytes()); f.write(np.zeros(nb, np.float32).tobytes())
if len(sys.argv) > 3:
    d = {'c': np.array(s['c'])}
    for n in names:
        w = st[n + '.weight'].numpy().astype(np.float32); k = n.replace('.', '_')
        d[k + '_weight'] = w; d[k + '_bias'] = np.zeros(w.shape[1] if n in ('u2', 'u1') else w.shape[0], np.float32)
    np.savez(sys.argv[3], **d)
