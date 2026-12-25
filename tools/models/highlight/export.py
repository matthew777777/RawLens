# SPDX-License-Identifier: GPL-3.0-or-later
"""Trained HlNet -> app asset. python export.py hl.pt app/src/main/assets/models/highlight/hlnet.bin   (half floats, layout: highlight_net.cpp load)"""
import struct, sys
import numpy as np, torch
z = torch.load(sys.argv[1], map_location='cpu')
w, ch = z['ema'], z['ch']
n = len(ch) - 1
order = ['inp']
for l in range(n): order += [f'e.{l}.{k}.{p}' for k in range(3) for p in 'ab']
for l in range(n): order += [f'u.{l}'] + [f'd.{l}.{k}.{p}' for k in range(2) for p in 'ab']
order += ['out']
flat = [w[f'{m}.{t}'].numpy().ravel() for m in order for t in ('weight', 'bias')]
v = np.concatenate(flat)
assert v.size == sum(t.numel() for t in w.values()) and np.abs(v).max() < 6e4
open(sys.argv[2], 'wb').write(b'HLN1' + struct.pack(f'<i{len(ch)}i', len(ch), *ch) + v.astype('<f2').tobytes())
print(v.size, 'weights')
