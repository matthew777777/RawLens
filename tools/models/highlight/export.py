# SPDX-License-Identifier: GPL-3.0-or-later
"""Trained HlNet -> app asset, half floats, layout: highlight_net.cpp load. Several networks of one training line are averaged.
python export.py a.pt [b.pt ...] app/src/main/assets/models/highlight/hlnet.bin"""
import struct, sys
import numpy as np, torch
nets = [torch.load(p, map_location='cpu') for p in sys.argv[1:-1]]
ch = nets[0]['ch']
w = {k: sum(z['ema'][k] for z in nets) / len(nets) for k in nets[0]['ema']}
n = len(ch) - 1
order = ['inp']
for l in range(n): order += [f'e.{l}.{k}.{p}' for k in range(3) for p in 'ab']
for l in range(n): order += [f'u.{l}'] + [f'd.{l}.{k}.{p}' for k in range(2) for p in 'ab']
order += ['out']
flat = [w[f'{m}.{t}'].numpy().ravel() for m in order for t in ('weight', 'bias')]
v = np.concatenate(flat)
assert v.size == sum(t.numel() for t in w.values()) and np.abs(v).max() < 6e4
open(sys.argv[-1], 'wb').write(b'HLN2' + struct.pack(f'<i{len(ch)}i', len(ch), *ch) + v.astype('<f2').tobytes())
print(v.size, 'weights')
