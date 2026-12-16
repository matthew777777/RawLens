# SPDX-License-Identifier: Apache-2.0
"""Export AlignNet v2 weights for alignnet_conv.comp / alignnet_head.comp: float32 little-endian,
per conv layer weight [out][in][3][3] then bias [out], then head weight [3][64*25] and bias [3].

usage: export.py NET.pt OUT.bin
"""
import sys
import numpy as np
import torch

sd = torch.load(sys.argv[1], map_location='cpu')
assert sd['head.weight'].shape[0] == 3, 'v2 / s1 only'
parts = []
convs = sorted(int(k.split('.')[1]) for k in sd if k.startswith('f.') and k.endswith('.weight'))
for i in convs:   # v2: 7 convs, student s1: 6
    parts += [sd[f'f.{i}.weight'].numpy().ravel(), sd[f'f.{i}.bias'].numpy().ravel()]
parts += [sd['head.weight'].numpy().ravel(), sd['head.bias'].numpy().ravel()]
w = np.concatenate(parts).astype('<f4')
w.tofile(sys.argv[2])
print(len(w), 'floats ->', sys.argv[2])
