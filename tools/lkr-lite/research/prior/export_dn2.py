# SPDX-License-Identifier: Apache-2.0
"""Export a train_dn2.py checkpoint as the conv-stack .bin lkrl_prior.cpp reads (packed: 13 in / 12 out).

Folds the input centring (x - 0.5) * 4 into conv0's 12 image channels and the 0.1 output scale into the
last conv; the runtime adds the identity skip and does space-to-depth / depth-to-space on the CPU.
Checks the folded graph (packed exactly like lkrl_prior.cpp MakeInput / WriteBack) against PyTorch.

  export_dn2.py MODEL.pt OUT.bin
"""
import os, struct, sys
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_dn2 import PackedPrior


def main():
    ck = torch.load(sys.argv[1], map_location='cpu')
    m = PackedPrior(ck['ch'], ck['layers']); m.load_state_dict(ck['state']); m.eval()
    convs = [l for l in m.net if isinstance(l, torch.nn.Conv2d)]
    L = []
    for i, c in enumerate(convs):
        W = c.weight.detach().double().clone(); b = c.bias.detach().double().clone()
        if i == 0: b = b - 2.0 * W[:, :12].sum((1, 2, 3)); W[:, :12] *= 4.0
        if i == len(convs) - 1: W *= 0.1; b *= 0.1
        L.append((W, b, i < len(convs) - 1))
    with open(sys.argv[2], 'wb') as f:
        f.write(struct.pack('<I', len(L)))
        for W, b, relu in L:
            co, ci, k, _ = W.shape
            f.write(struct.pack('<4I', ci, co, k, int(relu)))
            f.write(W.permute(0, 2, 3, 1).float().numpy().tobytes())   # OHWI
            f.write(b.float().numpy().tobytes())
    # check: random smooth image, runtime packing
    g = torch.Generator().manual_seed(1)
    x = F.avg_pool2d(torch.rand(1, 3, 132, 132, generator=g), 5, 1).clamp(0.01, 1) ** 0.5   # sqrt space
    s = torch.full((1, 1, 128, 128), 0.01)
    with torch.no_grad():
        ref = m(x, s).double()
        h = torch.cat([F.pixel_unshuffle(x, 2), torch.full((1, 1, 64, 64), 1.0)], 1).double()   # 100 * sigma
        t = h
        for W, b, relu in L:
            t = F.conv2d(t, W, b, padding=1)
            if relu: t = torch.relu(t)
        got = F.pixel_shuffle(t + h[:, :12], 2)
    d = (got - ref).abs()
    print('wrote', sys.argv[2], os.path.getsize(sys.argv[2]), 'bytes; max |folded - torch| all', d.max().item(), 'interior (16 px in)', d[..., 16:-16, 16:-16].max().item())


if __name__ == '__main__':
    main()
