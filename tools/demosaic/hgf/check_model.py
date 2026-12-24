# SPDX-License-Identifier: Apache-2.0
"""Invariants: exposure equivariance, measured samples untouched, CFA phase kept by padding."""
import torch
from model import HGF, demosaic
torch.manual_seed(0)
for k in ("full", "g4", "dw"):
    n = HGF(16, 4, k, 2, True).double()
    for p in n.parameters(): p.data += .05 * torch.randn_like(p)
    c = torch.rand(96, 128).double(); a = demosaic(n, c); b = demosaic(n, c * 4)
    assert (b - 4 * a).abs().max() < 1e-8; assert torch.equal(a[0::2, 0::2, 0], c[0::2, 0::2]); assert torch.equal(a[1::2, 1::2, 2], c[1::2, 1::2])
    flat = torch.empty(64, 64).double(); flat[0::2, 0::2] = .2; flat[0::2, 1::2] = .4; flat[1::2, 0::2] = .4; flat[1::2, 1::2] = .1
    f = demosaic(HGF(16, 4, k, 2, True).double(), flat); assert (f - torch.tensor([.2, .4, .1])).abs().max() < 1e-6, (f - torch.tensor([.2, .4, .1])).abs().max()
    assert (demosaic(n.collapse(), c) - a).abs().max() < 1e-9
    print(k, "ok", n.macs_per_pixel())
