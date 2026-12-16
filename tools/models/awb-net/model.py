# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tiny AWB net: 2x32x32 log-chroma histograms + 12 meta -> light (u, v) + log variance.

conv3x3 2->8, pool, conv3x3 8->16, pool, conv3x3 16->16, pool (4x4x16 = 256),
concat meta, dense 268->24, SiLU, dense 24->3. About 10k parameters. The
light is predicted as an offset from the histogram-weighted mean chroma
(gray-world in log space), or from the camera's own AWB when the route has
one; the conv features and metadata then correct it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from features import BINS, N_META, U_HI, U_LO, V_HI, V_LO

CENTRES_U = torch.tensor([U_LO + (i + 0.5) * (U_HI - U_LO) / BINS for i in range(BINS)])
CENTRES_V = torch.tensor([V_LO + (i + 0.5) * (V_HI - V_LO) / BINS for i in range(BINS)])


class AwbNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.c1 = nn.Conv2d(2, 8, 3, padding=1)
        self.c2 = nn.Conv2d(8, 16, 3, padding=1)
        self.c3 = nn.Conv2d(16, 16, 3, padding=1)
        self.d1 = nn.Linear(16 * 4 * 4 + N_META, 24)
        self.d2 = nn.Linear(24, 3)

    def forward(self, h, m):
        # Prior: mean chroma of channel 0 (square the sqrt-histogram back to area).
        a = h[:, 0] ** 2
        s = a.sum((1, 2)).clamp_min(1e-8)
        mu = (a.sum(2) * CENTRES_U.to(h)).sum(1) / s
        mv = (a.sum(1) * CENTRES_V.to(h)).sum(1) / s
        x = F.max_pool2d(F.silu(self.c1(h)), 2)
        x = F.max_pool2d(F.silu(self.c2(x)), 2)
        x = F.max_pool2d(F.silu(self.c3(x)), 2)
        x = torch.cat([x.flatten(1), m], 1)
        o = self.d2(F.silu(self.d1(x)))
        # With the camera's own AWB the base is that neutral; the net learns the correction.
        f = m[:, 11]
        bu = mu * (1 - f) + m[:, 9] * f
        bv = mv * (1 - f) + m[:, 10] * f
        return torch.stack([bu + o[:, 0], bv + o[:, 1], o[:, 2]], 1)
