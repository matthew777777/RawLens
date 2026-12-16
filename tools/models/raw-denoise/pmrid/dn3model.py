# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""dn3: plain-conv raw denoiser U-Net that replaces PMRID. NPU-native ops only: 3x3 CONV_2D (+fused RELU),
stride-2 3x3 CONV_2D down, 2x2 TRANSPOSE_CONV_2D up, ADD. No depthwise (slow to train, weak on MDLA in INT8).
Same contract as PMRID: input 4 GAT planes u + noise plane sig (constant per tile), output u + gain * sig * out(y).
One class for the big float teacher and the small INT8 student (Feature-Align KD, Wang et al. / NPU KD 2026)."""
import torch, torch.nn as nn, torch.nn.functional as F

TEACHER = dict(ch=(32, 64, 128, 192, 256), blocks=(1, 2, 2, 2, 3))
STUDENT = dict(ch=(16, 32, 64, 128, 192), blocks=(0, 1, 1, 1, 2))

def c3(ci, co, s=1): return nn.Conv2d(ci, co, 3, s, 1)

class Res(nn.Module):
    """x + conv(relu(conv(x))), then RELU (graph: conv+RELU, conv, ADD+RELU)."""
    def __init__(s, c): super().__init__(); s.a = c3(c, c); s.b = c3(c, c)
    def forward(s, x): return F.relu(x + s.b(F.relu(s.a(x))))

class DN3(nn.Module):
    def __init__(s, ch=STUDENT['ch'], blocks=STUDENT['blocks'], refine=False):
        # refine (dn3r): input = noisy u + classic rawdn output c (both GAT), output c + correction: starts as classic
        super().__init__(); s.cfg = dict(ch=tuple(ch), blocks=tuple(blocks), refine=bool(refine)); s.refine = bool(refine)
        s.cin = 8 if refine else 4
        s.inc = c3(s.cin + 1, ch[0])
        s.l0 = nn.Sequential(*[Res(ch[0]) for _ in range(blocks[0])])
        s.down = nn.ModuleList([c3(ch[i], ch[i + 1], 2) for i in range(4)])
        s.enc = nn.ModuleList([nn.Sequential(*[Res(ch[i + 1]) for _ in range(blocks[i + 1])]) for i in range(4)])
        s.up = nn.ModuleList([nn.ConvTranspose2d(ch[i + 1], ch[i], 2, 2) for i in range(4)])
        s.dec = nn.ModuleList([c3(ch[i], ch[i]) for i in range(4)])
        s.out = c3(ch[0], 4); s.gain = 4.0
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def features(s, u, sig):
        """u: [B, cin] graph input (refine: noisy 4 + classic 4 planes)."""
        x = s.l0(F.relu(s.inc(torch.cat([u, sig], 1))))
        sk = [x]
        for i in range(4):
            x = s.enc[i](F.relu(s.down[i](x))); sk.append(x)
        feats = [x]
        for i in (3, 2, 1, 0):
            x = F.relu(s.dec[i](F.relu(s.up[i](x) + sk[i]))); feats.append(x)
        return s.out(x), feats
    def forward(s, u, sig):
        y, _ = s.features(u, sig)
        return u[:, -4:] + s.gain * sig * y   # refine: base = the classic planes (last 4)

def load(path, dev='cpu'):
    S = torch.load(path, map_location=dev)
    m = DN3(**S['cfg']).to(dev); m.load_state_dict(S['model']); return m
def save(m, path):
    torch.save(dict(cfg=m.cfg, model=m.state_dict()), path + '.tmp'); import os; os.replace(path + '.tmp', path)
