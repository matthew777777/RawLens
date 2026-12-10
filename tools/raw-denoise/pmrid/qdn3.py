# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""INT8 dn3 as the NNAPI graph runs it (qnet.py conventions: uint8 asymmetric tensors, per-channel int8 weights,
fused RELU, the noise plane folded into a broadcast ADD 'inc.sb' after the first conv). Also records the graph as a
program (op / add steps by tensor name) that export_dn3.py writes into the blob, so the native side needs no topology.
QDN3(model): mode 'float' | 'calib' | 'q' (fake quant, straight-through: QAT trains the model's weights)."""
import torch, torch.nn as nn, torch.nn.functional as F
from qnet import Range, wq

class QDN3(nn.Module):
    def __init__(s, model):
        super().__init__(); s.m = model; s.mode = 'float'; s.ema = 0.01
        s.R = nn.ModuleDict(); s.order = []; s.src = {}; s.prog = []; s.mods = {}
        dev = next(model.parameters()).device
        with torch.no_grad(): s.body(torch.zeros(1, model.cin, 32, 32, device=dev), torch.full((1, 1, 32, 32), 0.01, device=dev))
        s.rec = False
    def r(s, n, x):
        k = n.replace('.', '__')
        if k not in s.R: s.R[k] = Range().to(x.device); s.order.append(n)
        y = s.R[k](x, s.mode, s.ema); y.qname = n; return y
    def range(s, n): return s.R[n.replace('.', '__')]
    def step(s, *a):
        if getattr(s, 'rec', True): s.prog.append(a)
    def conv(s, c, x, n, relu=False, kind=0):
        s.src[n] = x.qname; s.mods[n] = (c, kind); s.step('op', n, x.qname, '', relu)
        if kind == 2:
            w = wq(c.weight, 1) if s.mode == 'q' else c.weight
            y = F.conv_transpose2d(x, w, c.bias, 2)
        else:
            w = wq(c.weight) if s.mode == 'q' else c.weight
            y = F.conv2d(x, w, c.bias, c.stride, c.padding)
        return s.r(n, F.relu(y) if relu else y)
    def add(s, a, b, n, relu=True):
        s.step('add', n, a.qname, b.qname, relu)
        y = a + b; return s.r(n, F.relu(y) if relu else y)
    def res(s, blk, x, n):
        a = s.conv(blk.a, x, n + '.a', True); b = s.conv(blk.b, a, n + '.b')
        return s.add(b, x, n + '.add')
    def sigbias(s, sig):
        c = s.m.inc
        return (c.bias.view(1, -1) + sig.view(-1, 1) * c.weight[:, s.m.cin].sum((1, 2)).view(1, -1)).view(sig.shape[0], -1, 1, 1)
    def body(s, u, sig):
        m = s.m; u = s.r('in', u)
        w = wq(m.inc.weight[:, :m.cin]) if s.mode == 'q' else m.inc.weight[:, :m.cin]
        s.src['inc.conv'] = 'in'; s.mods['inc.conv'] = (m.inc, 0); s.step('op', 'inc.conv', 'in', '', False)
        x = s.r('inc.conv', F.conv2d(u, w, None, 1, 1))
        sb = s.r('inc.sb', s.sigbias(sig[:, :1, :1, :1]))
        x = s.add(x, sb, 'inc')
        for j, blk in enumerate(m.l0): x = s.res(blk, x, 'l0.%d' % j)
        sk = [x]
        for i in range(4):
            x = s.conv(m.down[i], x, 'down%d' % i, True)
            for j, blk in enumerate(m.enc[i]): x = s.res(blk, x, 'e%d.%d' % (i, j))
            sk.append(x)
        for i in (3, 2, 1, 0):
            up = s.conv(m.up[i], x, 'up%d' % i, False, kind=2)
            x = s.add(up, sk[i], 'u%d.add' % i)
            x = s.conv(m.dec[i], x, 'dec%d' % i, True)
        return s.conv(m.out, x, 'out')
    def forward(s, u, sig): return u[:, -4:] + s.m.gain * sig * s.body(u, sig)

def load(path, dev='cpu'):
    import dn3model
    S = torch.load(path, map_location=dev, weights_only=False)
    q = QDN3(dn3model.DN3(**S['cfg']).to(dev)); q.load_state_dict(S['q']); q.mode = 'q'; q.eval(); return q
def save(q, path): torch.save(dict(cfg=q.m.cfg, q=q.state_dict()), path)
