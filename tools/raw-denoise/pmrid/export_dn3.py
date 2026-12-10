# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""INT8 dn3 (.q.pt from quantize_dn3.py / QAT) -> pmrid.bin version 2 for the app's NNAPI graph (pmrid_nnapi.cpp).
  export_dn3.py NET.q.pt OUT.bin [--ref REF.bin]
Version 2 = version 1 (export_nnapi.py: header, tensors, ops, sb) + the graph program after sb:
  u32 nSteps; per step: u8 type (0 op, 1 add), u8 relu, name, srcA, srcB (u16-length strings; srcB empty for op)
The native side walks the program: no hard-coded topology. Graph inputs 'in', 'inc.sb', output 'out'."""
import argparse, os, sys, struct, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qdn3
ap = argparse.ArgumentParser(); ap.add_argument('net'); ap.add_argument('out'); ap.add_argument('--ref', default=None)
A = ap.parse_args()
q = qdn3.load(A.net); m = q.m
tq = {n: q.range(n).qparams() for n in q.order}
def S(n): b = n.encode(); return struct.pack('<H', len(b)) + b
ops = [st for st in q.prog if st[0] == 'op']
blob = bytearray(b'PMQ1' + struct.pack('<IfII', 2, float(m.gain), m.inc.out_channels, len(q.order)) + struct.pack('<I', len(ops)))
for n in q.order: blob += S(n) + struct.pack('<fi', *tq[n])
for _, name, src, _, _ in ops:
    c, kind = q.mods[name]
    w = c.weight.detach().double()
    if name == 'inc.conv': w = w[:, :m.cin]
    if kind == 0: W = w.permute(0, 2, 3, 1); cax = 0
    else: W = w.permute(1, 2, 3, 0); cax = 0
    W = W.numpy(); C = W.shape[cax]
    ws = np.maximum(np.abs(W).reshape(C, -1).max(1), 1e-8) / 127.0
    Wq = np.clip(np.round(W / ws.reshape(-1, 1, 1, 1)), -127, 127).astype(np.int8)
    st = c.stride[0]; ph = pt = 0 if kind == 2 else c.padding[0]
    bias = np.zeros(C) if name == 'inc.conv' else c.bias.detach().double().numpy()
    bq = np.round(bias / (tq[src][0] * ws)).astype(np.int64); assert np.abs(bq).max() < 2 ** 31
    blob += S(name) + struct.pack('<BBBB', kind, st, ph, pt) + struct.pack('<4I', *W.shape)
    blob += ws.astype('<f4').tobytes() + Wq.tobytes() + bq.astype('<i4').tobytes()
blob += m.inc.bias.detach().numpy().astype('<f4').tobytes() + m.inc.weight[:, m.cin].detach().sum((1, 2)).numpy().astype('<f4').tobytes()
blob += struct.pack('<I', len(q.prog))
for t, n, a, b, relu in q.prog: blob += struct.pack('<BB', 0 if t == 'op' else 1, int(relu)) + S(n) + S(a) + S(b)
open(A.out, 'wb').write(bytes(blob))
print('wrote', A.out, len(blob), 'bytes,', len(q.order), 'tensors,', len(ops), 'ops,', len(q.prog), 'steps')
if A.ref:
    rng = np.random.default_rng(1); H = 576
    t = rng.uniform(0.05, 0.6, (1, 4, H, H)).astype(np.float32); s = 0.02
    u = t + rng.normal(0, s, t.shape).astype(np.float32)
    if m.cin == 8: u = np.concatenate([u, t + rng.normal(0, s / 4, t.shape).astype(np.float32)], 1)   # noisy + 'classic'
    si, zi = tq['in']; so, zo = tq['out']
    uq = np.clip(np.round(u / si) + zi, 0, 255).astype(np.uint8)
    with torch.no_grad(): o = q.body(torch.from_numpy((uq.astype(np.float32) - zi) * si), torch.full((1, 1, H, H), s)).numpy()
    oq = np.clip(np.round(o / so) + zo, 0, 255).astype(np.uint8)
    open(A.ref, 'wb').write(struct.pack('<IIf', H, H, s) + uq[0].transpose(1, 2, 0).tobytes() + oq[0].transpose(1, 2, 0).tobytes())
    print('wrote', A.ref)
