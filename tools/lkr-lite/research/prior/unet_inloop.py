# SPDX-License-Identifier: Apache-2.0
"""LKRL_INLOOP_CMD prior (research, Mac): x = UNet2x(z) for the in-loop HQS pull.
  LKRL_INLOOP_CMD="python unet_inloop.py UNET.pt IO [NS.f32]"  (IO = LKRL_INLOOP_IO prefix; NS = noise-scale map, else 1)"""
import os, sys
import numpy as np, torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_unet2x import UNet2x
pt, io = sys.argv[1], sys.argv[2]
H, W, a = open(io + '.meta').read().split(); H, W, a = int(H), int(W), float(a)
z = np.fromfile(io + '.z', np.float32).reshape(3, H, W)
ns = np.ones((H, W), np.float32)
if len(sys.argv) > 3 and os.path.exists(sys.argv[3]):
    n = np.fromfile(sys.argv[3], np.float32)
    if n.size == H * W: ns = n.reshape(H, W)
s = torch.load(pt, map_location='cpu'); m = UNet2x(tuple(int(v) for v in s['c'].split(','))); m.load_state_dict(s['state']); m.eval()
torch.set_num_threads(4)
with torch.no_grad():
    xs = torch.from_numpy(np.sqrt(np.clip(z, 0, None))[None].copy())
    sg = torch.from_numpy((np.sqrt(0.18 * a) * ns * float(os.environ.get('UNET_SIGMA_SCALE', '1')))[None, None].astype(np.float32))
    ens = int(os.environ.get('UNET_ENS', '1'))   # 2: + (1,1) shift (cancels row/col packing bias), 4: all four
    shifts = [(0, 0), (1, 1), (0, 1), (1, 0)][:ens]
    acc = 0
    for dy, dx in shifts:
        xp = F.pad(xs, (dx, 2 - dx, dy, 2 - dy), mode='replicate'); sp = F.pad(sg, (dx, 2 - dx, dy, 2 - dy), mode='replicate')
        H2, W2 = xp.shape[-2] // 8 * 8, xp.shape[-1] // 8 * 8
        o = m(F.pad(xp, (0, (-xp.shape[-1]) % 8, 0, (-xp.shape[-2]) % 8), mode='replicate'),
              F.pad(sp, (0, (-sp.shape[-1]) % 8, 0, (-sp.shape[-2]) % 8), mode='replicate'))
        acc = acc + o[..., dy:dy + H, dx:dx + W]
    x = (acc / len(shifts))[0].numpy().clip(0, None) ** 2
x.astype(np.float32).tofile(io + '.x')
