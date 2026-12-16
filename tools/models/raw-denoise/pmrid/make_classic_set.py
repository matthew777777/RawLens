# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Training / eval sets for dn3r: the network refines the classic Vulkan rawdn output (engine Classic v1: coarseCut 0,
grain 0 here because grain is added after the denoised CFA in the app). Per crop: noisy, classic, clean (packed RGGB
4x256x256 fp16), mask, a, b. Real burst pairs (make_burst_pairs.py) and synthetic crops (train_dn3.py synthesis).
  make_classic_set.py OUTDIR --host rawdn_host --spv SPV --pairs pairs.npz [--cache CACHE_V4 --synth N] [--seed S]
-> OUTDIR/{noisy,classic,clean}.npy (fp16, mmap), mask.npy (u8), ab.npy (f32 a, b, real flag), wb.npy"""
import argparse, os, subprocess, tempfile, numpy as np, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--host', required=True); ap.add_argument('--spv', required=True)
ap.add_argument('--pairs', required=True); ap.add_argument('--cache'); ap.add_argument('--synth', type=int, default=0)
ap.add_argument('--seed', type=int, default=11); ap.add_argument('--amax', type=float, default=6e-3); ap.add_argument('--struct', type=float, default=0.2)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); rng = np.random.default_rng(A.seed)
P = np.load(A.pairs); C = np.load(os.path.join(A.cache, 'crops.npy'), mmap_mode='r') if A.synth else None
n = len(P['noisy']) + A.synth; p = P['noisy'].shape[2]
mk = lambda name, dt, shp: np.lib.format.open_memmap(os.path.join(A.out, name), 'w+', dt, shp)
NO, CL, TR = (mk(k + '.npy', np.float16, (n, 4, p, p)) for k in ('noisy', 'classic', 'clean'))
MA = mk('mask.npy', np.uint8, (n, p, p)); AB = np.zeros((n, 3), np.float32); WB = np.zeros((n, 2), np.float32)
BK, WH = 1000.0, 61000.0
def classic(x, a, b, wb, tmp):
    h, w = x.shape[1] * 2, x.shape[2] * 2; cfa = np.empty((h, w), np.float32)
    cfa[0::2, 0::2], cfa[0::2, 1::2], cfa[1::2, 0::2], cfa[1::2, 1::2] = x
    np.clip(np.round(cfa * (WH - BK) + BK), 0, 65535).astype('<u2').tofile(tmp + '/i.u16')
    r = subprocess.run([A.host, A.spv, tmp + '/i.u16', str(w), str(h), '0', str(BK), str(WH), str(wb[0]), str(wb[1]), tmp + '/o.u16',
                        repr(a), repr(b), '0', '3', '1', '0'], capture_output=True, text=True)
    if r.returncode: raise RuntimeError(r.stdout + r.stderr)
    o = (np.fromfile(tmp + '/o.u16', '<u2').reshape(h, w).astype(np.float32) / 65535.0 - 1.0 / 16) * 16.0 / 15
    return np.stack([o[0::2, 0::2], o[0::2, 1::2], o[1::2, 0::2], o[1::2, 1::2]])
def synth():
    c = C[rng.integers(64, len(C))]; t = np.asarray(c, np.float32)[:, :p, :p]
    if rng.random() < 0.5: t = t[[0, 2, 1, 3]].transpose(0, 2, 1)
    t = np.maximum(t / np.exp(rng.uniform(0, np.log(16))), 0)
    a = float(np.exp(rng.uniform(np.log(1e-5), np.log(A.amax)))); b = a * float(np.exp(rng.uniform(np.log(1e-4), np.log(0.6))))
    tt = torch.from_numpy(t); nn_ = a * torch.poisson(tt / a) + torch.randn_like(tt) * b ** 0.5
    if A.struct > 0:
        sw = torch.sqrt(a * tt + b); kr = rng.uniform(0, 0.30) * A.struct; kc = rng.uniform(0, 0.35) * A.struct
        lf = F.interpolate(torch.randn(1, 4, p // 8 + 2, p // 8 + 2), size=(p + 16, p + 16), mode='bicubic', align_corners=False)[0, :, 8:8 + p, 8:8 + p]
        nn_ = nn_ + sw * (kr * torch.randn(4, p, 1) + kc * lf / lf.std((1, 2), keepdim=True).clamp(min=1e-6))
    return nn_.numpy(), t, a, b
with tempfile.TemporaryDirectory() as tmp:
    for i in range(n):
        wb = (float(rng.uniform(1.3, 2.6)), float(rng.uniform(1.2, 2.4)))
        if i < len(P['noisy']):
            x = P['noisy'][i].astype(np.float32); t = P['clean'][i].astype(np.float32); m = P['mask'][i]; a, b = map(float, P['ab'][i, :2]); real = 1
        else:
            x, t, a, b = synth(); m = np.ones((p, p), np.uint8); real = 0
        NO[i] = x; CL[i] = classic(x, a, b, wb, tmp); TR[i] = t; MA[i] = m; AB[i] = (a, b, real); WB[i] = wb
        if i % 500 == 0: print(i, n, flush=True)
np.save(os.path.join(A.out, 'ab.npy'), AB); np.save(os.path.join(A.out, 'wb.npy'), WB)
for x in (NO, CL, TR, MA): x.flush()
print('wrote', A.out, n)
