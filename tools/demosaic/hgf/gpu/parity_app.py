# SPDX-License-Identifier: Apache-2.0
"""App engine (app_host) against torch on a multi-tile picture: parity_app.py APP_HOST TMP QUAD.pt HEXA.pt
Full size: every photosite matches torch, the measured ones too (denoised). View correction off (parity_views.py). Half: area mean, then Bayer.
One-step RGB: every colour of every pixel against torch."""
import os, re, subprocess, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import test_set
from unified import load_u, demosaic_u, cfa_index, masks
torch.set_grad_enabled(False)
host, tmp, q, h = sys.argv[1:5]; nets = {2: load_u(q), 4: load_u(h)}; torch.set_num_threads(4)
im = [l(f)[:512, :768] for f, l in [t for t in test_set("kodak") if t[1](t[0]).shape[1] == 768][:6]]
g = np.concatenate([np.concatenate(im[i:i + 2], 1) for i in (0, 2, 4)], 0)[:1200, :1296] * np.array([.5, 1, .6], np.float32)  # unbalanced, as a sensor
BL, WH = 1024, 61440; bad = 0
for blk, half, order, na in ((2, 0, "RGGB", 0), (2, 0, "GRBG", 1e-3), (2, 0, "GBRG", 0), (2, 0, "BGGR", 0), (4, 0, "GBRG", 1e-3), (4, 1, "GBRG", 0), (4, 1, "RGGB", 1e-3), (4, 1, "BGGR", 0)):
    H, W = g.shape[:2]; idx = cfa_index(H, W, blk, order); m = (g.transpose(2, 0, 1) * masks(idx).numpy()).sum(0)
    if na: m = m + np.random.default_rng(0).normal(size=m.shape) * np.sqrt(na * m + na * .01)
    c = np.clip(np.rint(m * (WH - BL) + BL), 0, WH - 2).astype(np.uint16); f = f"{tmp}/p.u16"; c.tofile(f)
    s = subprocess.run([host, f, str(W), str(H), str(blk), str(["RGGB", "GRBG", "GBRG", "BGGR"].index(order)), str(BL), str(WH), str(half), f + ".out"], capture_output=True, text=True, env={**os.environ, "RGB_OUT": f + ".rgb", "NO_VIEWS": "1"}); assert s.returncode == 0, s.stdout + s.stderr
    a, b, gr, gb = [float(re.search(k + r"=(\S+)", s.stdout)[1]) for k in ("a", "b", "gainR", "gainB")]
    gain = np.array([gr, 1, gb], np.float32); lin = (c.astype(np.float32) - BL) / (WH - BL)
    # torch takes one noise model per picture; per-colour noise is the same thing written into the balanced samples' model
    G = gain[idx]; x = torch.from_numpy(lin * G)
    import unified
    P = 2 * blk; keep = unified.cell_inputs
    def cells(mos, M, _a, _b):  # per-sample variance a g y + b g^2 averaged over the cell, as the shaders do
        X, mm, _ = keep(mos, M, _a, _b); gg = (M * torch.from_numpy(gain).view(1, 3, 1, 1)).sum(1, keepdim=True)
        v = torch.nn.functional.pixel_unshuffle(mos * gg * a + gg * gg * b, 2).mean(1, keepdim=True).clamp(min=0); return X, mm, torch.sqrt(torch.sqrt(v))
    unified.cell_inputs = cells; o = demosaic_u(nets[blk], x, blk, order).numpy() / gain; unified.cell_inputs = keep
    if half: o = o.reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3))
    bi = cfa_index(*o.shape[:2], 1, order); t = np.take_along_axis(o, bi[..., None], 2)[..., 0].clip(0, 1)
    r = (np.fromfile(f + ".out", np.uint16).reshape(t.shape).astype(np.float32) - BL) / (WH - BL); e = r - t
    psnr = -10 * np.log10(np.mean(e ** 2)); seam = np.abs(e[(1024 >> half) - 8:(1024 >> half) + 8]).mean() / np.abs(e).mean(); w = np.fromfile(f + ".rgb", np.uint32).reshape(t.shape); d = (np.stack([w & 2047, w >> 11 & 2047, w >> 22], -1) / np.array([2047, 2047, 1023])) ** 2 - o.clip(0, 1); rgb_db = -10 * np.log10(np.mean(d ** 2)); ok = psnr > 55 and rgb_db > 55; bad += not ok
    print(f"{'ok ' if ok else 'BAD'} block {blk} half {half} {order} noise {na:<5g} engine-vs-torch {psnr:5.1f} dB, max {np.abs(e).max():.4f}, one-step RGB {rgb_db:.1f} dB max {np.abs(d).max():.4f}, seam/mean error {seam:.2f}, est a={a:.2e} b={b:.2e} (true {na:g} {na*.01:g}) R{gr:.2f} B{gb:.2f} | {s.stdout.split('gainB')[1][6:].strip()}", flush=True)
sys.exit(bad > 0)
