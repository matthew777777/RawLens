# SPDX-License-Identifier: Apache-2.0
"""GPU output (gen_u.py shaders) vs PyTorch, every pattern.
parity_u.py CKPT SHADER_DIR IMAGE [--adb REMOTE_DIR] [--runner LOCAL_EXE]   (CKPT may be SHADER_DIR/net.pt for random weights)"""
import argparse, subprocess, sys, os, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import truth_full, metrics
from unified import load_u, demosaic_u, cfa_index, masks, canon_offset
a = argparse.ArgumentParser(); a.add_argument("ckpt"); a.add_argument("dir"); a.add_argument("image"); a.add_argument("--adb"); a.add_argument("--runner"); a = a.parse_args()
g = truth_full(a.image); g = g[:g.shape[0] // 12 * 12, :g.shape[1] // 12 * 12]; h, w = g.shape[:2]
net = load_u(a.ckpt); d = tempfile.mkdtemp(); sh = lambda *c: subprocess.run(c, check=True, capture_output=True, text=True).stdout
for blk, oy, ox, na in ((1, 0, 0, 0), (1, 1, 0, 0), (2, 0, 0, 0), (2, 1, 3, 1e-3), (3, 0, 0, 0), (3, 2, 5, 1e-3)):
    idx = cfa_index(h, w, blk, "RGGB", oy, ox); mos = (g.transpose(2, 0, 1) * masks(idx).numpy()).sum(0)
    if na: mos = mos + np.random.default_rng(1).normal(size=mos.shape).astype(np.float32) * np.sqrt(na * np.maximum(mos, 0) + na * .01)
    u = np.round(np.clip(mos, 0, 1) * 64511 + 1024).astype("<u2"); c = (u.astype(np.float32) - 1024) / 64511; u.tofile(d + "/i.u16")
    args = [str(w), str(h), "1024", "65535"]; extra = ["3", str(blk), str(canon_offset(blk, "RGGB", oy, ox)[0] * 16 + canon_offset(blk, "RGGB", oy, ox)[1]), str(na), str(na * .01)]
    if a.adb:
        sh("adb", "push", d + "/i.u16", a.adb + "/i.u16")
        out = sh("adb", "shell", " ".join([f"{os.path.dirname(a.adb)}/run", a.adb, a.adb + "/i.u16", *args, a.adb + "/o.f16", *extra])); sh("adb", "pull", a.adb + "/o.f16", d + "/o.f16")
    else:
        out = sh(a.runner, a.dir, d + "/i.u16", *args, d + "/o.f16", *extra)
    o = np.fromfile(d + "/o.f16", "<f2").reshape(h, w, 4)[..., :3].astype(np.float32)
    with torch.no_grad(): t = demosaic_u(net, torch.from_numpy(c), blk, "RGGB", oy, ox, na, na * .01).numpy()
    B = 24; e = np.abs(o - t)[B:-B, B:-B]
    print(f"blk {blk} off {oy},{ox} noise {na}: max {e.max():.4f} mean {e.mean():.5f} PSNR {-10 * np.log10((e ** 2).mean()):.1f} | truth sRGB gpu {metrics(o, g)[1]:.2f} torch {metrics(t, g)[1]:.2f} |", out.strip().split(" ms")[0][-60:])
