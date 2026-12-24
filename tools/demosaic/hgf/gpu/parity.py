# SPDX-License-Identifier: Apache-2.0
"""Phone GPU output vs PyTorch on one image. parity.py CKPT REMOTE_DIR IMAGE"""
import subprocess, sys, os, tempfile
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import truth_full, mosaic, metrics
from model import load_net, demosaic
ck, rd, im = sys.argv[1:]; g = truth_full(im); g = g[:g.shape[0] // 2 * 2, :g.shape[1] // 2 * 2]; h, w = g.shape[:2]
u = np.round(mosaic(g) * 64511 + 1024).astype("<u2"); c = (u.astype(np.float32) - 1024) / 64511
d = tempfile.mkdtemp(); u.tofile(d + "/i.u16"); sh = lambda *a: subprocess.run(a, check=True, capture_output=True, text=True).stdout
sh("adb", "push", d + "/i.u16", rd + "/i.u16")
print(sh("adb", "shell", f"{os.path.dirname(rd)}/run {rd} {rd}/i.u16 {w} {h} 1024 65535 {rd}/o.f16 3").strip()); sh("adb", "pull", rd + "/o.f16", d + "/o.f16")
o = np.fromfile(d + "/o.f16", "<f2").reshape(h, w, 4)[..., :3].astype(np.float32)
with torch.no_grad(): t = demosaic(load_net(ck), torch.from_numpy(c)).numpy()
B = 24; e = np.abs(o - t)[B:-B, B:-B]; print("max", e.max(), "mean", e.mean(), "PSNR", -10 * np.log10((e ** 2).mean()), "| vs truth dB phone", metrics(o, g).round(3), "torch", metrics(t, g).round(3))
