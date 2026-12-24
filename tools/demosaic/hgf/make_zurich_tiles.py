# SPDX-License-Identifier: Apache-2.0
"""Zurich RAW-to-RGB full-resolution Canon JPEGs (CC BY-NC-SA 4.0: research weights only unless the owner rules
otherwise), 3x3 area-downscaled in linear light, 20 tiles each (half most textured). make_zurich_tiles.py DIR OUT.npy"""
import glob, sys
import numpy as np
from common import load, split, to_srgb
T = 192
fs = [f for f in sorted(glob.glob(sys.argv[1] + "/*.jpg")) if split(f) >= 2]; rng = np.random.default_rng(5)
A = np.lib.format.open_memmap(sys.argv[2], "w+", np.uint8, (len(fs) * 20, T, T, 3)); n = 0
for f in fs:
    x = load(f); h, w = x.shape[0] // 3, x.shape[1] // 3; x = x[:3 * h, :3 * w].reshape(h, 3, w, 3, 3).mean((1, 3))
    c = []
    for _ in range(60):
        a, b = rng.integers(0, h - T + 1), rng.integers(0, w - T + 1); t = to_srgb(x[a:a + T, b:b + T]); g = t.mean(2)
        c.append((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean(), t))
    c.sort(key=lambda v: -v[0]); pick = c[:10] + [c[j] for j in 10 + rng.permutation(50)[:10]]
    for _, t in pick: A[n] = (np.clip(t, 0, 1) * 255 + .5).astype(np.uint8); n += 1
A.flush(); open(sys.argv[2] + ".n", "w").write(str(n)); print("zurich files", len(fs), "tiles", n)
