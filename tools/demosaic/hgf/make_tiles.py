# SPDX-License-Identifier: Apache-2.0
"""Training tiles: one 192x192 sRGB-coded uint8 tile per training image, the most textured of 6 random picks for 3 of 4 images."""
import sys
import numpy as np
from common import oi, truth_half, to_srgb

T = 192
def main(out):
    rng = np.random.default_rng(3); fs = oi("train"); rng.shuffle(fs)
    A = np.lib.format.open_memmap(out, "w+", np.uint8, (len(fs), T, T, 3)); n = 0
    for i, f in enumerate(fs):
        x = truth_half(f); h, w = x.shape[:2]
        if h < T or w < T: continue
        c = []
        for _ in range(6 if i % 4 else 1):
            a, b = rng.integers(0, h - T + 1), rng.integers(0, w - T + 1); t = to_srgb(x[a:a + T, b:b + T])
            g = t.mean(2); c.append((np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean(), t))
        A[n] = np.clip(max(c, key=lambda v: v[0])[1] * 255 + .5, 0, 255).astype(np.uint8); n += 1
        if i % 1000 == 0: print(i, n, flush=True)
    A.flush(); print("tiles", n)
    open(out + ".n", "w").write(str(n))
main(sys.argv[1])
