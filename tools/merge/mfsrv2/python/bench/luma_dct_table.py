# SPDX-License-Identifier: Apache-2.0
"""D108: noise spectrum of the merged brightness in 8 x 8 DCT blocks, for a flat merge kernel of std `sigma` raw px at output scale s.
Value = variance of the coefficient x frames / variance of one weighted RGGB luma sample set. Pure-noise bursts through the merge's own weights
(3 x 3 samples around the nearest one, red / blue exponent x 0.5, random sub-pixel shifts). Prints the separable fit c * p[i] * p[j]."""
import sys
import numpy as np
from scipy.fft import dctn

W, F, CS = np.array([0.25, 0.5, 0.25]), 10, 0.5


def merge(sigma, s, n, r):
    q = (np.arange(n * s) + 0.5) / s - 0.5
    N, D = np.zeros((3, n * s, n * s)), np.zeros((3, n * s, n * s))
    for f in range(F):
        v, z = (r.uniform(0, 2, 2) if f else np.zeros(2)), r.standard_normal((n, n))
        cy, cx = np.floor(q + v[1] + 0.5).astype(int), np.floor(q + v[0] + 0.5).astype(int)
        for j in (-1, 0, 1):
            for i in (-1, 0, 1):
                y, x = cy + j, cx + i
                d2 = ((y - q - v[1]) ** 2)[:, None] + ((x - q - v[0]) ** 2)[None]
                zz = z[np.ix_(y % n, x % n)]
                ch = (y % 2)[:, None] + (x % 2)[None]                       # RGGB: 0 = red, 1 = green, 2 = blue
                for k in range(3):
                    w = np.exp(-0.5 * d2 / sigma ** 2 * (1.0 if k == 1 else CS)) * (ch == k)
                    N[k] += w * zz
                    D[k] += w
    return N / np.maximum(D, 1e-300)


for s in (1, 2):
    for sigma in (0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0):
        P = 0
        for seed in range(2):
            Y = np.tensordot(W, merge(sigma, s, 192, np.random.default_rng(seed)), 1)
            B = Y[: Y.shape[0] // 8 * 8, : Y.shape[1] // 8 * 8].reshape(Y.shape[0] // 8, 8, -1, 8).transpose(0, 2, 1, 3)
            P = P + (dctn(B, axes=(2, 3), norm="ortho") ** 2).mean((0, 1)) * F / (W ** 2).sum() / 2
        L = np.log(0.5 * (P + P.T))
        p = np.exp(L.mean(1) - L.mean() / 2)
        e = np.exp(np.abs(L - np.log(np.outer(p, p)))).max()
        print("s%d sigma %.2f" % (s, sigma), "{" + ", ".join("%.4f" % v for v in p) + "},", "worst misfit x%.2f" % e, flush=True)
