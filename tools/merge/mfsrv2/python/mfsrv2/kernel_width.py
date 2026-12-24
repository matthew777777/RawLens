# SPDX-License-Identifier: Apache-2.0
"""D93 learned kernel width (MFSRv2-choice, experiment): a small CNN on the reference frame's quad grid picks the k_denoise factor
per pixel in place of law "context"'s hand rule (flat x 1.5 / texture x 0.35 by an excess-energy threshold), which over-smooths weak
texture at dusk and night (33TJ asphalt). Trained on image MSE vs truth with a do-no-harm term against today's law
(bench/out/m2a-prototypes/d93data.py, d93train.py). Inputs: context coherence and excess energy at 4 and 8 corners, log brightness,
log10 a, frames / 16. Output s in [0, 1] -> factor = piecewise-linear interpolation of the candidate factors C at s (K - 1)."""
import os

import numpy as np

from . import grey, kernel, noise
from .scene_gate import gate

WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_width.npz")


def features(j0, a, b, n):
    m = noise.NoiseModel([a] * 3, [b] * 3)
    G = grey.quad(noise.gat_rggb(j0, m, True))
    f, box0 = [], kernel.CTX_BOX
    try:
        for box in (4, 8):
            kernel.CTX_BOX = box
            coh, exc = kernel.context(G)
            f += [coh, np.log1p(np.clip(exc, -0.99, 1e3) + 1.0)]
    finally:
        kernel.CTX_BOX = box0
    lum = np.maximum(0.25 * (j0[0::2, 0::2] + j0[0::2, 1::2] + j0[1::2, 0::2] + j0[1::2, 1::2]), 1e-4)
    h, w = G.shape
    f += [np.log10(lum), np.full((h, w), np.log10(max(a, 1e-6))), np.full((h, w), n / 16.0)]
    return np.stack(f).astype(np.float32)


def factor_map(j0, a, b, n, weights=WEIGHTS):
    """k_denoise factor per quad pixel (h/2, w/2)."""
    wz = dict(np.load(weights))
    s = gate(features(j0, a, b, n), wz)[0]
    C = np.asarray(wz["C"], np.float64)
    return np.interp(s * (len(C) - 1), np.arange(len(C)), C)
