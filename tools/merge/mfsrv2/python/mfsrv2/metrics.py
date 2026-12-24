# SPDX-License-Identifier: Apache-2.0
"""Image metrics for the benchmarks (ledger P5).

PSNR: peak 1.0 on [0, 1]; MSE averaged over all pixels and the 3 channels (default, "mean over
channels" of the squared error). Variant: mean of the three per-channel PSNRs.
SSIM: Wang et al. 2004, Gaussian window sigma 1.5 truncated to 11x11, K1 0.01, K2 0.03, L = 1;
per channel then averaged (default) or on luma Y = 0.299 R + 0.587 G + 0.114 B.
The reconstruction is clipped to [0, 1] before scoring (variant: also quantised to 8 bit).
"""
import numpy as np
from scipy.ndimage import gaussian_filter

Y_WEIGHTS = np.array([0.299, 0.587, 0.114])


def _prep(est, ref, border, quantize8):
    est = np.clip(np.asarray(est, dtype=np.float64), 0.0, 1.0)
    ref = np.asarray(ref, dtype=np.float64)
    if quantize8:
        est = np.round(est * 255.0) / 255.0
    if border:
        est = est[border:-border, border:-border]
        ref = ref[border:-border, border:-border]
    return est, ref


def psnr(est, ref, border=0, per_channel_mean=False, quantize8=False):
    est, ref = _prep(est, ref, border, quantize8)
    if per_channel_mean:
        mses = ((est - ref) ** 2).reshape(-1, est.shape[-1]).mean(axis=0)
        return float(np.mean([10 * np.log10(1.0 / m) if m > 0 else np.inf for m in mses]))
    mse = float(((est - ref) ** 2).mean())
    return 10 * np.log10(1.0 / mse) if mse > 0 else np.inf


def _ssim_plane(a, b):
    k = dict(sigma=1.5, truncate=3.5, mode="reflect")
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_a, mu_b = gaussian_filter(a, **k), gaussian_filter(b, **k)
    saa = gaussian_filter(a * a, **k) - mu_a ** 2
    sbb = gaussian_filter(b * b, **k) - mu_b ** 2
    sab = gaussian_filter(a * b, **k) - mu_a * mu_b
    m = ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))
    return float(m[5:-5, 5:-5].mean())   # drop the window's own border


def ssim(est, ref, border=0, on_y=False, quantize8=False):
    est, ref = _prep(est, ref, border, quantize8)
    if on_y:
        return _ssim_plane(est @ Y_WEIGHTS, ref @ Y_WEIGHTS)
    return float(np.mean([_ssim_plane(est[..., c], ref[..., c]) for c in range(est.shape[-1])]))
