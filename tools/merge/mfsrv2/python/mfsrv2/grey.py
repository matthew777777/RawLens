# SPDX-License-Identifier: Apache-2.0
"""N7 (M1.4): alignment grey images from a phase-normalised RGGB mosaic (ledger D6).

Variants (all return (grey, grey_step); grey_step = raw pixels per grey pixel, coords.py):
  quad      2x2-quad average, half resolution (Hasinoff 2016 / likely Wronski; IPOL "decimated").
  sqrt_quad sqrt of the quad average: variance-stabilised for shot noise (PhotonCamera study, M0.5).
  fft       IPOL Alg.3: zero the mosaic's spectrum outside [-pi/2, pi/2]^2 (literal index ranges),
            full resolution. Full-frame FFT is a section 10.5 runtime exclusion: reference only.
  fir       separable half-band FIR (cut-off pi/2), full resolution: the runtime candidate.
            A half-band filter has H(pi) = 0 exactly, so the Bayer carrier at pi is removed.
"""
import numpy as np
from scipy.ndimage import convolve1d

VARIANTS = ("quad", "sqrt_quad", "fft", "fir")


def quad(J):
    return 0.25 * (J[0::2, 0::2] + J[0::2, 1::2] + J[1::2, 0::2] + J[1::2, 1::2])


def fft_lowpass(J):
    """IPOL Alg.3: keep frequencies f with -1/4 <= f < 1/4 cycles/pixel on both axes (centred-index ranges)."""
    H, W = J.shape
    F = np.fft.fftshift(np.fft.fft2(J))
    F[: H // 4, :] = 0
    F[3 * H // 4:, :] = 0
    F[:, : W // 4] = 0
    F[:, 3 * W // 4:] = 0
    return np.real(np.fft.ifft2(np.fft.ifftshift(F)))


def halfband_taps(half_length=5):
    """Hann-windowed half-band (ideal cut-off pi/2) FIR, 2*half_length+1 taps, DC gain 1."""
    k = np.arange(-half_length, half_length + 1)
    h = 0.5 * np.sinc(k / 2.0)
    w = 0.5 + 0.5 * np.cos(np.pi * k / (half_length + 1))
    h = h * w
    odd = (k % 2) != 0
    h[odd] *= 0.5 / h[odd].sum()          # exact half-band after windowing: centre 1/2, odd taps sum to 1/2
    return h                               # -> H(0) = 1, H(pi) = 0 exactly; even taps (k != 0) are 0


def fir_lowpass(J, half_length=5):
    h = halfband_taps(half_length)
    # whole-sample symmetric extension (scipy "mirror"): keeps the Bayer carrier alternating at the border
    return convolve1d(convolve1d(J, h, axis=0, mode="mirror"), h, axis=1, mode="mirror")


def grey(J, variant="fft"):
    if variant == "quad":
        return quad(J), 2
    if variant == "sqrt_quad":
        return np.sqrt(np.maximum(quad(J), 0.0)), 2
    if variant == "fft":
        return fft_lowpass(J), 1
    if variant == "fir":
        return fir_lowpass(J), 1
    raise ValueError(f"unknown grey variant {variant!r}; expected one of {VARIANTS}")


def noise_var(G, model, variant):
    """Noise variance map of an alignment grey image G, from the mosaic noise model (gain measured once)."""
    a, b = model.mosaic()
    if variant == "sqrt_quad":                           # G = sqrt(quad): var(G) = var(quad) / (4 G^2)
        q = np.maximum(G * G, 1e-6)
        return np.maximum(a * q + b, model.floor) * 0.25 / (4 * q)
    if variant not in _GAIN:
        one = lambda y, x: (grey(np.where((np.arange(64)[:, None] == y) & (np.arange(64) == x), 1.0, 0.0), variant)[0] ** 2).sum()
        _GAIN[variant] = float(np.mean([one(32 + i, 32 + j) for i in (0, 1) for j in (0, 1)])) * (4 if variant == "quad" else 1)
    return np.maximum(a * G + b, model.floor) * _GAIN[variant]


_GAIN = {}
