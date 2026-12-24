# SPDX-License-Identifier: Apache-2.0
"""N10 + N11 (M1.5): structure tensor and merge-kernel covariance per frame (IPOL'23 section 2.2.1, Alg.5).

Sources (paper text only): IPOL'23 Eq.7 (tensor), Eq.10 (A, D), Eq.12-16 (kernel law), Alg.5, and
Wronski'19 section 5.1.2 for the law as printed (ledger D1-D3).

Input is the quad grey of the variance-stabilised mosaic, G = quad(GAT(J_n)), one per frame (D14). Output is
the covariance Omega_n on the quad grid in RAW PIXELS^2, stored as (..., 3) = (xx, xy, yy), bilinearly
interpolated at the merge position (IPOL Alg.4 interpolates Omega itself, then inverts).

No eigenvectors are needed: with r = hypot(Sxx - Syy, 2 Sxy) and cos2t = (Sxx - Syy)/r, sin2t = 2 Sxy/r,
    Omega = (k1^2 + k2^2)/2 * I + (k1^2 - k2^2)/2 * [[cos2t, sin2t], [sin2t, -cos2t]]
equals IPOL Eq.16 exactly (k1 across the edge, k2 along it).
"""
from dataclasses import dataclass

import numpy as np

from . import coords, grey, noise

LAWS = ("threshold", "linear", "paper")     # IPOL Eq.15 (default) | IPOL Eq.14 | Wronski as printed (Eq.12)
CONTEXT = "context"                         # ledger D56; needs the neighbourhood: covariance_context
A_EDGE = 1.9                                # IPOL Eq.15 threshold


@dataclass
class Tensor:
    xx: np.ndarray
    xy: np.ndarray
    yy: np.ndarray

    @property
    def r(self):
        return np.hypot(self.xx - self.yy, 2.0 * self.xy)

    @property
    def lam1(self):
        return 0.5 * (self.xx + self.yy + self.r)

    @property
    def lam2(self):
        return np.maximum(0.5 * (self.xx + self.yy - self.r), 0.0)

    @property
    def axis2(self):
        """(cos 2t, sin 2t) of the dominant gradient direction t; (0, 0) where the tensor is isotropic."""
        r = self.r
        s = np.where(r > 0, r, 1.0)
        return np.where(r > 0, (self.xx - self.yy) / s, 0.0), np.where(r > 0, 2.0 * self.xy / s, 0.0)


def corner_gradients(G):
    """Gradients at the (H-1, W-1) pixel corners: forward differences / 2, averaged across the corner."""
    a, b, c, d = G[:-1, :-1], G[:-1, 1:], G[1:, :-1], G[1:, 1:]
    return 0.25 * (b - a + d - c), 0.25 * (c - a + d - b)


def structure_tensor(G):
    """Sum of the outer products of the four corner gradients around each grey pixel (IPOL Eq.7).

    Border pixels have 2 or 1 corners (Alg.5 does not say what to do); their sum is rescaled to four
    corners so that the noise floor, and with it D, is the same as in the interior (ledger D36).
    """
    G = np.asarray(G, dtype=np.float64)
    jx, jy = corner_gradients(G)
    H, W = G.shape

    def four(v):
        p = np.zeros((H + 1, W + 1))
        p[1:-1, 1:-1] = v
        return p[:-1, :-1] + p[:-1, 1:] + p[1:, :-1] + p[1:, 1:]

    n = four(np.ones_like(jx))
    return Tensor(*(four(v) * 4.0 / n for v in (jx * jx, jx * jy, jy * jy)))


def anisotropy(S):
    """A = 1 + sqrt((lam1 - lam2)/(lam1 + lam2)) in [1, 2] (Eq.10a); 1 where the image is constant."""
    tr = S.xx + S.yy
    return 1.0 + np.sqrt(np.clip(np.where(tr > 0, S.r / np.where(tr > 0, tr, 1.0), 0.0), 0.0, 1.0))


def noise_weight(S, D_th, D_tr):
    """D = clamp(1 - sqrt(lam1)/D_tr + D_th, 0, 1) (Eq.10b): 1 = noise dominates, 0 = detail."""
    return np.clip(1.0 - np.sqrt(S.lam1) / D_tr + D_th, 0.0, 1.0)


def shape_factors(A, k_stretch, k_shrink, law="threshold"):
    """(f1 across the edge, f2 along it)."""
    if law == "threshold":
        e = A > A_EDGE
        return np.where(e, 1.0 / k_shrink, 1.0), np.where(e, k_stretch, 1.0)
    if law == "linear":
        return (A - 1.0) / k_shrink + (2.0 - A), k_stretch * (A - 1.0) + (2.0 - A)
    if law == "paper":                         # stretches flat regions too (A = 1): for the record only
        return 1.0 / (A * k_shrink), A * k_stretch
    raise ValueError(f"unknown kernel law {law!r}; expected one of {LAWS}")


def covariance(S, p, law="threshold"):
    """Omega (..., 3) = (xx, xy, yy) in raw px^2 from a Tensor and the parameters p of noise.schedule."""
    A, D = anisotropy(S), noise_weight(S, p["D_th"], p["D_tr"])
    f1, f2 = shape_factors(A, p["k_stretch"], p["k_shrink"], law)
    k1 = p["k_detail"] * ((1.0 - D) * f1 + D * p["k_denoise"])
    k2 = p["k_detail"] * ((1.0 - D) * f2 + D * p["k_denoise"])
    m, h = 0.5 * (k1 * k1 + k2 * k2), 0.5 * (k1 * k1 - k2 * k2)
    c2, s2 = S.axis2
    # S isotropic (r = 0) has no axis: A = 1 there, so f1 = f2 and h = 0 for the corrected laws; the
    # as-printed law keeps h != 0 and an arbitrary basis, the axis (0, 0) then gives the isotropic mean
    return np.stack([m + h * c2, h * s2, m - h * c2], axis=-1)


# Law "context" (ledger D56), constants tuned on 9 synthetic scenes x 3 noise levels x 2 scales and checked on 5 real bursts
STRETCH_MIN, STRAIGHT = 1.5, (0.90, 0.98)      # stretch on a locally straight structure; coherence of a really straight edge
DENOISE_TEXTURE, DENOISE_FLAT, TEXTURE = 0.35, 0.45, 2.0   # factors on k_denoise; excess gradient energy that counts as texture
DENOISE_WEAK, WEAK_EXCESS = 0.7, 4.0           # D114, burst with a frame of another exposure: factor in texture close to the noise
CTX_BOX = 4                                     # corners per side of the context window (experiment: 8 = weak texture measurable)
KW_MAP = None                                   # D93: learned k_denoise factor per quad pixel (kernel_width.factor_map), replaces the rule


def context(G):
    """(coherence, excess energy) of the gradients at the 4 x 4 corners around each grey pixel.

    coherence = (l1 - l2) / (l1 + l2): near 1 only where one direction holds over the whole neighbourhood. Excess = gradient
    energy over that of pure noise, minus 1: G is the mean of four variance-stabilised samples, so its noise variance is 1/4 and
    the expected energy per corner is 2 / 16 in the units of corner_gradients.
    """
    jx, jy = corner_gradients(np.asarray(G, dtype=np.float64))
    H, W = G.shape

    B = CTX_BOX

    def box(v):
        c = np.pad(np.cumsum(np.cumsum(np.pad(v, B // 2), 0), 1), ((1, 0), (1, 0)))   # corners p - B/2 .. p + B/2 - 1, missing ones 0
        return (c[B:, B:] - c[:-B, B:] - c[B:, :-B] + c[:-B, :-B])[:H, :W]

    S, n = Tensor(box(jx * jx), box(jx * jy), box(jy * jy)), box(np.ones_like(jx))
    tr = S.xx + S.yy
    return S.r / np.maximum(tr, 1e-30), tr * 8.0 / n - 1.0


def covariance_context(S, G, p, mixed=False):
    """Threshold law with two widths decided by the neighbourhood: the full stretch only on really straight edges, wider
    where it is flat than in texture (brightness noise in flat areas: single.luma_dct, D108). Short accidental directions in texture and noise otherwise grow brush strokes."""
    coh, excess = context(G)
    u = np.clip((coh - STRAIGHT[0]) / (STRAIGHT[1] - STRAIGHT[0]), 0.0, 1.0)
    v = np.clip(excess / TEXTURE, 0.0, 1.0)
    tex = DENOISE_TEXTURE
    if mixed:                                                             # D114: thin kernels often miss the long frame's samples
        tex = DENOISE_WEAK + (DENOISE_TEXTURE - DENOISE_WEAK) * np.clip(0.5 * np.log2(np.maximum(excess, 1e-3) / WEAK_EXCESS), 0.0, 1.0)
    fac = DENOISE_FLAT + (tex - DENOISE_FLAT) * v
    if KW_MAP is not None and KW_MAP.shape == G.shape:                    # D93 (same quad grid as every frame: shifts are small)
        fac = KW_MAP
    q = dict(p, k_stretch=STRETCH_MIN + (p["k_stretch"] - STRETCH_MIN) * u, k_denoise=np.maximum(p["k_denoise"] * fac, 1.0))
    return covariance(S, q)


def kernel_map(J, model, p, law="threshold", per_channel=True, vst=True, mixed=False):
    """Frame mosaic (RGGB, normalised) -> Omega on the quad grid.

    model: noise model (per-channel GAT, or one mosaic GAT as in IPOL with per_channel=False).
    vst=False: raw-grey tensor, for the paper's own D_th / D_tr (noise.SCHEDULE_PAPER_RAW).
    """
    Z = noise.gat_rggb(J, model, per_channel) if vst else np.asarray(J, dtype=np.float64)
    G = grey.quad(Z)
    if law == CONTEXT:
        return covariance_context(structure_tensor(G), G, p, mixed)
    return covariance(structure_tensor(G), p, law)


def fetch(omega, x, y, interp="bilinear"):
    """Omega at raw coordinates (x, y) of its own frame, clamped at the border.

    bilinear = paper/IPOL; nearest = the quad containing the point (section 5 hypothesis H3 toggle).
    """
    H, W, _ = omega.shape
    if interp == "nearest":
        return omega[np.clip(coords.quad_index(y), 0, H - 1), np.clip(coords.quad_index(x), 0, W - 1)]
    if interp != "bilinear":
        raise ValueError(f"unknown interp {interp!r}")
    qx, qy = np.clip(coords.raw_to_quad(x), 0, W - 1), np.clip(coords.raw_to_quad(y), 0, H - 1)
    x0 = np.minimum(np.floor(qx).astype(np.int64), max(W - 2, 0))
    y0 = np.minimum(np.floor(qy).astype(np.int64), max(H - 2, 0))
    x1, y1 = np.minimum(x0 + 1, W - 1), np.minimum(y0 + 1, H - 1)
    fx, fy = (qx - x0)[..., None], (qy - y0)[..., None]
    return ((omega[y0, x0] * (1 - fx) + omega[y0, x1] * fx) * (1 - fy)
            + (omega[y1, x0] * (1 - fx) + omega[y1, x1] * fx) * fy)


def invert(omega):
    """Inverse of symmetric 2x2 Omega, same (xx, xy, yy) layout."""
    xx, xy, yy = omega[..., 0], omega[..., 1], omega[..., 2]
    det = xx * yy - xy * xy
    return np.stack([yy, -xy, xx], axis=-1) / det[..., None]


def weight(omega_inv, dx, dy):
    """w = exp(-d^T Omega^-1 d / 2); d in raw pixels of the same frame (Alg.4 lines 9-10)."""
    q = omega_inv[..., 0] * dx * dx + 2.0 * omega_inv[..., 1] * dx * dy + omega_inv[..., 2] * dy * dy
    return np.exp(-0.5 * q)
