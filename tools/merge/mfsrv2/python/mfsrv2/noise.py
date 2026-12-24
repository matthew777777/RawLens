# SPDX-License-Identifier: Apache-2.0
"""N3-N6 (M1.3): noise model, burst-fit estimator, Monte-Carlo sigma_t/d_t LUT, GAT, SNR schedule.

Noise model: per CFA channel c in {R, G, B}, variance of a normalised sample y is a_c * y + b_c
(plan section 8). Exactly two sources are permitted, in priority order:
  (1) the learned RawLens per-device model (ported at M4; passed in as `learned`), burst-checked;
  (2) the per-burst fit from the burst itself (`fit_burst`).
Camera2 SENSOR_NOISE_PROFILE / DNG NoiseProfile are never read (ledger D15).

IPOL'23 references: GAT Eq.11, Monte Carlo Alg.10, SNR Eq.22-23, schedule Eq.24 + T rule.
"""
import os
from dataclasses import dataclass, field

import numpy as np

from . import cfa

CHANNELS = ("R", "G", "B")


# ---------------------------------------------------------------- model

@dataclass
class NoiseModel:
    a: np.ndarray                 # (3,) shot coefficient per channel R, G, B
    b: np.ndarray                 # (3,) read variance per channel
    source: str = "burst-fit"     # "learned" | "burst-fit" | "learned+burst" | "synthetic"
    a_se: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))   # standard errors (fit)
    b_se: np.ndarray = field(default_factory=lambda: np.full(3, np.nan))
    n_samples: np.ndarray = field(default_factory=lambda: np.zeros(3))      # flat blocks used per channel
    floor: float = 0.0            # variance floor; quantisation 1/(12*(white-black)^2) when known (ledger D23)

    def __post_init__(self):
        self.a = np.asarray(self.a, dtype=np.float64).reshape(3)
        self.b = np.asarray(self.b, dtype=np.float64).reshape(3)

    def var(self, y, c):
        return np.maximum(self.a[c] * np.asarray(y, dtype=np.float64) + self.b[c], self.floor)

    def mosaic(self):
        """Single (a, b) of the RGGB mosaic (site-count weights 1:2:1), for SNR and pure-mode GAT."""
        w = np.array([0.25, 0.5, 0.25])
        return float(w @ self.a), float(w @ self.b)

    def var_map(self, img_rggb):
        """Per-pixel variance of a phase-normalised RGGB image."""
        h, w = img_rggb.shape
        cm = cfa.channel_map("RGGB", h, w)
        return np.maximum(self.a[cm] * img_rggb + self.b[cm], self.floor)


def quantisation_floor(white, black):
    """Variance of uniform rounding to integer counts, in normalised units: 1 / (12 (white - black)^2)."""
    return 1.0 / (12.0 * (float(white) - float(np.max(black))) ** 2)


# ---------------------------------------------------------------- burst fit (source 2)

# Weak-texture patch selection (after Liu, Tanaka, Okutomi, "Single-image noise level estimation for
# blind denoising", TIP 2013), made signal-dependent by brightness binning. For a P x P patch of
# same-colour samples, tau = sum of squared horizontal + vertical first differences. Under pure noise of
# variance s^2, tau / s^2 has a fixed distribution (simulated once). Texture only raises tau, so per bin:
#   s^2 <- mean(tau | tau < s^2 * Q) / M,   Q = q-quantile of tau/s^2 under noise, M = mean below Q,
# iterated to a fixed point. The only constant is the confidence level q (a test level, not a scene threshold).
_PATCH = 8
_CONF = 0.99
_NOISE_TAU = {}


def _noise_tau_stats(P=_PATCH, q=_CONF, n=100000, seed=777):
    key = (P, q)
    if key not in _NOISE_TAU:
        z = np.random.default_rng(seed).standard_normal((n, P, P))
        tau = (np.diff(z, axis=1) ** 2).sum(axis=(1, 2)) + (np.diff(z, axis=2) ** 2).sum(axis=(1, 2))
        Q = float(np.quantile(tau, q))
        below = tau[tau < Q]
        _NOISE_TAU[key] = (Q, float(below.mean()), float(below.std()))
    return _NOISE_TAU[key]


def _plane_patches(plane, ok, P=_PATCH):
    """Non-overlapping P x P patches of a same-colour plane: (mean, tau) for fully valid patches."""
    h, w = plane.shape
    H, W = h // P * P, w // P * P
    x = plane[:H, :W].reshape(H // P, P, W // P, P).transpose(0, 2, 1, 3).reshape(-1, P, P)
    o = ok[:H, :W].reshape(H // P, P, W // P, P).transpose(0, 2, 1, 3).reshape(-1, P * P).all(axis=1)
    x = x[o]
    tau = (np.diff(x, axis=1) ** 2).sum(axis=(1, 2)) + (np.diff(x, axis=2) ** 2).sum(axis=(1, 2))
    return x.mean(axis=(1, 2)), tau


def _bin_variance(tau, Q, M, S, iters=30):
    """Fixed-point weak-texture variance for one brightness bin -> (s2, se, n_selected)."""
    s2 = float(np.quantile(tau, 0.1)) / M          # start below the texture, iteration moves it to the fixed point
    sel = tau < s2 * Q
    for _ in range(iters):
        sel = tau < s2 * Q
        if sel.sum() < 2:
            return np.nan, np.nan, 0
        new = float(tau[sel].mean()) / M
        if abs(new - s2) <= 1e-6 * s2:
            s2 = new
            break
        s2 = new
    n = int(sel.sum())
    return s2, s2 * (S / M) / np.sqrt(n), n


def _fit_line(xs, ys, ses, name):
    """WLS var = a*mu + b over brightness bins, one-sided rejection of bins > 3 se above the line.

    Constrained to a >= 0 (sensor noise never falls with brightness): a falling line means texture or a lack of
    brightness range, and the solution is then the constant a = 0 over the same bins (ledger D42).
    """
    if xs.size < 2:
        raise ValueError(f"burst fit: fewer than 2 usable brightness bins for channel {name}")

    def wls(keep):
        A = np.column_stack([xs[keep], np.ones(keep.sum())])
        Wv = 1.0 / ses[keep] ** 2
        cov = np.linalg.inv(A.T @ (A * Wv[:, None]))
        coef = cov @ A.T @ (Wv * ys[keep])
        if coef[0] < 0:
            coef = np.array([0.0, float(Wv @ ys[keep] / Wv.sum())])
        elif coef[1] < 0:                          # D121: nor is it ever below zero in the dark: the line through the origin
            coef = np.array([float((Wv * xs[keep]) @ ys[keep] / ((Wv * xs[keep]) @ xs[keep])), 0.0])
        return coef, cov

    keep = np.ones(xs.size, bool)
    for _ in range(5):
        coef, _cov = wls(keep)
        new_keep = (ys - (coef[0] * xs + coef[1])) / ses < 3.0
        if new_keep.sum() < 2:
            break                              # nothing survives rejection: keep all, se reflects the scatter
        if np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coef, cov = wls(keep)
    r = (ys[keep] - (coef[0] * xs[keep] + coef[1])) / ses[keep]
    scale = max(float(r @ r) / max(keep.sum() - 2, 1), 1.0)
    se = np.sqrt(np.diag(cov) * scale)
    return coef[0], coef[1], se[0], se[1]


def fit_burst(frames, masks=None, bins=24, min_patches=40, floor=0.0):
    """Per-burst noise fit (source 2), stage 1 (spatial), from phase-normalised RGGB frames in normalised units.

    Spatial statistics cannot separate static scene texture/grain from sensor noise, so on content without
    flat areas this is an upper bound (never an under-estimate). It is used before alignment (SNR -> tile
    size). Stage 2 (temporal, from aligned frame differences) refines it after alignment (M1.4, ledger D22).

    frames: list of (h, w) arrays; masks: list of (h, w) bool "valid" (not saturated / black-clipped).
    Frames have independent noise, so patches are pooled over frames. Per channel: brightness bins ->
    weak-texture fixed-point variance -> weighted least squares var = a*mu + b, with one-sided rejection of
    bins that sit above the line by more than 3 standard errors (texture that survived selection).
    """
    Q, M, S = _noise_tau_stats()
    source = "burst-fit"
    a, b, a_se, b_se, ns = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for c in range(3):
        mus, taus = [], []
        for k, f in enumerate(frames):
            ok = np.ones(f.shape, bool) if masks is None else masks[k]
            for oy, ox in {0: [(0, 0)], 1: [(0, 1), (1, 0)], 2: [(1, 1)]}[c]:
                m, t = _plane_patches(f[oy::2, ox::2], ok[oy::2, ox::2])
                mus.append(m)
                taus.append(t)
        mu, tau = np.concatenate(mus), np.concatenate(taus)
        nb = int(np.clip(mu.size // (min_patches + 1), 2, bins))     # small crops: fewer bins, not empty ones
        edges = np.unique(np.quantile(mu, np.linspace(0, 1, nb + 1)))
        xs, ys, ses = [], [], []
        used = 0
        for i in range(len(edges) - 1):
            sel = (mu >= edges[i]) & ((mu < edges[i + 1]) if i < len(edges) - 2 else (mu <= edges[i + 1]))
            if sel.sum() < min_patches:
                continue
            s2, se, n = _bin_variance(tau[sel], Q, M, S)
            if n < min_patches // 4 or not np.isfinite(s2):
                continue
            xs.append(float(mu[sel].mean()))
            ys.append(s2)
            ses.append(se)
            used += n
        xs, ys, ses = map(np.asarray, (xs, ys, ses))
        if xs.size < 2 and tau.size >= min_patches:
            # No two brightness bins hold a flat population: constant variance of the flattest patches (D46)
            n = min_patches // 4
            b[c] = float(np.sort(tau)[:n].mean()) / M
            a_se[c], b_se[c], ns[c] = np.inf, np.inf, n
            source = "burst-fit (no flat areas: flattest patches)"
            continue
        a[c], b[c], a_se[c], b_se[c] = _fit_line(xs, ys, ses, CHANNELS[c])
        ns[c] = used
    return NoiseModel(a, b, source, a_se, b_se, ns, floor)


# ---------------------------------------------------------------- burst fit stage 2 (temporal)
# Frame pairs (reference included) whose relative shift on the same-colour plane is an integer within
# `tol` plane px: frame i at p + s_i and frame j at p + s_j (integer offsets, s_i - s_j = round(v_i - v_j))
# see the same scene point, so d = plane_i - plane_j cancels static texture and grain WITHOUT
# interpolation (bilinear on an aliased 2-px-pitch plane leaves scene residue, M1.4 finding F3).
# d has variance 2 s^2(mu); tau = sum (d - mean d)^2 (mean removes exposure differences); the
# weak-texture fixed point of stage 1 then rejects residual misregistration like texture.
_PAIR_TAU = {}
ALIGN_ERROR, LEAK_FLOOR = 0.05, 1.0    # D62 (off: 1.0 keeps tau): 0.1 fixed text but took 73-89 % too little on star, edge, patches by day


def _pair_tau_stats(P=_PATCH, q=_CONF, n=100000, seed=4242):
    """Noise-only tau / s^2 for d = z_i - z_j (unit variance each): ~ 2 chi2(P*P - 1), simulated."""
    key = (P, q)
    if key not in _PAIR_TAU:
        rng = np.random.default_rng(seed)
        d = rng.standard_normal((n, P, P)) - rng.standard_normal((n, P, P))
        tau = ((d - d.mean(axis=(1, 2), keepdims=True)) ** 2).sum(axis=(1, 2))
        Q = float(np.quantile(tau, q))
        below = tau[tau < Q]
        _PAIR_TAU[key] = (Q, float(below.mean()), float(below.std()))
    return _PAIR_TAU[key]


def _pair_patches(pi, pj, mi, mj, vi, vj, tile_raw, tol, P=_PATCH):
    """(mu, tau) of P x P patches (reference-plane anchored) for one frame pair on one colour plane.

    vi, vj: (ny, nx, 2) tile flows in plane px (x, y); the reference has v = 0.
    """
    h, w = pi.shape
    gy, gx = h // P, w // P
    tpp = tile_raw // (2 * P)
    ty = np.minimum(np.arange(gy) // tpp, vi.shape[0] - 1)
    tx = np.minimum(np.arange(gx) // tpp, vi.shape[1] - 1)
    Vi, Vj = vi[ty[:, None], tx[None, :]], vj[ty[:, None], tx[None, :]]
    rel = Vi - Vj
    r = np.round(rel)
    use = np.all(np.abs(rel - r) <= tol, axis=-1)
    if not use.any():
        return np.zeros(0), np.zeros(0), np.zeros(0)
    si = np.round(Vi).astype(np.int64)
    sj = si - r.astype(np.int64)
    py, px = np.nonzero(use)
    j = np.arange(P)
    oy, ox = (py * P)[:, None, None] + j[None, :, None], (px * P)[:, None, None] + j[None, None, :]
    yi, xi = oy + si[py, px, 1][:, None, None], ox + si[py, px, 0][:, None, None]
    yj, xj = oy + sj[py, px, 1][:, None, None], ox + sj[py, px, 0][:, None, None]
    inside = ((yi.min((1, 2)) >= 0) & (xi.min((1, 2)) >= 0) & (yi.max((1, 2)) < h) & (xi.max((1, 2)) < w)
              & (yj.min((1, 2)) >= 0) & (xj.min((1, 2)) >= 0) & (yj.max((1, 2)) < h) & (xj.max((1, 2)) < w))
    yi, xi, yj, xj = (np.clip(a, 0, lim - 1) for a, lim in ((yi, h), (xi, w), (yj, h), (xj, w)))
    a, b = pi[yi, xi], pj[yj, xj]
    ok = inside & mi[yi, xi].all((1, 2)) & mj[yj, xj].all((1, 2))
    if not ok.any():
        return np.zeros(0), np.zeros(0), np.zeros(0)
    a, b = a[ok], b[ok]
    # exposure: frames differ by a gain g (AE / flicker); texture * (1 - g) would survive the difference.
    # g = median patch-mean ratio of the pair; d = a - g b has variance ~ (1 + g^2) s^2, rescaled to 2 s^2.
    ma, mb = a.mean(axis=(1, 2)), b.mean(axis=(1, 2))
    pos = mb > 0
    g = float(np.median(ma[pos] / mb[pos])) if pos.sum() >= 8 else 1.0
    d = a - g * b
    tau = ((d - d.mean(axis=(1, 2), keepdims=True)) ** 2).sum(axis=(1, 2)) * (2.0 / (1.0 + g * g))
    # D62: what a sub-pixel shift between the two leaks into d through the patch's own edges: (residual^2 + align error^2) |grad|^2 / 2
    m = 0.5 * (a + g * b)
    grad = (np.diff(m, axis=1) ** 2).sum(axis=(1, 2)) + (np.diff(m, axis=2) ** 2).sum(axis=(1, 2))
    res = np.abs(rel - r)[py, px][ok]
    leak = 0.5 * ((res ** 2).sum(-1) + 2 * ALIGN_ERROR ** 2) * grad * (2.0 / (1.0 + g * g))
    return 0.5 * (ma + g * mb), tau, leak


def _fit_patch_level(mu, tau, Q, M, S, a0, b0, iters=50, min_var=1e-12):
    """Patch-level weak-texture fixed point for var = a*mu + b (no brightness bins).

    Each patch is kept when tau < Q * v(mu) with v from the current line; E[tau | kept] = M * v under
    pure noise, so a WLS fit of tau/M on mu over kept patches (weights 1/v^2) reproduces the line at the
    fixed point. Bins would mix brightness clusters (bimodal planes), this cannot. a >= 0 as in _fit_line.
    """
    a, b = float(a0), float(b0)
    for _ in range(iters):
        v = np.maximum(a * mu + b, min_var)
        sel = tau < Q * v
        if sel.sum() < 4:
            break
        A = np.column_stack([mu[sel], np.ones(sel.sum())])
        Wv = 1.0 / v[sel] ** 2
        coef = np.linalg.solve(A.T @ (A * Wv[:, None]), A.T @ (Wv * tau[sel] / M))
        if coef[0] < 0:
            coef = np.array([0.0, float(Wv @ tau[sel] / (M * Wv.sum()))])
        elif coef[1] < 0:                                                   # D121, as in _fit_line
            coef = np.array([float((Wv * mu[sel]) @ tau[sel] / (M * ((Wv * mu[sel]) @ mu[sel]))), 0.0])
        done = np.allclose(coef, (a, b), rtol=1e-6, atol=1e-15)
        a, b = float(coef[0]), float(coef[1])
        if done:
            break
    v = np.maximum(a * mu + b, min_var)
    sel = tau < Q * v
    A = np.column_stack([mu[sel], np.ones(sel.sum())])
    Wv = 1.0 / ((S / M) * v[sel]) ** 2
    se = np.sqrt(np.diag(np.linalg.inv(A.T @ (A * Wv[:, None]))))
    return a, b, float(se[0]), float(se[1]), int(sel.sum())


def fit_burst_temporal(ref, frames, flows, masks=None, ref_mask=None, bins=24, min_patches=40, floor=0.0,
                       tol=1.0 / 16):
    """Burst fit stage 2: noise from aligned frame-pair differences, no interpolation (ledger D22, D30).

    ref, frames: phase-normalised RGGB images (normalised units); flows: one align.TileFlow per frame
    (raw px, sampling convention: the reference point p is at p + v in the frame). The finest tile must be
    a multiple of 16 raw px so every 8x8 same-colour patch lies in one tile. tol: allowed distance of the
    pair's relative plane shift from an integer (plane px; 1/16 plane px = 1/8 raw px). Returns
    var = a*mu + b per channel, as stage 1. Raises ValueError when too few pairs qualify (caller keeps
    stage 1).
    """
    Q, M, S = _pair_tau_stats()
    imgs = [ref] + list(frames)
    msk = [np.ones(ref.shape, bool) if ref_mask is None else ref_mask] + \
          [np.ones(f.shape, bool) if masks is None else masks[k] for k, f in enumerate(frames)]
    tile_raw = flows[0].tile * flows[0].grey_step
    if tile_raw % (2 * _PATCH):
        raise ValueError(f"tile of {tile_raw} raw px is not a multiple of {2 * _PATCH}")
    V = [np.zeros_like(flows[0].flow)] + [f.flow for f in flows]
    a, b, a_se, b_se, ns = np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3)
    for c in range(3):
        mus, taus = [], []
        for oy, ox in {0: [(0, 0)], 1: [(0, 1), (1, 0)], 2: [(1, 1)]}[c]:
            planes = [im[oy::2, ox::2] for im in imgs]
            pm = [m[oy::2, ox::2] for m in msk]
            # a frame's plane sees ref plane point p at p + v/2 (plane px); the ox/oy site offset cancels
            for i in range(len(imgs)):
                for j in range(i + 1, len(imgs)):
                    mu, tau, ts = _pair_patches(planes[i], planes[j], pm[i], pm[j], V[i] / 2.0, V[j] / 2.0,
                                                tile_raw, tol)
                    mus.append(mu)                                              # D62: sharp edges (text) leak through any shift;
                    taus.append(np.maximum(tau - ts, LEAK_FLOOR * tau))         # their expected share is taken off
        mu, tau = np.concatenate(mus), np.concatenate(taus)
        if mu.size < 2 * min_patches:
            raise ValueError(f"temporal fit: only {mu.size} integer-shift patch pairs for {CHANNELS[c]}")
        nb = int(np.clip(mu.size // (4 * min_patches), 2, bins))     # >= 4 * min_patches per bin
        edges = np.unique(np.quantile(mu, np.linspace(0, 1, nb + 1)))
        xs, ys, ses = [], [], []
        used = 0
        for k in range(len(edges) - 1):
            sel = (mu >= edges[k]) & ((mu < edges[k + 1]) if k < len(edges) - 2 else (mu <= edges[k + 1]))
            if sel.sum() < min_patches:
                continue
            s2, se, n = _bin_variance(tau[sel], Q, M, S)
            if n < min_patches // 4 or not np.isfinite(s2):
                continue
            xs.append(float(mu[sel].mean()))
            ys.append(s2)
            ses.append(se)
            used += n
        a0, b0, _, _ = _fit_line(np.asarray(xs), np.asarray(ys), np.asarray(ses), CHANNELS[c])
        a[c], b[c], a_se[c], b_se[c], ns[c] = _fit_patch_level(mu, tau, Q, M, S, a0, b0)
    return NoiseModel(a, b, "burst-fit (temporal)", a_se, b_se, ns, floor)


# D90 (MFSRv2-choice): relative error of a learned per-device prior, per coefficient. Measured 2026-12-20 leave-one-out on nine
# REDMI Note 15 Pro ISO 50 bursts (full-frame temporal fits): a 9 %, b 40 % (read noise varies more between shots). A caller that
# knows its store's own residual spread passes it instead.
LEARNED_SPREAD = (0.09, 0.40)


def from_green(a_g, b_g, burst, n_samples=1.0):
    """Learned green coefficients -> R, G, B model: R and B follow the burst fit's own R/G and B/G ratios (the store is green only)."""
    ra = np.where(burst.a[1] > 0, burst.a / max(burst.a[1], 1e-30), 1.0)
    rb = np.where(burst.b[1] > 0, burst.b / max(burst.b[1], 1e-30), 1.0)
    return NoiseModel(a_g * ra, b_g * rb, "learned", n_samples=np.full(3, float(n_samples)), floor=burst.floor)


def resolve(learned, burst, y_check=0.18, z_max=3.0, spread=LEARNED_SPREAD):
    """Source priority (plan §8): learned first, burst-checked; burst fit if they disagree or no learned (D90).

    Check: |ln var_learned - ln var_burst| at y_check against both models' relative errors (the learned prior's measured
    spread, the burst fit's standard errors); z > z_max -> the burst fit wins for this burst.
    Agreement -> per coefficient inverse-variance blend: a weak burst fit (crop, flat scene, few frames: large or infinite
    standard error) leans on the learned prior, a strong full-frame fit keeps its own numbers.
    """
    if learned is None:
        return burst
    sa, sb = spread
    vl = learned.a * y_check + learned.b
    vb = burst.a * y_check + burst.b
    a_se = np.where(np.isfinite(burst.a_se), burst.a_se, np.inf); b_se = np.where(np.isfinite(burst.b_se), burst.b_se, np.inf)
    rel = lambda va, vbb, v: np.sqrt(va * y_check ** 2 + vbb) / np.maximum(v, 1e-30)
    with np.errstate(invalid="ignore", over="ignore"):
        sl = rel((sa * learned.a) ** 2, (sb * learned.b) ** 2, vl); sbu = rel(a_se ** 2, b_se ** 2, vb)
        z = np.abs(np.log(np.maximum(vl, 1e-30) / np.maximum(vb, 1e-30))) / np.sqrt(sl ** 2 + np.minimum(sbu, 1e30) ** 2)
    if np.any(~np.isfinite(z)) or np.any(z > z_max):
        return NoiseModel(burst.a, burst.b, "burst-fit (learned rejected)", burst.a_se, burst.b_se, burst.n_samples, burst.floor)
    def blend(xl, sl_, xb, se):
        vl_, vb_ = (sl_ * xl) ** 2, se ** 2
        w = np.where(np.isinf(vb_), 0.0, vl_ / np.maximum(vl_ + vb_, 1e-300))     # weight of the burst fit
        return (1 - w) * xl + w * xb, w
    a, wa = blend(learned.a, sa, burst.a, a_se)
    b, wb = blend(learned.b, sb, burst.b, b_se)
    m = NoiseModel(a, b, "learned+burst", burst.a_se, burst.b_se, burst.n_samples + learned.n_samples, max(burst.floor, learned.floor))
    m.burst_weight = (wa, wb)
    return m


# ---------------------------------------------------------------- Monte-Carlo LUT (IPOL Alg.10)

@dataclass
class MCTable:
    levels: np.ndarray            # (L+1,) brightness b/L
    sigma: np.ndarray             # (L+1,) E[sigma] of a clipped 3x3 constant patch
    d: np.ndarray                 # (L+1,) E[|mu1 - mu2|] of two such patches

    def sigma_at(self, mu):
        return np.interp(np.clip(mu, 0, 1), self.levels, self.sigma)

    def d_at(self, mu):
        return np.interp(np.clip(mu, 0, 1), self.levels, self.d)


def monte_carlo(a, b, L=1000, trials=10000, seed=0, samples_per_pixel=1, gain=1.0, chunk=50, floor=0.0):
    """IPOL Alg.10 for one channel. sigma = (std(I1) + std(I2)) / 2 (population std, ddof 0);
    d = |mean(I1) - mean(I2)|; noise I + g*sqrt(a*I/g + b)*randn, clipped to [0, 1].

    samples_per_pixel = 2 models the guide green (mean of two clipped G sites) exactly (ledger D21).
    """
    rng = np.random.default_rng(seed)
    levels = np.arange(L + 1) / L
    sig = np.zeros(L + 1)
    dd = np.zeros(L + 1)
    for s in range(0, L + 1, chunk):
        lv = levels[s:s + chunk][:, None, None, None]                    # (c, 1, 1, 1)
        sd = gain * np.sqrt(np.maximum(a * lv / gain + b, floor))
        shape = (lv.shape[0], trials, 2, 9, samples_per_pixel)
        x = np.clip(lv[..., None] + sd[..., None] * rng.standard_normal(shape), 0.0, 1.0).mean(axis=-1)
        sig[s:s + chunk] = x.std(axis=-1).mean(axis=(1, 2))
        dd[s:s + chunk] = np.abs(x[:, :, 0].mean(axis=-1) - x[:, :, 1].mean(axis=-1)).mean(axis=1)
    return MCTable(levels, sig, dd)


_CURVES = {}


def curve_table(a, b, L=1000, samples_per_pixel=1, floor=0.0):
    """The table of monte_carlo from the universal curves (gen/noise_curves.py, ledger D50): no simulation per burst."""
    if not _CURVES:
        with np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_curves.npz")) as f:
            _CURVES.update(step=float(f["step"]), c=f["curves"])
    levels = np.arange(L + 1) / L
    sd = np.sqrt(np.maximum(a * levels + b, floor))
    z = np.minimum(levels, 1 - levels) / np.maximum(sd, 1e-30)
    c = _CURVES["c"][samples_per_pixel - 1]
    g = np.arange(c.shape[1]) * _CURVES["step"]
    return MCTable(levels, sd * np.interp(z, g, c[0]), sd * np.interp(z, g, c[1]))


def monte_carlo_guide(model, L=1000, trials=10000, seed=0, green_two_samples=True):
    """Per guide channel (R, G, B) tables. Guide G = mean of the two G sites (IPOL Alg.7)."""
    out = []
    for c in range(3):
        spp = 2 if (c == 1 and green_two_samples) else 1
        out.append(monte_carlo(model.a[c], model.b[c], L, trials, seed + c, samples_per_pixel=spp, floor=model.floor))
    return out


# ---------------------------------------------------------------- GAT (IPOL Eq.11)

def gat(J, a, b):
    """Generalised Anscombe transform (2/a) * sqrt(a*J + 3/8 a^2 + b); unit noise std after transform.

    a = 0 (constant noise): the limit J / sqrt(b), up to a constant offset. Only gradients are used downstream.
    """
    if a == 0:
        return np.asarray(J, dtype=np.float64) / np.sqrt(b)
    return (2.0 / a) * np.sqrt(np.maximum(a * np.asarray(J, dtype=np.float64) + 0.375 * a * a + b, 0.0))


def gat_rggb(img, model, per_channel=True):
    """GAT of a phase-normalised RGGB image: per-channel (a_c, b_c) (MFSRv2) or one mosaic model (IPOL)."""
    if not per_channel:
        a, b = model.mosaic()
        return gat(img, a, b)
    h, w = img.shape
    cm = cfa.channel_map("RGGB", h, w)
    out = np.empty_like(img, dtype=np.float64)
    for c in range(3):
        m = cm == c
        out[m] = gat(img[m], model.a[c], model.b[c])
    return out


# ---------------------------------------------------------------- SNR + schedule (IPOL Eq.22-24)

# (value at SNR 6, value at SNR 30); ledger D3 / D5
SCHEDULE_IPOL = {"k_detail": (0.33, 0.25), "k_denoise": (5.0, 3.0), "D_th": (0.81, 0.71), "D_tr": (1.24, 1.0)}
SCHEDULE_PAPER_RAW = {"k_detail": (0.33, 0.25), "k_denoise": (5.0, 3.0), "D_th": (0.010, 0.001), "D_tr": (0.020, 0.006)}
NOISE_AGNOSTIC = {"k_stretch": 4.0, "k_shrink": 2.0, "t": 0.12, "s_moving": 2.0, "s_static": 12.0, "M_th": 0.8}


def snr(J1, mc_mosaic):
    """IPOL Eq.22-23: SNR = b / sigma_t(b), b = mean of the reference raw J1 (all sites)."""
    bbar = float(np.mean(J1))
    return bbar / float(mc_mosaic.sigma_at(bbar)), bbar


def tile_size(snr_value):
    """T = 64 if SNR < 14, 32 if 14 <= SNR <= 22, 16 if SNR > 22 (IPOL)."""
    return 64 if snr_value < 14 else (32 if snr_value <= 22 else 16)


def schedule(snr_value, table=None):
    """Noise-dependent parameters, linear in clip(SNR, 6, 30) (IPOL Eq.24), plus T and the constants."""
    table = SCHEDULE_IPOL if table is None else table
    u = (np.clip(snr_value, 6.0, 30.0) - 6.0) / 24.0
    out = {k: lo + (hi - lo) * u for k, (lo, hi) in table.items()}
    out["T"] = tile_size(snr_value)
    out.update(NOISE_AGNOSTIC)
    return out


# ---------------------------------------------------------------- D63: RAW that the camera has already brightened towards the corners

def shading_gain(frames, masks, floor, grid=3, size=384, least=1.3):
    """Smooth map g (H/2, W/2 quads) of a gain the camera applied before saving (D63): noise variance there is g^2 (a J / g + b).

    The burst noise fit runs on grid x grid crops; g = a(crop) / a(centre). A surface log g = c0 + c1 x + c2 y + c3 (x^2 + y^2) is fitted
    and its minimum set to 1. Returns None when the largest gain is below `least` (unshaded RAW, most cameras).
    Single-frame tests (green pairs, flattest patches) were tried first: aliasing texture fooled them on Pixel bursts.
    """
    from . import pipeline
    H, W = frames[0].shape
    pts = []
    for gy in range(grid):
        for gx in range(grid):
            y = int(round(gy * (H - size) / (grid - 1))) // 2 * 2
            x = int(round(gx * (W - size) / (grid - 1))) // 2 * 2
            c = [f[y:y + size, x:x + size] for f in frames]
            try:
                a = pipeline.estimate_noise(c, [m[y:y + size, x:x + size] for m in masks], floor).mosaic()[0]
            except Exception:
                continue
            if a > 0:
                pts.append(((y + size / 2) / H - 0.5, (x + size / 2) / W - 0.5, np.log(a)))
    if len(pts) < 5:
        return None
    ys, xs, la = np.array(pts).T
    A = lambda y, x: np.stack([np.ones_like(x), x, y, x * x + y * y], -1)
    coef = np.linalg.lstsq(A(ys, xs), la, rcond=None)[0]
    yy, xx = np.meshgrid((np.arange(H // 2) + 0.5) / (H // 2) - 0.5, (np.arange(W // 2) + 0.5) / (W // 2) - 0.5, indexing="ij")
    lg = A(yy, xx) @ coef
    g = np.exp(lg - lg.min())
    return g if g.max() >= least and coef[3] > 0 else None
