# SPDX-License-Identifier: Apache-2.0
"""N8 + N9 (M1.4): multi-scale block matching + inverse-compositional (ICA) refinement (IPOL'23 Alg.2).

Sources (paper text only):
- IPOL'23 section 2.1: non-overlapping T x T reference tiles; 4-level Gaussian pyramid BM, l2 at the three
  coarsest levels and l1 at the finest; flow upsampled between levels by testing the 3 closest coarse
  tiles; then 3 ICA iterations at the finest level only.
- BM details from Monod, Delon, Veit, IPOL 2021 (HDR+): downsampling factors 2, 4, 4 (finest -> coarsest),
  tile sizes 16, 16, 16, 8 (finest -> coarsest, level pixels), search radius +-4, 3 candidates = the coarse
  tile containing the fine tile plus its nearest coarse neighbour in x and in y, chosen by l1 distance.
  The HDR+ quadratic sub-pixel fit between levels is not used (Wronski tried and rejected peak fits).
- ICA from Sanchez, IPOL 2016: central-difference gradients of the reference, constant Gauss-Newton
  Hessian, bicubic warping of the moving image, update p <- p - dp for translations.

MFSRv2 choices (ledger D26-D29): tile sizes scale with the SNR tile size T (T, T, T, T/2 in level pixels);
pyramid step = Gaussian blur (sigma = f/2) + f x f box average (centre-aligned, displacements scale by f);
out-of-image samples are dropped (edge="mask"; BM scores all candidates of a tile on their COMMON
in-image reference samples, ICA rebuilds the Hessian on border tiles; toggles: "extend", "zero" =
Sanchez 2016); ill-conditioned ICA tiles use the minimum-norm
(least-squares) update, flat tiles keep the BM vector.

Flow convention (coords.py): v = sampling displacement, the reference point p is seen in frame n at p + v,
returned in raw pixels per finest-level tile.
"""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.stats import norm

FACTORS = (2, 4, 4)          # finest -> coarsest downsampling between consecutive levels
NORMS = (1, 2, 2, 2)         # finest -> coarsest
RADIUS = 4


@dataclass
class TileFlow:
    flow: np.ndarray          # (ny, nx, 2) raw-pixel sampling displacement per finest tile
    tile: int                 # finest tile size in grey pixels
    grey_step: int            # raw pixels per grey pixel
    bm_flow: np.ndarray       # (ny, nx, 2) after block matching only (raw px)
    ica_steps: list           # per ICA iteration (ny, nx, 2) flows (raw px), for convergence studies
    valid: np.ndarray         # (ny, nx) bool: ICA had a usable Hessian (else BM vector kept)
    gain: float = 1.0         # exposure gain of the moving frame relative to the reference (D34)


# ---------------------------------------------------------------- pyramid

PYR_SIGMA = 0.5             # Gaussian sigma = PYR_SIGMA * f before each f x f decimation (ledger D26)


def _down(img, f, sigma_scale=PYR_SIGMA):
    b = gaussian_filter(img, sigma=sigma_scale * f, mode="nearest")
    H, W = img.shape[0] // f * f, img.shape[1] // f * f
    return b[:H, :W].reshape(H // f, f, W // f, f).mean(axis=(1, 3))


def pyramid(G, factors=FACTORS, sigma_scale=PYR_SIGMA):
    lv = [np.asarray(G, dtype=np.float64)]
    for f in factors:
        lv.append(_down(lv[-1], f, sigma_scale))
    return lv


_CORR = {}


def _spectrum_stats(f, key):
    """(variance gain, sum of squared autocorrelation) of unit white noise after the linear map f, by simulation."""
    if key not in _CORR:
        rng = np.random.default_rng(97)
        X = [f(rng.standard_normal((512, 512))) for _ in range(8)]
        P = np.mean([np.abs(np.fft.fft2(x - x.mean())) ** 2 for x in X], axis=0)
        # the average of 8 exponential periodogram values has E[P^2] = (1 + 1/8) (true spectrum)^2
        _CORR[key] = float(np.mean([x.var() for x in X])), float((P * P).mean() / P.mean() ** 2 / (1 + 1 / 8))
    return _CORR[key]


def pyramid_noise(nv, grey_fn, key, factors=FACTORS, sigma_scale=PYR_SIGMA):
    """Per level (noise variance map, correlation) of a grey pyramid; nv = finest variance map, grey_fn = mosaic ->
    grey (linear), key = a name for it (simulated once)."""
    out, v = [], np.asarray(nv, dtype=np.float64)
    g0 = None
    for l in range(len(factors) + 1):
        g, corr = _spectrum_stats(lambda z, l=l: pyramid(grey_fn(z), factors, sigma_scale)[l], (key, l, sigma_scale))
        g0 = g if g0 is None else g0
        out.append((v * (g / g0), corr))
        if l < len(factors):
            v = _down(v, factors[l], sigma_scale)
    return out


def tile_sizes(T):
    return (T, T, T, max(T // 2, 4))


# ---------------------------------------------------------------- sampling helpers

def _inside(img, ys, xs):
    H, W = img.shape
    return (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)


def _take(img, ys, xs, edge="extend"):
    H, W = img.shape
    if edge in ("extend", "mask"):          # "mask": callers drop out-of-image samples via _inside
        return img[np.clip(ys, 0, H - 1), np.clip(xs, 0, W - 1)]
    out = np.zeros(np.broadcast(ys, xs).shape)
    ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
    out[ok] = img[np.broadcast_to(ys, out.shape)[ok], np.broadcast_to(xs, out.shape)[ok]]
    return out


def _tile_grid(H, W, n):
    """Non-overlapping n x n tiles covering the image; partial last tiles are clipped.

    Returns (ny, nx, ys, xs, mask): ys/xs (ny, nx, n, n) integer pixel coords, mask = inside the image.
    """
    ny, nx = -(-H // n), -(-W // n)
    j = np.arange(n)
    ys = (np.arange(ny)[:, None, None, None] * n + j[None, None, :, None])
    xs = (np.arange(nx)[None, :, None, None] * n + j[None, None, None, :])
    ys, xs = np.broadcast_to(ys, (ny, nx, n, n)), np.broadcast_to(xs, (ny, nx, n, n))
    mask = (ys < H) & (xs < W)
    return ny, nx, np.minimum(ys, H - 1), np.minimum(xs, W - 1), mask


def _dist(ref_t, mov, ys, xs, u, valid, p, edge):
    """Per-tile sum |ref - mov(y + uy, x + ux)|^p over `valid` samples; u (ny, nx, 2) = (ux, uy) ints.

    With edge="mask" the caller passes the COMMON valid set of all candidates being compared (see
    _common), so every candidate is scored on the same reference pixels and nothing outside the image
    is read; "zero"/"extend" score the whole tile with fake border samples.
    """
    my, mx = ys + u[..., 1][..., None, None], xs + u[..., 0][..., None, None]
    m = _take(mov, my, mx, "extend" if edge == "mask" else edge)
    d = np.abs(ref_t - m)
    if p == 2:
        d = d * d
    return np.where(valid, d, 0.0).sum(axis=(-2, -1))


def _common(mov, ys, xs, mask, offsets, edge):
    """Reference samples inside the moving image for EVERY candidate offset (edge="mask").

    offsets: list of (ny, nx, 2) integer vectors. A tile whose common set is empty (it sits off the
    image for some candidate) falls back to its full mask with edge-extended samples.
    """
    if edge != "mask":
        return mask
    H, W = mov.shape
    lo = np.min(np.stack(offsets), axis=0)
    hi = np.max(np.stack(offsets), axis=0)
    ok = (mask & (ys + lo[..., 1][..., None, None] >= 0) & (ys + hi[..., 1][..., None, None] <= H - 1)
          & (xs + lo[..., 0][..., None, None] >= 0) & (xs + hi[..., 0][..., None, None] <= W - 1))
    empty = ~ok.any(axis=(-2, -1))
    return np.where(empty[..., None, None], mask, ok)


def _nearest_plausible(D, U, u0, n, s2, corr, p, g2=0.0):
    """Of the candidates the noise cannot tell from the best one, the closest to the prediction u0 (D47).

    D (K, ny, nx) costs of vectors U (K, ny, nx, 2); n samples per tile, s2 noise variance per sample, corr = its
    sum of squared autocorrelation (samples per independent sample). Two candidates that fit equally well differ by
    noise with variance corr n 2 s2 (l1) or corr n (12 s2^2 + 8 s2 m) (l2, m = mean squared misfit beyond noise). The
    margin is that sd times the normal quantile at 1 % false alarms over the K candidates.
    g2 = per tile sum |grad|^2 beyond noise: a whole-pixel vector misses the true one by up to half a pixel per axis
    (uniform, variance 1/12), which costs g2 / 12 on average (l2) however right the match is. Without it a tile slides
    along a slanted edge to wherever the pixel grid happens to line up.
    """
    best = D.min(0)
    if p == 2:
        m = np.maximum(best / np.maximum(n, 1) - 2 * s2, 0.0)
        var = corr * n * (12 * s2 * s2 + 8 * s2 * m)
    else:
        var = corr * n * 2 * s2
    nn = np.maximum(n, 1)
    sub = g2 / 12 if p == 2 else np.sqrt(2 / np.pi) * nn * (np.sqrt(2 * s2 + g2 / 12 / nn) - np.sqrt(2 * s2))
    ok = D <= best + sub + norm.isf(0.01 / len(D)) * np.sqrt(var)
    d2 = ((U - u0) ** 2).sum(-1).astype(np.float64)
    near = np.where(ok, d2, np.inf).min(0)
    k = np.where(ok & (d2 == near), D, np.inf).argmin(0)
    return np.take_along_axis(U, k[None, ..., None], 0)[0]


def _search(ref_t, mov, ys, xs, u0, mask, p, r, edge, noise=None):
    # one common sample set for the whole (2r+1)^2 window (edge="mask"), so candidates are comparable
    valid = _common(mov, ys, xs, mask, [u0 - r, u0 + r], edge)
    # zero innovation first: ties (flat tiles) keep the upsampled vector instead of drifting to (-r, -r)
    if noise is not None:
        U = np.stack([u0 + np.array([dx, dy]) for dy in range(-r, r + 1) for dx in range(-r, r + 1)])
        D = np.stack([_dist(ref_t, mov, ys, xs, u, valid, p, edge) for u in U])
        return _nearest_plausible(D, U, u0, valid.sum((-2, -1)), noise[0], noise[1], p, noise[2])
    best = _dist(ref_t, mov, ys, xs, u0, valid, p, edge)
    arg = u0.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx == 0 and dy == 0:
                continue
            u = u0 + np.array([dx, dy])
            d = _dist(ref_t, mov, ys, xs, u, valid, p, edge)
            better = d < best          # strict: ties keep zero innovation
            best = np.where(better, d, best)
            arg = np.where(better[..., None], u, arg)
    return arg


# ---------------------------------------------------------------- block matching

def block_match(ref_pyr, mov_pyr, T, factors=FACTORS, norms=NORMS, radius=RADIUS, edge="mask",
                candidates=3, noise=None):
    """Integer flow per finest tile (grey pixels). ref_pyr/mov_pyr: lists finest -> coarsest.

    noise: pyramid_noise(...) or None. With it, a tile leaves its predicted vector only for a significantly better
    match (D47); None = the plain minimum (paper / IPOL).
    """
    sizes = tile_sizes(T)
    L = len(ref_pyr)
    u = None
    prev = None
    for l in range(L - 1, -1, -1):
        R, M = ref_pyr[l], mov_pyr[l]
        n = sizes[l]
        ny, nx, ys, xs, mask = _tile_grid(R.shape[0], R.shape[1], n)
        ref_t = R[ys, xs]
        nz = None
        if noise is not None:
            v, corr = noise[l]
            nz = np.where(mask, v[ys, xs], 0.0).sum((-2, -1)) / mask.sum((-2, -1)), corr
            nz += (np.trace(tile_hessian(R, n, v), axis1=-2, axis2=-1),)
        if u is None:
            u0 = np.zeros((ny, nx, 2), dtype=np.int64)
        else:
            f = factors[l]                         # coarse level l+1 -> fine level l
            pu, pn, pny, pnx = prev
            # fine tile centre in coarse-level pixel coordinates (centre-aligned box pyramid)
            cy = ((np.arange(ny) * n + (n - 1) / 2.0) - (f - 1) / 2.0) / f
            cx = ((np.arange(nx) * n + (n - 1) / 2.0) - (f - 1) / 2.0) / f
            ty = np.clip(np.floor((cy + 0.5) / pn).astype(int), 0, pny - 1)   # tile k covers [k*pn - 1/2, (k+1)*pn - 1/2)
            tx = np.clip(np.floor((cx + 0.5) / pn).astype(int), 0, pnx - 1)
            # nearest neighbour tile in each dimension: the side of the coarse tile centre the fine centre is on
            sy = np.where(cy - (ty * pn + (pn - 1) / 2.0) >= 0, 1, -1)
            sx = np.where(cx - (tx * pn + (pn - 1) / 2.0) >= 0, 1, -1)
            ny2 = np.clip(ty + sy, 0, pny - 1)
            nx2 = np.clip(tx + sx, 0, pnx - 1)
            TY, TX = np.meshgrid(ty, tx, indexing="ij")
            NY, NX = np.meshgrid(ny2, nx2, indexing="ij")
            cands = [pu[TY, TX] * f]
            if candidates == 3:
                cands += [pu[NY, TX] * f, pu[TY, NX] * f]
            valid = _common(M, ys, xs, mask, cands, edge)
            best = _dist(ref_t, M, ys, xs, cands[0], valid, 1, edge)    # ties keep the containing tile
            u0 = cands[0].copy()
            if nz is not None and len(cands) > 1:
                D = np.stack([best] + [_dist(ref_t, M, ys, xs, c, valid, 1, edge) for c in cands[1:]])
                u0 = _nearest_plausible(D, np.stack(cands), cands[0], valid.sum((-2, -1)), nz[0], nz[1], 1, nz[2])
                cands = cands[:1]
            for cnd in cands[1:]:
                d = _dist(ref_t, M, ys, xs, cnd, valid, 1, edge)
                better = d < best
                best = np.where(better, d, best)
                u0 = np.where(better[..., None], cnd, u0)
        r = radius if np.isscalar(radius) else radius[l]
        # the finest search is a plain minimum: a margin there holds tiles of a moving object at the background (D47)
        u = _search(ref_t, M, ys, xs, u0, mask, norms[l], r, edge, nz if l else None)
        prev = (u, n, ny, nx)
    return u


RADII_NEAR = (RADIUS, 1, 1, 1)      # finest -> coarsest: +-1 at the coarse levels, full search at the finest


def block_match_dual(ref_pyr, mov_pyr, T, edge="mask", **kw):
    """Two coarse-to-fine chains, decided at full resolution (ledger D35, for F8).

    Chain A = block_match as specified by IPOL. Chain B = the same with RADII_NEAR, so it stays near the
    motion found so far and cannot jump a period of repetitive structure at a coarse level (reach still
    ((1*4+1)*4+1)*2+4 = 46 grey px). Per tile the lower l1 distance at the finest level wins, both scored
    on the same samples; ties go to B, the smaller motion. Returns (u, took_a).
    """
    ua = block_match(ref_pyr, mov_pyr, T, edge=edge, **kw)
    ub = block_match(ref_pyr, mov_pyr, T, edge=edge, radius=RADII_NEAR, **kw)
    R, M = ref_pyr[0], mov_pyr[0]
    _, _, ys, xs, mask = _tile_grid(R.shape[0], R.shape[1], T)
    ref_t = R[ys, xs]
    valid = _common(M, ys, xs, mask, [ua, ub], edge)
    took_a = _dist(ref_t, M, ys, xs, ua, valid, 1, edge) < _dist(ref_t, M, ys, xs, ub, valid, 1, edge)
    return np.where(took_a[..., None], ua, ub), took_a


# ---------------------------------------------------------------- ICA

def _cubic_weights(t):
    """Keys cubic convolution (a = -0.5) weights for offsets -1, 0, 1, 2 given fractional t."""
    a = -0.5
    def k(x):
        x = np.abs(x)
        return np.where(x <= 1, (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1,
                        np.where(x < 2, a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a, 0.0))
    return [k(t + 1), k(t), k(1 - t), k(2 - t)]


def sample(img, y, x, interp="bicubic", edge="extend"):
    """Image value at fractional (y, x) (any shapes), edge-extended or zero outside."""
    y0, x0 = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
    fy, fx = y - y0, x - x0
    if interp == "bilinear":
        out = 0.0
        for dy, wy in ((0, 1 - fy), (1, fy)):
            for dx, wx in ((0, 1 - fx), (1, fx)):
                out = out + wy * wx * _take(img, y0 + dy, x0 + dx, edge)
        return out
    wy, wx = _cubic_weights(fy), _cubic_weights(fx)
    out = 0.0
    for i, dy in enumerate((-1, 0, 1, 2)):
        row = 0.0
        for j, dx in enumerate((-1, 0, 1, 2)):
            row = row + wx[j] * _take(img, y0 + dy, x0 + dx, edge)
        out = out + wy[i] * row
    return out


def ica(G1, Gn, T, v0, iters=3, interp="bicubic", edge="mask"):
    """Translation ICA per finest tile (grey pixels). v0 (ny, nx, 2) start (BM). Returns (v, steps, valid)."""
    H, W = G1.shape
    gy, gx = np.gradient(G1)                      # central differences inside, one-sided at the border
    ny, nx, ys, xs, mask = _tile_grid(H, W, T)
    p1 = G1[ys, xs]
    Gx, Gy = np.where(mask, gx[ys, xs], 0.0), np.where(mask, gy[ys, xs], 0.0)
    Hxx, Hxy, Hyy = (Gx * Gx).sum((-2, -1)), (Gx * Gy).sum((-2, -1)), (Gy * Gy).sum((-2, -1))
    Hm = np.stack([np.stack([Hxx, Hxy], -1), np.stack([Hxy, Hyy], -1)], -2)     # (ny, nx, 2, 2)
    tr = Hxx + Hyy
    valid = tr > 0
    Hp = np.zeros_like(Hm)
    Hp[valid] = np.linalg.pinv(Hm[valid], rcond=1e-9)    # minimum-norm update for rank-1 (edge) tiles
    v = v0.astype(np.float64).copy()
    steps = []
    Hn, Wn = Gn.shape
    for _ in range(iters):
        sy, sx = ys + v[..., 1][..., None, None], xs + v[..., 0][..., None, None]
        w = sample(Gn, sy, sx, interp, edge)
        if edge == "mask":
            # samples whose interpolation support leaves the moving image are dropped; the constant
            # Hessian is rebuilt from the remaining pixels only on the (border) tiles that lost some
            ok = mask & (sy >= 0) & (sy <= Hn - 1) & (sx >= 0) & (sx <= Wn - 1)
            e = np.where(ok, w - p1, 0.0)
            gxo, gyo = np.where(ok, Gx, 0.0), np.where(ok, Gy, 0.0)
            b = np.stack([(gxo * e).sum((-2, -1)), (gyo * e).sum((-2, -1))], -1)
            lost = (ok != mask).any(axis=(-2, -1))
            Hpi = Hp.copy()
            if lost.any():
                hxx, hxy, hyy = ((gxo * gxo).sum((-2, -1))[lost], (gxo * gyo).sum((-2, -1))[lost],
                                 (gyo * gyo).sum((-2, -1))[lost])
                Hl = np.stack([np.stack([hxx, hxy], -1), np.stack([hxy, hyy], -1)], -2)
                Hpi[lost] = np.linalg.pinv(Hl, rcond=1e-9)
            dp = np.einsum("...ij,...j->...i", Hpi, b)
        else:
            e = np.where(mask, w - p1, 0.0)
            b = np.stack([(Gx * e).sum((-2, -1)), (Gy * e).sum((-2, -1))], -1)
            dp = np.einsum("...ij,...j->...i", Hp, b)
        v = v - dp
        steps.append(v.copy())
    return v, steps, valid


def warp_l1(G1, Gn, T, flows, interp="bicubic", edge="mask"):
    """Per-tile l1 residual of several sub-pixel flows, all on their common in-image samples."""
    H, W = Gn.shape
    _, _, ys, xs, mask = _tile_grid(G1.shape[0], G1.shape[1], T)
    ref_t, ok, d = G1[ys, xs], mask.copy(), []
    for v in flows:
        sy, sx = ys + v[..., 1][..., None, None], xs + v[..., 0][..., None, None]
        if edge == "mask":
            ok &= (sy >= 0) & (sy <= H - 1) & (sx >= 0) & (sx <= W - 1)
        d.append(np.abs(sample(Gn, sy, sx, interp, edge) - ref_t))
    empty = ~ok.any(axis=(-2, -1))
    ok = np.where(empty[..., None, None], mask, ok)
    return [np.where(ok, x, 0.0).sum(axis=(-2, -1)) for x in d]


# ---------------------------------------------------------------- registration (IPOL Alg.2)

def exposure_gain(G1, Gn, T):
    """Gain of Gn relative to G1: median over T x T tiles of the tile-mean ratio (ledger D34).

    The tiles are not motion-compensated; the median makes local motion and occlusion irrelevant, and a
    hand-shake translation of a few px barely changes a tile mean. Tiles with a non-positive mean are
    skipped (pure black after black subtraction).
    """
    H, W = G1.shape[0] // T * T, G1.shape[1] // T * T
    m1 = G1[:H, :W].reshape(H // T, T, W // T, T).mean(axis=(1, 3)).ravel()
    mn = Gn[:H, :W].reshape(H // T, T, W // T, T).mean(axis=(1, 3)).ravel()
    ok = (m1 > 0) & (mn > 0)
    return float(np.median(mn[ok] / m1[ok])) if ok.sum() >= 4 else 1.0


def register(G1, Gn, T, grey_step, ica_iters=3, interp="bicubic", edge="mask", candidates=3,
             ref_pyr=None, sigma_scale=PYR_SIGMA, exposure=True, dual=True, noise=None):
    """Align grey Gn to grey G1 with tiles of T grey pixels. Returns TileFlow in raw pixels.

    dual: second near-motion BM chain against period jumps (D35; pure IPOL mode: False).
    exposure: divide Gn by its gain relative to G1 before BM and ICA (D34; pure IPOL mode: False). L1/L2
    block matching is not brightness-invariant: on low-contrast coarse levels a 2-3 % AE / flicker step
    out-scores the true position and the error grows through the pyramid (M1.4: text chart 112 px median).
    """
    gain = exposure_gain(G1, Gn, max(T, 16)) if exposure else 1.0
    if gain != 1.0:
        Gn = Gn / gain
    ref_pyr = pyramid(G1, sigma_scale=sigma_scale) if ref_pyr is None else ref_pyr
    mov_pyr = pyramid(Gn, sigma_scale=sigma_scale)
    kw = dict(edge=edge, candidates=candidates, noise=noise)
    if not dual:
        u = block_match(ref_pyr, mov_pyr, T, **kw)
    elif not ica_iters:
        u = block_match_dual(ref_pyr, mov_pyr, T, **kw)[0]
    else:
        u = block_match(ref_pyr, mov_pyr, T, radius=RADII_NEAR, **kw)
        ua = block_match(ref_pyr, mov_pyr, T, **kw)
    if ica_iters:
        v, steps, valid = ica(G1, Gn, T, u, ica_iters, interp, edge)
        if dual and (ua != u).any():
            # decide between the chains after refinement: at integer vectors a half-pixel true shift can
            # score worse than a wrong period (D35). Only tiles where the chains differ can change.
            va, sa, _ = ica(G1, Gn, T, ua, ica_iters, interp, edge)
            ra, rb = warp_l1(G1, Gn, T, (va, v), interp, edge)
            if noise is not None:                               # D47: the far chain must win significantly
                _, _, ys, xs, mask = _tile_grid(*G1.shape, T)
                cnt = mask.sum((-2, -1))
                s2 = np.where(mask, noise[0][0][ys, xs], 0.0).sum((-2, -1)) / cnt
                rb = rb - norm.isf(0.01) * np.sqrt(noise[0][1] * cnt * 2 * s2)
            took_a = (ra < rb)[..., None]                       # ties keep the near chain
            u, v = np.where(took_a, ua, u), np.where(took_a, va, v)
            steps = [np.where(took_a, p, q) for p, q in zip(sa, steps)]
    else:
        v, steps, valid = u.astype(np.float64), [], np.ones(u.shape[:2], bool)
    tf = TileFlow(v * grey_step, T, grey_step, u.astype(np.float64) * grey_step,
                  [s * grey_step for s in steps], valid)
    tf.gain = gain
    return tf


def grey_tile(T_raw, grey_step):
    """Tile size on the grey grid for an SNR tile size given in raw pixels (ledger D26)."""
    return max(T_raw // grey_step, 4)


# ---------------------------------------------------------------- aperture-aware consensus (D43)

def tile_hessian(G1, T, noise_var):
    """Per tile sum of grad grad^T of G1 minus what noise alone adds (variance noise_var / 2 per axis), PSD."""
    gy, gx = np.gradient(G1)
    _, _, ys, xs, mask = _tile_grid(G1.shape[0], G1.shape[1], T)
    s = lambda a: np.where(mask, a[ys, xs], 0.0).sum((-2, -1))
    n, xy = 0.5 * s(np.broadcast_to(noise_var, G1.shape)), s(gx * gy)
    H = np.stack([np.stack([s(gx * gx) - n, xy], -1), np.stack([xy, s(gy * gy) - n], -1)], -2)
    w, U = np.linalg.eigh(H)
    return (U * np.maximum(w, 0.0)[..., None, :]) @ np.swapaxes(U, -1, -2)


def consensus(v0, H, noise_mean, eps=0.05, smooth=0.1, far=4.0, iters=40, gate=0.0):
    """Tile vectors (ny, nx, 2) -> tile vectors, each direction weighted by how well the tile can observe it.

    On a straight edge the motion along the edge is unobservable: tiles slide along it independently, often to
    the position where the sampling grid repeats, so frames add no new samples and neighbours disagree.
    Precision of a tile A = H / (noise_mean + eps^2 tr H): noise, plus a model error (aliasing) worth eps px.
    Neighbours pull with std `smooth` px, robustly (Lorentzian), so motion borders stay. far: weak pull to 0.
    gate (px, D102; 0 = off): a neighbour counts only as far as its vector does not contradict what the tile can see itself, the tile's own
    vector never being trusted better than `gate` px. Plain 5 x 5 pooling started still road tiles at a walker's motion and kept them there.
    """
    A = precision(H, noise_mean, eps)
    b = (A @ v0[..., None])[..., 0]
    I = np.eye(2)

    def shifted(a, j, i):
        p = np.pad(a, [(1, 1), (1, 1)] + [(0, 0)] * (a.ndim - 2))
        return p[1 + j:1 + j + a.shape[0], 1 + i:1 + i + a.shape[1]]

    def sum5(a):
        return uniform_filter(a, (5, 5) + (0,) * (a.ndim - 2), mode="constant") * 25

    one = np.ones(v0.shape[:2])
    Ag = A / (1.0 + gate * gate * np.trace(A, axis1=-2, axis2=-1))[..., None, None] / 9.0

    def agree(u):
        d = u - v0
        return 1.0 / (1.0 + np.einsum("...i,...ij,...j->...", d, Ag, d) ** 2) if gate > 0 else one

    # start: pooled least squares over 5 x 5 tiles, so unobservable directions start at the neighbours' value
    if gate > 0:
        M, q = np.broadcast_to(I / far ** 2, A.shape).copy(), np.zeros_like(b)
        pad = lambda a: np.pad(a, [(2, 2), (2, 2)] + [(0, 0)] * (a.ndim - 2))
        pA, pb, pv, (ny, nx) = pad(A), pad(b), pad(v0), v0.shape[:2]
        for j in range(5):
            for i in range(5):
                s_ = np.s_[j:j + ny, i:i + nx]
                w = agree(pv[s_])                                # outside the grid A and b are 0
                M, q = M + w[..., None, None] * pA[s_], q + w[..., None] * pb[s_]
        v = np.linalg.solve(M, q[..., None])[..., 0]
    else:
        v = np.linalg.solve(sum5(A) + I / far ** 2, sum5(b)[..., None])[..., 0]
    for _ in range(iters):
        M, q = A + I / far ** 2, b.copy()
        for j, i in ((j, i) for j in (-1, 0, 1) for i in (-1, 0, 1) if j or i):
            u = shifted(v, j, i)
            w = shifted(one, j, i) / (smooth ** 2 * (1 + ((u - v) ** 2).sum(-1) / (3 * smooth) ** 2)) * agree(u)
            M = M + w[..., None, None] * I
            q = q + w[..., None] * u
        v = 0.5 * v + 0.5 * np.linalg.solve(M, q[..., None])[..., 0]
    return v



# ---------------------------------------------------------------- camera-motion prior against period jumps (D45)

def precision(H, noise_mean, eps=0.05):
    """Per tile 2x2 precision of its vector: structure matrix / (noise + eps^2 tr H), eps = aliasing model error."""
    return H / (noise_mean + eps * eps * np.trace(H, axis1=-2, axis2=-1) + 1e-30)[..., None, None]


def global_affine(v, A, iters=10):
    """Robust affine motion v(x) = t + M (x - centre) fitted to tile vectors v (ny, nx, 2) with precisions A.

    Weighted least squares on the precision (unobservable directions do not count), Cauchy reweighting on the
    Mahalanobis residual with a scale from its median, so moving objects and wrong tiles do not pull the fit.
    Returns the model at every tile.
    """
    ny, nx = v.shape[:2]
    yy, xx = np.mgrid[0:ny, 0:nx].astype(np.float64)
    X = np.stack([xx - xx.mean(), yy - yy.mean()], -1)
    P = np.zeros((ny, nx, 2, 6))
    P[..., 0, 0] = P[..., 1, 1] = 1.0
    P[..., 0, 2], P[..., 0, 3], P[..., 1, 4], P[..., 1, 5] = X[..., 0], X[..., 1], X[..., 0], X[..., 1]
    Pf, Af, vf = P.reshape(-1, 2, 6), A.reshape(-1, 2, 2), v.reshape(-1, 2)
    seen = np.trace(Af, axis1=-2, axis2=-1) > 0
    w = np.ones(len(vf))
    for _ in range(iters):
        WA = Af * w[:, None, None]
        th = np.linalg.solve(np.einsum("nai,nab,nbj->ij", Pf, WA, Pf) + 1e-9 * np.eye(6),
                             np.einsum("nai,nab,nb->i", Pf, WA, vf))
        e = vf - Pf @ th
        m2 = np.einsum("na,nab,nb->n", e, Af, e)
        w = 1.0 / (1.0 + m2 / (4.0 * max(float(np.median(m2[seen])) if seen.any() else 1.0, 1.0)))
    return P @ th


VOTE_SUPPORT, VOTE_ODDS, VOTE_JUMP = 0.25, 0.6, 1.5                # D98


def local_motion(v, A, model):
    """D98: (motion most of the textured tiles around agree on, share of their weight that agrees), per tile; the tile itself has no vote.

    Robust weighted mean over the 24 tiles at offsets -4, -2, 0, 2, 4, started at the camera model, with a shrinking scale. Weight = smaller
    eigenvalue of the tile's precision (a straight edge sees one direction and slides along the other), capped at its 80 % quantile.
    """
    w = np.maximum(0.5 * (A[..., 0, 0] + A[..., 1, 1] - np.hypot(A[..., 0, 0] - A[..., 1, 1], 2 * A[..., 0, 1])), 0.0)
    w = np.minimum(w, np.sort(w, axis=None)[int(0.8 * (w.size - 1))])
    ny, nx = w.shape
    pv, pw = np.pad(v, ((4, 4), (4, 4), (0, 0))), np.pad(w, 4)
    U, V = [], []
    for j in range(-4, 5, 2):
        for i in range(-4, 5, 2):
            if i or j:
                U.append(pv[4 + j:4 + j + ny, 4 + i:4 + i + nx])
                V.append(pw[4 + j:4 + j + ny, 4 + i:4 + i + nx])
    U, V = np.stack(U), np.stack(V)
    total = V.sum(0)
    m, sup = np.array(model, dtype=np.float64), np.zeros((ny, nx))
    for sc in (1.0, 0.5, 0.3, 0.3):
        t = V / (1.0 + ((U - m) ** 2).sum(-1) / sc ** 2)
        d = t.sum(0)
        m = np.where((total > 0)[..., None], (t[..., None] * U).sum(0) / np.maximum(d, 1e-300)[..., None], m)
        sup = np.where(total > 0, d / np.maximum(total, 1e-300), 0.0)
    return m, sup


GRAIN_ODDS, GRAIN_JUMP, CONSENSUS_GATE = 0.9, 1.5, 0.6              # D101 (ratio, px), D102 (px)


def camera_prior(G1, Gn, T, v, A, sigma=3.0, jump=0.5, local=False, grain=False):
    """Period jumps on fine repetitive detail (F24/F25): a tile whose vector is more than `jump` grey px from the
    global affine motion takes the model's vector when that fits a Gaussian-blurred copy (sigma grey px) better.

    At full resolution the aliased grey can prefer a wrong period; blurred, the alias is gone. The model's vector
    is used as is: ICA from it falls back into the alias. A tile that really moves fits its own vector better,
    blurred or not, and keeps it. Returns (vectors, share of tiles changed).
    local (D98): a tile more than VOTE_JUMP away from the motion its neighbourhood agrees on is compared with that instead, and must fit better
    by exp(VOTE_ODDS x support) to keep its own: the more neighbours agree, the more a lone tile is a period jump.
    grain (D101): the blur also removes asphalt grain, the only thing that shows the motion of a still road next to a walker's strong edge.
    So a tile more than GRAIN_JUMP from the camera motion also takes it when that fits the unblurred half-size grey clearly better.
    """
    g, fac = global_affine(v, A), 1.0
    cam = g
    if local:
        m, sup = local_motion(v, A, g)
        use = (sup >= VOTE_SUPPORT) & (np.hypot(*np.moveaxis(v - m, -1, 0)) > VOTE_JUMP)
        g, fac = np.where(use[..., None], m, g), np.where(use, np.exp(VOTE_ODDS * sup), 1.0)
    ro, rg = warp_l1(gaussian_filter(G1, sigma), gaussian_filter(Gn, sigma), T, (v, g))
    take = (np.hypot(*np.moveaxis(v - g, -1, 0)) > jump) & (rg < fac * ro)
    out = np.where(take[..., None], g, v)
    if grain:
        half = lambda x: 0.25 * (x[0::2, 0::2] + x[1::2, 0::2] + x[0::2, 1::2] + x[1::2, 1::2])
        so, sc = warp_l1(half(G1), half(Gn), T // 2, (v / 2, cam / 2))
        t = (np.hypot(*np.moveaxis(v - cam, -1, 0)) > GRAIN_JUMP) & (sc < GRAIN_ODDS * so)
        out, take = np.where(t[..., None], cam, out), take | t
    return out, float(take.mean())


# ---------------------------------------------------------------- D57: 4 px motion where one vector per tile is not enough

BLOCK, WINDOW, REFINE_STEPS, REFINE_PRIOR = 4, 12, 2, 0.25       # grey px, grey px, iterations, px
CHANGE_SIGMA = 3.0                                               # a new vector must fit better by this many noise sigmas
REFINE_SPAN = 0.5                                                # refine only where the tile vectors around disagree by more (px)


def fine_motion(tf, span, G1, Gn, noise_mean):
    """(TileFlow with BLOCK px blocks, motion span per block). Gn: grey of frame n divided by its gain.

    Each block takes the vector of its tile or of one of the 8 tiles around it, whichever fits a WINDOW px window best; where the
    tiles disagree (span > 0.5 px) it is then refined by at most 1 px. Every change must beat the noise, so flat areas keep the
    tile's vector. No vectors are blended.
    """
    if tf.grey_step != 1:
        raise ValueError("fine_motion needs a full-resolution alignment grey")
    H, W = G1.shape
    ny, nx = H // BLOCK, W // BLOCK
    cy, cx = np.mgrid[:ny, :nx]
    ty = np.minimum(cy * BLOCK // tf.tile, tf.flow.shape[0] - 1)
    tx = np.minimum(cx * BLOCK // tf.tile, tf.flow.shape[1] - 1)
    o = np.arange(WINDOW) - (WINDOW - BLOCK) // 2
    Y = np.clip(cy[..., None, None] * BLOCK + o[:, None], 0, H - 1)
    X = np.clip(cx[..., None, None] * BLOCK + o[None, :], 0, W - 1)
    ref = G1[Y, X]
    warp = lambda f: sample(Gn, Y + f[..., 1][..., None, None], X + f[..., 0][..., None, None])
    cost = lambda f: ((warp(f) - ref) ** 2).sum((-1, -2))
    least = CHANGE_SIGMA * 2.0 * noise_mean * np.sqrt(2.0) * WINDOW          # sigma of a sum of WINDOW^2 squared differences
    own = tf.flow[ty, tx]
    c0 = cost(own)
    best, cb = own.copy(), c0.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                f = tf.flow[np.clip(ty + dy, 0, tf.flow.shape[0] - 1), np.clip(tx + dx, 0, tf.flow.shape[1] - 1)]
                c = cost(f)
                k = c < cb
                best[k], cb[k] = f[k], c[k]
    f0 = np.where((c0 - cb > least)[..., None], best, own)
    gy, gx = np.gradient(G1)
    gy, gx = gy[Y, X], gx[Y, X]
    lam = 2.0 * noise_mean / REFINE_PRIOR ** 2
    a, b, d = (gx * gx).sum((-1, -2)) + lam, (gx * gy).sum((-1, -2)), (gy * gy).sum((-1, -2)) + lam
    f = f0.copy()
    for _ in range(REFINE_STEPS):
        e = ref - warp(f)
        p = (gx * e).sum((-1, -2)) - lam * (f - f0)[..., 0]
        q = (gy * e).sum((-1, -2)) - lam * (f - f0)[..., 1]
        f = f + np.stack([d * p - b * q, a * q - b * p], -1) / (a * d - b * b)[..., None]
        f = f0 + np.clip(f - f0, -1.0, 1.0)
    M = span[ty, tx]
    f = np.where(((cost(f0) - cost(f) > least) & (M > REFINE_SPAN))[..., None], f, f0)
    if SEARCH:                                                       # D71: own motion for blocks that still misfit (LK-R Lite idea)
        f = _local_search(f, G1, Gn, Y, X, ref, noise_mean, warp, gx, gy, lam)
    return TileFlow(f, BLOCK, 1, f, [], np.ones(f.shape[:2], bool), tf.gain), M


SEARCH, SEARCH_R = False, 6                                          # D71 (off, F59): own motion for misfit blocks


def _local_search(f, G1, Gn, Y, X, ref, noise_mean, warp, gx, gy, lam):
    """Blocks whose misfit is significant (chi^2 over the WINDOW^2 samples, noise of a frame difference) search +-SEARCH_R px around
    their vector, then two Gauss-Newton steps; the new vector is kept when chi^2 falls by more than 2 x 2 parameters (AIC) and by
    more than 10 % (a real misalignment, not the noise of the fit)."""
    n = WINDOW * WINDOW
    var = 2.0 * noise_mean
    chi = lambda v: ((warp(v) - ref) ** 2).sum((-1, -2)) / var
    c0 = chi(f)
    bad = c0 > n + 3.0 * np.sqrt(2.0 * n)
    if not bad.any():
        return f
    by, bx = np.nonzero(bad)
    Yb, Xb, Rb = Y[by, bx], X[by, bx], ref[by, bx]
    fb = f[by, bx].copy()
    wb = lambda v: sample(Gn, Yb + v[:, 1][:, None, None], Xb + v[:, 0][:, None, None])
    cb = lambda v: ((wb(v) - Rb) ** 2).sum((-1, -2)) / var
    best, cbest = fb.copy(), cb(fb)
    for dy in range(-SEARCH_R, SEARCH_R + 1):
        for dx in range(-SEARCH_R, SEARCH_R + 1):
            if dx or dy:
                v = fb + np.array([dx, dy], float)
                c = cb(v)
                k = c < cbest
                best[k], cbest[k] = v[k], c[k]
    gxb, gyb = gx[by, bx], gy[by, bx]
    a, b2, d = (gxb * gxb).sum((-1, -2)) + lam, (gxb * gyb).sum((-1, -2)), (gyb * gyb).sum((-1, -2)) + lam
    v0, v = best.copy(), best.copy()
    for _ in range(2):
        e = Rb - wb(v)
        p = (gxb * e).sum((-1, -2)) - lam * (v - v0)[:, 0]
        q = (gyb * e).sum((-1, -2)) - lam * (v - v0)[:, 1]
        v = v0 + np.clip(v + np.stack([d * p - b2 * q, a * q - b2 * p], -1) / (a * d - b2 * b2)[:, None] - v0, -1.0, 1.0)
    cv = cb(v)
    v = np.where((cv < cbest)[:, None], v, best)
    cn = np.minimum(cv, cbest)
    keep = (c0[by, bx] - cn > 4.0) & (cn < 0.9 * c0[by, bx])
    f = f.copy()
    f[by[keep], bx[keep]] = v[keep]
    return f


def flow_median(tf):
    """3x3 median of each vector component over the blocks (D58)."""
    from dataclasses import replace
    from scipy.ndimage import median_filter
    return replace(tf, flow=np.stack([median_filter(tf.flow[..., c], 3, mode="nearest") for c in (0, 1)], -1))
