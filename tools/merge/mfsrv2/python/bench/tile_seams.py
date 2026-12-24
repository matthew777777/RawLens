# SPDX-License-Identifier: Apache-2.0
"""M1.9 tile-boundary study (plan section 5, manifest section 6): same frames, one axis changed at a time.

Base = MFSRv2 defaults without the consensus step (D43): one tile-constant flow field shared by merge, guide difference and motion prior.

  bilinear         H2  flow interpolated between tile centres, used everywhere
  dense            H2  per-pixel Lucas-Kanade refinement of the base field (window = tile), used everywhere
  merge-bilinear   H1  merge uses the bilinear field, robustness keeps the tile field (fields not shared)
  stale            H1  robustness uses the field before refinement, merge the final one
  ktile            H3  kernel covariance constant per tile
  noerode          H4  no 5x5 minimum
  erodeclip        H4  5x5 minimum that stops at tile borders
  noprior          H4  no motion prior
  edge-extend / edge-zero  H5  alignment at the image border
  overlap          H6  tiles every T/2 with window T, 2x2 blended merge
  median           H7  3x3 vector median of the flow
  map:eps:smooth       aperture-aware consensus flow (align.consensus, adopted as D43)
  medmap               the same after a 3x3 vector median (removes period jumps)
  prop:d               neighbour candidate taken if it matches within (1 + d), then consensus
  soft / cross / s3 / strict   consensus + blended Rc rule (combine: cross-soft) / r also checked with the vector of
                       the tile across the border / S.3 rejection / s_moving 1 instead of 2
  norob                no robustness at all (shows what the metric reacts to)
  true-tile / true     exact flow, per-tile mean / per pixel (synthetic only: limits of tile-constant flow)

Metrics (output grid, border of one tile left out):
  seam    mean step of the error image across tile borders / across all other pixel borders (1 = no seam)
  seamO   the same on the image itself (real bursts have no truth)
  stair   slanted edge: RMS distance of the 50 % crossing from a straight line, raw px
  PSNR, detail = SNR of the high-pass band (x - Gaussian of one raw pixel), dB

  python bench/tile_seams.py [--scenes a,b] [--variants a,b] [--workers 3] [--out bench/out/tile_seams.csv]
"""
import argparse
import csv
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter, uniform_filter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from gen import honest, table1  # noqa: E402
from mfsrv2 import align, grey, kernel, merge, metrics, noise, robust  # noqa: E402

S = 2
VARIANTS = ["base", "bilinear", "dense", "merge-bilinear", "stale", "ktile", "noerode", "erodeclip", "noprior",
            "edge-extend", "edge-zero", "overlap", "median", "norob", "true-tile", "true"]
TILE = {"lapis_day": 16, "lapis_dusk": 32, "lapis_night": 64}
# name: (content, K, h, w, noise, extra)
SCENES = {
    "texture-day": ("noise_texture", 4, 256, 256, "lapis_day", {"roll_deg": 0.3}),
    "texture-dusk": ("noise_texture", 4, 256, 256, "lapis_dusk", {"roll_deg": 0.3}),
    "texture-night": ("noise_texture", 4, 384, 384, "lapis_night", {"roll_deg": 0.3}),
    "bricks-day": (0, 2, 192, 304, "lapis_day", {"roll_deg": 0.3}),
    "houses-dusk": (7, 2, 192, 304, "lapis_dusk", {"roll_deg": 0.3}),
    "fence-day": (18, 2, 192, 304, "lapis_day", {"roll_deg": 0.3}),
    "edge-day": ("slanted_edge", 4, 256, 256, "lapis_day", {"roll_deg": 0.3}),
    "zoneplate-day": ("zoneplate", 4, 256, 256, "lapis_day", {}),
    "text-day": ("text", 4, 256, 256, "lapis_day", {"roll_deg": 0.3}),
    "object-day": ("noise_texture", 4, 256, 256, "lapis_day", {"object": 2.5}),
}
REAL = {"wall_buildings_133623": (0, 0), "foliage_hedge_125318": (0, 0), "water_rocks_155201": (0, 200),
        "person_rock_0039": (384, 100)}


# ---------------------------------------------------------------- inputs

def synthetic(name, n=8, seed=31):
    kind, K, h, w, nz, ex = SCENES[name]
    ex = dict(ex)
    if isinstance(kind, int):
        hr = honest.srgb_to_linear(table1.load_rgb(table1.dataset("kodak")[kind][0]))
        hr = hr.transpose(1, 0, 2) if hr.shape[0] > hr.shape[1] else hr
    else:
        m = 2 * honest.required_margin(h, w, K, 12 + 4 * np.deg2rad(0.3) * np.hypot(h, w) / 2 + 2.5 * n)
        hr = honest.chart(kind, h * K + m, w * K + m, seed=seed)
    v = ex.pop("object", None)
    if v:
        ex["objects"] = [{"centre": (w * 0.5, h * 0.5), "radius": 60.0, "content": hr[::-1, ::-1]}]
        ex["obj_velocity"] = [(v, 0.3 * v)]
    kw = {"sigma_px": 1.0} if isinstance(kind, int) else {}        # Kodak leaves little margin around the crop
    b = honest.make_burst(hr, h, w, n, seed, K=K, s=S, noise=nz, S=4, **kw, **ex)
    J = [(r.astype(float) - 64) / 959 for r in b["raw"]]
    a, bb = honest.NOISE_PRESETS[nz]
    fl = noise.quantisation_floor(1023, 64)
    return J, noise.NoiseModel([a] * 3, [bb + fl] * 3, "given", floor=fl), TILE[nz], b["gt"], b["flows"]


def real(name, n=8, half=192):
    from mfsrv2 import rawio
    m = json.load(open(os.path.join(os.path.dirname(ROOT), "gate-set/manifest.json")))
    root = os.path.expanduser(m["roots"]["bursts"])
    tab = {}
    for line in open(os.path.join(os.path.dirname(ROOT), "research/data/noise_temporal_gate_2026-12-16.txt")):
        q = re.search(r"^(\S+).*\| a2 (\S+) (\S+) (\S+) b2 (\S+) (\S+) (\S+)", line)
        if q:
            tab[q[1]] = [float(q[i]) for i in range(2, 8)]
    burst = next(z for z in m["real_bursts"] if z["name"] == name)
    J = []
    for f in burst["files"][:n]:
        j = rawio.read_raw(os.path.join(root, f["path"])).normalized()[0]
        cy, cx = j.shape[0] // 4 * 2 + REAL[name][1], j.shape[1] // 4 * 2 + REAL[name][0]
        J.append(j[cy - half:cy + half, cx - half:cx + half])
    t = tab[name]
    return J, noise.NoiseModel(t[:3], t[3:], "burst-fit", floor=1e-7), None, None, None


# ---------------------------------------------------------------- flow fields as (TileFlow, span) pairs

def per_pixel(tf, flow):
    return replace(tf, flow=flow, tile=1, grey_step=1)


def up(values, tile, H, W):
    """Tile values -> raw pixel map, tile-constant."""
    ty, tx = np.minimum(np.arange(H) // tile, values.shape[0] - 1), np.minimum(np.arange(W) // tile, values.shape[1] - 1)
    return values[ty[:, None], tx[None, :]]


def bilinear(values, tile, H, W):
    """Tile values at tile centres -> raw pixel map, linear in between, clamped at the border."""
    def ax(n, m):
        t = np.clip((np.arange(n) + 0.5) / tile - 0.5, 0, m - 1)
        i = np.minimum(t.astype(int), max(m - 2, 0))
        return i, np.minimum(i + 1, m - 1), t - i
    (a, b, u), (c, d, v) = ax(H, values.shape[0]), ax(W, values.shape[1])
    u, v = u[:, None, None], v[None, :, None]
    return ((1 - u) * ((1 - v) * values[a][:, c] + v * values[a][:, d])
            + u * ((1 - v) * values[b][:, c] + v * values[b][:, d]))


def dense_lk(G1, Gn, v0, T, iters=3):
    """Per-pixel LK around v0 (H, W, 2) with a T x T box window; slightly damped towards v0."""
    gy, gx = np.gradient(G1)
    box = lambda a: uniform_filter(a, T, mode="nearest")
    xx, xy, yy = box(gx * gx), box(gx * gy), box(gy * gy)
    lam = 1e-3 * (xx + yy) + 1e-12
    y, x = np.mgrid[0:G1.shape[0], 0:G1.shape[1]].astype(float)
    v = v0.copy()
    for _ in range(iters):
        e = align.sample(Gn, y + v[..., 1], x + v[..., 0]) - G1
        t = gx * v[..., 0] + gy * v[..., 1] - e
        bx, by = box(gx * t) + lam * v[..., 0], box(gy * t) + lam * v[..., 1]
        a, d = xx + lam, yy + lam
        det = a * d - xy * xy
        v = np.stack([(d * bx - xy * by) / det, (a * by - xy * bx) / det], -1)
    return v


def vector_median(f):
    p = np.pad(f, ((1, 1), (1, 1), (0, 0)), mode="edge")
    n = np.stack([p[j:j + f.shape[0], i:i + f.shape[1]] for j in range(3) for i in range(3)])
    cost = np.linalg.norm(n[:, None] - n[None], axis=-1).sum(1)
    return np.take_along_axis(n, cost.argmin(0)[None, ..., None], 0)[0]


def true_tiles(flow, T):
    ny, nx = -(-flow.shape[0] // T), -(-flow.shape[1] // T)
    return np.array([[flow[y * T:(y + 1) * T, x * T:(x + 1) * T].reshape(-1, 2).mean(0) for x in range(nx)] for y in range(ny)])


def propagate(G1, Gn, T, v, H, noise_mean, delta, eps=0.05):
    """Period jumps: offer each tile the vector median of its 3x3 neighbourhood (refined by ICA) and take it
    when the two differ in a direction the tile does observe (else consensus handles it) and the image match
    is at most (1 + delta) times worse."""
    m, _, _ = align.ica(G1, Gn, T, vector_median(v), 3)
    ro, rm = align.warp_l1(G1, Gn, T, (v, m))
    A = H / (noise_mean + eps * eps * np.trace(H, axis1=-2, axis2=-1) + 1e-30)[..., None, None]
    d = m - v
    z2 = np.einsum("...i,...ij,...j->...", d, A, d)
    take = (z2 > 9) & (rm <= (1 + delta) * ro)
    return np.where(take[..., None], m, v)


def global_affine(v, A, iters=10):
    """Robust (Cauchy on the precision-weighted residual) affine fit v(x) = M (x - c) + t to tile vectors.
    A: per tile 2x2 precision. Returns the model evaluated at every tile."""
    ny, nx = v.shape[:2]
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    X = np.stack([xx - xx.mean(), yy - yy.mean()], -1)
    # design per tile: v = P theta, theta = (t_x, t_y, m00, m01, m10, m11)
    P = np.zeros((ny, nx, 2, 6))
    P[..., 0, 0] = P[..., 1, 1] = 1
    P[..., 0, 2], P[..., 0, 3], P[..., 1, 4], P[..., 1, 5] = X[..., 0], X[..., 1], X[..., 0], X[..., 1]
    w = np.ones((ny, nx))
    for _ in range(iters):
        WA = A * w[..., None, None]
        N = np.einsum("nai,nab,nbj->ij", P.reshape(-1, 2, 6), WA.reshape(-1, 2, 2), P.reshape(-1, 2, 6))
        b = np.einsum("nai,nab,nb->i", P.reshape(-1, 2, 6), WA.reshape(-1, 2, 2), v.reshape(-1, 2))
        th = np.linalg.solve(N + 1e-9 * np.eye(6), b)
        e = v - P @ th
        m2 = np.einsum("...a,...ab,...b->...", e, A, e)
        c2 = max(float(np.median(m2[np.trace(A, axis1=-2, axis2=-1) > 0])), 1.0) * 4.0
        w = 1.0 / (1.0 + m2 / c2)
    return P @ th


def affine_tiebreak(G1, Gn, T, v, H, noise_mean, var_px, z=3.0, eps=0.05):
    """Period jumps (F24): per tile, candidate = global affine motion refined by ICA. Take it when its warp residual
    is not worse than the tile's own by more than z noise standard deviations of the difference (a tie: the image
    cannot tell them apart, so the camera-motion prior decides)."""
    A = H / (noise_mean + eps * eps * np.trace(H, axis1=-2, axis2=-1) + 1e-30)[..., None, None]
    g = global_affine(v, A)
    c, _, _ = align.ica(G1, Gn, T, g, 3)
    ro, rc = align.warp_l1(G1, Gn, T, (v, c))
    sd = np.sqrt(2.0 * T * T * (1 - 2 / np.pi) * 2 * var_px)          # sd of the difference of two sums of |N(0, 2 var)|
    take = rc <= ro + z * sd
    return np.where(take[..., None], c, v), float(take.mean())


def affine_blurred(G1, Gn, T, v, H, noise_mean, sigma=3.0, jump=0.5, eps=0.05):
    """Period jumps (F24): aliasing makes the full-resolution grey prefer a wrong period; blurred, it prefers the
    true one. Tiles whose vector is > jump px from the global affine motion take the model's vector (unrefined:
    ICA from it drifts back into the alias) when it fits the blurred grey better."""
    from scipy.ndimage import gaussian_filter
    A = H / (noise_mean + eps * eps * np.trace(H, axis1=-2, axis2=-1) + 1e-30)[..., None, None]
    g = global_affine(v, A)
    a, b = gaussian_filter(G1, sigma), gaussian_filter(Gn, sigma)
    ro, rg = align.warp_l1(a, b, T, (v, g))
    take = (np.hypot(*np.moveaxis(v - g, -1, 0)) > jump) & (rg < ro)
    return np.where(take[..., None], g, v), float(take.mean())


def soft_reference(acc, J1, om1, rmax):
    """Rc rule without the switch: burst and reference-only results blended over Rc in [rmax/2, 3 rmax/2]."""
    burst = merge.Accumulator(acc.num.copy(), acc.den.copy(), acc.Rc, acc.s)
    merge.accumulate_reference(burst, J1, om1, None)
    alone = merge.Accumulator.empty(J1.shape, acc.s)
    merge.accumulate_reference(alone, J1, om1, 1.0)
    w = np.clip(gaussian_filter(acc.Rc, 1.0) / rmax - 0.5, 0, 1)
    w = np.repeat(np.repeat(w, acc.s, 0), acc.s, 1)[..., None]
    return w * merge.divide(burst) + (1 - w) * merge.divide(alone), float((w < 0.5).mean())


def cross_tile(r, tf, T, rob):
    """Lower r towards a tile border when the vector of the tile across it would be rejected there.
    rob(flow map) -> r for that flow; hat = 1 at the border, 0 at the tile centre."""
    H, W = r.shape
    y, x = (np.arange(H) + 0.5) / T, (np.arange(W) + 0.5) / T
    ny, nx = tf.flow.shape[:2]
    iy, ix = np.minimum(y.astype(int), ny - 1), np.minimum(x.astype(int), nx - 1)
    jy, jx = np.clip(np.round(y).astype(int) * 2 - 1 - iy, 0, ny - 1), np.clip(np.round(x).astype(int) * 2 - 1 - ix, 0, nx - 1)
    hy, hx = np.clip(1 - 2 * np.abs(y - np.round(y)), 0, 1), np.clip(1 - 2 * np.abs(x - np.round(x)), 0, 1)
    a = np.minimum(r, rob(tf.flow[jy[:, None], ix[None, :]]))
    b = np.minimum(r, rob(tf.flow[iy[:, None], jx[None, :]]))
    return np.minimum(r + hy[:, None] * (a - r), r + hx[None, :] * (b - r))


def overlapped(G1, Gn, T, kw):
    """Four tile grids shifted by T/2 with hat windows that add up to 1 at every pixel."""
    H, W = G1.shape
    h = T // 2
    for oy in (0, h):
        for ox in (0, h):
            pad = lambda a: np.pad(a, ((oy, 0), (ox, 0)), mode="edge")
            tf = align.register(pad(G1), pad(Gn), T, 1, **kw)
            m = lambda v: up(v, T, H + oy, W + ox)[oy:, ox:]
            hat = lambda n, o: 1 - np.abs((np.arange(n) + o + 0.5) % T - h) / h
            yield per_pixel(tf, m(tf.flow)), m(robust.flow_span(tf.flow)), hat(H, oy)[:, None] * hat(W, ox)[None, :]


# ---------------------------------------------------------------- one merge

def run(J, model, T, variant, flows=None, cache=None):
    cache = {} if cache is None else cache
    if "p" not in cache:
        mc = {"L": 500, "trials": 4000}
        snr = noise.snr(J[0], noise.monte_carlo(*model.mosaic(), floor=model.floor, **mc))[0]
        cache["p"] = noise.schedule(snr)
        cache["tab"] = noise.monte_carlo_guide(model, **mc)
        cache["G"] = [grey.fir_lowpass(j) for j in J]
        cache["ref"] = robust.reference_stats(J[0])
        cache["om"] = [kernel.kernel_map(j, model, cache["p"]) for j in J]
        cache["tf"] = {}
    p, G, (H, W) = cache["p"], cache["G"], J[0].shape
    T = T or p["T"]
    edge = variant[5:] if variant.startswith("edge-") else "mask"
    if edge not in cache["tf"]:
        rp = align.pyramid(G[0])
        cache["tf"][edge] = [align.register(G[0], g, T, 1, ref_pyr=rp, edge=edge) for g in G[1:]]
    om = cache["om"]
    if variant == "ktile":
        om = [up(np.array([[o[y:y + T // 2, x:x + T // 2].reshape(-1, o.shape[-1]).mean(0) for x in range(0, o.shape[1], T // 2)]
                           for y in range(0, o.shape[0], T // 2)]), T // 2, *o.shape[:2]) for o in om]
    interp = "nearest" if variant == "ktile" else "bilinear"
    acc = merge.Accumulator.empty((H, W), S)
    rmean = []
    for k, tf in enumerate(cache["tf"][edge]):
        span = robust.flow_span(tf.flow)
        rob, mrg = (tf, None), tf
        if variant in ("bilinear", "merge-bilinear"):
            mrg = per_pixel(tf, bilinear(tf.flow, T, H, W))
            rob = (mrg, up(span, T, H, W)) if variant == "bilinear" else rob
        elif variant in ("dense", "true"):
            f = flows[k + 1].astype(float) if variant == "true" else dense_lk(G[0], G[k + 1] / tf.gain, up(tf.flow, T, H, W), T)
            mrg = per_pixel(tf, f)
            rob = (mrg, up(span, T, H, W))
        elif variant == "stale":
            rob = (replace(tf, flow=tf.bm_flow), None)
        elif variant in ("median", "true-tile"):
            mrg = replace(tf, flow=vector_median(tf.flow) if variant == "median" else true_tiles(flows[k + 1].astype(float), T))
            rob = (mrg, None)
        elif variant.startswith("aff"):                  # aff[:z] = affine tie-break, then consensus (+ D44 if "affx")
            if "H" not in cache:
                nv = grey.noise_var(G[0], model, "fir")
                cache["H"] = align.tile_hessian(G[0], T, nv), float(nv.mean())
            z = float(variant.split(":")[1]) if ":" in variant else 3.0
            if variant.startswith("affb"):
                f, took = affine_blurred(G[0], G[k + 1] / tf.gain, T, tf.flow, *cache["H"], z)
            else:
                f, took = affine_tiebreak(G[0], G[k + 1] / tf.gain, T, tf.flow, *cache["H"], cache["H"][1], z)
            mrg = replace(tf, flow=align.consensus(f, *cache["H"]))
            rob = (mrg, None)
        elif variant.startswith(("prop", "soft", "cross", "s3", "strict")):
            # all on top of consensus; prop:delta = checked neighbour candidate first
            if "H" not in cache:
                nv = grey.noise_var(G[0], model, "fir")
                cache["H"] = align.tile_hessian(G[0], T, nv), float(nv.mean())
            f = tf.flow
            if "prop" in variant:
                f = propagate(G[0], G[k + 1] / tf.gain, T, f, *cache["H"], float(variant.split(":")[1]))
            mrg = replace(tf, flow=align.consensus(f, *cache["H"]))
            rob = (mrg, None)
        elif variant.startswith(("map", "medmap")):      # map[:eps[:smooth]]; medmap: vector median first
            a = [float(x) for x in variant.split(":")[1:]]
            if "H" not in cache:
                nv = grey.noise_var(G[0], model, "fir")
                cache["H"] = align.tile_hessian(G[0], T, nv), float(nv.mean())
            mrg = replace(tf, flow=align.consensus(vector_median(tf.flow) if variant.startswith("med") else tf.flow, *cache["H"], *a))
            rob = (mrg, None)
        parts = [(rob, mrg, 1.0)]
        if variant == "overlap":
            parts = [((t, sp), t, win) for t, sp, win in overlapped(G[0], G[k + 1], T, {})]
        total = 0.0
        for (rt, sp), mt, win in parts:
            res = robust.robustness(cache["ref"], J[k + 1], rt, cache["tab"], gain=tf.gain, span=sp,
                                    s3=robust.variance_loss(J[0], model) if variant.startswith("s3") else None,
                                    s_moving=1.0 if variant.startswith("strict") else robust.S_MOVING,
                                    prior=variant != "noprior", window=1 if variant in ("noerode", "erodeclip") else 5)
            r = res.r
            if variant.startswith(("cross", "affx", "affbx")):
                r = cross_tile(r, rt, T, lambda f: robust.robustness(
                    cache["ref"], J[k + 1], per_pixel(tf, f), cache["tab"], gain=tf.gain, span=up(res.M, T, H, W)).r)
            if variant == "norob":
                r = np.ones_like(r)
            if variant == "erodeclip":
                q = np.pad(r, ((0, -H % T), (0, -W % T)), mode="edge")
                t4 = q.reshape(q.shape[0] // T, T, q.shape[1] // T, T)
                r = minimum_filter(t4, size=(1, 5, 1, 5), mode="nearest").reshape(q.shape)[:H, :W]
            merge.accumulate(acc, J[k + 1] / tf.gain, mt, om[k + 1], r * win, interp)
            total = total + r * win
        rmean.append(float(np.mean(total)))
    if "soft" in variant:
        out, few = soft_reference(acc, J[0], om[0], merge.r_max(len(J)))
        return out, T, float(np.mean(rmean)), few
    few = merge.accumulate_reference(acc, J[0], om[0], merge.r_max(len(J)), interp)
    return merge.divide(acc), T, float(np.mean(rmean)), float(few.mean())


# ---------------------------------------------------------------- metrics

def seam(img, T):
    """Mean |step| of the green channel across tile borders / across all other pixel borders."""
    g, b = img[..., 1], T * S
    on, off = [], []
    for a in (g, g.T):
        d = np.abs(np.diff(a, axis=1))[b:-b]
        c = np.arange(1, a.shape[1])                              # step between columns c - 1 and c
        ins = (c > b) & (c < a.shape[1] - b)
        on.append(d[:, ins & (c % b == 0)].ravel())
        off.append(d[:, ins & (c % b != 0)].ravel())
    return float(np.concatenate(on).mean() / np.concatenate(off).mean())


def stair(img, T):
    g = img[T * S:-T * S, :, 1]
    lo, hi = np.quantile(g, 0.05), np.quantile(g, 0.95)
    up_ = (g > 0.5 * (lo + hi))
    i = np.argmax(up_ != up_[:, :1], axis=1)
    y = np.arange(len(i))
    a, b = g[y, i - 1], g[y, i]
    x = i - 1 + (0.5 * (lo + hi) - a) / (b - a)
    return float((x - np.polyval(np.polyfit(y, x, 1), y)).std() / S)


def detail(est, gt, T):
    hp = lambda a: (a - gaussian_filter(a, (S, S, 0)))[T * S:-T * S, T * S:-T * S]
    return float(10 * np.log10((hp(gt) ** 2).sum() / (hp(est - gt) ** 2).sum()))


def job(args):
    name, variants, seed, keep = args
    J, model, T, gt, flows = synthetic(name, seed=seed) if name in SCENES else real(name)
    cache, rows = {}, []
    for v in variants:
        if gt is None and v.startswith("true"):
            continue
        out, t, r, few = run(J, model, T, v, flows, cache)
        row = {"scene": name, "seed": seed, "variant": v, "T": t, "r": r, "refonly": few, "seamO": seam(out, t)}
        if gt is not None:
            row.update(seam=seam(out - gt, t), psnr=metrics.psnr(out, gt, border=t * S), detail=detail(out, gt, t))
            if name.startswith("edge"):
                row["stair"] = stair(out, t)
        if keep:
            np.save(os.path.join(HERE, "out", "seams", f"{name}_{seed}_{v}.npy"), out.astype(np.float32))
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", default=",".join(list(SCENES) + list(REAL)))
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--seeds", default="31,32")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--keep", action="store_true", help="save every merged image as .npy")
    ap.add_argument("--out", default=os.path.join(HERE, "out", "tile_seams.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "out", "seams"), exist_ok=True)
    vs = a.variants.split(",")
    jobs = [(n, vs, int(s), a.keep) for n in a.scenes.split(",") for s in (a.seeds.split(",") if n in SCENES else ["0"])]
    cols = ["scene", "seed", "variant", "T", "seam", "seamO", "stair", "psnr", "detail", "r", "refonly"]
    with open(a.out, "w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        wr = csv.DictWriter(fh, cols, restval="")
        wr.writeheader()
        for rows in ex.map(job, jobs):
            for r in rows:
                wr.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
                print(" ".join(f"{k} {v:.3f}" if isinstance(v, float) else str(v) for k, v in r.items()), flush=True)
            fh.flush()


if __name__ == "__main__":
    main()
