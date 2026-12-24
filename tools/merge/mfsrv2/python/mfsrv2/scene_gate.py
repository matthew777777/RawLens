# SPDX-License-Identifier: Apache-2.0
"""D92: learned scene-change gate (Wronski 2019 §7.5 "specialized artifact detection and correction").

Where small scene changes (leaves, grass, ripples) pass the robustness test, the merge's checker / zipper content is not detail but
contradicting samples. E_s = the merge's content beyond the single-frame fallback at the checker (-1)^(x+y) and the zipper carriers
(-1)^x, (-1)^y (demodulated, Gaussian sigma 1.5); out = merge - sum_s g_s E_s. g comes from a small CNN at quad resolution trained
on image error against truth (synthetic bursts with non-rigid wind; bench/out/m2a-prototypes/ldata.py, ltrain.py). Weights:
scene_gate.npz (exported from the torch training, NumPy forward here, no torch dependency).
"""
import os
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter

SIG = 1.5
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scene_gate.npz")


def excess(o, F, sig=SIG):
    """E (3, H, W, 3): image-space pattern content of o beyond F per carrier; C (3, H, W, 3): demodulated amplitudes."""
    H, W = o.shape[:2]
    yy, xx = np.mgrid[:H, :W]
    D = o - F
    Es, Cs = [], []
    for s in ((-1.0) ** (yy + xx), (-1.0) ** xx, (-1.0) ** yy):
        c = np.stack([gaussian_filter(D[..., k] * s, sig) for k in range(3)], -1)
        Es.append(s[..., None] * c)
        Cs.append(c)
    return np.stack(Es), np.stack(Cs)


def _conv(x, w, b, d=1):
    """x (Ci, H, W), w (Co, Ci, k, k), zero padding 'same', dilation d."""
    co, ci, k, _ = w.shape
    p = d * (k // 2)
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    H, W = x.shape[1:]
    out = np.broadcast_to(b[:, None, None], (co, H, W)).astype(np.float32).copy()
    for i in range(k):
        for j in range(k):
            out += np.tensordot(w[:, :, i, j], xp[:, i * d:i * d + H, j * d:j * d + W], axes=(1, 0))
    return out


def gate(feat, wz):  # noqa: D401
    """feat (C, h, w) quad-resolution features (normalised here) -> g (3, h, w) in [0, 1]."""
    f = ((feat - wz["mu"][:, None, None]) / wz["sd"][:, None, None]).astype(np.float32)
    x = np.maximum(_conv(f, wz["inp.weight"], wz["inp.bias"]), 0)
    for l, d in enumerate((1, 2, 4, 1)):
        x = x + np.maximum(_conv(x, wz[f"body.{l}.weight"], wz[f"body.{l}.bias"], d), 0)
    z = _conv(x, wz["out.weight"], wz["out.bias"])
    return 1.0 / (1.0 + np.exp(-z))


def quad(x):
    return 0.25 * (x[:, 0::2, 0::2] + x[:, 0::2, 1::2] + x[:, 1::2, 0::2] + x[:, 1::2, 1::2])


def features(J, o, F, C, r, a, b, extra=None):
    """The gate inputs at full resolution in training order: 7 detector channels (A, sdA, Pf, Sb, Pb, Sr, Pr; zeros unless `extra`,
    the shipped weights do not use them), robustness share, local contrast / noise, log10 a, frames / 16, 9 pattern amplitudes / noise,
    single-frame vs merge luma difference energy / noise."""
    n = len(J)
    H, W = J[0].shape
    Rc = np.sum(np.stack(r), 0) / max(n - 1, 1)
    g0 = J[0]
    sd = np.sqrt(np.maximum(a * np.clip(uniform_filter(g0, 4), 0, None) + b, 1e-12))
    con = np.sqrt(np.maximum(uniform_filter(g0 ** 2, 4) - uniform_filter(g0, 4) ** 2, 0)) / sd
    det = extra if extra is not None else np.zeros((7, H, W))
    base = np.concatenate([det, np.stack([Rc, np.log1p(con), np.full((H, W), np.log10(max(a, 1e-6))), np.full((H, W), n / 16.0)])])
    sdo = np.sqrt(np.maximum(a * np.clip(F.mean(-1), 0, None) + b, 1e-12))
    camp = np.log1p(np.abs(C).transpose(0, 3, 1, 2).reshape(9, H, W) / sdo[None])
    lum = lambda x: 0.25 * x[..., 0] + 0.5 * x[..., 1] + 0.25 * x[..., 2]
    dY = lum(F) - lum(o)
    var1 = np.maximum(a * np.clip(lum(F), 0, None) + b, 1e-12) * 0.375
    dfe = np.log1p(uniform_filter(dY * dY, 7) / var1)[None]
    return np.concatenate([base, camp, dfe]).astype(np.float32), dY


def apply(J, o, F, r, a, b, extra=None, weights=WEIGHTS):
    """Merge o, fallback F (H, W, 3), per-frame robustness r, green noise (a, b) -> corrected merge, gate (3, H/2, W/2)."""
    wz = dict(np.load(weights))
    E, C = excess(o, F)
    f, dY = features(J, o, F, C, r, a, b, extra)
    if "feats" in wz:
        f = f[wz["feats"]]
    g = gate(quad(f), wz)
    G = _bilinear2(g)
    out = o - (G[:3, ..., None] * E).sum(0)
    if len(G) > 3:                                                         # single-frame luma detail take-back (moving areas)
        out = out + (G[3] * dY)[..., None]
    return out, g


def _bilinear2(g):
    """x2 bilinear upsampling, align_corners=False (torch semantics)."""
    c, h, w = g.shape
    ys = (np.arange(2 * h) + 0.5) / 2 - 0.5
    xs = (np.arange(2 * w) + 0.5) / 2 - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 1); y1 = np.clip(y0 + 1, 0, h - 1); fy = np.clip(ys - np.floor(ys), 0, 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 1); x1 = np.clip(x0 + 1, 0, w - 1); fx = np.clip(xs - np.floor(xs), 0, 1)
    ys_neg = ys < 0; fy = np.where(ys_neg, 0, fy); xs_neg = xs < 0; fx = np.where(xs_neg, 0, fx)
    top = g[:, y0][:, :, x0] * (1 - fx) + g[:, y0][:, :, x1] * fx
    bot = g[:, y1][:, :, x0] * (1 - fx) + g[:, y1][:, :, x1] * fx
    return top * (1 - fy)[None, :, None] + bot * fy[None, :, None]


def export_bin(npz=WEIGHTS, path=None):
    """Weights for the GPU (shaders/nodes/sg.glsl layout, 5492 float32 + pool): mu[14], sd[14], in W[12][14], b[12], 4 x (W[12][12][3][3],
    b[12]), out W[4][12], b[4], then the pool factor (D92b). The 14 input slots are features 7..20 of `features`; slots the weights do not use get zero weight,
    a missing fourth head bias -1e4 (gate 0)."""
    wz = dict(np.load(npz))
    feats = wz.get("feats", np.arange(wz["inp.weight"].shape[1]) + 7)
    mu, sd = np.zeros(14, np.float32), np.ones(14, np.float32)
    win = np.zeros((12, 14), np.float32)
    for j, fi in enumerate(feats):
        k = int(fi) - 7
        assert 0 <= k < 14, f"feature {fi} has no GPU slot"
        mu[k], sd[k], win[:, k] = wz["mu"][j], wz["sd"][j], wz["inp.weight"][:, j, 0, 0]
    heads = wz["out.weight"].shape[0]
    wo, bo = np.zeros((4, 12), np.float32), np.full(4, -1e4, np.float32)
    wo[:heads], bo[:heads] = wz["out.weight"][:, :, 0, 0], wz["out.bias"]
    parts = [mu, sd, win.ravel(), wz["inp.bias"]]
    for l in range(4):
        parts += [wz[f"body.{l}.weight"].ravel(), wz[f"body.{l}.bias"]]
    parts += [wo.ravel(), bo, [float(wz.get("pool", 1))]]
    flat = np.concatenate([np.asarray(p, np.float32).ravel() for p in parts])
    assert flat.size == 5493, flat.size
    flat.tofile(path or npz.replace(".npz", ".bin"))
    return flat


# ---------------------------------------------------------------- D92b: mobile layout (pattern amplitudes and features on the even
# pixel grid, network on that grid pooled `pool` x; one up-sampling rule). Same model family, cheaper on the phone (see DEVIATIONS D92b).

def up_even(a, f=2):
    """(C, h, w) samples at pixels f*i -> (C, f*h, f*w): linear between samples, edge rows/columns past the last sample held."""
    c, h, w = a.shape
    ys, xs = np.arange(f * h) / f, np.arange(f * w) / f
    y0 = np.minimum(np.floor(ys).astype(int), h - 1); y1 = np.minimum(y0 + 1, h - 1); fy = np.where(y0 + 1 <= h - 1, ys - y0, 0.0)
    x0 = np.minimum(np.floor(xs).astype(int), w - 1); x1 = np.minimum(x0 + 1, w - 1); fx = np.where(x0 + 1 <= w - 1, xs - x0, 0.0)
    top = a[:, y0][:, :, x0] * (1 - fx) + a[:, y0][:, :, x1] * fx
    bot = a[:, y1][:, :, x0] * (1 - fx) + a[:, y1][:, :, x1] * fx
    return top * (1 - fy)[None, :, None] + bot * fy[None, :, None]


def inputs_b(J, o, F, r, a, b, pool=1):
    """D92b inputs: features (14, h/2/pool, w/2/pool) in GPU slot order, carrier amplitudes cq (3, 3, h/2, w/2) on the even grid, dY."""
    n = len(J)
    H, W = J[0].shape
    _, C = excess(o, F)
    cq = C[:, 0::2, 0::2, :].transpose(0, 3, 1, 2)                        # (carrier, channel, h/2, w/2)
    e = (slice(0, None, 2), slice(0, None, 2))
    Rc = quad((np.sum(np.stack(r), 0) / max(n - 1, 1))[None])[0]           # 2 x 2 mean (cheap on the GPU from the buffer)
    g0 = J[0]
    m4 = uniform_filter(g0, 4)
    sd = np.sqrt(np.maximum(a * np.clip(m4, 0, None) + b, 1e-12))
    con = (np.sqrt(np.maximum(uniform_filter(g0 ** 2, 4) - m4 ** 2, 0)) / sd)[e]
    lum = lambda x: 0.25 * x[..., 0] + 0.5 * x[..., 1] + 0.25 * x[..., 2]
    dY = lum(F) - lum(o)
    var1 = np.maximum(a * np.clip(lum(F), 0, None) + b, 1e-12) * 0.375
    dfe = np.log1p(uniform_filter(dY * dY, 7) / var1)[e]
    sdo = np.sqrt(np.maximum(a * np.clip(F.mean(-1), 0, None) + b, 1e-12))[e]
    h, w = Rc.shape
    f = np.concatenate([np.stack([Rc, np.log1p(con), np.full((h, w), np.log10(max(a, 1e-6))), np.full((h, w), n / 16.0)]),
                        np.log1p(np.abs(cq).reshape(9, h, w) / sdo[None]), dfe[None]]).astype(np.float32)
    if pool > 1:                                                           # edge repeated to whole blocks (GPU: grid rounded up)
        f = np.pad(f, ((0, 0), (0, (-h) % pool), (0, (-w) % pool)), mode="edge")
        f = f.reshape(14, f.shape[1] // pool, pool, f.shape[2] // pool, pool).mean((2, 4))
    return f, cq, dY


def apply_b(J, o, F, r, a, b, weights=WEIGHTS):
    """D92b: corrected merge and gate. Weights npz carries `pool` (network grid = even grid pooled that many times)."""
    wz = dict(np.load(weights))
    pool = int(wz.get("pool", 1))
    H, W = o.shape[:2]
    f, cq, dY = inputs_b(J, o, F, r, a, b, pool)
    if "feats" in wz:                                                      # GPU slot k = feature index - 7
        f = f[np.asarray(wz["feats"]) - 7]
    g = gate(f, wz)
    G = up_even(g, 2 * pool)[:, :H, :W]
    Cf = up_even(cq.reshape(9, H // 2, W // 2), 2).reshape(3, 3, H, W)
    yy, xx = np.mgrid[:H, :W]
    out = o.copy()
    for k, s in enumerate(((-1.0) ** (yy + xx), (-1.0) ** xx, (-1.0) ** yy)):
        out -= (G[k] * s)[..., None] * Cf[k].transpose(1, 2, 0)
    if len(G) > 3:
        out = out + (G[3] * dY)[..., None]
    return out, g
