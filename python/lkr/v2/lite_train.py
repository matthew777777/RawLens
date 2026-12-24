# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite v2 lite-protocol training (plan §2, step 2). Never mix its numbers with paper-protocol runs.

Synthesis (no inverse crime): a scene C at M = 4x the HR grid (DSLR JPEG, JPEG-decoded at 1/2 to suppress
demosaic/JPEG artefacts, sRGB -> linear, random WB/exposure) is box-integrated through each frame's TRUE
continuous affine: every LR sample averages (s M)^2 bilinear points of C over its warped footprint. The
solver's operator is bilinear-on-z at s^2 sub-samples, a different discretisation. GT = box average of C
over each HR pixel. Then block-CFA selection (cfa_block 1/2/4, random phase), Poisson-Gaussian noise
var = a x + b (a, b log-uniform over the phone range), clip at white = 1, a moving occluder in some bursts.
The Bayer view (seed only) is the ideal Bayer sampling of frame 0 with its own noise draw.

Run (Mac, MPS, low priority):
  nice -n 15 ~/AndroidStudioProjects/mfsr-refs/venv/bin/python lite_train.py --s 2 --out runs/s2 \
      --images ~/RawLens-prior/data/zurich --steps 20000
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from lite_model import LiteV2
from ops_v2 import channel_mask

MS = 4   # scene supersampling over the HR grid


# ------------------------------------------------------------------ scene source
class Scenes:
    def __init__(self, paths, cache=12, seed=0, half=True, ms=4):
        self.paths, self.rng = paths, random.Random(seed)
        self.cache, self.imgs, self.n = cache, [], 0
        self.half, self.ms = half, ms      # ms = scene supersampling for this pool (small images: 2)

    def next_ms(self):
        return self.ms

    def _load(self):
        p = self.rng.choice(self.paths)
        with Image.open(p) as im:
            if self.half:
                im.draft('RGB', (im.size[0] // 2, im.size[1] // 2))      # JPEG DCT-domain 1/2 decode
            return np.asarray(im.convert('RGB'))


    def crop(self, size):
        if len(self.imgs) < self.cache:
            self.imgs.append(self._load())
        elif self.n % 8 == 0:
            self.imgs[self.rng.randrange(self.cache)] = self._load()
        self.n += 1
        im = self.imgs[self.rng.randrange(len(self.imgs))]
        H, W = im.shape[:2]
        y0, x0 = self.rng.randrange(H - size), self.rng.randrange(W - size)
        c = im[y0:y0 + size, x0:x0 + size]
        if self.rng.random() < 0.5:
            c = c[:, ::-1]
        if self.rng.random() < 0.5:
            c = c[::-1]
        return np.ascontiguousarray(c)


class MixedScenes:
    """Several scene pools (e.g. Zurich Canon 6720 px at MS 4 + Open Images ~1024 px at MS 2), one picked per burst
    by weight. make_burst asks next_ms() first, so the crop size and supersampling follow the picked pool."""

    def __init__(self, pools, weights, seed=0):
        self.pools, self.w, self.rng, self.cur = pools, weights, random.Random(seed), pools[0]

    def next_ms(self):
        self.cur = self.rng.choices(self.pools, self.w)[0]
        return self.cur.ms

    def crop(self, size):
        return self.cur.crop(size)


def pool_scenes(spec, val_n=16, seed=1):
    """spec = 'DIR_OR_LIST[:MS[:WEIGHT]],...' (a .txt list = one image path per line, e.g. screened Open Images).
    Returns (train scenes, val scenes): the last val_n images of each pool are held out (val uses pool 0 only, so the
    eval numbers stay comparable with earlier runs). MS 4 pools decode at 1/2 (Zurich 6720 px), MS 2 at full size."""
    pools, w, vals = [], [], []
    for i, item in enumerate(spec.split(',')):
        f = item.split(':')
        src = os.path.expanduser(f[0])
        ms = int(f[1]) if len(f) > 1 else 4
        wt = float(f[2]) if len(f) > 2 else 1.0
        paths = sorted(l.strip() for l in open(src) if l.strip()) if src.endswith('.txt') else sorted(glob.glob(os.path.join(src, '*.jpg')))
        pools.append(Scenes(paths[:-val_n], seed=seed + 10 * i, half=(ms >= 4), ms=ms)); w.append(wt)
        vals.append(Scenes(paths[-val_n:], cache=val_n, seed=seed + 1 + 10 * i, half=(ms >= 4), ms=ms))
    tr = pools[0] if len(pools) == 1 else MixedScenes(pools, w, seed=seed)
    return tr, vals[0], sum(len(p.paths) for p in pools)


# ---- P5 (plan §0.8): Brooks et al. 2019 unprocessing, as used by Lecouat 2021 / 2022 (constants from
# google-research/unprocessing/unprocess.py, Apache-2.0, rechecked 2026-12-15; own implementation)
_XYZ2CAM = torch.tensor([[[1.0234, -0.2969, -0.2266], [-0.5625, 1.6328, -0.0469], [-0.0703, 0.2188, 0.6406]],
                         [[0.4913, -0.0541, -0.0202], [-0.613, 1.3513, 0.2906], [-0.1564, 0.2151, 0.7183]],
                         [[0.838, -0.263, -0.0639], [-0.2887, 1.0725, 0.2496], [-0.0627, 0.1427, 0.5438]],
                         [[0.6596, -0.2079, -0.0562], [-0.4782, 1.3016, 0.1933], [-0.097, 0.1581, 0.5181]]])
_RGB2XYZ = torch.tensor([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750],
                         [0.0193339, 0.1191920, 0.9503041]])


def brooks_params(g):
    """random_ccm + random_gains of unprocess.py (weights U[1e-8, 1e8) per matrix, rows of rgb2cam sum to 1;
    rgb_gain = 1 / N(0.8, 0.1) (kept > 0 here), red U[1.9, 2.4), blue U[1.5, 1.9))."""
    wts = 1e-8 + (1e8 - 1e-8) * torch.rand(4, 1, 1, generator=g)
    xyz2cam = (wts * _XYZ2CAM).sum(0) / wts.sum()
    rgb2cam = xyz2cam @ _RGB2XYZ
    rgb2cam = rgb2cam / rgb2cam.sum(-1, keepdim=True)
    rgb_gain = 1.0 / max(0.8 + 0.1 * float(torch.randn((), generator=g)), 0.3)
    red = 1.9 + 0.5 * float(torch.rand((), generator=g))
    blue = 1.5 + 0.4 * float(torch.rand((), generator=g))
    return rgb2cam, rgb_gain, red, blue


def brooks_unprocess(u8, prm):
    """sRGB uint8 HxWx3 -> camera-linear (3,H,W): inverse smoothstep, gamma 2.2 expansion, rgb2cam, highlight-safe
    inverse gains (mask ((gray - 0.9) / 0.1)^2 above 0.9), clip [0, 1] (unprocess.py order; mosaic is ours)."""
    rgb2cam, rgb_gain, red, blue = prm
    x = torch.from_numpy(u8).float().permute(2, 0, 1) / 255
    x = x.clamp(0, 1)
    x = 0.5 - torch.sin(torch.asin(1 - 2 * x) / 3)
    x = x.clamp_min(1e-8) ** 2.2
    x = torch.einsum('cj,jhw->chw', rgb2cam, x)
    gains = torch.tensor([1 / red, 1.0, 1 / blue])[:, None, None] / rgb_gain
    gray = x.mean(0, keepdim=True)
    mask = ((gray - 0.9).clamp_min(0) / 0.1) ** 2
    safe = torch.maximum(mask + (1 - mask) * gains, gains)
    return (x * safe).clamp(0, 1)


def brooks_noise(g):
    """random_noise_levels: shot log-uniform [1e-4, 0.012), read = exp(2.18 log(shot) + 1.20 + N(0, 0.26))
    (both are variance terms: var = shot * x + read, the same form as our a, b)."""
    ls = math.log(1e-4) + (math.log(0.012) - math.log(1e-4)) * float(torch.rand((), generator=g))
    lr = 2.18 * ls + 1.20 + 0.26 * float(torch.randn((), generator=g))
    return math.exp(ls), math.exp(lr)


UNPROCESS = 'ours'      # 'brooks' = P5 (scenes via brooks_unprocess, noise via brooks_noise, 2022 motion ranges)


def srgb_to_linear(u8):
    x = torch.from_numpy(u8).float().permute(2, 0, 1) / 255
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# ------------------------------------------------------------------ burst synthesis
def rand_motion(K, g, max_t=4.0, max_rot_deg=0.5, max_scale=0.005):
    p = torch.zeros(K, 6)
    for k in range(K):
        if k == 0:
            p[k] = torch.tensor([1., 0, 0, 0, 1, 0])
            continue
        th = math.radians((torch.rand((), generator=g) * 2 - 1) * max_rot_deg)
        sc = 1 + (torch.rand((), generator=g) * 2 - 1) * max_scale
        aff = torch.rand((), generator=g) < 0.5        # half Euclidean, half general affine (small shear)
        sh = (torch.rand((), generator=g) * 2 - 1) * 0.002 if aff else 0.0
        t = (torch.rand(2, generator=g) * 2 - 1) * max_t
        p[k] = torch.tensor([sc * math.cos(th), -sc * math.sin(th) + sh, t[0],
                             sc * math.sin(th), sc * math.cos(th), t[1]])
    return p


def integrate(C, p, h, w, s, ox, oy):
    """Box integral of scene C (3, h s M, w s M) over each frame's warped LR footprints -> (K,3,h,w).
    LR pixel (i, j) of frame k covers [j, j+1) x [i, i+1) mapped by p_k into reference LR coords; the
    reference LR origin sits at (ox, oy) LR px inside C (margin for the warps)."""
    n = s * MS
    o = (torch.arange(n, device=C.device) + 0.5) / n
    jj = torch.arange(w, device=C.device).float()
    ii = torch.arange(h, device=C.device).float()
    ux = (jj[:, None] + o[None, :]).reshape(-1)       # (w n)
    uy = (ii[:, None] + o[None, :]).reshape(-1)       # (h n)
    UY, UX = torch.meshgrid(uy, ux, indexing='ij')
    out = []
    Hc, Wc = C.shape[-2:]
    for k in range(p.shape[0]):
        a = p[k]
        rx = a[0] * UX + a[1] * UY + a[2] + ox
        ry = a[3] * UX + a[4] * UY + a[5] + oy
        qx, qy = rx * n, ry * n                        # C pixel coords (centres at +0.5)
        grid = torch.stack([2 * qx / Wc - 1, 2 * qy / Hc - 1], -1)[None]
        smp = F.grid_sample(C[None], grid, mode='bilinear', padding_mode='border', align_corners=False)[0]
        out.append(F.avg_pool2d(smp[None], n)[0])
    return torch.stack(out)


def bilinear_seed(view, mask, s):
    """Normalised-convolution bilinear demosaic of the Bayer view, bilinear x s (z0 = x0)."""
    k = view.new_tensor([[1., 2., 1.], [2., 4., 2.], [1., 2., 1.]]).expand(3, 1, 3, 3)
    num = F.conv2d((view[None, None] * mask[None]), k, padding=1, groups=3)
    den = F.conv2d(mask[None], k, padding=1, groups=3)
    rgb = num / den
    if s > 1:
        rgb = F.interpolate(rgb, scale_factor=s, mode='bilinear', align_corners=False)
    return rgb[0]


_SEED_LIB = None


def rcd_seed(view, s, a, b):
    """Lite's CPU RCD start + UpsampleBilinear (tools/merge/lkr-v2 host/v2_seed.cpp via ctypes, the same code the
    tile hook runs), so training and device see bit-identical seeds. a, b = fitted noise: RCD runs on the view plus a
    few-sigma offset (its colour ratios blow up in noisy darks). Build: make -C tools/merge/lkr-v2/build/next v2_seed."""
    global _SEED_LIB
    import ctypes
    if _SEED_LIB is None:
        here = os.path.dirname(os.path.abspath(__file__))
        lib = os.environ.get('LKRV2_SEED_LIB', os.path.join(here, '../../../tools/merge/lkr-v2/build/next/libv2_seed.dylib'))
        _SEED_LIB = ctypes.CDLL(lib)
        _SEED_LIB.lkrv2_seed_rcd_noise.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                   ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
    v = np.ascontiguousarray(view.detach().float().cpu().numpy())
    h, w = v.shape
    z = np.empty((3, h * s, w * s), np.float32)
    _SEED_LIB.lkrv2_seed_rcd_noise(v.ctypes.data, h, w, s, a, b, z.ctypes.data)
    return torch.from_numpy(z).to(view.device)


SEED = 'bilinear'


def avg_seed(y, p0, clip, gain, rcd, cfa, s, a, b, kappa=0.25, robust_k=2.0):
    """Plan §0.8 P1 (Lecouat 2022 §4.2: align + exposure-normalised average of all frames, then upscale), done
    with the exact operator: per-pixel least squares z = U^T(g W y) / U^T(g^2 W), coarse motion p0, g = exposure /
    reference. W = valid * unclipped * Cauchy agreement with the reference RCD prediction (k sigma), one-sided
    where that prediction is clipped (a brighter short frame is not an outlier there): moving content does not
    ghost into the start. Thin coverage falls back to the reference RCD (weight kappa * mean coverage, x 1e-3
    where the RCD is clipped, so fully clipped areas stay white instead of 0 / 0)."""
    from ops_v2 import OpsV2
    K, h, w = y.shape
    ops = OpsV2(h, w, s, *cfa, dtype=y.dtype, device=y.device)
    ops.setup(p0, gain=gain)
    v = ops.fwd(rcd)
    g = torch.ones(K, 1, 1, dtype=y.dtype, device=y.device) if gain is None else gain[:, None, None].to(y.dtype)
    var = a * v.clamp_min(0) + b
    r = v - y
    r = torch.where(v >= 0.97 * g, r.clamp_min(0), r)
    W = clip / (1 + (r / (robust_k * var.sqrt())) ** 2)
    num, den = ops.adj(W * y), ops.coverage(W)
    dbar = den.mean((1, 2), keepdim=True)
    fill = kappa * dbar * torch.where(rcd < 0.98, torch.ones_like(rcd), torch.full_like(rcd, 1e-3))
    return (num + fill * rcd) / (den + fill)


WLEVEL = 'tile'
HDR_P = 0.0
WIDE_WB = 0.0
LEVEL_LO = 0.04   # lowest scene median level (--level-lo)
NOISE_LO = -3.8   # log10 of the lowest shot gain a (base ISO); -5 adds big-sensor / very bright cases
LOCAL_P = 0.0      # share of bursts with local-motion layers (objects, wind, parallax: learned rejection P3b)
POINTS_P = 0.0     # share of bursts with flickering point lights (night dots, plan §0.7 rejection / chroma)


def blob_mask(Hs, Ws, g, dev):
    """Soft irregular mask (1, Hs, Ws): thresholded smooth noise inside a Gaussian bump (people, cars, bushes)."""
    nz = torch.randn(1, 1, 6, 6, generator=g)
    nz = F.interpolate(nz, size=(Hs, Ws), mode='bicubic', align_corners=False)[0]
    cy, cx = float(torch.rand((), generator=g)) * Hs, float(torch.rand((), generator=g)) * Ws
    r = (0.07 + 0.18 * float(torch.rand((), generator=g))) * min(Hs, Ws)
    yy, xx = torch.meshgrid(torch.arange(Hs).float(), torch.arange(Ws).float(), indexing='ij')
    bump = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * r * r))
    k = 10.0 + 30.0 * float(torch.rand((), generator=g))              # soft (hair, leaves) .. hard (car body) edges
    m = torch.sigmoid(k * (bump + 0.35 * nz[0] - 0.55)) * (bump > 0.02).float()
    return m[None].to(dev)


def add_local_layers(frames, gt, C, p, h, w, s, margin, scenes, g, dev, bp, wb, expo):
    """1..3 layers composited over the burst; frame 0 (reference) sees each at its own position, so GT = reference view.
    object: other texture, own random-walk motion (up to ~8 LR px, +-2 deg); wind: same scene, independent per-frame
    jitter 0.5..2 px (non-rigid-like); parallax: same scene, camera translation x depth factor 0.6..1.6."""
    K = p.shape[0]
    Hs, Ws = C.shape[-2:]
    n_l = 1 + int(torch.randint(3, (), generator=g))
    for _ in range(n_l):
        kind = ['object', 'wind', 'parallax'][int(torch.randint(3, (), generator=g))]
        if kind == 'object':
            T = scenes.crop(min(Hs, 1900))
            T = brooks_unprocess(T, bp) if bp else srgb_to_linear(T) / wb[:, None, None]
            T = T * expo * (0.5 + float(torch.rand((), generator=g)))
            if T.shape[-1] != Ws:
                T = F.interpolate(T[None], size=(Hs, Ws), mode='bilinear', align_corners=False)[0]
            T = T.to(dev)
        else:
            T = C
        M = blob_mask(Hs, Ws, g, dev)
        q = p.clone()
        if kind == 'object':
            v = (torch.rand(2, generator=g) * 2 - 1) * 1.2                   # LR px per frame
            for k in range(1, K):
                th = math.radians(float(torch.rand((), generator=g) * 2 - 1) * 2.0) * min(k, 3) / 3
                c, sn = math.cos(th), math.sin(th)
                t = v * k + 0.3 * torch.randn(2, generator=g)
                A = torch.tensor([[c, -sn], [sn, c]])
                Pk = torch.tensor([[p[k, 0], p[k, 1]], [p[k, 3], p[k, 4]]]).cpu()
                Q = Pk @ A
                q[k] = torch.tensor([Q[0, 0], Q[0, 1], float(p[k, 2]) + float(t[0]), Q[1, 0], Q[1, 1], float(p[k, 5]) + float(t[1])]).to(dev)
        elif kind == 'wind':
            amp = 0.5 + 1.5 * float(torch.rand((), generator=g))
            for k in range(1, K):
                j = torch.randn(2, generator=g) * amp
                q[k, 2] += float(j[0]); q[k, 5] += float(j[1])
        else:
            d = 0.6 + float(torch.rand((), generator=g))
            for k in range(1, K):
                q[k, 2] = p[k, 2] * d; q[k, 5] = p[k, 5] * d
        Fl = integrate(T, q, h, w, s, margin, margin)
        Ml = integrate(M.expand(3, -1, -1).contiguous(), q, h, w, s, margin, margin)
        frames = frames * (1 - Ml) + Fl * Ml
        # reference (q_0 = p_0 = identity): exact composite at full resolution, as the GT
        C = C * (1 - M) + T * M
        frames[0] = integrate(C, p[:1], h, w, s, margin, margin)[0]
        sl = (slice(None), slice(margin * s, (margin + h) * s), slice(margin * s, (margin + w) * s))
        gt = F.avg_pool2d(C[None], MS)[0][sl]
    return frames, gt


def make_burst(scenes, s, h, g, dev, K=None, block=None, train=True, local=None):
    global MS
    MS = scenes.next_ms() if hasattr(scenes, 'next_ms') else 4
    margin = 12 if UNPROCESS == 'brooks' else 8         # LR px around the reference crop (2022 motion needs more)
    w = h
    n = s * MS
    size = (h + 2 * margin) * n
    # Scene: DSLR crop at the size needed; if the image is smaller, upsample (rare at these sizes).
    bp = brooks_params(g) if UNPROCESS == 'brooks' else None
    C = brooks_unprocess(scenes.crop(min(size, 1900)), bp) if bp else srgb_to_linear(scenes.crop(min(size, 1900)))
    if C.shape[-1] < size:
        C = F.interpolate(C[None], size=(size, size), mode='bilinear', align_corners=False)[0]
    wb = torch.tensor([1.6 + 0.6 * float(torch.rand((), generator=g)), 1.0, 1.3 + 0.6 * float(torch.rand((), generator=g))])
    if WIDE_WB > 0 and float(torch.rand((), generator=g)) < WIDE_WB:   # neutral / unusual camera colour (casts, truth scenes)
        wb = torch.tensor([0.7 + 1.9 * float(torch.rand((), generator=g)), 1.0, 0.7 + 1.9 * float(torch.rand((), generator=g))])
    if bp:
        wb = torch.ones(3)          # the camera colour / WB come from the unprocessing
    C = C / wb[:, None, None]
    # after the app's AE the scene sits at a usable level; low light = higher ISO (noise), not a dark mean
    # (2026-12-16: --level-lo below 0.04 adds dark scenes: synthetic night_902 median 0.018, real night shadows)
    target = 10 ** (math.log10(LEVEL_LO) + math.log10(0.25 / LEVEL_LO) * float(torch.rand((), generator=g)))
    lum = C.mean(0)
    # mostly unclipped, sometimes a highlight crosses white (top 0.1 % at 0.6..1.4 of white)
    top = 0.6 + 0.8 * float(torch.rand((), generator=g))
    # exposure bracket (Lecouat 2022 Eq. 4, plan §0.8 P2): HDR share of bursts; gain_k = exposure / reference (k0 = 0)
    hdr = HDR_P > 0 and float(torch.rand((), generator=g)) < HDR_P
    if hdr:
        top = 1.5 * 2.0 ** (2.4 * float(torch.rand((), generator=g)))   # highlights 1.5..8 x white: the shorts recover them
    q999 = float(torch.quantile(C.max(0).values.flatten()[::7], 0.999).clamp_min(1e-4))
    expo = min(target / float(lum.median().clamp_min(1e-4)), top / q999)
    if hdr:
        expo = top / q999          # bracket bursts: the reference clips its highlights (top 0.1 % at 1.5..8 x white)
    C = C * expo
    C = C.to(dev)
    K = K or int(torch.randint(6, 17, (), generator=g))
    gain = None
    if hdr:
        if float(torch.rand((), generator=g)) < 0.5:          # the app's LK-R HDR capture: 0 EV frames + -3 / -6 EV shorts
            ev = [0.0] * K
            ns = 1 + int(torch.randint(min(3, K - 2), (), generator=g))
            for j in range(ns):
                ev[K - 1 - j] = [-3.0, -6.0, -3.0][j]
        else:                                                   # 2022 App. B style: per-frame -3..0 EV, reference 0 EV
            ev = [0.0] + [-3.0 * float(torch.rand((), generator=g)) for _ in range(K - 1)]
        gain = torch.tensor([2.0 ** e for e in ev], dtype=torch.float32, device=dev)
    p = (rand_motion(K, g, max_t=6.0, max_rot_deg=1.0) if bp else rand_motion(K, g)).to(dev)   # 2022 App. B: +-6 px, +-1 deg
    frames = integrate(C, p, h, w, s, margin, margin)                   # (K,3,h,w)
    gt = F.avg_pool2d(C[None], MS)[0][:, margin * s:(margin + h) * s, margin * s:(margin + w) * s]
    if (local if local is not None else (train and LOCAL_P > 0 and float(torch.rand((), generator=g)) < LOCAL_P)):
        frames, gt = add_local_layers(frames, gt, C, p, h, w, s, margin, scenes, g, dev, bp, wb, expo)
    if POINTS_P > 0 and float(torch.rand((), generator=g)) < POINTS_P:
        # small bright sources (street lights through leaves, LEDs): 1-3 scene px, warm or white, 2-30 x the scene
        # level, flickering per frame (0.15-1 x; the reference = 1). GT = the reference's view of them, so frames that
        # disagree must be rejected rather than averaged into a false-colour dot.
        Cp = torch.zeros_like(C)
        n_pts = 5 + int(torch.randint(26, (), generator=g))
        Hs, Ws = C.shape[-2:]
        lvl = float(C.mean())
        for _ in range(n_pts):
            yy, xx = int(torch.randint(Hs, (), generator=g)), int(torch.randint(Ws, (), generator=g))
            r = 1 + int(torch.randint(3, (), generator=g))
            warm = float(torch.rand((), generator=g))
            col = torch.tensor([1.0, 0.75 + 0.25 * (1 - warm), 0.45 + 0.55 * (1 - warm)], device=C.device)
            amp = lvl * 2.0 * 15.0 ** float(torch.rand((), generator=g))
            Cp[:, yy:yy + r, xx:xx + r] += (amp * col)[:, None, None]
        fp = integrate(Cp, p, h, w, s, margin, margin)
        flick = torch.ones(K, device=C.device)
        flick[1:] = 0.15 + 0.85 * torch.rand(K - 1, generator=g).to(C.device)
        frames = frames + fp * flick[:, None, None, None]
        gt = gt + F.avg_pool2d(Cp[None], MS)[0][:, margin * s:(margin + h) * s, margin * s:(margin + w) * s]
    if block is None:
        block = [1, 1, 1, 2, 4][int(torch.randint(5, (), generator=g))]
    dx = int(torch.randint(2 * block, (), generator=g)) if block > 1 else 0
    dy = int(torch.randint(2 * block, (), generator=g)) if block > 1 else 0
    mask, _ = channel_mask(h, w, block, dx, dy, dtype=torch.float32, device=dev)
    clean = (frames * mask[None]).sum(1)
    if gain is not None:
        clean = clean * gain[:, None, None]
    # occluder: a textured patch moving on its own in some frames (robust-weight exposure)
    if train and torch.rand((), generator=g) < 0.3 and K > 3:
        ps = int(h * 0.25)
        pu = scenes.crop(ps * 2)
        patch = ((brooks_unprocess(pu, bp) if bp else srgb_to_linear(pu))[:, ::2, ::2] / wb[:, None, None] * expo).to(dev)
        pm = (patch * mask[:, :ps, :ps]).sum(0)
        for k in range(1, K):
            if torch.rand((), generator=g) < 0.5:
                y0, x0 = [int(v) for v in torch.randint(0, h - ps, (2,), generator=g)]
                clean[k, y0:y0 + ps, x0:x0 + ps] = pm * (1.0 if gain is None else float(gain[k]))
    # shot gain a: base ISO (~1.5e-4 for ~6.5k e- full well) to ISO ~8000 (x64); read b <= a / 30
    if bp:
        a, b = brooks_noise(g)
    else:
        la = NOISE_LO + (-1.9 - NOISE_LO) * float(torch.rand((), generator=g))
        a = 10 ** la
        b = a * 10 ** (-4.5 + 3.0 * float(torch.rand((), generator=g)))
    noise = torch.randn(clean.shape, generator=g).to(dev)
    y = (clean + noise * (a * clean.clamp_min(0) + b).sqrt()).clamp(max=1.0)
    clip = (y < 1.0).float()          # deployable rule (the graph only sees y), not the clean-signal oracle
    # Bayer view of the reference (seed only): ideal Bayer sampling + its own noise draw
    bmask, _ = channel_mask(h, w, 1, 0, 0, dtype=torch.float32, device=dev)
    vclean = (frames[0] * bmask).sum(0)
    view = (vclean + torch.randn(vclean.shape, generator=g).to(dev) * (a * vclean.clamp_min(0) + b).sqrt()).clamp(max=1.0)
    # coarse-align error the in-loop GN must remove (plan §4 candidate init lands within ~0.5 px)
    p0 = p.clone()
    p0[1:, 2] += 0.3 * torch.randn(K - 1, generator=g).to(dev)
    p0[1:, 5] += 0.3 * torch.randn(K - 1, generator=g).to(dev)
    # fitted-noise error (EstimateNoise is +-10 %)
    ae = a * (1 + 0.1 * float(torch.randn((), generator=g)))
    be = b * (1 + 0.1 * float(torch.randn((), generator=g)))
    z0 = rcd_seed(view, s, max(ae, 1e-9), max(be, 1e-10)) if SEED in ('rcd', 'avg') else bilinear_seed(view, bmask, s)
    if SEED == 'avg':                  # deployable: the fitted noise model, as on the device
        z0 = avg_seed(y, p0, clip, gain, z0, (block, dx, dy), s, max(ae, 1e-9), max(be, 1e-10))
    gmin = 1.0 if gain is None else float(gain.min())
    hot = (gt.max(0).values * gmin >= 0.98).float()[None, None]     # clipped in every frame (no information)
    gtm = 1 - F.max_pool2d(hot, 5, 1, 2)[0, 0]
    level = float(view.flatten()[::3].median().clamp_min(1e-5)) if WLEVEL == 'image' else None
    return dict(gain=gain, level=level, y=y, p0=p0, p=p, z0=z0, gt=gt, gtm=gtm, a=max(ae, 1e-9), b=max(be, 1e-10), cfa=(block, dx, dy),
                clip=clip, K=K)


# ------------------------------------------------------------------ metrics
def hf(x, sig=1.5):
    r = int(3 * sig + 0.5)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sig ** 2)); k = k / k.sum()
    xx = x[None]
    lo = F.conv2d(F.pad(xx, (r, r, 0, 0), mode='replicate'), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3)
    lo = F.conv2d(F.pad(lo, (0, 0, r, r), mode='replicate'), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)
    return (xx - lo)[0]


def geo_err(p, q, h, w):
    """Mean displacement error (LR px) of affines p vs q over the tile, non-reference frames."""
    yy, xx = torch.meshgrid(torch.arange(h, dtype=p.dtype), torch.arange(w, dtype=p.dtype), indexing='ij')
    u = torch.stack([xx.flatten() + .5, yy.flatten() + .5], 0).to(p.device)
    def mp(a):
        return torch.stack([a[:, 0, None] * u[0] + a[:, 1, None] * u[1] + a[:, 2, None],
                            a[:, 3, None] * u[0] + a[:, 4, None] * u[1] + a[:, 5, None]], 0)
    return float((mp(p[1:]) - mp(q[1:])).norm(dim=0).mean())


def metrics(x, gt, m=8, gtm=None):
    x, gt = x[:, m:-m, m:-m], gt[:, m:-m, m:-m]
    vm = torch.ones_like(gt[0]) if gtm is None else gtm[m:-m, m:-m]
    mse = float(((x - gt) ** 2 * vm).sum() / (3 * vm.sum()).clamp_min(1))
    scale = float(gt.mean().clamp_min(1e-4))
    hx, hg = hf(x), hf(gt)
    slope = float((hx * hg).sum() / (hg * hg).sum().clamp_min(1e-20))
    lum = gt.mean(0)
    flat = (hf(gt).abs().mean(0) < 0.01 * scale) & (lum < 0.3 * float(lum.max())) & (vm > 0)
    dark = float((((x - gt) ** 2).mean(0)[flat]).mean().sqrt()) / scale if flat.any() else float('nan')
    return dict(psnr_rel=-10 * math.log10(mse / scale ** 2 + 1e-20), hf_slope=slope, dark_flat_rel=dark)


# ------------------------------------------------------------------ train / eval
def evaluate(model, scenes, s, h, dev, n=24, seed=4242):
    """Same-exposure set (the old eval, comparable across runs); with --hdr also a bracket set ('hdr_*')."""
    global HDR_P
    keep = HDR_P
    try:
        HDR_P = 0.0
        out = _evaluate(model, scenes, s, h, dev, n, seed)
        if keep > 0:
            HDR_P = 1.0
            out.update({'hdr_' + k: v for k, v in _evaluate(model, scenes, s, h, dev, n, seed + 1).items()})
            HDR_P = 0.0
        if LOCAL_P > 0:   # local motion set (objects / wind / parallax layers in every burst): rejection
            out.update({'loc_' + k: v for k, v in _evaluate(model, scenes, s, h, dev, n, seed + 2, local=True).items()})
    finally:
        HDR_P = keep
    return out


def _evaluate(model, scenes, s, h, dev, n, seed, local=None):
    g = torch.Generator().manual_seed(seed)
    acc = {'prior': [], 'noprior': []}
    model.eval()
    with torch.no_grad():
        for i in range(n):
            bt = make_burst(scenes, s, h, g, dev, train=False, local=local)
            for name, up in (('prior', True), ('noprior', False)):
                x = model(bt['y'], bt['p0'], bt['z0'], s, bt['a'], bt['b'], bt['cfa'], bt['clip'], use_prior=up, level=bt['level'], gain=bt['gain'])
                acc[name].append(metrics(x, bt['gt'], gtm=bt['gtm']))
    model.train()
    out = {}
    for name, rows in acc.items():
        out[name] = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--s', type=int, default=2)
    ap.add_argument('--h', type=int, default=0, help='LR patch (default 128 at s=1... see below)')
    ap.add_argument('--schedule', default='ZZM|ZZMP|ZZP')
    ap.add_argument('--width', type=int, default=16)
    ap.add_argument('--levels', type=int, default=3)
    ap.add_argument('--widths', default='', help='per-level prior widths, e.g. 16,32,64 (default: --width everywhere)')
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--images', default=os.path.expanduser('~/RawLens-prior/data/zurich'))
    ap.add_argument('--val-images', type=int, default=16, help='last N images (sorted) held out')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cpu', help='cpu: 2.0 s/step vs mps 2.7 (M1, batch 4, 2026-12-15)')
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--seed', default='bilinear', choices=['bilinear', 'rcd', 'avg'], help='start image (rcd = Lite RcdRggb; avg = P1 multi-frame LS average + RCD fill)')
    ap.add_argument('--wlevel', default='tile', choices=['tile', 'image'], help='data-weight level (image = reference median, seam-free)')
    ap.add_argument('--censor', action='store_true', help='clipped samples = lower bound (active while yhat < 1)')
    ap.add_argument('--hdr', type=float, default=0.0, help='share of bracketed bursts (P2)')
    ap.add_argument('--unprocess', default='ours', choices=['ours', 'brooks'], help='P5: Brooks 2019 unprocessing + noise + 2022 motion')
    ap.add_argument('--lk-robust', type=float, default=0.0, help='token L: Cauchy IRLS k (noise sigmas), 0 = plain LS')
    ap.add_argument('--noise-lo', type=float, default=-3.8, help='log10 lowest shot gain a')
    ap.add_argument('--loss-norm', action='store_true', help='burst loss / its error without the prior (never-worse objective)')
    ap.add_argument('--level-lo', type=float, default=0.04, help='lowest scene median level (log-uniform up to 0.25)')
    ap.add_argument('--cdet-w', type=float, default=0.0, help='weight of the 1-2.5 px colour-detail L1 (R-G, B-G band-pass)')
    ap.add_argument('--tex-snr', action='store_true', help='texture loss only where truth detail beats the no-prior residual noise')
    ap.add_argument('--tex-w', type=float, default=0.0, help='weight of the one-sided local texture-energy loss (detail kept)')
    ap.add_argument('--hf-w', type=float, default=0.0, help='weight of the luma high-pass L1 (fine detail)')
    ap.add_argument('--batch', type=int, default=1, help='bursts per optimiser step (gradient accumulation)')
    ap.add_argument('--chroma-w', type=float, default=0.0, help='loss in luma/chroma space, chroma weight (0 = RGB L1)')
    ap.add_argument('--chroma-lo', type=float, default=0.0, help='extra weight of 4x4 low-pass chroma error (blotches)')
    ap.add_argument('--rej', type=int, default=0, help='P3b learned rejection channels (0 = Cauchy only)')
    ap.add_argument('--lowlock', type=int, default=0, help='prior change minus its B x B block-mean low-pass (0 off)')
    ap.add_argument('--wide-wb', type=float, default=0.0, help='share of bursts with wide / neutral WB (0.7..2.6 per R, B)')
    ap.add_argument('--local', type=float, default=0.0, help='share of bursts with local-motion layers (objects, wind, parallax)')
    ap.add_argument('--points', type=float, default=0.0, help='share of bursts with flickering point lights')
    ap.add_argument('--init', default='', help='checkpoint to start the weights from (fine-tune)')
    a = ap.parse_args()
    h = a.h or (128 if a.s == 2 else 192)
    if ',' in a.images or ':' in a.images or a.images.endswith('.txt'):   # several pools (Zurich + Open Images)
        train_sc, val_sc, nimg = pool_scenes(a.images, a.val_images, seed=1)
        paths = range(nimg)
    else:
        paths = sorted(glob.glob(os.path.join(a.images, '*.jpg')))
        if len(paths) < a.val_images + 8:
            sys.exit(f'need images in {a.images}')
        train_sc = Scenes(paths[:-a.val_images], seed=1)
        val_sc = Scenes(paths[-a.val_images:], cache=a.val_images, seed=2)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device(a.device)
    torch.manual_seed(2026)
    global SEED, WLEVEL, HDR_P, UNPROCESS, POINTS_P, LOCAL_P, WIDE_WB, NOISE_LO, LEVEL_LO
    SEED, WLEVEL, HDR_P, UNPROCESS, POINTS_P, LOCAL_P, WIDE_WB, NOISE_LO = a.seed, a.wlevel, a.hdr, a.unprocess, a.points, a.local, a.wide_wb, a.noise_lo
    LEVEL_LO = a.level_lo
    WID = [int(c) for c in a.widths.split(',')] if a.widths else None
    model = LiteV2(a.schedule, a.width, a.levels, censor=a.censor, lk_robust=a.lk_robust, lowlock=a.lowlock, rej=a.rej, widths=WID).to(dev)
    if a.init:
        st0 = torch.load(a.init, map_location=dev)['model']
        own = model.state_dict()
        keep = {k: v for k, v in st0.items() if k in own and own[k].shape == v.shape}
        # grow a narrower prior into a wider one (2026-12-20): old weights in the leading channels; a new channel's input
        # weights small random, weights reading it zero -> the same function at step 0, gradients flow into the new channels
        for k, v in st0.items():
            if k in own and k not in keep and v.dim() == own[k].dim() and all(x <= y for x, y in zip(v.shape, own[k].shape)):
                g = own[k].clone() * 0.1
                if 'weight' in k and v.dim() == 4:
                    tconv = '.up.' in k
                    ci_old = v.shape[0] if tconv else v.shape[1]
                    if tconv: g[ci_old:] = 0
                    else: g[:, ci_old:] = 0
                g[tuple(slice(0, n) for n in v.shape)] = v
                keep[k] = g
        model.load_state_dict(keep, strict=False)
        skipped = sorted(set(own) - set(keep))
        if skipped:
            print('init: kept defaults for', skipped, flush=True)   # e.g. schedule with another P / Z count
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.05)
    start = 0
    ck = os.path.join(a.out, 'last.pt')
    if a.resume and os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st['model']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
        start = st['step']
    meta = dict(protocol='lite', s=a.s, h=h, schedule=a.schedule, width=a.width, levels=a.levels, widths=a.widths,
                params=sum(p.numel() for p in model.prior.parameters()), lr=a.lr, steps=a.steps,
                images=len(paths), image_spec=a.images, val_images=a.val_images, seed=a.seed, wlevel=a.wlevel, censor=a.censor, hdr=a.hdr, unprocess=a.unprocess, points=a.points, local=a.local, lowlock=a.lowlock, rej=a.rej, chroma_w=a.chroma_w, chroma_lo=a.chroma_lo, wide_wb=a.wide_wb, noise_lo=a.noise_lo, level_lo=a.level_lo, loss_norm=a.loss_norm, batch=a.batch, lk_robust=a.lk_robust, init=a.init)
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    print(meta, flush=True)
    g = torch.Generator().manual_seed(1000 + start)
    t0 = time.time(); run = 0.0
    for step in range(start, a.steps):
        opt.zero_grad()
        loss_sum, bad = 0.0, False
        for _ in range(a.batch):
            bt = make_burst(train_sc, a.s, h, g, dev)
            x = model(bt['y'], bt['p0'], bt['z0'], a.s, bt['a'], bt['b'], bt['cfa'], bt['clip'], level=bt['level'], gain=bt['gain'])
            m = 8
            sc = bt['gt'].mean().clamp_min(1e-3)
            vm = bt['gtm'][m:-m, m:-m]
            nv = vm.sum().clamp_min(1) * 3
            d = (x - bt['gt'])[:, m:-m, m:-m] / sc
            gx = (x.diff(dim=-1) - bt['gt'].diff(dim=-1))[:, m:-m, m:-m + 1] / sc
            gy = (x.diff(dim=-2) - bt['gt'].diff(dim=-2))[:, m:-m + 1, m:-m] / sc
            if a.chroma_w > 0:   # plan §0.9 look target: luma / chroma space, colour errors weighted, + low-pass chroma (blotches)
                def opp(t):
                    return torch.stack([(t[0] + 2 * t[1] + t[2]) / 4, t[0] - t[1], t[2] - t[1]])
                do = opp(d)
                lo = F.avg_pool2d(do[1:][None], 4, 1, 2, count_include_pad=False)[0][:, :do.shape[1], :do.shape[2]]
                l1 = ((do[0].abs() + a.chroma_w * 0.5 * (do[1].abs() + do[2].abs())) * vm).sum() / (nv / 3)
                l1 = l1 + a.chroma_lo * ((lo.abs().sum(0)) * vm).sum() / (nv / 3)
                lb = (l1 / 3 + 0.1 * ((gx.abs() * vm).sum() + (gy.abs() * vm).sum()) / nv) / a.batch
            else:
                lb = ((d.abs() * vm).sum() / nv + 0.1 * ((gx.abs() * vm).sum() + (gy.abs() * vm).sum()) / nv) / a.batch
            if a.hf_w > 0:   # fine-detail term (2026-12-19, 1x panel detail -17 % vs Lite): L1 of the sigma-1 high-pass of luma
                hd = hf(x, 1.0) - hf(bt['gt'], 1.0)   # hf works on 3 planes
                dh = ((hd[0] + 2 * hd[1] + hd[2]) / 4)[m:-m, m:-m] / sc
                lb = lb + a.hf_w * (dh.abs() * vm).sum() / (nv / 3) / a.batch
            if a.cdet_w > 0:   # colour detail (2026-12-20: v2 keeps ~65 % of desktop LK-R's 1-2.5 px colour on trees / roofs,
                # IMG_20261110_161912_300): L1 of the band-pass (sigma 0.7 - 2.5) of R - G and B - G against the truth; two-sided, so
                # invented colour (zipper) costs as much as lost colour
                def cband(z):   # hf works on 3 planes: R - G, B - G, zeros; band = hf(2.5) - hf(0.7)
                    cc = torch.stack([z[0] - z[1], z[2] - z[1], torch.zeros_like(z[1])])
                    return (hf(cc, 2.5) - hf(cc, 0.7))[:2]
                dc = (cband(x) - cband(bt['gt']))[:, m:-m, m:-m] / sc
                lb = lb + a.cdet_w * (dc.abs() * vm).sum() / (nv / 3) / a.batch
            if a.tex_w > 0:   # texture kept (2026-12-20, user: trees / rocks smeared): one-sided, local high-pass energy of the luma below
                # the truth's (sigma-1 high-pass squared, 5 x 5 mean) costs; more energy than the truth is left to the L1 terms
                hx = hf(x, 1.0); hg = hf(bt['gt'], 1.0)
                ex = F.avg_pool2d((((hx[0] + 2 * hx[1] + hx[2]) / 4) ** 2)[None, None], 5, 1, 2)[0, 0]
                eg = F.avg_pool2d((((hg[0] + 2 * hg[1] + hg[2]) / 4) ** 2)[None, None], 5, 1, 2)[0, 0]
                lost = (eg.sqrt() - (ex + 1e-12).sqrt()).clamp_min(0)
                if a.tex_snr:   # 2026-12-20 (final2d invented texture at night / weak, -0.6 dB scenes): count texture only where the
                    # truth's high-pass energy beats the merge's own residual noise there, measured from the same solve without the prior
                    with torch.no_grad():
                        xn = model(bt['y'], bt['p0'], bt['z0'], a.s, bt['a'], bt['b'], bt['cfa'], bt['clip'], level=bt['level'],
                                   gain=bt['gain'], use_prior=False)
                        hn = hf(xn - bt['gt'], 1.0)
                        en = F.avg_pool2d((((hn[0] + 2 * hn[1] + hn[2]) / 4) ** 2)[None, None], 5, 1, 2)[0, 0]
                        lost = lost * (eg / (eg + en + 1e-12))
                lost = lost[m:-m, m:-m] / sc
                lb = lb + a.tex_w * (lost * vm).sum() / (nv / 3) / a.batch
            if a.loss_norm:
                # each burst relative to the same solve without the prior: clean bursts (tiny absolute error) count as much
                # as noisy ones, so a prior that edits an already clean merge is penalised (weak_902, 2026-12-16)
                with torch.no_grad():
                    xn = xn if (a.tex_w > 0 and a.tex_snr) else model(bt['y'], bt['p0'], bt['z0'], a.s, bt['a'], bt['b'], bt['cfa'], bt['clip'], level=bt['level'],
                               gain=bt['gain'], use_prior=False)
                    e0 = ((((xn - bt['gt'])[:, m:-m, m:-m] / sc).abs() * vm).sum() / nv)
                lb = lb * 0.1 / (e0 + 2e-3)
            if not torch.isfinite(lb):
                bad = True; break
            lb.backward(); loss_sum += float(lb)
        loss = torch.tensor(loss_sum)
        if bad:
            print('nonfinite loss, skipped', flush=True); opt.zero_grad(); continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.98 * run + 0.02 * float(loss) if step > start else float(loss)
        if (step + 1) % 50 == 0:
            print(f'step {step + 1} loss {run:.4f} {(time.time() - t0) / (step + 1 - start):.2f} s/step', flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), step=step + 1), ck)
            ev = evaluate(model, val_sc, a.s, h, dev)
            sch = {'mu': model.log_mu.exp().tolist(), 'eta': model.log_eta.exp().tolist(),
                   'alpha': torch.sigmoid(model.logit_alpha).tolist(), 'gamma': model.log_gamma.exp().tolist()}
            print(json.dumps({'step': step + 1, 'eval': ev, 'schedule': sch}), flush=True)
            with open(os.path.join(a.out, 'eval.jsonl'), 'a') as f:
                f.write(json.dumps({'step': step + 1, 'eval': ev, 'schedule': sch}) + '\n')


if __name__ == '__main__':
    main()
