# SPDX-License-Identifier: Apache-2.0
"""Kernel + polynomial deblur network for MFSRv2 (plan M3, M3b; research/polykernels-study.md). See train/README.md."""
import argparse
import hashlib
import json
import math
import os
import queue
import re
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from gen import honest                                                      # noqa: E402
from mfsrv2 import align, coords, kernel, merge, metrics, noise, pipeline, robust, single    # noqa: E402

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
RAW_EXT = (".dng",)
KINDS = ("fixed", "deblur", "kernel", "both")
STEPS = {"fixed": 3000, "deblur": 12000, "kernel": 12000, "both": 20000}
BATCH, FRAMES, SIZE = 6, 8, 64
V3, CHROMA_SCALE, LAM_MAX = False, 1.0, 2.0                               # --v3 (2026-12-19): the current merge (D73, D77, D78), sharpening-only luma deblur
CARRIER_LOSS, HARM_LOSS = 0.0, 0.0                                        # --v4 (2026-12-22): Bayer-pitch patterns in the error; places worse than the analytic merge
WHITE, OVER_DETAIL, LENS_COLOUR = False, False, 0.0                        # --v6 (2026-12-23): sharpening in the white-balanced colour; too much detail costs too; extra red / blue lens blur (sigma, raw px)
TRUE_DETAIL, LENS = 0.0, 0.0                                              # --v5 (2026-12-23): weight of the noise-blind detail loss; largest lens blur (sigma, raw px)
CHARTS, DETAIL_LOSS, NOISE_ERROR = 0.0, 0.0, 0.0                           # set by --v2: chart share, anti-smoothing weight, log-std of noise misestimate                                              # training: bursts, frames, raw px


# ------------------------------------------------------------------------------------------------ differentiable merge

def gat(J, a, b):
    """Variance-stabilised J minus its value at 0. a, b broadcast against J."""
    c = 0.375 * a * a + b
    return (2.0 / a) * (torch.sqrt((a * J + c).clamp_min(0)) - torch.sqrt(c))


def quad_mean(Z):
    return 0.25 * (Z[..., 0::2, 0::2] + Z[..., 0::2, 1::2] + Z[..., 1::2, 0::2] + Z[..., 1::2, 1::2])


def _box(v, k, pad):
    s = v.shape
    return (F.avg_pool2d(F.pad(v.reshape(-1, 1, *s[-2:]), (pad,) * 4), k, 1) * k * k).reshape(*s[:-2], s[-2] + 2 * pad - k + 1, s[-1] + 2 * pad - k + 1)


def analytic(G, p):
    """Context kernels (D56) of quad greys G (..., h, w). p: dict of tensors broadcastable to G. Returns Omega (..., 3, h, w) and features."""
    a, b, c, d = G[..., :-1, :-1], G[..., :-1, 1:], G[..., 1:, :-1], G[..., 1:, 1:]
    jx, jy = 0.25 * (b - a + d - c), 0.25 * (c - a + d - b)
    one = torch.ones_like(jx)
    n, wn = _box(one, 2, 1), _box(one, 4, 2)
    t = [_box(v, 2, 1) * 4.0 / n for v in (jx * jx, jx * jy, jy * jy)]
    w = [_box(v, 4, 2) for v in (jx * jx, jx * jy, jy * jy)]
    rad = lambda q: torch.sqrt((q[0] - q[2]) ** 2 + 4.0 * q[1] ** 2 + 1e-20)
    tr, r = t[0] + t[2], rad(t)
    A = 1.0 + torch.sqrt((r / tr.clamp_min(1e-12)).clamp(0, 1))
    D = (1.0 - torch.sqrt(0.5 * (tr + r)) / p["D_tr"] + p["D_th"]).clamp(0, 1)
    coh = rad(w) / (w[0] + w[2]).clamp_min(1e-12)
    ex = (w[0] + w[2]) * 8.0 / wn - 1.0
    u = ((coh - kernel.STRAIGHT[0]) / (kernel.STRAIGHT[1] - kernel.STRAIGHT[0])).clamp(0, 1)
    v = (ex / kernel.TEXTURE).clamp(0, 1)
    stretch = kernel.STRETCH_MIN + (4.0 - kernel.STRETCH_MIN) * u
    den = (p["k_denoise"] * (kernel.DENOISE_FLAT + (kernel.DENOISE_TEXTURE - kernel.DENOISE_FLAT) * v)).clamp_min(1.0)
    e = A > kernel.A_EDGE
    f1, f2 = torch.where(e, torch.full_like(A, 0.5), torch.ones_like(A)), torch.where(e, stretch, torch.ones_like(A))
    k1, k2 = p["k_detail"] * ((1 - D) * f1 + D * den), p["k_detail"] * ((1 - D) * f2 + D * den)
    m, h = 0.5 * (k1 * k1 + k2 * k2), 0.5 * (k1 * k1 - k2 * k2)
    c2, s2 = (t[0] - t[2]) / r, 2.0 * t[1] / r
    return torch.stack([m + h * c2, h * s2, m - h * c2], -3), torch.stack([torch.log(k1 * k2), torch.log(k2 / k1), coh, torch.log1p(ex.clamp_min(0))], -3)


def _fetch(img, x, y, mode="bilinear"):
    """img (N, C, h, w) at pixel coordinates x, y (N, H, W), clamped."""
    h, w = img.shape[-2:]
    g = torch.stack([2.0 * x / (w - 1) - 1.0, 2.0 * y / (h - 1) - 1.0], -1)
    return F.grid_sample(img, g, mode=mode, padding_mode="border", align_corners=True)


def out_coords(H, W, s, dev):
    y, x = (torch.arange(n * s, device=dev, dtype=torch.float32) for n in (H, W))
    return torch.meshgrid((y + 0.5) / s - 0.5, (x + 0.5) / s - 0.5, indexing="ij")


def gather_burst(J, Om, flow, r, M, s):
    """Merge. J (B, N, H, W), frame 0 = reference, already divided by gain; Om (B, N, 3, h, w); flow (B, N, 2, H, W) raw px, 0 for the reference;
    r (B, N, H, W), 1 for the reference; M (B, 3, h, w) or None: bounded change of the kernels. Returns (B, 3, H s, W s)."""
    B, N, H, W = J.shape
    up = lambda v: v.repeat_interleave(s, -2).repeat_interleave(s, -1)
    y, x = out_coords(H, W, s, J.device)
    num, den = J.new_zeros(B, 3, H * s, W * s), J.new_zeros(B, 3, H * s, W * s)
    if M is not None:
        m = _fetch(M, ((x - 0.5) / 2).expand(B, -1, -1), ((y - 0.5) / 2).expand(B, -1, -1))
        m11, m21, m22 = torch.exp(m[:, 0]), m[:, 1], torch.exp(m[:, 2])
    for n in range(N):
        v = up(flow[:, n])
        xn, yn, w0 = x + v[:, 0], y + v[:, 1], up(r[:, n])
        o = _fetch(Om[:, n], (xn - 0.5) / 2, (yn - 0.5) / 2)
        xx, xy, yy = o[:, 0], o[:, 1], o[:, 2]
        if M is not None:                                                   # M Omega M^T, M = [[m11, 0], [m21, m22]]
            xx, xy, yy = m11 * m11 * xx, m11 * (m21 * xx + m22 * xy), m21 * m21 * xx + 2 * m21 * m22 * xy + m22 * m22 * yy
        det = (xx * yy - xy * xy).clamp_min(1e-9)
        cx, cy = torch.floor(xn + 0.5), torch.floor(yn + 0.5)
        flat = J[:, n].reshape(B, -1)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ix, iy = cx + dx, cy + dy
                ok = (ix >= 0) & (iy >= 0) & (ix < W) & (iy < H)
                ex, ey = ix - xn, iy - yn
                q = 0.5 * (yy * ex * ex - 2 * xy * ex * ey + xx * ey * ey) / det
                jx, jy = ix.clamp(0, W - 1).long(), iy.clamp(0, H - 1).long()
                c = (jx & 1) + (jy & 1)
                if CHROMA_SCALE != 1.0:                                     # D77: red / blue exponent x CHROMA_SCALE (fm_window.glsl)
                    q = q * torch.where(c == 1, 1.0, CHROMA_SCALE)
                w = w0 * ok * torch.exp(-q.clamp_max(60.0))
                val = w * flat.gather(1, (jy * W + jx).reshape(B, -1)).reshape(w.shape)
                sel = torch.stack([c == 0, c == 1, c == 2], 1)
                num, den = num + sel * val[:, None], den + sel * w[:, None]
    return num / den.clamp_min(1e-30)


def reblur(v, sigma, coef):
    """PKN 4.2: (1 - b - c - d) v + b B v + c B^2 v + d B^3 v. coef (B, 3, H, W)."""
    t = torch.arange(-3, 4, device=v.device, dtype=v.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    C = v.shape[1]
    blur = lambda z: F.conv2d(F.conv2d(F.pad(z, (3, 3, 3, 3), mode="replicate"), k.view(1, 1, 1, 7).expand(C, 1, 1, 7), groups=C),
                              k.view(1, 1, 7, 1).expand(C, 1, 7, 1), groups=C)
    out, z = v, v
    for i in range(3):
        z = blur(z)
        out = out + coef[:, i:i + 1] * (z - v)
    return out


def _gauss(z, sigma):
    t = torch.arange(-3, 4, device=z.device, dtype=z.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    C = z.shape[1]
    return F.conv2d(F.conv2d(F.pad(z, (3, 3, 3, 3), mode="replicate"), k.view(1, 1, 1, 7).expand(C, 1, 1, 7), groups=C), k.view(1, 1, 7, 1).expand(C, 1, 7, 1), groups=C)


def sharpen(v, sigma, lam, sd, white=None):
    """v3 deblur (Polyblur / PKN 4.2 family): Y' = Y + sum_k lam_k (I - B)^k Y, lam >= 0, so the response is >= 1 at every frequency (it can only
    sharpen, never smear). Brightness only, Y = (R + 2 G + B) / 4, added to all three channels (colour noise not raised); Y' kept inside the 3x3
    range of Y +- sd (one noise std of Y): no halos. lam (B, 3, H, W), sd (B, 1, H, W).
    white (B, 3, 1, 1): camera colour of a neutral surface (1 / white balance); the change is added in that colour (D121), so a neutral edge stays
    neutral. The same raw amount in all channels gave red, with its weak raw signal, about twice the sharpening of green."""
    Y = 0.25 * (v[:, 0:1] + 2 * v[:, 1:2] + v[:, 2:3])
    out, D = Y, Y
    for k in range(3):
        D = D - _gauss(D, sigma)
        out = out + lam[:, k:k + 1] * D
    lo, hi = -F.max_pool2d(F.pad(-Y, (1, 1, 1, 1), mode="replicate"), 3, 1), F.max_pool2d(F.pad(Y, (1, 1, 1, 1), mode="replicate"), 3, 1)
    out = torch.minimum(torch.maximum(out, lo - sd), hi + sd)
    d = out - Y
    return v + (d if white is None else d * white / (0.25 * (white[:, 0:1] + 2 * white[:, 1:2] + white[:, 2:3])))


class Net(nn.Module):
    """Half-resolution input, < 20k parameters: kernel change (3) and polynomial coefficients (3). Starts as the analytic law, no deblurring."""
    IN, CH = 7, 18

    def __init__(self, kind, s):
        super().__init__()
        self.kind, self.s = kind, s
        c = self.CH
        self.sigma = nn.Parameter(torch.tensor(math.log(0.35 * s + 0.1)))
        self.base, self.slope = nn.Parameter(torch.full((3,), -3.0) if V3 else torch.zeros(3)), nn.Parameter(torch.zeros(3))     # polynomial for the whole image: linear in its log SNR
        self.inp, self.down = nn.Conv2d(self.IN, c, 3, padding=1), nn.Conv2d(c, c, 3, stride=2, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(c, c, 3, padding=1) for _ in range(4)])
        if V3:                                                              # GPU single pass: the trunk sees the reference only (kernel change
            self.inp = nn.Conv2d(self.IN - 1, c, 3, padding=1)              # before the frames are merged); frames merged (Rc) enter the
            self.mid, self.out = nn.Conv2d(2 * c, c, 1), nn.Conv2d(c, 3, 1)  # deblur head only, which runs after the merge
            self.head = nn.Conv2d(c + 1, 3, 1)
            nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)
        else:
            self.mid, self.out = nn.Conv2d(2 * c, c, 1), nn.Conv2d(c, 6, 1)
        nn.init.zeros_(self.out.weight), nn.init.zeros_(self.out.bias)

    def forward(self, f):
        if self.kind == "fixed":
            z = f.new_zeros(f.shape[0], 6, *f.shape[-2:])
        else:
            a = F.relu(self.inp(f[:, :-1] if V3 else f))
            h = F.relu(self.down(a))
            for i in (0, 2):
                h = h + self.body[i + 1](F.relu(self.body[i](h)))
            h = F.interpolate(h, size=a.shape[-2:], mode="nearest")
            m = F.relu(self.mid(torch.cat([a, h], 1)))
            z = torch.cat([self.out(m), self.head(torch.cat([m, f[:, -1:]], 1))], 1) if V3 else self.out(m)
        M = torch.cat([math.log(2.5) * torch.tanh(z[:, :1]), torch.tanh(z[:, 1:2]), math.log(2.5) * torch.tanh(z[:, 2:3])], 1) if self.kind in ("kernel", "both") else None
        g = self.base.view(1, 3, 1, 1) + self.slope.view(1, 3, 1, 1) * (f[:, 1:2].mean((2, 3), keepdim=True) - 1.0) + z[:, 3:]
        coef = None if self.kind == "kernel" else (LAM_MAX * torch.sigmoid(g) if V3 else 4.0 * torch.tanh(g / 4.0))
        return M, coef


def features(G0, level, a, b, feat, Rc):
    """G0: stabilised quad grey of the reference (B, h, w); level: its linear mean; feat from analytic(); Rc: accepted frames per quad."""
    mean = F.avg_pool2d(G0[:, None], 7, 1, 3, count_include_pad=False)
    snr = torch.log(level.clamp_min(1e-4) / torch.sqrt(a * level.clamp_min(0) + b))[:, None]
    return torch.cat([((G0[:, None] - mean) / 4).clamp(-4, 4), snr / 3, feat * feat.new_tensor([0.5, 0.5, 1.0, 0.3]).view(1, 4, 1, 1), Rc[:, None].clamp_max(FRAMES - 1.0) / 8], 1)


def reconstruct(net, J, flow, r, a, b, p, s, share=None, fallback=None, white=None):
    """Whole learned merge. a, b (B, 1, 1). Returns (B, 3, H s, W s)."""
    ch = lambda v: v[..., None] if v.dim() == 3 else v
    G = quad_mean(gat(J, a[:, None], b[:, None]))
    Om, feat = analytic(G, {k: v.view(-1, 1, 1, 1) for k, v in p.items()})
    Rc = F.avg_pool2d(r[:, 1:].sum(1, keepdim=True), 2)[:, 0]
    M = coef = None
    if net is not None:
        e = torch.exp(NOISE_ERROR * torch.randn_like(a)) if net.training and NOISE_ERROR else 1.0
        if net.training and OVER_DETAIL:                                    # --v6: fine text everywhere makes the fit read up to ~6 x too much noise
            e = e * torch.where(torch.rand_like(a) < 0.15, 1.0 + 5.0 * torch.rand_like(a), torch.ones_like(a))
        M, coef = net(features(G[:, 0], quad_mean(J[:, 0]), a * e, b * e, feat[:, 0], Rc))
    out = gather_burst(J, Om, flow, r, M, s)
    if fallback is not None:
        out = fallback + share * (out - fallback)
    if coef is not None:
        y, x = out_coords(J.shape[-2], J.shape[-1], s, J.device)
        c = _fetch(coef, ((x - 0.5) / 2).expand(J.shape[0], -1, -1), ((y - 0.5) / 2).expand(J.shape[0], -1, -1))
        c = c if share is None else c * share
        if V3:
            Y = 0.25 * (out[:, 0:1] + 2 * out[:, 1:2] + out[:, 2:3])
            fm = 1.0 + r[:, 1:].sum(1, keepdim=True)
            fm = fm.repeat_interleave(s, -2).repeat_interleave(s, -1) if s > 1 else fm
            sd = torch.sqrt((0.375 * (a[:, None] * Y.clamp_min(0) + b[:, None])).clamp_min(1e-12) / fm)
            out = sharpen(out, torch.exp(net.sigma), c, sd, white if WHITE else None)
        else:
            out = reblur(out, torch.exp(net.sigma), c)
    return out


# ------------------------------------------------------------------------------------------------ synthetic bursts on the GPU

def lens_blur(hr, sigma):
    """Gaussian lens softness, one sigma (HR px) per image. Web photos shrunk K times are sharper than any lens: without this the network learns to
    restore detail that a real sensor never received."""
    R = int(math.ceil(3 * float(np.max(sigma)))) or 1
    t = torch.arange(-R, R + 1, device=hr.device, dtype=hr.dtype)
    k = torch.exp(-0.5 * (t[None] / torch.as_tensor(np.maximum(sigma, 0.05).reshape(-1), device=hr.device, dtype=hr.dtype)[:, None]) ** 2)
    k = k / k.sum(1, keepdim=True)
    if k.shape[0] == hr.shape[0]:
        k = k.repeat_interleave(3, 0)
    v, n = hr.reshape(1, -1, *hr.shape[-2:]), 3 * hr.shape[0]
    v = F.conv2d(F.pad(v, (R, R, R, R), mode="replicate"), k.view(n, 1, 1, -1), groups=n)
    return F.conv2d(v, k.view(n, 1, -1, 1), groups=n).view_as(hr)


def simulate(hr, K, rng, models, s, size=SIZE, frames=FRAMES):
    """hr (B, 3, P, P) linear, K HR pixels per raw pixel. Returns the inputs of reconstruct() and the truth."""
    B, dev = hr.shape[0], hr.device
    if LENS:
        lens = rng.uniform(0, LENS, B)
        if LENS_COLOUR:                                                     # real lenses focus red and blue a little worse than green
            lens = np.sqrt(lens[:, None] ** 2 + np.stack([rng.uniform(0, LENS_COLOUR, B), np.zeros(B), rng.uniform(0, LENS_COLOUR, B)], 1) ** 2)
        hr = lens_blur(hr, K * lens)                     # the truth is what the lens delivered, softness included
    T = lambda v: torch.as_tensor(np.asarray(v, dtype=np.float32), device=dev)
    c = (size - 1) / 2
    tr = np.stack([honest.trajectory(frames, rng, sigma_px=rng.uniform(0.6, 1.6), roll_deg=rng.uniform(0, 0.3)) for _ in range(B)]).clip(-5, 5)
    moving = rng.random(B) < 0.5
    vel = np.where(moving[:, None], rng.normal(0, 0.6, (B, 2)), 0.0)
    centre, radius = rng.uniform(0.2 * size, 0.8 * size, (B, 2)), np.where(moving, rng.uniform(8, 28, B), -1.0)
    other = torch.roll(hr, 1, 0).flip(-1)
    P, off = hr.shape[-1], hr.shape[-1] / 2

    def scene(px, py, k):                                                   # scene coordinates (raw px, reference frame) -> colour
        q = lambda img, x, y: _fetch(img, (x - c) * K + off - 0.5, (y - c) * K + off - 0.5)
        dx, dy = T(vel[:, 0] * k).view(B, 1, 1), T(vel[:, 1] * k).view(B, 1, 1)
        inside = (px - dx - T(centre[:, 0]).view(B, 1, 1)) ** 2 + (py - dy - T(centre[:, 1]).view(B, 1, 1)) ** 2 < T(np.sign(radius) * radius ** 2).view(B, 1, 1)
        return torch.where(inside[:, None], q(other, px - dx, py - dy), q(hr, px, py))

    def grid(n, scale, S):                                                  # S x S points per output pixel
        g = (torch.arange(n * S, device=dev, dtype=torch.float32) + 0.5) / (S * scale) - 0.5
        return torch.meshgrid(g, g, indexing="ij")

    cast = T(np.stack([rng.uniform(0.35, 0.8, B), np.ones(B), rng.uniform(0.35, 0.85, B)], 1)).view(B, 3, 1, 1)
    expo = T(np.exp(rng.uniform(math.log(0.15), math.log(1.15), B))).view(B, 1, 1, 1)
    ab = np.array([models[i] for i in rng.integers(0, len(models), B)]) * np.exp(rng.uniform(-0.7, 0.7, (B, 1)))
    a, b = T(ab[:, 0]).view(B, 1, 1), T(np.maximum(ab[:, 1], 1e-7)).view(B, 1, 1)
    gy, gx = grid(size, 1, 4)
    yy, xx = torch.meshgrid(torch.arange(size, device=dev), torch.arange(size, device=dev), indexing="ij")
    site = ((yy & 1) + (xx & 1))[None, None].expand(B, 1, -1, -1)
    J, flow = [], []
    ry, rx = yy.float()[None].expand(B, -1, -1), xx.float()[None].expand(B, -1, -1)
    on = (rx - T(centre[:, 0]).view(B, 1, 1)) ** 2 + (ry - T(centre[:, 1]).view(B, 1, 1)) ** 2 < T(np.sign(radius) * radius ** 2).view(B, 1, 1)
    for k in range(frames):
        tx, ty, th = (T(tr[:, k, i]).view(B, 1, 1) for i in range(3))
        ux, uy = gx[None] - c - tx, gy[None] - c - ty                        # inverse of p -> R(p - c) + c + t
        rgb = F.avg_pool2d(scene(torch.cos(th) * ux + torch.sin(th) * uy + c, -torch.sin(th) * ux + torch.cos(th) * uy + c, k), 4)
        sig = (rgb * cast * expo).gather(1, site)[:, 0]
        J.append((sig + torch.sqrt((a * sig + b).clamp_min(0)) * torch.randn_like(sig)).clamp_max(1.0))
        ox, oy = rx + on * T(vel[:, 0] * k).view(B, 1, 1), ry + on * T(vel[:, 1] * k).view(B, 1, 1)
        flow.append(torch.stack([torch.cos(th) * (ox - c) - torch.sin(th) * (oy - c) + c + tx - rx, torch.sin(th) * (ox - c) + torch.cos(th) * (oy - c) + c + ty - ry], 1))
    J, flow = torch.stack(J, 1), torch.stack(flow, 1)
    J = torch.round(J * 959.0) / 959.0
    S = 4 if s == 1 else 2
    gy, gx = grid(size * s, s, S)
    gt = F.avg_pool2d(scene(gx[None].expand(B, -1, -1), gy[None].expand(B, -1, -1), 0), S) * cast * expo
    # estimated motion: constant per 4 px block, wrong by a little everywhere and by a lot in a few tiles
    est = flow[..., 2::4, 2::4].clone()
    n4, n16 = est.shape[-1], (size + 15) // 16
    tile = torch.randn(B, frames, 2, n16, n16, device=dev) * T(rng.uniform(0.02, 0.16, B)).view(B, 1, 1, 1, 1)
    tile = tile + (torch.rand(B, frames, 1, n16, n16, device=dev) < 0.04) * torch.randn(B, frames, 2, n16, n16, device=dev) * 1.0
    est = est + tile.repeat_interleave(4, -1).repeat_interleave(4, -2)[..., :n4, :n4] + 0.03 * torch.randn_like(est)
    est[:, 0] = 0
    r = rejection(J, est, a, b)
    est = est.repeat_interleave(4, -1).repeat_interleave(4, -2)
    snr = J[:, 0].mean((-1, -2)) / torch.sqrt(a[:, 0, 0] * J[:, 0].mean((-1, -2)).clamp_min(0) + b[:, 0, 0])
    return dict(J=J, flow=est, r=r, a=a, b=b, p=schedule(snr * math.sqrt(frames) if V3 else snr), white=cast), gt, (cast * expo)


def schedule(snr):
    u = (snr.clamp(6, 30) - 6) / 24
    p = {k: lo + (hi - lo) * u for k, (lo, hi) in noise.SCHEDULE_IPOL.items()}
    if V3:                                                                  # D78: as pipeline.mfsrv2 (thin_kernels)
        p["k_detail"], p["k_denoise"] = p["k_detail"] * pipeline.THIN[0], p["k_denoise"] * pipeline.THIN[1]
    return p


def rejection(J, f4, a, b):
    """Short form of robust.robustness (bilinear warp, analytic noise terms) on the quad grid; enough to teach the network rejected areas."""
    B, N, H, W = J.shape
    g = torch.stack([J[..., 0::2, 0::2], 0.5 * (J[..., 0::2, 1::2] + J[..., 1::2, 0::2]), J[..., 1::2, 1::2]], 2)
    box = lambda v: F.avg_pool2d(F.pad(v.flatten(0, 1), (1, 1, 1, 1), mode="replicate"), 3, 1).view_as(v)
    mu = box(g)
    var = (box(g * g) - mu * mu).clamp_min(0)
    h, w = H // 2, W // 2
    y, x = torch.meshgrid(torch.arange(h, device=J.device).float(), torch.arange(w, device=J.device).float(), indexing="ij")
    v = f4.repeat_interleave(2, -1).repeat_interleave(2, -2) / 2
    x, y = (x + v[:, :, 0]).flatten(0, 1), (y + v[:, :, 1]).flatten(0, 1)
    mn, vn = (_fetch(t.flatten(0, 1), x, y).view(B, N, 3, h, w) for t in (mu, var))
    nv = (a.view(B, 1, 1, 1, 1) * mu[:, :1].clamp_min(0) + b.view(B, 1, 1, 1, 1)) * J.new_tensor([1, 0.5, 1]).view(1, 1, 3, 1, 1)
    d2 = (mu[:, :1] - mn) ** 2
    d2 = d2 * (d2 / (d2 + 0.14 * nv)) ** 2
    q = d2.sum(2) / torch.maximum(torch.minimum(var[:, :1], vn), nv).sum(2)
    t = f4[..., ::4, ::4]
    pad = F.pad(t.flatten(0, 1), (1, 1, 1, 1), mode="replicate")
    span = torch.linalg.vector_norm(F.max_pool2d(pad, 3, 1) + F.max_pool2d(-pad, 3, 1), dim=1).view(B, N, *t.shape[-2:]).repeat_interleave(8, -1).repeat_interleave(8, -2)[..., :h, :w]
    R = (torch.where(span > 0.8, 2.0, 12.0) * torch.exp(-q) - 0.12).clamp(0, 1)
    r = -F.max_pool2d(F.pad(-R, (1, 1, 1, 1), mode="replicate"), 3, 1)
    r[:, 0] = 1
    return r.repeat_interleave(2, -1).repeat_interleave(2, -2)


# ------------------------------------------------------------------------------------------------ work folder, data

class Work:
    def __init__(self, a):
        self.dir = os.path.expanduser(a.work)
        self.a = a
        os.makedirs(self.dir, exist_ok=True)

    def path(self, *p):
        return os.path.join(self.dir, *p)

    def load(self, name, default=None):
        return json.load(open(self.path(name))) if os.path.exists(self.path(name)) else default

    def save(self, name, obj):
        with open(self.path(name + ".tmp"), "w") as fh:
            json.dump(obj, fh, indent=1)
        os.replace(self.path(name + ".tmp"), self.path(name))

    def log(self, *m):
        t = time.strftime("%m-%d %H:%M ") + " ".join(str(x) for x in m)
        print(t, flush=True)
        with open(self.path("log.txt"), "a") as fh:
            fh.write(t + "\n")


def idle_seconds():
    try:
        out = subprocess.run(["ioreg", "-r", "-d", "1", "-c", "IOHIDSystem"], capture_output=True, text=True, timeout=5).stdout
        return int(out.split('"HIDIdleTime" = ')[1].split()[0]) / 1e9
    except Exception:
        return 1e9


def burst_dirs(roots, skip=()):
    out = {}
    for root in roots:
        for d, _, fs in os.walk(os.path.expanduser(root)):
            groups = {}                                                     # frames share a name up to the digits; results lie beside them
            for f in sorted(fs):
                if f.lower().endswith(RAW_EXT):
                    groups.setdefault(re.sub(r"\d+", "#", f), []).append(f)
            fs = max(groups.values(), key=len, default=[])
            if len(fs) >= 4 and os.path.basename(d) not in skip:
                out[os.path.basename(d)] = [os.path.join(d, f) for f in fs]
    return out


def read_burst(files, n, size, at=(0.5, 0.5)):
    """Central (or relative position `at`) crop of n frames, RGGB, normalised; None if the files are no usable Bayer burst."""
    from mfsrv2 import cfa, rawio
    J, masks = [], []
    for f in files[:n]:
        fr = rawio.read_raw(f)
        if fr.raw.ndim != 2 or (J and fr.raw.shape != shape):
            return None
        shape = fr.raw.shape
        im, _ = cfa.to_rggb(fr.raw, fr.pattern)
        y, x = (int(q * (m - size)) // 2 * 2 for q, m in zip(at, im.shape))
        im = im[y:y + size, x:x + size].astype(np.float64)
        bl, wh = float(np.mean(fr.black)), float(fr.white)
        J.append((im - bl) / (wh - bl)), masks.append((im > 0) & (im < wh))
    return (J, masks, noise.quantisation_floor(wh, bl)) if len(J) >= 4 else None


def stage_noise(w):
    """Noise (a, b) of every real burst by our own fit; these are the levels the training bursts get."""
    got = w.load("noise.json", {})
    for name, files in burst_dirs(w.a.bursts, w.a.skip).items():
        if name in got:
            continue
        try:
            z = read_burst(files, 6, 1024)
            m = pipeline.estimate_noise(*z) if z else None
            got[name] = [float(v) for v in m.mosaic()] if m else None
        except Exception as e:
            got[name] = None
            w.log("noise:", name, "skipped:", type(e).__name__, str(e)[:80])
        w.save("noise.json", got)
    ok = {k: v for k, v in got.items() if v and v[0] > 1e-7}
    if len(ok) < 3:
        raise SystemExit("too few usable bursts for the noise levels")
    w.log(f"noise: {len(ok)} bursts, a {min(v[0] for v in ok.values()):.1e} .. {max(v[0] for v in ok.values()):.1e}")


def stage_stills(w):
    """Index of sharp stills; photos over 2000 px are cut into tiles. Evaluation images never enter training."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    ban = {os.path.splitext(f)[0] for f in (w.a.exclude or [])}
    idx, big = [], w.path("tiles")
    os.makedirs(big, exist_ok=True)
    for root in w.a.stills:
        root = os.path.expanduser(root)
        src = os.path.basename(root.rstrip("/"))
        for f in sorted(os.listdir(root)):
            stem, ext = os.path.splitext(f)
            if ext.lower() not in (".jpg", ".jpeg", ".png") or stem in ban:
                continue
            try:
                im = Image.open(os.path.join(root, f)).convert("RGB")
                parts = [(os.path.join(root, f), im)]
                if max(im.size) > 2000:
                    parts = []
                    for y in range(0, im.size[1] - 639, max((im.size[1] - 640) // 2, 1)):
                        for x in range(0, im.size[0] - 639, max((im.size[0] - 640) // 3, 1)):
                            p = os.path.join(big, f"{src}_{stem}_{y}_{x}.jpg")
                            t = im.crop((x, y, x + 640, y + 640))
                            if not os.path.exists(p):
                                t.save(p, quality=97)
                            parts.append((p, t))
                for p, t in parts:
                    if min(t.size) >= 400:
                        g = np.asarray(t.convert("L"), dtype=np.float32)
                        lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
                        idx.append([p, src, round(float(np.sqrt(np.mean(lap ** 2))), 2)])
            except Exception as e:
                w.log("stills:", f, type(e).__name__)
    cut = {s: np.quantile([i[2] for i in idx if i[1] == s], 0.25) for s in {i[1] for i in idx}}
    keep = [i for i in idx if i[2] > cut[i[1]]]
    held = [i for i in keep if int(hashlib.sha1(os.path.basename(i[0]).split("_")[-3 if "/tiles/" in i[0] else 0].encode()).hexdigest(), 16) % 50 == 0]
    train = [i for i in keep if i not in held]
    w.save("stills.json", {"train": train, "held": held})
    w.save("manifest.json", {"sources": {s: sum(i[1] == s for i in train) for s in cut}, "images": sorted(os.path.basename(i[0]) for i in train)})
    w.log("stills:", {s: sum(i[1] == s for i in train) for s in cut}, "held out", len(held))


class Loader:
    """Threads that decode random patches. Every image source is drawn with the given share."""

    def __init__(self, items, seed, threads=2):
        self.by = {}
        for p, s, _ in items:
            self.by.setdefault(s, []).append(p)
        self.q, self.stop = queue.Queue(6), False
        for t in range(threads):
            threading.Thread(target=self._run, args=(np.random.default_rng([seed, t]),), daemon=True).start()

    def _run(self, rng):
        from PIL import Image
        names = sorted(self.by)
        share = np.array([0.8 if len(self.by[n]) > 3000 else 0.2 for n in names])
        while not self.stop:
            K = int(rng.choice([2, 3, 4]))
            P, out = K * (SIZE + 16), []
            while len(out) < BATCH and CHARTS and rng.random() < CHARTS:
                kind = str(rng.choice(["text", "siemens", "slanted_edge", "colour_patches", "zoneplate"]))
                out.append(honest.linear_to_srgb(np.clip(honest.chart(kind, P, P, seed=int(rng.integers(1 << 30))), 0, 1)).astype(np.float32)
                           if hasattr(honest, "linear_to_srgb") else (np.clip(honest.chart(kind, P, P, seed=int(rng.integers(1 << 30))), 0, 1) ** (1 / 2.2)).astype(np.float32))
            while len(out) < BATCH:
                s = names[rng.choice(len(names), p=share / share.sum())]
                try:
                    im = Image.open(self.by[s][rng.integers(len(self.by[s]))]).convert("RGB")
                    x, y = (int(rng.integers(0, n - P + 1)) for n in im.size)
                    v = np.asarray(im.crop((x, y, x + P, y + P)), dtype=np.float32) / 255
                except Exception:
                    continue
                v = v[:, ::-1] if rng.random() < 0.5 else v
                out.append(np.rot90(v, int(rng.integers(4))).copy())
            self.q.put((K, honest.srgb_to_linear(np.stack(out)).astype(np.float32).transpose(0, 3, 1, 2)))

    def get(self):
        K, v = self.q.get()
        return K, torch.from_numpy(v).to(DEV)


# ------------------------------------------------------------------------------------------------ training

def loss_fn(o, gt, scale, today=None, s=1):
    f = lambda v: torch.sqrt((v / scale).clamp_min(0) + 0.004)              # white balanced, close to what is seen
    m = 6
    e = (f(o) - f(gt))[..., m:-m, m:-m]
    L = torch.sqrt(e * e + 1e-6).mean()
    if DETAIL_LOSS:
        hp = lambda v: (f(v) - F.avg_pool2d(f(v), 3, 1, 1, count_include_pad=False))[..., m:-m, m:-m]
        L = L + DETAIL_LOSS * F.relu(F.avg_pool2d(hp(gt).abs(), 8) - F.avg_pool2d(hp(o).abs(), 8)).mean()
    if TRUE_DETAIL:                                                         # |hp(o)| above also counts noise, so smearing under noise went unseen: project on the truth
        n = 2 * s + 1
        hp = lambda v: (f(v) - F.avg_pool2d(f(v), n, 1, s, count_include_pad=False))[..., m:-m, m:-m]
        h = hp(gt)
        gg, og = F.avg_pool2d(h * h, 8 * s, 4 * s), F.avg_pool2d(hp(o) * h, 8 * s, 4 * s)
        L = L + TRUE_DETAIL * ((gg - og).abs() if OVER_DETAIL else F.relu(gg - og)).div((gg + 1e-6).sqrt()).mean()
    if CARRIER_LOSS:                                                        # amplitudes of the three patterns at the raw pitch (checker, columns, rows)
        q = F.avg_pool2d(f(o) - f(gt), s) if s > 1 else f(o) - f(gt)
        y, x = (torch.arange(n, device=q.device) for n in q.shape[-2:])
        sy, sx = 1.0 - 2.0 * (y % 2)[:, None], 1.0 - 2.0 * (x % 2)[None]
        L = L + CARRIER_LOSS * sum(F.avg_pool2d(q * c, 8, 4).abs().mean() for c in (sy * sx, sx, sy))
    if today is not None:
        t = (f(today) - f(gt))[..., m:-m, m:-m]
        L = L + HARM_LOSS * F.relu(F.avg_pool2d(e * e, 8) - F.avg_pool2d(t * t, 8)).add(1e-8).sqrt().mean()
    return L


def psnr_t(o, gt, scale):
    e = ((o - gt) / scale).clamp(-1, 1)[..., 8:-8, 8:-8]
    return float(-10 * torch.log10((e * e).mean((1, 2, 3))).mean())


def stage_train(w, kind, s):
    tag = f"{kind}_{s}x"
    models = [v for v in w.load("noise.json").values() if v and v[0] > 1e-7] + list(honest.NOISE_PRESETS.values())
    net = Net(kind, s).to(DEV)
    if kind == "both" and os.path.exists(w.path(f"deblur_{s}x.pt")) and not os.path.exists(w.path(tag + ".ckpt")):
        net.load_state_dict(torch.load(w.path(f"deblur_{s}x.pt"), map_location=DEV)["net"])          # head start
    if os.path.exists(w.path(f"start_{tag}.pt")) and not os.path.exists(w.path(tag + ".ckpt")):     # continue from an earlier version's weights
        net.load_state_dict(torch.load(w.path(f"start_{tag}.pt"), map_location=DEV)["net"])
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    total = w.a.steps or STEPS[kind]
    glob = [net.sigma, net.base, net.slope]
    rest = [p for n, p in net.named_parameters() if n not in ("sigma", "base", "slope")]
    opt = torch.optim.Adam([{"params": glob, "lr": 1e-2}, {"params": rest, "lr": 1e-3}])
    lrs = [g["lr"] for g in opt.param_groups]
    step = 0
    if os.path.exists(w.path(tag + ".ckpt")):
        c = torch.load(w.path(tag + ".ckpt"), map_location=DEV)
        net.load_state_dict(c["net"]), opt.load_state_dict(c["opt"])
        ema, step = c["ema"], c["step"]
    ld = Loader(w.load("stills.json")["train"], seed=1000 * s + step)
    rng = np.random.default_rng([s, step, 7])
    t0, run, n0 = time.time(), [], step
    while step < total:
        tic = time.time()
        K, hr = ld.get()
        with torch.no_grad():
            z, gt, scale = simulate(hr, K, rng, models, s)
        for g, lr in zip(opt.param_groups, lrs):
            g["lr"] = lr * min(1.0, (step + 1) / 200) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / total)))
        o = reconstruct(net, s=s, **z)
        today = None
        if HARM_LOSS:
            with torch.no_grad():
                today = reconstruct(None, s=s, **z)
        L = loss_fn(o, gt, scale, today, s)
        opt.zero_grad(set_to_none=True)
        L.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        if torch.isfinite(L):
            opt.step()
        step += 1
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].lerp_(v.detach(), 0.002 if step > 1000 else 0.02)
            if step % 25 == 0:
                run.append([float(L), psnr_t(o, gt, scale) - psnr_t(reconstruct(None, s=s, **z), gt, scale)])
        if step % 500 == 0 or step == total:
            r = np.mean(run[-20:], 0)
            w.log(f"{tag} step {step}/{total} loss {r[0]:.4f}, over the analytic merge {r[1]:+.2f} dB, sigma {float(torch.exp(net.sigma)):.2f}, base {[round(float(v), 2) for v in net.base]} slope {[round(float(v), 2) for v in net.slope]}, "
                  f"{(time.time() - t0) / (step - n0):.2f} s/step")
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "ema": ema, "step": step}, w.path(tag + ".ckpt.tmp"))
            os.replace(w.path(tag + ".ckpt.tmp"), w.path(tag + ".ckpt"))
            if DEV == "mps":
                torch.mps.empty_cache()
        if not w.a.full_speed and step % 5 == 0 and idle_seconds() < 180:   # somebody is using the machine: half speed
            time.sleep(5 * (time.time() - tic))
    ld.stop = True
    torch.save({"net": ema, "kind": kind, "s": s, "steps": step, "ch": Net.CH}, w.path(tag + ".pt"))
    os.remove(w.path(tag + ".ckpt"))


def load_net(w, tag):
    c = torch.load(w.path(tag + ".pt"), map_location="cpu")
    n = Net(c["kind"], c["s"])
    n.load_state_dict(c["net"])
    return n.eval()


# ------------------------------------------------------------------------------------------------ full pipeline checks

def prepare(J, model, s):
    """Runs the Python reference once and returns its image and everything reconstruct() needs (batch of one, CPU)."""
    opt = pipeline.mfsrv2(s, chroma=False, diff_lowpass=False)            # the torch merge stops here; finish() adds D81 + the colour denoise
    ref, info = pipeline.merge_burst(J, model, opt)
    H, W = J[0].shape
    y, x = np.mgrid[:H, :W].astype(np.float64)
    fl = [np.zeros((H, W, 2))] + [robust.at_tiles(t.flow, x, y, t.tile, t.grey_step) for t in info["flows"]]
    T = lambda v: torch.from_numpy(np.ascontiguousarray(v, dtype=np.float32))
    a, b = model.mosaic()
    z = dict(J=T(np.stack([J[0]] + [v / t.gain for v, t in zip(J[1:], info["flows"])]))[None], flow=T(np.stack(fl).transpose(0, 3, 1, 2))[None],
             r=T(np.stack([np.ones((H, W))] + info["r"]))[None], a=torch.full((1, 1, 1), a), b=torch.full((1, 1, 1), max(b, model.floor)),
             p={k: torch.tensor([float(info["params"][k])]) for k in noise.SCHEDULE_IPOL})
    om = kernel.kernel_map(J[0], model, info["params"], kernel.CONTEXT)
    z["fallback"] = T(single.reconstruct(J[0], om, a, b, s).transpose(2, 0, 1))[None]
    z["share"] = T(single.burst_share(info["Rc"], merge.r_max(len(J)), s))[None, None]
    wb = single.white_balance(J[0])
    z["white"] = torch.tensor([1.0 / wb[0], 1.0, 1.0 / wb[-1]], dtype=torch.float32).view(1, 3, 1, 1)
    fm = 1.0 + np.repeat(np.repeat(info["Rc"], s, 0), s, 1)
    finish = lambda o: single.chroma_denoise(single.diff_lowpass(o, wb, s), model, fm, s, wb)
    return ref, z, finish


def infer(net, z, s):
    with torch.no_grad():
        return reconstruct(net, s=s, **z)[0].numpy().transpose(1, 2, 0).astype(np.float64)


def eval_scenes(w):
    """Held-out stills and charts through the honest simulator (its own code, motion and objects)."""
    held = [i for i in w.load("stills.json")["held"]]
    rng = np.random.default_rng(5)
    pick = [held[i][0] for i in rng.permutation(len(held))[:8]]
    N = 160
    for j, p in enumerate(pick):
        for nz in ("pixel_day", "lapis_dusk", "lapis_night"):
            hr = honest.load_still(p)
            v = (0.35, 0.12) if j % 2 else None
            m = honest.required_margin(N, N, 2, 9)
            k = 2 * N + 2 * m
            if min(hr.shape[:2]) < k:
                continue
            y, x = (hr.shape[0] - k) // 2, (hr.shape[1] - k) // 2
            hr = hr[y:y + k, x:x + k]
            ex = dict(objects=[{"centre": (N / 2, N / 2), "radius": 40.0, "content": hr[::-1, ::-1]}], obj_velocity=[v]) if v else {}
            yield f"still{j}{'m' if v else ''}", nz, (lambda s, hr=hr, ex=ex, nz=nz, j=j: honest.make_burst(hr, N, N, 8, 900 + j, K=2, s=s, noise=nz, S=4, sigma_px=1.0, roll_deg=0.2, **ex))
    for kind in ("slanted_edge", "siemens", "colour_patches", "text"):
        for nz in ("pixel_day", "lapis_night"):
            def make(s, kind=kind, nz=nz):
                m = 2 * honest.required_margin(N, N, 4, 10)
                return honest.make_burst(honest.chart(kind, 4 * N + m, 4 * N + m, seed=77), N, N, 8, 77, K=4, s=s, noise=nz, S=4, sigma_px=1.0, roll_deg=0.2)
            yield kind, nz, make


def detail(o, g, s):
    from scipy.ndimage import gaussian_filter
    h = lambda v: (v[..., 1] - gaussian_filter(v[..., 1], 0.8 * s))[12:-12, 12:-12]
    a, b = h(o), h(g)
    return float((a * b).sum() / (b * b).sum()), float(np.sqrt(((a - b) ** 2).mean()) / (b.std() + 1e-12))


def stage_eval(w, s):
    nets = {k: load_net(w, f"{k}_{s}x") for k in w.a.kinds if os.path.exists(w.path(f"{k}_{s}x.pt"))}
    rows = []
    for name, nz, make in eval_scenes(w):
        b = make(s)
        J = [(v.astype(float) - 64) / 959 for v in b["raw"]]
        model = pipeline.estimate_noise(J, [(v > 0) & (v < 1023) for v in b["raw"]], noise.quantisation_floor(1023, 64))
        ref, z, fin = prepare(J, model, s)
        row = {"torch_parity_db": -10 * math.log10(max(float(((infer(None, z, s) - ref) ** 2).mean()), 1e-20))}
        ref = fin(ref)
        row.update({"scene": name, "noise": nz, "analytic": [metrics.psnr(ref, b["gt"], border=12), *detail(ref, b["gt"], s)]})
        for k, n in nets.items():
            o = fin(infer(n, z, s))
            row[k] = [metrics.psnr(o, b["gt"], border=12), *detail(o, b["gt"], s)]
        rows.append(row)
        w.log("eval", f"{s}x", name, nz, f"parity {row['torch_parity_db']:.0f} dB,", "analytic %.2f" % row["analytic"][0], {k: round(row[k][0] - row["analytic"][0], 2) for k in nets})
    w.save(f"eval_{s}x.json", rows)


def stage_parity(w):
    hr = honest.chart("text", 4 * 96 + 120, 4 * 96 + 120, seed=3)
    b = honest.make_burst(hr, 96, 96, 4, 3, K=4, s=2, noise="lapis_day", S=4, sigma_px=1.0)
    J = [(v.astype(float) - 64) / 959 for v in b["raw"]]
    a, c = honest.NOISE_PRESETS["lapis_day"]
    ref, z, _ = prepare(J, noise.NoiseModel([a] * 3, [c] * 3, floor=noise.quantisation_floor(1023, 64)), 2)
    db = -10 * math.log10(float(((infer(None, z, 2) - ref) ** 2).mean()))
    w.log(f"parity: torch merge against the Python reference {db:.1f} dB")
    if db < 60:
        raise SystemExit("the torch merge does not match the reference")
    w.save("parity.json", {"db": db})


def holdout(o, J, flow, r, s, base):
    """Image o against the samples of a frame it never saw. Returns squared error per sample (box average over the pixel footprint) and, on green, the
    products of its fine band with the unseen samples: their mean is real detail only, as the noise of the unseen frame is independent."""
    from scipy.ndimage import gaussian_filter, map_coordinates, uniform_filter
    H, W = J.shape
    y, x = np.mgrid[:H, :W].astype(np.float64)
    qx, qy = np.floor(x + flow[0] + 0.5), np.floor(y + flow[1] + 0.5)
    ok = (qx >= 12) & (qy >= 12) & (qx < W - 12) & (qy < H - 12) & (r > 0.95) & (x > 12) & (y > 12) & (x < W - 12) & (y < H - 12)
    qx, qy = qx[ok].astype(int), qy[ok].astype(int)
    px, py = coords.raw_to_out(qx - flow[0][ok], s), coords.raw_to_out(qy - flow[1][ok], s)
    c, e = (qx & 1) + (qy & 1), np.zeros(ok.sum())
    for k in range(3):
        m = c == k
        img = uniform_filter(o[..., k], s) if s > 1 else o[..., k]
        shift = -0.5 if s % 2 == 0 else 0.0                                 # scipy centres even windows half a pixel late
        e[m] = map_coordinates(img, [py[m] - shift, px[m] - shift], order=3, mode="nearest") - J[qy[m], qx[m]]
    g, at = c == 1, lambda v: map_coordinates(v, [py[c == 1], px[c == 1]], order=3, mode="nearest")
    fine = at(o[..., 1] - gaussian_filter(o[..., 1], 1.0 * s)) * (J[qy[g], qx[g]] - at(gaussian_filter(base[..., 1], 3.0 * s)))
    return e * e, fine, c


def compare(net, base):
    """Paired: the noise of the unseen frame cancels in the difference (a ratio of noise-corrected errors is meaningless near zero or below it).
    net, base: one holdout() result per unseen frame. Returns error change as a share of the raw held-out error, its standard error (the larger of
    the one over samples and the one over unseen frames: a single frame may be blurrier than the burst), real fine detail against the analytic
    merge, its standard error, error change of R, G, B."""
    E, E0 = np.concatenate([v[0] for v in net]), np.concatenate([v[0] for v in base])
    f, f0, c = np.concatenate([v[1] for v in net]), np.concatenate([v[1] for v in base]), np.concatenate([v[2] for v in net])
    if len(E) < 2000 or len(f) < 500:
        return [float("nan")] * 7
    d, n = E - E0, 40
    j = [(f.sum() - a.sum()) / (f0.sum() - b.sum()) for a, b in zip(np.array_split(f, n), np.array_split(f0, n))]
    per = [v[0].mean() / u[0].mean() - 1 for v, u in zip(net, base) if len(v[0]) > 500]
    se = max(float(d.std() / math.sqrt(len(d)) / E0.mean()), float(np.std(per, ddof=1) / math.sqrt(len(per))) if len(per) > 1 else 0.0)
    return [float(d.mean() / E0.mean()), se, float(f.sum() / f0.sum()), float(np.std(j) * math.sqrt(n - 1)), *(float(d[c == k].mean() / E0[c == k].mean()) for k in range(3))]


def stage_real(w, s):
    """Every real burst: 7 frames merged, the 8th predicted, for four choices of the 8th; flat-area grain and fine detail against the analytic merge."""
    from scipy.ndimage import gaussian_filter
    nets = {k: load_net(w, f"{k}_{s}x") for k in w.a.kinds if os.path.exists(w.path(f"{k}_{s}x.pt"))}
    rows = w.load(f"real_{s}x.json", [])
    done = {r["burst"] for r in rows}
    hp = lambda v: v[..., 1] - gaussian_filter(v[..., 1], 1.5 * s)
    t = 8 * s
    blk = lambda v: hp(v)[:v.shape[0] // t * t, :v.shape[1] // t * t].reshape(v.shape[0] // t, t, -1, t).std((1, 3)).ravel()
    for name, files in burst_dirs(w.a.bursts, w.a.skip).items():
        if name in done or len(files) < 8 or not w.load("noise.json").get(name):
            continue
        h0, h, grain = [], {k: [] for k in nets}, {k: [] for k in nets}
        try:
            J, masks, floor = read_burst(files, 8, 1024)
            model = pipeline.estimate_noise(J, masks, floor)
            c = slice(352, 672)
            for hold in (7, 5, 3, 1):
                ref, z, fin = prepare([J[i][c, c] for i in range(8) if i != hold] + [J[hold][c, c]], model, s)
                last, fl, rl = z["J"][0, 7].numpy().astype(np.float64), z["flow"][0, 7].numpy().astype(np.float64), z["r"][0, 7].numpy().copy()
                z["r"][:, 7] = 0
                base = fin(infer(None, z, s))
                e0 = blk(base)
                flat = e0 <= np.quantile(e0, 0.1)
                h0.append(holdout(base, last, fl, rl, s, base))
                for k, n in nets.items():
                    o = fin(infer(n, z, s))
                    h[k].append(holdout(o, last, fl, rl, s, base)), grain[k].append(float(blk(o)[flat].mean() / e0[flat].mean()))
        except Exception as e:
            w.log("real:", name, "skipped:", type(e).__name__, str(e)[:80])
            continue
        row = {"burst": name, "scores": "error change, +-, real detail, +-, flat grain, error change R, G, B"}
        for k in nets:
            q = compare(h[k], h0)
            row[k] = [*q[:4], float(np.mean(grain[k])), *q[4:]]
        rows.append(row)
        w.save(f"real_{s}x.json", rows)
        w.log("real", f"{s}x", name, {k: "unseen-frame error %+.2f%% +-%.2f, real detail x%.3f +-%.3f, grain x%.2f, R %+.1f%% G %+.1f%% B %+.1f%%" % (
            100 * row[k][0], 100 * row[k][1], *row[k][2:5], *(100 * v for v in row[k][5:])) for k in nets})


def stage_report(w):
    L = ["# Kernel + deblur network: results", "", f"Training images: {w.load('manifest.json')['sources']}; noise levels of {sum(bool(v) for v in w.load('noise.json').values())} real bursts.", ""]
    for s in w.a.scales:
        ev, re = w.load(f"eval_{s}x.json", []), w.load(f"real_{s}x.json", [])
        if not ev:
            continue
        L += [f"## {s}x", "", "| Variant | PSNR, mean (worst) | detail kept | real: worse / better (2 sigma) | real detail, median (worst) | real: flat grain |", "|---|---|---|---|---|---|",
              f"| analytic | {np.mean([r['analytic'][0] for r in ev]):.2f} dB | {100 * np.mean([r['analytic'][1] for r in ev]):.0f} % | - | 1.000 | 1.00 |"]
        for k in KINDS:
            d = [r[k][0] - r["analytic"][0] for r in ev if k in r]
            if d:
                q = np.array([r[k] for r in re if k in r and np.isfinite(r[k]).all()]).reshape(-1, 8)
                worse, better = int((q[:, 0] > 2 * q[:, 1]).sum()), int((q[:, 0] < -2 * q[:, 1]).sum())
                L.append(f"| {k} | {np.mean(d):+.2f} ({min(d):+.2f}) dB | {100 * np.mean([r[k][1] for r in ev if k in r]):.0f} % | {worse} / {better} of {len(q)} | "
                         f"{np.median(q[:, 2]):.3f} ({q[:, 2].min():.3f}) | {np.median(q[:, 4]):.2f} |" if len(q) else f"| {k} | {np.mean(d):+.2f} ({min(d):+.2f}) dB | | | | |")
        L.append("")
    open(w.path("REPORT.md"), "w").write("\n".join(L))
    w.log("report written")


# ------------------------------------------------------------------------------------------------ automation

def stages(a):
    out = [("noise", stage_noise, ()), ("stills", stage_stills, ()), ("parity", stage_parity, ())]
    for s in a.scales:
        out += [(f"train {k} {s}x", stage_train, (k, s)) for k in a.kinds]
        out += [(f"eval {s}x", stage_eval, (s,)), (f"real {s}x", stage_real, (s,)), (f"report {s}x", stage_report, ())]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=("run", "status"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--stills", nargs="+", default=[])
    ap.add_argument("--bursts", nargs="+", default=[])
    ap.add_argument("--skip", nargs="*", default=[], help="burst folders to leave out: brackets, merged results, copies")
    ap.add_argument("--exclude", nargs="*", help="image names that are used for evaluation elsewhere")
    ap.add_argument("--scales", nargs="+", type=int, default=[2, 1])
    ap.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    ap.add_argument("--steps", type=int, help="steps per network (tests)")
    ap.add_argument("--v2", action="store_true", help="charts in the mix, anti-smoothing loss, noisy noise level (1x fix 2026-12-18)")
    ap.add_argument("--v3", action="store_true", help="v2 plus the current merge (D73, D77, D78) and the sharpening-only luma deblur (2026-12-19)")
    ap.add_argument("--v4", action="store_true", help="v3 with 24 channels, checker loss and do-no-harm loss (2026-12-22)")
    ap.add_argument("--v5", action="store_true", help="v4 with lens blur in the simulation and a detail loss that noise cannot satisfy (2026-12-23)")
    ap.add_argument("--v6", action="store_true", help="v5 with sharpening in the white-balanced colour, a loss against too much detail, softer red and blue (2026-12-23)")
    ap.add_argument("--full-speed", action="store_true", help="do not slow down while somebody uses the machine")
    a = ap.parse_args()
    global CHARTS, DETAIL_LOSS, NOISE_ERROR, V3, CHROMA_SCALE, CARRIER_LOSS, HARM_LOSS, TRUE_DETAIL, LENS, WHITE, OVER_DETAIL, LENS_COLOUR
    if a.v6:
        a.v5, WHITE, OVER_DETAIL, LENS_COLOUR = True, True, True, 0.5
    if a.v5:
        a.v4, TRUE_DETAIL, LENS = True, 1.0, 0.9
    if a.v4:
        a.v3, CARRIER_LOSS, HARM_LOSS, Net.CH = True, 1.0, 0.5, 24
    if a.v2 or a.v3:
        CHARTS, DETAIL_LOSS, NOISE_ERROR = 0.15, 0.5, 0.3
    if a.v3:
        V3, CHROMA_SCALE = True, 1.0 - 0.125 * 4                            # D77 code 4, as pipeline.mfsrv2
    w = Work(a)
    state = w.load("state.json", {"done": []})
    if a.command == "status":
        print("done:", ", ".join(state["done"]) or "nothing")
        if os.path.exists(w.path("log.txt")):
            print("".join(open(w.path("log.txt")).readlines()[-4:]), end="")
        return
    for name, fn, args in stages(a):
        if name in state["done"]:
            continue
        w.log("== ", name)
        fn(w, *args)
        state["done"].append(name)
        w.save("state.json", state)
    w.log("all done")


if __name__ == "__main__":
    main()
