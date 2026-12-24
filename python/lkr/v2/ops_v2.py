# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite v2 oracle operator (M0 draft, 2026-12-15).

Forward model, Lecouat ICCV'21 Eq.1 (rechecked 2026-12-15 at arXiv:2104.06191v2):
    y_k = D B W_{p_k} x + eps_k
  W_p  6-param affine of the image plane (Sec.3.1), plus (lite only) the Lite local
       block field d_k(u): bilinear between LB x LB block centres, evaluated at the
       sub-sample position u (lite_common.glsl blockOffset / warpLR / subPos).
  B    box average over the LR pixel (Sec.3.4: Gaussian tried, "simple averaging" kept).
  D    spatial decimation + CFA colour selection. Paper: 2x2 RGGB. v2 day one: block CFA,
       channel(i, j) = bayer((i + dy) >> shift, (j + dx) >> shift), shift = log2(block)
       (lite_common.glsl:20-27 dataChannel; block 1 = paper RGGB).
Lecouat TOG'22 Eq.4 adds the exposure: A_k = dt_k C D_s B W_k; `gain` carries dt_k
(already divided by dt_{k0}, so the output is in k0 exposure units).

Conventions are those of lkr.py / lkr_torch.py / Lite: LR pixel centres at integer + 0.5,
p = (a11 a12 tx a21 a22 ty) maps a frame-k LR point to reference LR coords, HR = s * LR,
a sample is valid only if every bilinear tap of every sub-sample is inside the image.

Differences from lkr_torch.Ops (intentional, all checked in m0_parity.py):
  * explicit tap cache (indices + weights + validity) shared by fwd and adj: the adjoint is
    the exact transpose by construction (same taps), as the v2 operator-cache node (§1);
  * any dtype (float64 oracle), block-CFA mask, exposure gain, local field;
  * analytic Jacobians for the 6 affine params and for the 2 local-field values per block.
"""
import math

import torch


def bayer_channel(i, j):
    """lite_common.glsl bayerChannel: RGGB, 0 R, 1 G, 2 B (works on ints or int tensors)."""
    ei, ej = (i & 1) == 0, (j & 1) == 0
    if isinstance(ei, torch.Tensor):
        return torch.where(ei & ej, 0, torch.where(~ei & ~ej, 2, 1))
    return 0 if (ei and ej) else (2 if (not ei and not ej) else 1)


def block_shift(cfa_block):
    if cfa_block not in (1, 2, 4):
        raise ValueError('cfa_block must be 1, 2 or 4')
    return {1: 0, 2: 1, 4: 2}[cfa_block]


def data_channel(i, j, cfa_block=1, dx=0, dy=0):
    """lite_common.glsl dataChannel with LITE_CFA_SHIFT/DX/DY spec constants."""
    sh = block_shift(cfa_block)
    return bayer_channel((i + dy) >> sh, (j + dx) >> sh)


def lite_block_phase(cfa, grid_x0, grid_y0, cfa_block):
    """lkrl_full.cpp:381-383 + :991-993: (shift, dx, dy) for a grid origin.

    cfa: 4 ints of the Bayer view's 2x2 pattern (0 R, 1 G, 2 B), row major; the block CFA
    has the same pattern at block level. Returns spec constants (shift, dx, dy)."""
    ox = oy = -1
    for k in range(4):
        if cfa[k] == 0:
            ox, oy = k & 1, k >> 1
    if ox < 0:
        raise ValueError('unsupported CFA')
    period = 2 * cfa_block
    dx = ((grid_x0 - ox * cfa_block) % period + period) % period
    dy = ((grid_y0 - oy * cfa_block) % period + period) % period
    return block_shift(cfa_block), dx, dy


def channel_mask(h, w, cfa_block=1, dx=0, dy=0, dtype=torch.float64, device='cpu'):
    i = torch.arange(h, device=device)[:, None].expand(h, w)
    j = torch.arange(w, device=device)[None, :].expand(h, w)
    ch = data_channel(i, j, cfa_block, dx, dy)
    return torch.stack([(ch == c) for c in range(3)]).to(dtype), ch


class OpsV2:
    """All K frame operators of one tile. p: (K,6); field: (K, nby, nbx, 2) LR px or None."""

    def __init__(self, h, w, s, cfa_block=1, dx=0, dy=0, dtype=torch.float64, device='cpu', LB=16):
        self.h, self.w, self.s, self.dtype, self.dev, self.LB = h, w, s, dtype, device, LB
        self.H, self.W = s * h, s * w
        self.cfa = (cfa_block, dx, dy)
        self.mask, self.ch = channel_mask(h, w, cfa_block, dx, dy, dtype, device)
        o = (torch.arange(s, device=device, dtype=dtype) + 0.5) / s
        jj = torch.arange(w, device=device, dtype=dtype)
        ii = torch.arange(h, device=device, dtype=dtype)
        # sub-sample positions (S, h, w), S = s*s in (oy, ox) row-major order (Lite subPos)
        self.ux = (jj[None, None, :] + o[:, None, None]).reshape(1, s, 1, w).expand(s, s, h, w).reshape(s * s, h, w)
        self.uy = (ii[None, :, None] + o[:, None, None]).reshape(s, 1, h, 1).expand(s, s, h, w).reshape(s * s, h, w)
        self.gain = None
        self.field = None

    # ------------------------------------------------------------------ geometry
    def _block_offset(self, field, ux, uy):
        """Lite blockOffset: bilinear between block centres at sub-sample position u."""
        K, nby, nbx, _ = field.shape
        cx, cy = ux / self.LB - 0.5, uy / self.LB - 0.5
        fx, fy = torch.floor(cx), torch.floor(cy)
        ax, ay = cx - fx, cy - fy
        x0 = fx.long().clamp(0, nbx - 1); x1 = (fx.long() + 1).clamp(0, nbx - 1)
        y0 = fy.long().clamp(0, nby - 1); y1 = (fy.long() + 1).clamp(0, nby - 1)
        f = field.reshape(K, nby * nbx, 2)
        def g(yy, xx):
            return f[:, (yy * nbx + xx).reshape(-1)].reshape(K, *ux.shape, 2)
        w00 = ((1 - ax) * (1 - ay))[None, ..., None]; w01 = (ax * (1 - ay))[None, ..., None]
        w10 = ((1 - ax) * ay)[None, ..., None]; w11 = (ax * ay)[None, ..., None]
        d = w00 * g(y0, x0) + w01 * g(y0, x1) + w10 * g(y1, x0) + w11 * g(y1, x1)
        # block weights for the field Jacobian: (4, S, h, w) indices + weights
        self._fb = ((y0 * nbx + x0, w00[0, ..., 0]), (y0 * nbx + x1, w01[0, ..., 0]),
                    (y1 * nbx + x0, w10[0, ..., 0]), (y1 * nbx + x1, w11[0, ..., 0]), nby * nbx)
        return d[..., 0], d[..., 1]

    def setup(self, p, field=None, gain=None):
        """Build the tap cache for motions p (K,6), optional local field, optional gains (K,)."""
        a = p[:, :, None, None, None]
        rx = a[:, 0] * self.ux + a[:, 1] * self.uy + a[:, 2]
        ry = a[:, 3] * self.ux + a[:, 4] * self.uy + a[:, 5]
        if field is not None:
            fx, fy = self._block_offset(field, self.ux, self.uy)
            rx, ry = rx + fx, ry + fy
        qx, qy = self.s * rx, self.s * ry                          # (K, S, h, w) HR coords
        gx, gy = qx - 0.5, qy - 0.5
        x0f, y0f = torch.floor(gx), torch.floor(gy)
        ax, ay = gx - x0f, gy - y0f
        x0, y0 = x0f.long(), y0f.long()
        inside = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < self.W) & (y0 + 1 < self.H)
        self.valid = inside.all(1).to(self.dtype)                  # (K, h, w)
        x0c, y0c = x0.clamp(0, self.W - 2), y0.clamp(0, self.H - 2)
        base = y0c * self.W + x0c + self.ch[None, None] * (self.H * self.W)
        self.idx = torch.stack([base, base + 1, base + self.W, base + self.W + 1])   # (4,K,S,h,w)
        self.wts = torch.stack([(1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay])
        self.ax, self.ay = ax, ay
        self.p, self.field = p, field
        self.K = p.shape[0]
        self.gain = gain
        return self

    # ------------------------------------------------------------------ operator
    def fwd(self, z, masked=True):
        """(3,H,W) -> (K,h,w): gain * valid * D B W z."""
        flat = z.reshape(-1)
        v = (flat[self.idx] * self.wts).sum(0).mean(1)             # sum taps, mean sub-samples
        if self.gain is not None:
            v = v * self.gain[:, None, None]
        return v * self.valid if masked else v

    def adj(self, r):
        """Exact transpose of fwd(masked=True): (K,h,w) -> (3,H,W)."""
        rr = r * self.valid
        if self.gain is not None:
            rr = rr * self.gain[:, None, None]
        S = self.s * self.s
        vals = (self.wts * (rr[None, :, None] / S)).reshape(-1)
        out = r.new_zeros(3 * self.H * self.W)
        out = out.index_add(0, self.idx.reshape(-1), vals)
        return out.reshape(3, self.H, self.W)

    def coverage(self, wsq=None):
        """Jacobi diagonal D = U^T W 1 (plan §1 LkrCoverage); wsq: (K,h,w) weights or None."""
        one = torch.ones(self.K, self.h, self.w, dtype=self.dtype, device=self.dev)
        g = self.gain
        self.gain = None if g is None else g * g     # diag(U^T W U) bound uses gain^2 (rows of U sum to gain)
        d = self.adj(one if wsq is None else wsq)
        self.gain = g
        return d

    # ------------------------------------------------------------------ Jacobians
    def _dq(self, z):
        """d(sample)/dq for every tap set, (K,S,h,w) each: exact bilinear derivative in the cell."""
        flat = z.reshape(-1)
        v00, v01, v10, v11 = flat[self.idx]
        ax, ay = self.ax, self.ay
        sx = ((v01 - v00) * (1 - ay) + (v11 - v10) * ay)
        sy = ((v10 - v00) * (1 - ax) + (v11 - v01) * ax)
        return sx, sy

    def jacobian(self, z):
        """(K, h*w, 6) = d(fwd z)/dp, Lecouat'21 Eq.7 J_k = (dU_p/dp) z (masked by validity)."""
        sx, sy = self._dq(z)
        s = self.s
        cols = []
        for g in (sx, sy):
            for f in (self.ux, self.uy, None):
                c = (g if f is None else g * f[None]) * s
                cols.append(c.mean(1))
        J = torch.stack(cols, -1)                                    # (K,h,w,6)
        if self.gain is not None:
            J = J * self.gain[:, None, None, None]
        J = J * self.valid[..., None]
        return J.reshape(self.K, -1, 6)

    def jacobian_field(self, z):
        """d(fwd z)/d field: (K, h*w, nb, 2) dense (oracle only; small tiles)."""
        if self.field is None:
            raise ValueError('setup with a field first')
        sx, sy = self._dq(z)
        s = self.s
        *blk, nb = self._fb
        K, h, w = self.K, self.h, self.w
        J = z.new_zeros(K, h * w, nb, 2)
        S = s * s
        pix = torch.arange(h * w, device=self.dev).reshape(h, w)
        for bi, bw in blk:                                           # (S,h,w)
            for c, g in enumerate((sx, sy)):
                v = g * bw[None] * s / S                             # (K,S,h,w)
                for si in range(S):
                    J[:, pix.reshape(-1), bi[si].reshape(-1), c] += v[:, si].reshape(K, -1)
        if self.gain is not None:
            J = J * self.gain[:, None, None, None]
        return J * self.valid.reshape(K, -1)[..., None, None]


# ---------------------------------------------------------------------- feature LK (TOG'22 §4.3)

class FeatureWarp:
    """Single-channel LR feature map f (h,w) sampled at W_p(u) on its own LR grid.

    TOG'22 §4.3: forward-additive LK on per-frame feature maps; ICCV'21 §3.4 init is the
    same algorithm on bilinear grey. Residual r = f_ref(W_p u) - f_k(u) (lkr.lk_affine
    convention: find p so ref(A u + t) ~= mov(u)). Jacobian = grad f_ref(W_p u) . dW/dp,
    with the exact in-cell bilinear derivative (not central differences)."""

    def __init__(self, h, w, dtype=torch.float64, device='cpu'):
        self.h, self.w = h, w
        jj = torch.arange(w, dtype=dtype, device=device) + 0.5
        ii = torch.arange(h, dtype=dtype, device=device) + 0.5
        self.uy, self.ux = torch.meshgrid(ii, jj, indexing='ij')

    def sample(self, f, p):
        """Returns sampled f (B,h,w), d/dqx, d/dqy, validity; p (B,6), f (B,h,w) or (h,w)."""
        if f.dim() == 2:
            f = f[None].expand(p.shape[0], -1, -1)
        B = p.shape[0]
        a = p[:, :, None, None]
        qx = a[:, 0] * self.ux + a[:, 1] * self.uy + a[:, 2]
        qy = a[:, 3] * self.ux + a[:, 4] * self.uy + a[:, 5]
        gx, gy = qx - 0.5, qy - 0.5
        x0f, y0f = torch.floor(gx), torch.floor(gy)
        ax, ay = gx - x0f, gy - y0f
        x0, y0 = x0f.long(), y0f.long()
        valid = ((x0 >= 0) & (y0 >= 0) & (x0 + 1 < self.w) & (y0 + 1 < self.h)).to(f.dtype)
        x0c, y0c = x0.clamp(0, self.w - 2), y0.clamp(0, self.h - 2)
        flat = f.reshape(B, -1)
        i00 = y0c * self.w + x0c
        g = lambda i: torch.gather(flat, 1, i.reshape(B, -1)).reshape(B, self.h, self.w)
        v00, v01, v10, v11 = g(i00), g(i00 + 1), g(i00 + self.w), g(i00 + self.w + 1)
        val = (v00 * (1 - ax) * (1 - ay) + v01 * ax * (1 - ay) + v10 * (1 - ax) * ay + v11 * ax * ay)
        dx = (v01 - v00) * (1 - ay) + (v11 - v10) * ay
        dy = (v10 - v00) * (1 - ax) + (v11 - v01) * ax
        return val, dx, dy, valid

    def cells(self, p):
        """(2,B,h,w) bilinear cell indices (x0, y0) -- for FD checks."""
        a = p[:, :, None, None]
        qx = a[:, 0] * self.ux + a[:, 1] * self.uy + a[:, 2]
        qy = a[:, 3] * self.ux + a[:, 4] * self.uy + a[:, 5]
        return torch.stack([torch.floor(qx - 0.5), torch.floor(qy - 0.5)])

    def jacobian(self, f, p):
        """(B, h*w, 6) d f(W_p u)/dp, masked by validity."""
        _, dx, dy, valid = self.sample(f, p)
        J = torch.stack([dx * self.ux, dx * self.uy, dx, dy * self.ux, dy * self.uy, dy], -1)
        return (J * valid[..., None]).reshape(p.shape[0], -1, 6)


def gn_step(J, r, ridge=1e-9):
    """One Gauss-Newton step dp = (J^T J)^-1 J^T r (Eq.7: p <- p - dp). J (B,N,6), r (B,N)."""
    A = J.transpose(1, 2) @ J
    b = (J.transpose(1, 2) @ r[..., None])[..., 0]
    # 6x6 solves in float64 on the CPU (MPS has no float64); .to() keeps the autograd graph.
    eye = torch.eye(6, dtype=torch.float64)
    dp = torch.linalg.solve(A.cpu().double() + ridge * eye, b.cpu().double())
    return dp.to(J.dtype).to(J.device)          # cast on the CPU first: MPS cannot hold float64 grads


def _downsample2(f):
    """Box 2x2 pyramid level (LR coords halve: p translation /2)."""
    h, w = f.shape[-2] // 2 * 2, f.shape[-1] // 2 * 2
    f = f[..., :h, :w]
    return 0.25 * (f[..., 0::2, 0::2] + f[..., 1::2, 0::2] + f[..., 0::2, 1::2] + f[..., 1::2, 1::2])


def feature_lk(f_ref, f_mov, p0, levels=4, iters=3, ridge=1e-6):
    """Differentiable multi-scale forward-additive LK (TOG'22 §4.3: fixed 3 iterations per
    scale; §4.2 cites the '21 LK with a 4-level Gaussian pyramid -- box pyramid here, labelled).
    f_ref (h,w) reference features; f_mov (B,h,w); p0 (B,6) -> p (B,6). Every op is torch,
    so gradients flow to the feature net through the solve."""
    pyr = [(f_ref, f_mov)]
    for _ in range(levels - 1):
        r, m = pyr[-1]
        pyr.append((_downsample2(r), _downsample2(m)))
    scale = 2.0 ** (levels - 1)
    p = p0.clone()
    p = torch.cat([p[:, :2], p[:, 2:3] / scale, p[:, 3:5], p[:, 5:6] / scale], 1)
    for lv in range(levels - 1, -1, -1):
        r, m = pyr[lv]
        fw = FeatureWarp(r.shape[-2], r.shape[-1], dtype=r.dtype, device=r.device)
        for _ in range(iters):
            val, _, _, valid = fw.sample(r, p)
            J = fw.jacobian(r, p)
            res = ((m - val) * valid).reshape(p.shape[0], -1)       # mov - ref(W u)
            dp = gn_step(J, res, ridge)
            p = p + dp                                               # forward additive (lkr.lk_affine sign)
        if lv:
            p = torch.cat([p[:, :2], p[:, 2:3] * 2, p[:, 3:5], p[:, 5:6] * 2], 1)
    return p


# ---------------------------------------------------------------------- HDR helpers (TOG'22)

def select_k0(exposure, metered=None):
    """Reference frame k0 (capture index).

    TOG'22 §3.4 / Eq.5: "typically the central one" with reasonable exposure. That rule assumes a
    symmetric bracket. RawLens LK-R HDR captures are asymmetric (LkrHdrDecision.kt: ZSL 0 EV frames +
    shorts -3/-6 EV + optional long +1.5 EV), where "central" can pick a short frame (e.g. K=4
    [0,0,-3,-6] -> -3 EV). So: the metered 0 EV frame when the caller knows it (app: the reference
    ZSL frame); otherwise the earliest frame whose exposure equals the median exposure value
    (paper's central rule, by value not by position)."""
    if metered is not None:
        return int(metered)
    e = [float(v) for v in exposure]
    order = sorted(range(len(e)), key=lambda k: (e[k], k))
    med = e[order[(len(order) - 1) // 2]]
    return min(k for k in range(len(e)) if e[k] == med)


def exposure_weights(raw, gain, white, mask_ch=None):
    """TOG'22 Eq.7/12 base term dt_k m(y_k,c) / sum_j dt_j m(y_j,c), uniform where all clip.
    raw (K,h,w) in black-subtracted units; white: scalar or (K,) per-frame saturation level
    (plan §8.7: per-frame white level, not 2^q-1). m is per sample, i.e. per its CFA channel."""
    wl = torch.as_tensor(white, dtype=raw.dtype, device=raw.device)
    wl = wl.reshape(-1, 1, 1) if wl.dim() else wl
    m = (raw < wl).to(raw.dtype)
    avail = gain[:, None, None] * m
    tot = avail.sum(0)
    safe = torch.where(tot > 0, tot, torch.ones_like(tot))
    return torch.where(tot > 0, avail / safe, torch.full_like(avail, 1.0 / raw.shape[0]))
