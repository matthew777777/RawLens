# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite v2 lite-mode reconstruction, trained through EXACTLY the inference schedule (plan §2).

Schedule string (same string drives tools/merge/lkr-v2 at inference), tokens in order:
  Z  Jacobi-preconditioned weighted z-step (hqs_v2 lite form):
       z <- z - eta_i (D + mu_i)^-1 [U^T W (U z - y) + mu_i (z - x)],  D = U^T W 1
  M  one Gauss-Newton step of every non-reference frame's affine (Eq.7, J^T W J), geometry changes
  P  bounded residual prior pull  x = z + alpha_j N(z)  (alpha in (0,1), zero-init tail)
  R  robust-weight refresh against the current z (Cauchy, k sigma)
  B  one Gauss-Newton step of the local 16 px block field d_k (2 values per block per frame, on top of the affine):
       lumped block normal equations H_b = sum_i W_i w_b(u_i) g_i g_i^T, r_b = sum_i W_i w_b(u_i) g_i r_i
       (g_i = d fwd_i / d translation, w_b = the clamped bilinear block weight at the sample centre), ridge
       field_ridge x the frame's mean block trace / 2, step clamped to field_max LR px; GPU v2_jacblk.comp
  |  iteration separator (cosmetic)
mu_i, eta_i, alpha_j, gamma_j are learned per token occurrence. The last token must be P (the deliverable
is a bounded pull); every other P is followed by a Z (plan §0 schedule rule) -- checked in parse().

Weights W (lite deviation group 1): inverse variance (a m + b) / (a yhat + b) with yhat = U z (model, not
noisy y) and m = mean(z0) (one scalar per tile), x clip mask, x Cauchy robust factor 1 / (1 + (r / (k sigma))^2).
Validity + clip (+ inverse variance) only until the first M; robust after every M / R.
Prior N: bias-free narrow ResUNet (gain-equivariant), input [z/m, gamma sigma(z)/m, coverage s^2/K], residual out.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ops_v2 import OpsV2, gn_step, feature_lk


def parse(schedule):
    toks = [c for c in schedule if c != '|']
    if not toks or toks[-1] != 'P':
        raise ValueError('schedule must end with P (final bounded pull)')
    for i, c in enumerate(toks[:-1]):
        if c not in 'ZMPRLB':
            raise ValueError(f'bad token {c}')
        if c == 'P' and 'Z' not in toks[i + 1:]:
            raise ValueError('a non-final P must be followed by a Z')
    return toks


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = nn.Conv2d(c, c, 3, padding=1, bias=False)
        self.b = nn.Conv2d(c, c, 3, padding=1, bias=False)

    def forward(self, x):
        return x + self.b(F.relu(self.a(x)))


class TinyUNet(nn.Module):
    """Bias-free narrow ResUNet restricted to the ops of tools/merge/lkr-lite unet_conv.comp (no new kernel):
    3x3 zero-pad conv stride 1 / 2 (= Conv2d(k3, s2, p1)), 2x2 stride-2 transposed conv, skip-add before ReLU.
    `levels` scales (plan §3: 3 scales), one resblock per level down and up; width a multiple of 8 (fp16 blocks).
    Packed like Lite's UNet: 2x2 space-to-depth in (cin*4 ch), depth-to-space out (cout*4), so every conv runs on a
    quarter of the HR pixels (the pack / unpack shaders do the shuffles)."""

    def __init__(self, cin=5, cout=3, width=16, levels=3, widths=None):
        super().__init__()
        self.levels = levels
        # widths: per level (2026-12-20 detail work: coarse levels wider = texture capacity at 1/4 and 1/16 of the cost)
        w = list(widths) if widths else [width] * levels
        assert len(w) == levels and all(c % 8 == 0 for c in w)
        self.head = nn.Conv2d(cin * 4, w[0], 3, padding=1, bias=False)
        self.enc = nn.ModuleList(ResBlock(w[l]) for l in range(levels - 1))
        self.down = nn.ModuleList(nn.Conv2d(w[l], w[l + 1], 3, stride=2, padding=1, bias=False)
                                  for l in range(levels - 1))
        self.body = ResBlock(w[-1])
        L = levels - 1   # up[i] / dec[i]: level L - i -> L - i - 1
        self.up = nn.ModuleList(nn.ConvTranspose2d(w[L - i], w[L - i - 1], 2, stride=2, bias=False) for i in range(L))
        self.dec = nn.ModuleList(ResBlock(w[L - i - 1]) for i in range(L))
        self.tail = nn.Conv2d(w[0], cout * 4, 3, padding=1, bias=False)
        nn.init.zeros_(self.tail.weight)                  # worst case at init = no-prior solver

    def forward(self, x):
        h, w = x.shape[-2:]
        m = 2 ** self.levels
        x = F.pad(x, (0, (-w) % m, 0, (-h) % m))           # graph tiles are multiples of m: no pad there
        x = self.head(F.pixel_unshuffle(x, 2))
        skips = []
        for e, d in zip(self.enc, self.down):
            x = e(x)
            skips.append(x)
            x = d(x)
        x = self.body(x)
        for u, d, s in zip(self.up, self.dec, reversed(skips)):
            x = d(u(x) + s)
        return F.pixel_shuffle(self.tail(x), 2)[..., :h, :w]


def feature_lk_multi(ref, mov, p0, levels=4, iters=3, ridge=1e-6, sig=None, robust_k=3.0):
    """feature_lk over C channels (normal equations summed over channels). ref (C,h,w), mov (B,C,h,w).
    sig (B,h,w): noise std of mov - ref(W u) per pixel (level 0) -> Cauchy IRLS weights (k sigma); halves per level."""
    from ops_v2 import FeatureWarp, _downsample2
    pyr = [(ref, mov)]
    for _ in range(levels - 1):
        r, m = pyr[-1]
        pyr.append((_downsample2(r), _downsample2(m)))
    scale = 2.0 ** (levels - 1)
    p = torch.cat([p0[:, :2], p0[:, 2:3] / scale, p0[:, 3:5], p0[:, 5:6] / scale], 1)
    B, C = mov.shape[:2]
    for lv in range(levels - 1, -1, -1):
        r, m = pyr[lv]
        sg = None if sig is None else sig(r[0], m[:, 0], lv)      # (B, h, w); sig(ref, mov, level) callable
        fw = FeatureWarp(r.shape[-2], r.shape[-1], dtype=r.dtype, device=r.device)
        # about the level centre c (conditioning): q = A u + t = A (u - c) + c + t', t' = t + (A - I) c
        cx, cy = r.shape[-1] / 2.0, r.shape[-2] / 2.0
        uxc, uyc = fw.ux - cx, fw.uy - cy
        for _ in range(iters):
            Js, rs = [], []
            for c in range(C):
                val, dx, dy, valid = fw.sample(r[c], p)
                J = (torch.stack([dx * uxc, dx * uyc, dx, dy * uxc, dy * uyc, dy], -1) * valid[..., None]).reshape(B, -1, 6)
                res = ((m[:, c] - val) * valid).reshape(B, -1)
                if sg is not None:
                    sw = (1 / (1 + (res / (robust_k * sg.reshape(B, -1))) ** 2)).detach().sqrt()
                    J, res = J * sw[..., None], res * sw
                Js.append(J); rs.append(res)
            dq = gn_step(torch.cat(Js, 1), torch.cat(rs, 1), ridge)          # in centred parameters (A, t')
            # back to p: A += dA, t = t' - (A - I) c with t' += dt'  =>  t += dt' - dA c
            p = torch.stack([p[:, 0] + dq[:, 0], p[:, 1] + dq[:, 1], p[:, 2] + dq[:, 2] - dq[:, 0] * cx - dq[:, 1] * cy,
                             p[:, 3] + dq[:, 3], p[:, 4] + dq[:, 4], p[:, 5] + dq[:, 5] - dq[:, 3] * cx - dq[:, 4] * cy], 1)
        if lv:
            p = torch.cat([p[:, :2], p[:, 2:3] * 2, p[:, 3:5], p[:, 5:6] * 2], 1)
    return p


def low_pass(x, B):
    """(C, H, W) -> B x B block means, bilinear back to H x W (half-block centres, edge clamp) = v2_nlow.comp + v2_pull."""
    lo = F.avg_pool2d(x[None], B)
    return F.interpolate(lo, size=x.shape[-2:], mode='bilinear', align_corners=False)[0]


class RejNet(nn.Module):
    """P3b learned rejection (Lecouat 2022 g_rho, learned): per frame and LR sample a logit correction to the Cauchy
    weight from 4 detached features: log1p(e), e = r^2 / var; its mean over frames (aliasing / model error shows in
    every frame, motion in some); log1p(texture / var) of the prediction (same-colour steps, CFA period); clipped.
    Zero-init output = the hand Cauchy weight exactly. The reference frame keeps the Cauchy weight."""

    def __init__(self, ch=8):
        super().__init__()
        self.a = nn.Conv2d(4, ch, 3, padding=1)
        self.b = nn.Conv2d(ch, ch, 3, padding=2, dilation=2)
        self.c = nn.Conv2d(ch, 1, 1)
        nn.init.zeros_(self.c.weight); nn.init.zeros_(self.c.bias)

    def forward(self, f):                    # (K, 4, h, w) -> (K, h, w) logit correction
        return self.c(F.relu(self.b(F.relu(self.a(f)))))[:, 0]


class LiteV2(nn.Module):
    def __init__(self, schedule='ZZM|ZZMP|ZZP', width=16, levels=3, robust_k=2.0, censor=False, feat=0, feat_width=8,
                 feat_levels=2, lk_levels=3, lk_iters=3, lk_robust=0.0, lowlock=0, rej=0, field_ridge=0.1, field_max=1.0, widths=None):
        super().__init__()
        self.toks = parse(schedule)
        self.schedule = schedule
        nz = self.toks.count('Z')
        npri = self.toks.count('P')
        self.prior = TinyUNet(5, 3, width, levels, widths)
        # mu grows along the schedule (HQS), eta ~ 1 (Jacobi-normalised step is stable for eta < 2)
        self.log_mu = nn.Parameter(torch.linspace(math.log(0.02), math.log(0.5), nz))
        self.log_eta = nn.Parameter(torch.zeros(nz))
        self.logit_alpha = nn.Parameter(torch.full((npri,), 2.0))
        self.log_gamma = nn.Parameter(torch.zeros(npri))
        self.robust_k = robust_k
        self.rej = RejNet(rej) if rej else None   # P3b learned rejection (None = Cauchy only)
        self.lowlock = lowlock      # > 0: the prior's change loses its B x B block-mean low-pass (no colour casts)
        # censor: a clipped sample counts only while the model predicts below the clip (lower bound, censored data)
        self.censor = censor
        # P3 (plan §0.8, Lecouat 2022 §4.2-4.3): token L = multi-scale forward-additive LK on per-frame feature maps
        # (lk_levels scales x lk_iters GN iterations). feat = channels of a tiny U-Net on the CFA-free grey; 0 = LK on
        # the grey itself (the 2021 init LK). Trained end to end through the solve.
        self.feat = TinyUNet(1, feat, feat_width, feat_levels) if feat else None
        self.lk_levels, self.lk_iters, self.lk_robust = lk_levels, lk_iters, lk_robust
        self.field_ridge, self.field_max = field_ridge, field_max   # token B (no learned parameters)

    def weights(self, ops, z, y, a, b, clip, robust, m):
        """W = valid clip (a m + b) / (a yhat + b) [/ (1 + (r / (k sigma))^2)]: inverse variance scaled to 1 at
        the tile level m (one scalar per tile, no per-iteration reduction on the GPU)."""
        yhat = ops.fwd(z)
        var = a * yhat.clamp_min(0) + b
        w = ops.valid * (a * m + b) / var
        cy = None
        if robust:
            r = yhat - y * ops.valid
            cy = 1 / (1 + (r / (self.robust_k * var.sqrt())) ** 2)
            w = w * cy
        if self.censor:
            tau = math.sqrt(max(a + b, 1e-12))             # noise std at white: soft active set (smooth, GPU-stable)
            clip = clip + (1 - clip) * torch.sigmoid((1.0 - yhat) / tau)
        W = (w * clip).detach()
        if robust and self.rej is not None:
            W = W * self.rej_factor(yhat.detach(), r.detach(), var.detach(), cy.detach(), y, ops)
        return W

    def rej_factor(self, yhat, r, var, cy, y, ops):
        """sigmoid(logit(cauchy) + net) / cauchy on the non-reference frames (1 on the reference)."""
        K = y.shape[0]
        e = (r * r / var) * ops.valid
        le = torch.log1p(e)
        P = 2 * self._cfa_block
        yp = F.pad(yhat[:, None], (0, P, 0, P), mode='replicate')[:, 0]
        tx = (yp[:, :-P, P:] - yhat) ** 2 + (yp[:, P:, :-P] - yhat) ** 2
        f = torch.stack([le, le.mean(0, keepdim=True).expand_as(le), torch.log1p(tx / var), (y >= 1).float()], 1)
        c = cy.clamp(1e-4, 1 - 1e-4)
        wn = torch.sigmoid(torch.log(c / (1 - c)) + self.rej(f))
        fac = wn / c
        keep = torch.ones(K, 1, 1, dtype=y.dtype, device=y.device)
        keep[self._k0] = 0
        return fac * keep + (1 - keep)

    def grey(self, y, clip, gain, cfa_block, mw):
        """CFA-free grey per frame (K,h,w): a 2B x 2B box always holds 1 R : 2 G : 1 B (Bayer, Quad, 4x4), over the
        unclipped samples, / exposure gain, / the image level (gain equivariant)."""
        B = 2 * cfa_block
        wt = clip
        num = F.avg_pool2d(F.pad((y * wt)[:, None], (B // 2 - 1, B // 2, B // 2 - 1, B // 2), mode='replicate'), B, 1)[:, 0]
        den = F.avg_pool2d(F.pad(wt[:, None], (B // 2 - 1, B // 2, B // 2 - 1, B // 2), mode='replicate'), B, 1)[:, 0]
        g = 1.0 if gain is None else gain[:, None, None]
        return num / den.clamp_min(1e-3) / g / mw

    def lk_motion(self, y, clip, gain, cfa_block, mw, p, k0):
        f = self.grey(y, clip, gain, cfa_block, mw)
        if self.feat is not None:
            f = self.feat(f[:, None])                      # (K, C, h, w)
        else:
            f = f[:, None]
        K = y.shape[0]
        idx = [k for k in range(K) if k != k0]
        pn = p.clone()
        # multi-channel LK = the channels' normal equations summed: run per channel stacked as extra rows
        C = f.shape[1]
        ref = f[k0]                                        # (C, h, w)
        mov = f[idx]                                       # (K-1, C, h, w)
        pk = p[idx]
        sig = None
        if self.feat is None and self.lk_robust > 0:
            # grey noise: var(sample) = a x + b over n = (2B)^2 box samples, / (g mw)^2; difference of two -> x 2
            g = torch.ones(K, device=y.device, dtype=y.dtype) if gain is None else gain
            n = float((2 * cfa_block) ** 2)
            a_, b_ = float(self._a), float(self._b)
            gm, g0 = g[idx].reshape(-1, 1, 1), g[k0]
            # per level, from that level's grey (v2_lkjac.comp): var(v) = a max(v,0) / (n g mw) + b / (n g^2 mw^2), / 4^l
            def sig(r, m_, lv):
                var = lambda v, gg: a_ * v.clamp_min(0) / (n * gg * mw) + b_ / (n * gg * gg * mw * mw)
                return ((var(m_, gm) + var(r[None], g0)) / 4.0 ** lv).sqrt()
        pk = feature_lk_multi(ref, mov, pk, levels=self.lk_levels, iters=self.lk_iters, sig=sig, robust_k=self.lk_robust)
        pn[idx] = pk
        return pn

    def prior_pull(self, j, z, cov, a, b, K, s, m):
        sig = (a * z.mean(0, keepdim=True).clamp_min(0) + b).sqrt()
        inp = torch.cat([z / m, self.log_gamma[j].exp() * sig / m, cov.mean(0, keepdim=True) * (s * s / K)], 0)
        alpha = torch.sigmoid(self.logit_alpha[j])
        N = self.prior(inp[None])[0]
        if self.lowlock:
            N = N - low_pass(N, self.lowlock)
        return z + alpha * (N * m)

    def block_step(self, ops, z, y, W, fld, k0):
        """Token B: one lumped Gauss-Newton step of the 16 px block field (see the module docstring)."""
        K, nby, nbx, _ = fld.shape
        h, w, LB = ops.h, ops.w, ops.LB
        rr = (ops.fwd(z) - y * ops.valid).reshape(K, -1)
        J = ops.jacobian(z)
        gx, gy = J[..., 2], J[..., 5]
        Wd = W.detach().reshape(K, -1)
        cx = (torch.arange(w, dtype=z.dtype, device=z.device) + 0.5) / LB - 0.5
        cy = (torch.arange(h, dtype=z.dtype, device=z.device) + 0.5) / LB - 0.5
        def axis(c, n):
            fl = torch.floor(c); f = c - fl; i0 = fl.long()
            return i0.clamp(0, n - 1), (i0 + 1).clamp(0, n - 1), 1 - f, f
        x0, x1, wx0, wx1 = axis(cx, nbx)
        y0, y1, wy0, wy1 = axis(cy, nby)
        sums = z.new_zeros(K, nby * nbx, 5)
        q = torch.stack([Wd * gx * gx, Wd * gx * gy, Wd * gy * gy, Wd * gx * rr, Wd * gy * rr], -1)   # (K, hw, 5)
        for yy, wy in ((y0, wy0), (y1, wy1)):
            for xx, wx in ((x0, wx0), (x1, wx1)):
                idx = (yy[:, None] * nbx + xx[None, :]).reshape(-1)
                wb = (wy[:, None] * wx[None, :]).reshape(-1)
                sums = sums.index_add(1, idx, q * wb[None, :, None])
        hxx, hxy, hyy, bx, by = sums.unbind(-1)
        lam = self.field_ridge * 0.5 * (hxx + hyy).mean(1, keepdim=True) + 1e-12
        a11, a22 = hxx + lam, hyy + lam
        det = a11 * a22 - hxy * hxy
        dx = (a22 * bx - hxy * by) / det
        dy = (a11 * by - hxy * bx) / det
        d = torch.stack([dx, dy], -1).clamp(-self.field_max, self.field_max).reshape(K, nby, nbx, 2)
        keep = torch.ones(K, 1, 1, 1, dtype=z.dtype, device=z.device)
        keep[k0] = 0
        return fld - d * keep

    def forward(self, y, p0, z0, s, a, b, cfa=(1, 0, 0), clip=None, k0=0, use_prior=True, trace=False, level=None, gain=None,
                field=None):
        """y (K,h,w) original block-CFA samples, p0 (K,6) coarse motion, z0 (3,sh,sw) seed from the Bayer
        view (the only place the view enters), a/b fitted noise model, clip (K,h,w) 1 = unclipped."""
        K, h, w = y.shape
        ops = OpsV2(h, w, s, *cfa, dtype=y.dtype, device=y.device)
        clip = torch.ones_like(y) if clip is None else clip
        p, z = p0, z0
        x = z0
        m = z0.mean().clamp_min(1e-4).detach()     # tile level: the only normaliser (gain equivariance)
        mw = m if level is None else torch.as_tensor(float(level), dtype=y.dtype, device=y.device).clamp_min(1e-4)
        # mw = data-weight level: per tile (old) or one per image (the reference median, seam-free on device)
        self._cfa_block, self._k0 = cfa[0], k0
        fld = field   # (K, nby, nbx, 2) LR px on top of the affine (Lite front end); B tokens refine it
        if fld is None and 'B' in self.toks:
            fld = z0.new_zeros(K, (h + ops.LB - 1) // ops.LB, (w + ops.LB - 1) // ops.LB, 2)
        self.field_out = fld
        ops.setup(p, field=fld, gain=gain)   # gain (K,) = exposure / reference exposure (Lecouat 2022 Eq. 4); None = same exposure
        # plan §4: validity + clip (+ inverse-variance) weights until geometry settles; robust after M
        W = self.weights(ops, z, y, a, b, clip, False, mw)
        D = ops.coverage(W)
        iz = ip = 0
        log = []
        for tok in self.toks:
            if tok == 'Z':
                mu, eta = self.log_mu[iz].exp(), self.log_eta[iz].exp()
                r = ops.fwd(z) - y * ops.valid
                g = ops.adj(r * W)
                z = z - eta * (g + mu * (z - x)) / (D + mu)
                iz += 1
            elif tok == 'M':
                rr = (ops.fwd(z) - y * ops.valid).reshape(K, -1)
                J = ops.jacobian(z)
                sw = W.detach().reshape(K, -1).sqrt()   # weights are constants in the GN step (sqrt: inf grad at 0)
                dp = gn_step(J * sw[..., None], rr * sw, ridge=1e-6)
                keep = torch.ones(K, 1, dtype=p.dtype, device=p.device)
                keep[k0] = 0
                p = p - dp * keep
                if trace:
                    log.append(p.detach().clone())
                ops.setup(p, field=fld, gain=gain)
                W = self.weights(ops, z, y, a, b, clip, True, mw)
                D = ops.coverage(W)
            elif tok == 'L':
                self._a, self._b = a, b
                p = self.lk_motion(y, clip, gain, cfa[0], mw, p, k0)
                if trace:
                    log.append(p.detach().clone())
                ops.setup(p, field=fld, gain=gain)
                W = self.weights(ops, z, y, a, b, clip, True, mw)
                D = ops.coverage(W)
            elif tok == 'B':
                fld = self.block_step(ops, z, y, W, fld, k0)
                self.field_out = fld
                if trace:
                    log.append(fld.detach().clone())
                ops.setup(p, field=fld, gain=gain)
                W = self.weights(ops, z, y, a, b, clip, True, mw)
                D = ops.coverage(W)
            elif tok == 'R':
                W = self.weights(ops, z, y, a, b, clip, True, mw)
                D = ops.coverage(W)
            elif tok == 'P':
                x = self.prior_pull(ip, z, D, a, b, K, s, m) if use_prior else z
                ip += 1
                if trace:
                    log.append(x)
        return (x, p, log) if trace else x
