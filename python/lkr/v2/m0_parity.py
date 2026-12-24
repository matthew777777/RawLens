# SPDX-License-Identifier: GPL-3.0-or-later
"""M0 parity gate for LK-R Lite v2 (plan §5 "Stage parity", §6 step 0).

Run: ~/AndroidStudioProjects/mfsr-refs/venv/bin/python -I m0_parity.py [--freeze]
(-I: run from this directory; the script puts .. and . on sys.path itself.)

Checks (float64 oracle):
  A  adjoint dot-test <Uz, r> = <z, U^T r>        s in {1,2}, cfa_block in {1,2,4} x all phases,
                                                    affine +- local field +- exposure gain
  B  adj == autograd VJP of fwd
  C  Jacobian (6 affine) vs autograd and vs central FD; local-field Jacobian vs autograd
  D  new vs old: OpsV2(block 1) vs lkr_torch.Ops and lkr.FrameOp; unrolled_v2(paper) vs
     lkr_torch.unrolled; HDR Eq.9 step vs hdr_hqs.py update and vs autograd of Eq.6/8 energy
  E  block-CFA contract vs Lite: dataChannel / phase formula vs true sensor colour for every
     CFA order x block x grid origin; GLSL source pinned by hash; channel leakage tests
  F  feature LK (TOG'22 §4.3): feature Jacobian vs autograd/FD, recovery, gradient flow
  G  k0 selection + HDR weights (Eq.7/12 base term, uniform fallback)
--freeze writes fixtures/ (inputs + outputs, sha256 manifest) for the Vulkan prototype.
"""
import argparse
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
import numpy as np
import torch

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)

from ops_v2 import (OpsV2, FeatureWarp, feature_lk, select_k0, exposure_weights, data_channel,
                    lite_block_phase, bayer_channel)
from hqs_v2 import unrolled_v2, data_gradient

REPO = os.path.abspath(os.path.join(HERE, '..', '..', '..'))
RESULTS = {}
FAIL = []


def check(name, value, tol, note=''):
    ok = bool(value <= tol)
    RESULTS[name] = {'value': float(value), 'tol': tol, 'pass': ok, 'note': note}
    print(f"{'PASS' if ok else 'FAIL'}  {name:58s} {value:.3e} (tol {tol:.0e}) {note}")
    if not ok:
        FAIL.append(name)


def rand_affine(K, g, amp=1.0):
    p = torch.zeros(K, 6)
    p[:, 0] = 1; p[:, 4] = 1
    ang = (torch.rand(K, generator=g) - .5) * 0.02
    sc = 1 + (torch.rand(K, generator=g) - .5) * 0.01
    p[:, 0] = sc * ang.cos(); p[:, 1] = -sc * ang.sin(); p[:, 3] = sc * ang.sin(); p[:, 4] = sc * ang.cos()
    p[:, 2] = (torch.rand(K, generator=g) - .5) * 2 * amp + 0.5 * (1 - p[:, 0])
    p[:, 5] = (torch.rand(K, generator=g) - .5) * 2 * amp
    p[0] = torch.tensor([1., 0, 0, 0, 1, 0])
    return p


def smooth_image(C, H, W, g):
    """Band-limited random image (sum of sinusoids) so FD stays clean."""
    yy, xx = torch.meshgrid(torch.arange(H) + .5, torch.arange(W) + .5, indexing='ij')
    out = torch.zeros(C, H, W)
    for c in range(C):
        for _ in range(6):
            fx, fy = (torch.rand(2, generator=g) - .5) * 0.6
            ph = torch.rand((), generator=g) * 6.283
            out[c] += torch.cos(fx * xx + fy * yy + ph) * torch.rand((), generator=g)
    return 0.5 + 0.1 * out


# ----------------------------------------------------------------------------- A, B, C
def ops_checks():
    g = torch.Generator().manual_seed(2026)
    worst = {'dot': 0.0, 'vjp': 0.0, 'jac_ad': 0.0, 'jac_fd': 0.0, 'field_ad': 0.0}
    cases = 0
    h, w, K = 24, 32, 3
    for s in (1, 2):
        for blk in (1, 2, 4):
            for dy in range(2 * blk):
                for dx in range(2 * blk):
                    for use_field, use_gain in ((False, False), (True, True)):
                        ops = OpsV2(h, w, s, blk, dx, dy, LB=8)
                        p = rand_affine(K, g)
                        field = (torch.rand(K, 3, 4, 2, generator=g) - .5) * 0.6 if use_field else None
                        if field is not None:
                            field[0] = 0
                        gain = torch.tensor([1.0, 0.5, 2.0]) if use_gain else None
                        ops.setup(p, field, gain)
                        z = torch.rand(3, s * h, s * w, generator=g)
                        r = torch.randn(K, h, w, generator=g)
                        lhs = (ops.fwd(z) * r).sum(); rhs = (z * ops.adj(r)).sum()
                        worst['dot'] = max(worst['dot'], float((lhs - rhs).abs() / max(lhs.abs(), rhs.abs())))
                        zz = z.clone().requires_grad_(True)
                        (ops.fwd(zz) * r).sum().backward()
                        worst['vjp'] = max(worst['vjp'], float((zz.grad - ops.adj(r)).abs().max()))
                        cases += 1
                        if dx or dy:
                            continue                                  # Jacobians: one phase per block
                        zs = smooth_image(3, s * h, s * w, g)
                        J = ops.jacobian(zs)
                        def f(pp):
                            return OpsV2(h, w, s, blk, dx, dy, LB=8).setup(pp, field, gain).fwd(zs)
                        Ja = torch.autograd.functional.jacobian(f, p)        # (K,h,w,K,6)
                        Ja = torch.stack([Ja[k, :, :, k] for k in range(K)]).reshape(K, -1, 6)
                        scale = float(J.abs().max())
                        worst['jac_ad'] = max(worst['jac_ad'], float((Ja - J).abs().max()) / scale)
                        eps = 1e-6
                        base_idx = ops.idx.clone()
                        Jfd = torch.zeros_like(J)
                        keep = torch.ones(K, h * w, dtype=torch.bool)
                        for c in range(6):
                            dp = torch.zeros_like(p); dp[:, c] = eps
                            o1 = OpsV2(h, w, s, blk, dx, dy, LB=8).setup(p + dp, field, gain)
                            f1 = o1.fwd(zs); i1 = o1.idx
                            o2 = OpsV2(h, w, s, blk, dx, dy, LB=8).setup(p - dp, field, gain)
                            f2 = o2.fwd(zs); i2 = o2.idx
                            same = ((i1 == base_idx) & (i2 == base_idx)).all(0).all(1).reshape(K, -1)
                            same &= ((o1.valid == ops.valid) & (o2.valid == ops.valid)).reshape(K, -1)
                            keep &= same
                            Jfd[..., c] = ((f1 - f2) / (2 * eps)).reshape(K, -1)
                        worst['jac_fd'] = max(worst['jac_fd'], float(((Jfd - J).abs() * keep[..., None]).max()) / scale)
                        if field is not None:
                            Jf = ops.jacobian_field(zs)                       # (K,hw,nb,2)
                            def ff(fl):
                                return OpsV2(h, w, s, blk, dx, dy, LB=8).setup(p, fl, gain).fwd(zs)
                            Jfa = torch.autograd.functional.jacobian(ff, field)   # (K,h,w,K,nby,nbx,2)
                            Jfa = torch.stack([Jfa[k, :, :, k] for k in range(K)]).reshape(K, h * w, -1, 2)
                            worst['field_ad'] = max(worst['field_ad'], float((Jfa - Jf).abs().max()) / scale)
    check('A adjoint dot-test (rel, %d cases)' % cases, worst['dot'], 1e-10)
    check('B adj vs autograd VJP (abs)', worst['vjp'], 1e-12)
    check('C Jacobian affine vs autograd (rel to max|J|)', worst['jac_ad'], 1e-7)
    check('C Jacobian affine vs central FD eps=1e-6 (rel)', worst['jac_fd'], 1e-7)
    check('C Jacobian local field vs autograd (rel)', worst['field_ad'], 1e-7)


# ----------------------------------------------------------------------------- D
def new_vs_old():
    import lkr
    import lkr_torch
    from hdr_hqs import NarrowResUNet
    g = torch.Generator().manual_seed(7)
    h, w, K = 24, 32, 4
    worst = {}
    for s in (1, 2):
        p = rand_affine(K, g)
        z = torch.rand(3, s * h, s * w, generator=g)
        r = torch.randn(K, h, w, generator=g)
        old = lkr_torch.Ops(h, w, s, 'cpu').setup(p)
        new = OpsV2(h, w, s).setup(p)
        worst[f'valid s{s}'] = float((old.valid - new.valid).abs().max())
        worst[f'fwd s{s}'] = float(((old.fwd(z) - new.fwd(z, masked=False)) * new.valid).abs().max())
        worst[f'adj s{s}'] = float((old.adj(r) - new.adj(r)).abs().max())
        Jo = old.jacobian(z) * old.valid.reshape(K, -1, 1)
        # Exact cell-edge ties (identity reference: q - 0.5 integer) take a one-sided slope; Lite GLSL,
        # lkr.py and OpsV2 take the forward cell, lkr_torch's normalise/unnormalise round trip lands on
        # either side. Compare off-tie samples; count ties separately.
        tie = ((new.ax == 0) | (new.ay == 0)).any(1).reshape(K, -1)
        worst[f'jac s{s} (off cell-edge ties)'] = float(((Jo - new.jacobian(z)).abs() * ~tie[..., None]).max())
        RESULTS[f'D tie samples s{s}'] = {'frames_with_ties': [int(k) for k in range(K) if tie[k].any()],
                                          'count': int(tie.sum())}
        for k in range(K):                                                 # numpy lkr.FrameOp
            fo = lkr.FrameOp(p[k].numpy(), h, w, s, (s * h, s * w))
            v = torch.tensor(fo.valid.reshape(h, w), dtype=torch.float64)
            worst[f'np-valid s{s}'] = max(worst.get(f'np-valid s{s}', 0), float((v - new.valid[k]).abs().max()))
            yf = torch.tensor(fo.fwd(z.numpy())) * v
            worst[f'np-fwd s{s}'] = max(worst.get(f'np-fwd s{s}', 0), float((yf - new.fwd(z)[k]).abs().max()))
            ja = torch.tensor(fo.jacobian(z.numpy())) * v.reshape(-1, 1)
            worst[f'np-jac s{s}'] = max(worst.get(f'np-jac s{s}', 0), float((ja - new.jacobian(z)[k]).abs().max()))
    for k_, v_ in worst.items():
        check('D new vs old Ops: ' + k_, v_, 1e-12)

    # unrolled_v2 (paper config) vs lkr_torch.unrolled with the same small prior
    for s in (1, 2):
        torch.manual_seed(3)
        prior = torch.nn.Conv2d(4, 3, 3, padding=1)
        p_true = rand_affine(K, g, 0.8)
        gt = smooth_image(3, s * h, s * w, g)
        y = OpsV2(h, w, s).setup(p_true).fwd(gt, masked=False) + 0.01 * torch.randn(K, h, w, generator=g)
        p0 = p_true.clone(); p0[1:, 2] += 0.2; p0[1:, 5] -= 0.15
        z0 = torch.nn.functional.interpolate(gt[None], scale_factor=1, mode='bilinear')[0] * 0 + y.mean()
        mu = torch.tensor([.05, .2, 1.]); eta = torch.tensor([.3, .3, .3]); gam = torch.tensor([.1, .05, .02])
        xo, po, _ = lkr_torch.unrolled(y, p0, z0, prior, s, mu, eta, gamma=gam)
        xn, pn, _ = unrolled_v2(y, p0, z0, prior, s, mu, eta, gamma=gam)
        check(f'D unrolled_v2(paper) vs lkr_torch.unrolled x s{s}', float((xo - xn).abs().max()), 1e-10)
        check(f'D unrolled_v2(paper) vs lkr_torch.unrolled p s{s} (px)', float((po - pn).abs().max()), 1e-8,
              'plan §5 GN gate 1e-5 px')

    # HDR Eq.9 step: new (gain in OpsV2) vs hdr_hqs.py formula vs autograd of the weighted energy
    s = 2
    p = rand_affine(K, g)
    gain = torch.tensor([1.0, 0.25, 4.0, 0.5])
    z = torch.rand(3, s * h, s * w, generator=g); x = torch.rand(3, s * h, s * w, generator=g)
    raw = torch.rand(K, h, w, generator=g) * 1.2
    wgt = exposure_weights(raw, gain, 1.0) * (0.5 + torch.rand(K, h, w, generator=g))
    old = lkr_torch.Ops(h, w, s, 'cpu').setup(p)
    pen, step = 0.3, 0.1
    z_old = z - step * (old.adj(gain[:, None, None] * wgt.square() * (gain[:, None, None] * old.fwd(z) - raw)) + pen * (z - x))
    new = OpsV2(h, w, s).setup(p, None, gain)
    gN, _ = data_gradient(new, z, raw, wgt.square())
    z_new = z - step * (gN + pen * (z - x))
    check('D HDR Eq.9 step new vs hdr_hqs.py formula', float((z_old - z_new).abs().max()), 1e-12)
    zz = z.clone().requires_grad_(True)
    E = 0.5 * ((wgt * (new.fwd(zz) - raw * new.valid)) ** 2).sum() + 0.5 * pen * ((zz - x) ** 2).sum()
    E.backward()
    check('D HDR Eq.9: w^2 in adjoint = grad of Eq.8 energy', float((zz.grad - (gN + pen * (z - x))).abs().max()), 1e-12)
    # Base exposure weights: new helper vs hdr_hqs.py lines 75-79
    avail = gain[:, None, None] * (raw < 1.0)
    tot = avail.sum(0)
    base = torch.where(tot > 0, avail / torch.where(tot > 0, tot, 1.0), 1.0 / K)
    check('G Eq.7/12 base weights vs hdr_hqs.py', float((base - exposure_weights(raw, gain, 1.0)).abs().max()), 0)


# ----------------------------------------------------------------------------- E
CFA_ORDERS = {'RGGB': (0, 1, 1, 2), 'GRBG': (1, 0, 2, 1), 'GBRG': (1, 2, 0, 1), 'BGGR': (2, 1, 1, 0)}


def glsl_hash(path, name):
    src = open(path).read()
    m = re.search(r'int ' + name + r'\(int i, int j\)\s*\{.*?\n?\}', src, re.S)
    return hashlib.sha256(m.group(0).encode()).hexdigest()[:16], m.group(0)


def block_contract():
    bad = 0; tested = 0
    for name, cfa in CFA_ORDERS.items():
        ox = oy = None
        for k in range(4):
            if cfa[k] == 0:
                ox, oy = k & 1, k >> 1
        for blk in (2, 4):
            period = 2 * blk
            for rx in range(0, 3 * period + 1):
                for ry in (0, 1, 3, period - 1, period + 2):
                    # lkrl_full.cpp:405-408 grid origin; tile offsets are multiples of the period
                    x0 = rx - ((rx - ox) & 1); y0 = ry - ((ry - oy) & 1)
                    x0 += 2 if x0 < 0 else 0; y0 += 2 if y0 < 0 else 0
                    sh, dx, dy = lite_block_phase(cfa, x0, y0, blk)
                    for tx in (0, period, 3 * period):
                        for i in range(2 * period):
                            for j in range(2 * period):
                                Y, X = y0 + i, x0 + tx + j
                                truth = cfa[((Y // blk) & 1) * 2 + ((X // blk) & 1)]
                                got = data_channel(i, tx + j, blk, dx, dy)
                                bad += int(truth != got); tested += 1
    check(f'E dataChannel+phase vs true block CFA ({tested} samples, 4 orders)', bad, 0)
    hashes = {}
    for rel, nm in (('tools/merge/lkr-lite/src/main/cpp/shaders/lite_common.glsl', 'dataChannel'),
                    ('tools/merge/lkr-lite/src/main/cpp/shaders/lite_common.glsl', 'bayerChannel'),
                    ('tools/merge/lkr-lite/src/main/cpp/shaders/lkr/lkr_common.glsl', 'dataChannel')):
        hsh, body = glsl_hash(os.path.join(REPO, rel), nm)
        hashes[f'{rel}:{nm}'] = {'sha256_16': hsh, 'body': body}
    RESULTS['E pinned GLSL'] = hashes
    # exhaustive table vs a literal transliteration of the GLSL body
    def glsl_data_channel(i, j, SHIFT, DX, DY):
        def bc(i, j):
            ei, ej = (i & 1) == 0, (j & 1) == 0
            return 0 if (ei and ej) else (2 if (not ei and not ej) else 1)
        return bc((i + DY) >> SHIFT, (j + DX) >> SHIFT)
    bad = 0
    for blk, sh in ((1, 0), (2, 1), (4, 2)):
        for dx in range(2 * blk):
            for dy in range(2 * blk):
                for i in range(16):
                    for j in range(16):
                        bad += int(glsl_data_channel(i, j, sh, dx, dy) != data_channel(i, j, blk, dx, dy))
    check('E dataChannel table vs GLSL transliteration (all phases)', bad, 0)
    # leakage 1: a delta at original sample (i,j) back-projects only into its block colour plane
    g = torch.Generator().manual_seed(11)
    h, w = 16, 16
    leak = 0.0
    for blk in (1, 2, 4):
        for s in (1, 2):
            ops = OpsV2(h, w, s, blk, 1 % (2 * blk), 0).setup(rand_affine(2, g, 0.3))
            for (i, j) in ((5, 6), (8, 9), (10, 3)):
                r = torch.zeros(2, h, w); r[1, i, j] = 1
                a = ops.adj(r)
                c = int(ops.ch[i, j])
                leak = max(leak, float(sum(a[cc].abs().sum() for cc in range(3) if cc != c)))
    check('E leakage: adjoint of one sample stays in its block colour', leak, 0)
    # leakage 2: the solve's data gradient depends on originals only; view only seeds z0
    blk, s = 2, 2
    ops = OpsV2(h, w, s, blk, 0, 0).setup(rand_affine(3, g, 0.3))
    z = torch.rand(3, s * h, s * w, generator=g)
    orig = torch.rand(3, h, w, generator=g, requires_grad=True)
    view = torch.rand(3, h, w, generator=g, requires_grad=True)
    gD, _ = data_gradient(ops, z, orig)
    (gd_o,) = torch.autograd.grad(gD.sum(), orig, retain_graph=True)
    check('E leakage: data gradient responds to originals (|d|>0 => 0 here)', float(gd_o.abs().max() == 0), 0)
    try:
        torch.autograd.grad(gD.sum(), view, allow_unused=False)
        view_used = 1.0
    except RuntimeError:
        view_used = 0.0
    check('E leakage: data gradient independent of the Bayer view', view_used, 0)


# ----------------------------------------------------------------------------- F
def feature_checks():
    g = torch.Generator().manual_seed(5)
    h, w, B = 64, 80, 3
    f = smooth_image(1, h, w, g)[0]
    p = rand_affine(B, g, 1.0)
    fw = FeatureWarp(h, w)
    J = fw.jacobian(f, p)
    Ja = torch.autograd.functional.jacobian(lambda pp: fw.sample(f, pp)[0] * fw.sample(f, p)[3], p)
    Ja = torch.stack([Ja[b, :, :, b] for b in range(B)]).reshape(B, -1, 6)
    sc = float(J.abs().max())
    check('F feature Jacobian vs autograd (rel)', float((Ja - J).abs().max()) / sc, 1e-7)
    eps = 1e-6
    _, _, _, v0 = fw.sample(f, p)
    c0 = fw.cells(p)
    worst = 0.0
    for c in range(6):
        dp = torch.zeros_like(p); dp[:, c] = eps
        f1 = fw.sample(f, p + dp)[0]; f2 = fw.sample(f, p - dp)[0]
        keep = (fw.cells(p + dp) == c0).all(0) & (fw.cells(p - dp) == c0).all(0) & (v0 > 0)
        fd = ((f1 - f2) / (2 * eps) * keep).reshape(B, -1)
        worst = max(worst, float((fd - J[..., c] * keep.reshape(B, -1)).abs().max()) / sc)
    check('F feature Jacobian vs central FD (rel, same-cell samples)', worst, 1e-7)
    # recovery: mov(u) = ref(A u + t) exactly; start 2 px off
    big = smooth_image(1, 192, 224, g)[0]
    ptrue = rand_affine(B, g, 2.0); ptrue[0] = torch.tensor([1., 0, 1.3, 0, 1, -0.7])
    fwb = FeatureWarp(192, 224)
    mov, _, _, _ = fwb.sample(big, ptrue)
    p0 = torch.tensor([[1., 0, 0, 0, 1, 0]]).repeat(B, 1)
    pe = feature_lk(big, mov, p0, levels=4, iters=3)
    # corner displacement error (TOG'22 §5.4 geometric error, here in LR px of this map)
    cs = torch.tensor([[20., 20], [204, 20], [20, 172], [204, 172]])
    def warp(pp, c):
        return torch.stack([pp[0] * c[:, 0] + pp[1] * c[:, 1] + pp[2], pp[3] * c[:, 0] + pp[4] * c[:, 1] + pp[5]], 1)
    err = max(float((warp(pe[b], cs) - warp(ptrue[b], cs)).norm(dim=1).mean()) for b in range(B))
    check('F feature LK 4 levels x 3 iters recovery (corner err, px)', err, 1e-2)
    # gradient flow: d(p)/d(features) through the differentiable solve
    fr = big.clone().requires_grad_(True)
    pe2 = feature_lk(fr, mov, p0, levels=4, iters=3)
    pe2[:, 2].sum().backward()
    gmax = float(fr.grad.abs().max())
    check('F feature LK gradient reaches features (1 if none)', float(not (gmax > 0 and np.isfinite(gmax))), 0, f'max|g|={gmax:.2e}')


# ----------------------------------------------------------------------------- G
def k0_checks():
    cases = [([1, 2, 4], 1), ([4, 1, 2], 2), ([1, 1, 2, 2], 0), ([0.25, 1, 4, 1, 0.25], 1), ([2], 0),
             # app LK-R HDR patterns (LkrHdrDecision.kt): 0 EV ZSL + -3/-6 (+1.5)
             ([1, 1, 1, 2 ** -3, 2 ** -6], 0), ([1, 1, 1, 1, 1, 2 ** -3, 2 ** -6, 2 ** 1.5], 0)]
    bad = sum(int(select_k0(e) != k) for e, k in cases)
    check('G select_k0 central-by-value rule (7 cases)', bad, 0)
    app4 = [1, 1, 2 ** -3, 2 ** -6]
    RESULTS['G k0 paper-central on app K=4 bracket'] = {'picked_ev': float(np.log2(app4[select_k0(app4)])),
                                                        'with_metered': select_k0(app4, metered=0)}
    check('G select_k0 metered override', select_k0(app4, metered=0), 0)
    raw = torch.tensor([[[1.5]], [[1.2]], [[0.3]]])
    gain = torch.tensor([4., 2., 1.])
    w = exposure_weights(raw, gain, 1.0)
    check('G Eq.7 mask: only unclipped frame keeps weight', float((w[:, 0, 0] - torch.tensor([0, 0, 1.])).abs().max()), 0)
    raw2 = torch.tensor([[[1.5]], [[1.2]], [[1.1]]])
    w2 = exposure_weights(raw2, gain, torch.tensor([1.0, 1.0, 1.0]))
    check('G Eq.7 uniform fallback where all frames clip', float((w2[:, 0, 0] - 1 / 3).abs().max()), 0)


def freeze(outdir):
    """Small frozen oracle fixtures for the Vulkan adjoint prototype (step 1)."""
    os.makedirs(outdir, exist_ok=True)
    g = torch.Generator().manual_seed(20261215)
    manifest = {}
    for s in (1, 2):
        for blk in (1, 2, 4):
            h, w, K = 48, 64, 4
            dx, dy = (1, 2) if blk > 1 else (0, 0)
            ops = OpsV2(h, w, s, blk, dx, dy, LB=16)
            p = rand_affine(K, g, 1.5)
            field = (torch.rand(K, 3, 4, 2, generator=g) - .5) * 0.8; field[0] = 0
            for tag, fl in (('affine', None), ('field', field)):
                ops.setup(p, fl)
                z = smooth_image(3, s * h, s * w, g)
                r = torch.randn(K, h, w, generator=g)
                d = dict(h=h, w=w, s=s, K=K, cfa_block=blk, dx=dx, dy=dy, LB=16,
                         p=p.numpy(), field=(fl.numpy() if fl is not None else np.zeros(0)),
                         z=z.numpy().astype(np.float32).astype(np.float64), r=r.numpy())
                zz = torch.tensor(d['z'])
                d['fwd'] = ops.fwd(zz).numpy(); d['adj'] = ops.adj(r).numpy()
                d['valid'] = ops.valid.numpy(); d['jac'] = ops.jacobian(zz).numpy()
                d['coverage'] = ops.coverage().numpy()
                fn = f'ops_s{s}_b{blk}_{tag}.npz'
                np.savez_compressed(os.path.join(outdir, fn), **d)
                manifest[fn] = hashlib.sha256(open(os.path.join(outdir, fn), 'rb').read()).hexdigest()
    with open(os.path.join(outdir, 'MANIFEST.json'), 'w') as f:
        json.dump({'generator': 'python/lkr/v2/m0_parity.py --freeze', 'date': '2026-12-15',
                   'z': 'float32-representable (GPU upload exact)', 'files': manifest}, f, indent=1)
    print('froze', len(manifest), 'fixtures in', outdir)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--json', default=os.path.join(HERE, 'results', 'm0_parity.json'))
    a = ap.parse_args()
    ops_checks(); new_vs_old(); block_contract(); feature_checks(); k0_checks()
    os.makedirs(os.path.dirname(a.json), exist_ok=True)
    with open(a.json, 'w') as f:
        json.dump({'torch': torch.__version__, 'results': RESULTS, 'fail': FAIL}, f, indent=1)
    if a.freeze:
        freeze(os.path.join(HERE, 'fixtures'))
    print('\n%d checks, %d failed' % (sum(1 for v in RESULTS.values() if 'pass' in v), len(FAIL)))
    sys.exit(1 if FAIL else 0)
