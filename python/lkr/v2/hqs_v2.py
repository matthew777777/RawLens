# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LK-R Lite v2 differentiable HQS reference (M0 draft, 2026-12-15).

One loop, two configurations (plan §1). Per iteration t, interleaved as in the paper:
  z-step   Lecouat'21 Eq.5  z <- z - eta_t [ U^T (U z - y) + mu_t (z - x) ]        (paper)
           lite             z <- z - (D + mu_t)^-1 eta_t [ U^T W (U z - y) + mu_t (z - x) ], D = U^T W 1
           HDR (TOG'22 Eq.9) same with W = w^2 and A_k = gain_k U_k (gain applied once in fwd,
                             once in adj = the transpose of A_k).
  motion   Eq.7  p_k <- p_k - (J^T J)^-1 J^T r,  r = U_{p^{t-1}} z^t - y,  J = dU/dp z^t
           (lite: J^T W J, W the same data weights). Reference k0 is kept fixed (gauge).
  x-step   x = prior(z [, gamma_t])  -- caller-supplied prox (paper mode: CNN every iteration).

Notation (plan §8.7 recheck item, fixed here): this file uses the ICCV'21 names.
  ICCV'21:  mu = HQS penalty, eta = z step.         (Eq.4/5)
  TOG'22:   eta = HQS penalty, delta = z step, gamma = prior input plane. (Eq.8/9/11)
  hdr_hqs.py: log_penalty (= '22 eta = our mu), log_step (= '22 delta = our eta), gamma.
So TOG'22 Eq.9 "eta(z - x)" is our mu_t, and its "delta" is our eta_t.

The solve data are the ORIGINAL block-CFA samples only; `view` (Bayer remosaic) enters only
through the seed (plan §1); `data_gradient` has no view argument by construction.
"""
import torch

from ops_v2 import OpsV2, gn_step


def data_gradient(ops, z, y, wsq=None):
    """U^T W (U z - y) and the weighted residual energy. wsq: (K,h,w) or None (= paper, W = 1)."""
    r = ops.fwd(z) - y * ops.valid
    rw = r if wsq is None else r * wsq
    return ops.adj(rw), 0.5 * (r * rw).sum()


def motion_step(ops, z, y, p, k0=0, wsq=None, field=None, gain=None):
    """Eq.7 GN step for all frames at once, reference k0 fixed. Returns new p."""
    ops.setup(p, field, gain)
    r = (ops.fwd(z) - y * ops.valid).reshape(ops.K, -1)
    J = ops.jacobian(z)
    if wsq is not None:
        sw = wsq.reshape(ops.K, -1).sqrt()
        J, r = J * sw[..., None], r * sw
    dp = gn_step(J, r)
    keep = torch.ones(ops.K, 1, dtype=p.dtype, device=p.device)
    keep[k0] = 0
    return p - dp * keep


def unrolled_v2(y, p, z0, prior, s, mu, eta, *, refine_motion=True, gamma=None, z_steps=1,
                cfa_block=1, cfa_dx=0, cfa_dy=0, wsq=None, jacobi=False, gain=None, field=None,
                k0=0, motion_weights=False):
    """Paper mode: wsq=None, jacobi=False, z_steps=1 (== lkr_torch.unrolled; checked in
    m0_parity). Lite mode: wsq (inverse-variance x robust), jacobi=True, z_steps=2.
    HDR: gain=(dt_k/dt_k0), wsq=w^2 (TOG'22 Eq.9), k0 = select_k0(dt)."""
    if len(mu) != len(eta) or not len(mu):
        raise ValueError('mu/eta must have equal nonzero length')
    if bool((mu <= 0).any()) or bool((eta <= 0).any()):
        raise ValueError('positive schedules required')
    if z_steps < 1 or (gamma is not None and len(gamma) != len(mu)):
        raise ValueError('positive z_steps and one gamma per iteration required')
    ops = OpsV2(y.shape[-2], y.shape[-1], s, cfa_block, cfa_dx, cfa_dy, dtype=y.dtype, device=y.device)
    z = x = z0
    trace = {'reference_rgb': z0}
    for t in range(len(mu)):
        ops.setup(p, field, gain)
        if jacobi:
            # Hessian diagonal bound of 1/2||U z - y||_W^2 + mu/2||z - x||^2 is D + mu (rows of U
            # sum to 1): plan §1 wrote D^-1 alone, which freezes HR pixels no sample covers (D = 0).
            Dinv = 1.0 / (ops.coverage(wsq) + mu[t])
        for _ in range(z_steps):
            g, energy = data_gradient(ops, z, y, wsq)
            step = g + mu[t] * (z - x)
            z = z - eta[t] * (Dinv * step if jacobi else step)
        if refine_motion and len(p) > 1:
            p = motion_step(ops, z, y, p, k0, wsq if motion_weights else None, field, gain)
        prior_input = z if gamma is None else torch.cat((z, gamma[t].expand_as(z[:1])))
        x = prior(prior_input[None])[0]
        trace.update({f'iter{t}_z': z, f'iter{t}_x': x, f'iter{t}_motion': p,
                      f'iter{t}_gradient': g, f'iter{t}_energy': energy})
    return x, p, trace
