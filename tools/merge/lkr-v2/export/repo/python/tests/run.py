#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Checks of the Python version, no photos and no GPU needed (about 20 s): python python/tests/run.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'python'))
import numpy as np
import torch

import burst
from ops_v2 import OpsV2

torch.manual_seed(3)


def geometry(K):
    p = torch.tensor([[1., 0, 0, 0, 1, 0]], dtype=torch.float64).repeat(K, 1)
    return p + torch.randn_like(p) * torch.tensor([2e-3, 2e-3, 1.5, 2e-3, 2e-3, 1.5], dtype=torch.float64)


def test_adjoint():
    """<U z, r> = <z, U^T r>: the gradient of the solve is the exact transpose of the camera model."""
    for s in (1, 2):
        ops = OpsV2(24, 32, s).setup(geometry(4))
        z, r = torch.randn(3, 24 * s, 32 * s, dtype=torch.float64), torch.randn(4, 24, 32, dtype=torch.float64)
        u, v = (ops.fwd(z) * r).sum(), (z * ops.adj(r)).sum()
        assert abs(u - v) < 1e-10 * abs(u), (s, u, v)


def test_motion_jacobian():
    """Derivatives with respect to the motion against finite differences."""
    for s in (1, 2):
        p, z, h = geometry(3), torch.randn(3, 24 * s, 32 * s, dtype=torch.float64), 1e-7
        ops = OpsV2(24, 32, s)
        J = ops.setup(p).jacobian(z)
        valid = ops.valid
        for i in range(6):
            d = torch.zeros_like(p); d[:, i] = h
            up = ops.setup(p + d).fwd(z); ok = valid * ops.valid
            down = ops.setup(p - d).fwd(z); ok = (ok * ops.valid).reshape(3, -1)
            fd = ((up - down) / (2 * h)).reshape(3, -1)
            e = ((fd - J[..., i]).abs() * ok).median()
            assert e < 1e-5 * J[..., i].abs().max(), (s, i, float(e))


def test_noise():
    """The noise model comes from the frame itself."""
    rng = np.random.default_rng(0)
    clean = np.tile(np.linspace(.02, .6, 512), (512, 1))
    a, b = burst.noise_model((clean + rng.normal(size=clean.shape) * np.sqrt(3e-4 * clean + 2e-6)).astype(np.float32))
    for x in (.05, .3):
        assert abs((a * x + b) / (3e-4 * x + 2e-6) - 1) < .15, (a, b)


def test_merge():
    """The merge of a drawn scene is closer to the truth than one frame."""
    for s, gain in ((1, .1), (2, 3.)):
        y, p, a, b, truth = burst.synthetic(s)
        z, one = burst.merge(y, p, s, a, b, ROOT / 'models/lkr_v2.hgf.bin', sharpen=False)
        q1, q = burst.psnr(one, truth), burst.psnr(z, truth)
        print(f'  {s}x: one frame {q1:.2f} dB, merged {q:.2f} dB')
        assert q > q1 + gain


if __name__ == '__main__':
    failed = 0
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            try:
                test(); print('ok  ', name)
            except AssertionError as e:
                failed += 1; print('FAIL', name, e)
    sys.exit(bool(failed))
