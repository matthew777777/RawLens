# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""steps_v2.py against the shipped steps (tools/merge/lkr-v2, target v2_steps). python steps_parity.py [LIBRARY]; exit 1 on a miss.
Each line: largest difference / largest change the step made; how much of the image the step changed (a step that does nothing proves nothing)."""
import ctypes as C
import os
import sys
from pathlib import Path

import numpy as np

import steps_v2 as P

HERE = Path(__file__).resolve()
KK = sorted(Path.home().glob('VulkanSDK/*/macOS/share/vulkan/icd.d/libkosmickrisp_icd.json'))   # the Mac driver used in development
if KK: os.environ.setdefault('VK_DRIVER_FILES', str(KK[-1]))
BUILDS = [HERE.parents[1] / 'vulkan/build'] + [q / 'tools/merge/lkr-v2/build/current' for q in HERE.parents[3:4]]
LIBS = [Path(sys.argv[1])] if len(sys.argv) > 1 else [q for b in BUILDS for q in b.glob('libv2_steps.*')]
if not LIBS: sys.exit('build the target v2_steps first')
L = C.CDLL(str(LIBS[0]))
F, I = C.c_float, C.c_int
fp = lambda a: a.ctypes.data_as(C.POINTER(F))
f32 = lambda a: np.ascontiguousarray(a, np.float32)
rng = np.random.default_rng(5)
A, B, LEVEL = 4e-4, 2e-6, 0.12
TOL = 2e-3
misses = 0


def report(name, c, p, before):
    global misses
    change = np.abs(p - before)
    d, m = np.abs(c - p).max(), change.max()
    bad = not (np.isfinite(c).all() and m > 0 and d <= TOL * m)
    misses += bad
    print(f"{'MISS' if bad else 'ok  '} {name:34s} {d / max(m, 1e-30):.1e}   changed {np.mean(change > 1e-3 * m):.0%}")


def scene(H, W, period, detail=True):
    """Dark to bright, an edge, stripes of `period` px, a checker, a bright speck."""
    y, x = np.mgrid[:H, :W]
    g = .01 + .25 * x / W + .1 * (y > H // 2)
    g = g + np.where((x > W // 2) & (y < H // 2), .05 * np.sign(np.sin(2 * np.pi * (x + .3) / period)), 0) + np.where(detail & (x < W // 4) & (y > 3 * H // 4), .03 * (-1.) ** (x + y), 0)
    if detail: g[H // 3, W // 3] = .9
    z = np.stack([g * .6, g, g * .8])
    return np.maximum(z + rng.normal(size=z.shape) * np.sqrt(A * z + B) * .4, 1e-4)


def images(s, h=96, w=112, K=12):
    H, W = s * h, s * w
    z = f32(scene(H, W, 2.6 * s))
    cov = np.full((3, H, W), K / (3 * s * s))
    cov[:, H // 4:H // 2, W // 8:W // 2] /= K                     # a mover: one frame left
    cov = f32(cov * rng.uniform(.8, 1.2, cov.shape))
    D, zd = cov.astype(float), z.astype(float)
    cr = dict(g=.2, sigma=1., q=0., kn=.2) if s == 1 else dict(g=.9, sigma=.85, q=0., kn=.2)   # v2_config.cpp
    for step, name, q in ((0, 'top_cut', P.top_cut(zd, s)), (1, 'shrink', P.shrink(zd, D, s, K, A, B, LEVEL)),
                          (2, 'contrast + pepper' if s == 2 else 'contrast', P.contrast(zd, D, s, A, B, **cr))):
        c = z.copy()
        assert L.v2_step_image(step, s, h, w, K, F(A), F(B), F(LEVEL), fp(cov), fp(c)) == 0
        report(f'{name} {s}x', c, q, zd)
    if s == 2:
        full = f32(np.full((3, H, W), K / (3 * s * s)))
        x = f32(scene(H, W, 2.6 * s))
        for parts in (1, 2):
            o = np.zeros_like(z)
            lv = A * LEVEL + B
            assert L.v2_step_restart(s, h, w, K, F(A), F(B), F(lv), F(2.), parts, fp(z), fp(x), fp(cov), fp(full), fp(o)) == 0
            report(f'restart {s}x parts {parts}', o, P.restart(zd, x.astype(float), D, full.astype(float), K, A, B, lv, 2., parts), zd)


def fine():
    for name, period, want in (('pattern', 2.2, True), ('no pattern', 9., False)):
        z = f32(scene(128, 160, period, want)); m = np.zeros((128, 160), np.float32); on = I()
        L.v2_step_fine(fp(z), 128, 160, F(A), F(B), F(6), F(12), fp(m), C.byref(on))
        p = P.fine_map(z.astype(float), A, B, 6., 12.)
        if (p is not None) != want or bool(on.value) != want:
            globals().__setitem__('misses', misses + 1); print('MISS fine_map', name, 'python', p is not None, 'C++', bool(on.value)); continue
        if want: report('fine_map', m, p, np.zeros_like(p))
        else: print('ok   fine_map: none in the plain scene')


def frames(s, h=64, w=80, K=6, k0=2):
    i, j = np.mgrid[:h, :w]
    ch = (i & 1) + (j & 1)
    base = scene(h, w, 2.6)
    sh = rng.uniform(-3, 3, (K, 2)); sh[k0] = 0
    cy, cx = (h + 7) // 8, (w + 7) // 8
    cells = np.zeros((K, cy, cx, 8), np.float32)                    # (c0, cx, cy, cxy) as x, y pairs
    for k in range(K):
        cells[k, ..., 0] = (np.arange(cx) + .5) * 8 + sh[k, 0]; cells[k, ..., 1] = (np.arange(cy)[:, None] + .5) * 8 + sh[k, 1]
        cells[k, ..., 2] = cells[k, ..., 5] = 1
    v = np.stack([np.take_along_axis(np.roll(base, k, 2), ch[None], 0)[0] for k in range(K)])
    y = v + rng.normal(size=v.shape) * np.sqrt(A * v + B)
    y[4, 16:44, 20:60] += .02                                       # a mover in one frame, a faint shadow in another
    y[5, 10:50, 10:50] -= 1.2 * np.sqrt(A * .15 + B)
    v[:, 5:9, 5:12] = 1.02; y[:, 5:9, 5:12] = 1.0                   # clipped, the solve above the clip
    v = f32(v); r = v - f32(y)                                       # in float, as the shader: exact at the clip
    r[:, 30:33, 70:75] = 0                                          # invalid
    rr = f32(r + rng.normal(size=r.shape) * .004)
    spread = f32(rng.uniform(0, 1, (h, w)))
    fm = f32(np.append(np.where(j > w // 2, .7, 0.), 1.5))
    W = f32(rng.uniform(.5, 1, v.shape))
    q = [np.floor(((i // 2) * 2 + 1 + sh[k, 1])).clip(0, h - 1).astype(int) for k in range(K)], [np.floor(((j // 2) * 2 + 1 + sh[k, 0])).clip(0, w - 1).astype(int) for k in range(K)]
    pos = list(zip(*q))
    d = lambda a: a.astype(float)
    for name, quad, par, fi in (('first round, quad', 1, (3, 0, .01, 0, .05, 3), 0), ('energy only, quad', 1, (3, 8, .01, 0, .05, 3), 0), ('energy + mean, quad', 1, (1, 2, .01, 2.5, .05, 3), 0),
                                ('energy + mean, plain', 0, (1, 2, .01, 2.5, .05, 3), 0), ('fine pattern', 0, (1, 2, .01, 2.5, .05, 3), 1)):
        wt, wr = W.copy(), np.zeros_like(W)
        assert L.v2_step_frame_check(quad, s, h, w, K, k0, F(A), F(B), fp(f32(par)), fp(cells), fp(r), fp(v), fp(rr), fp(spread), fp(fm) if fi else None, fp(wt), fp(wr)) == 0
        p, pr = P.frame_check(d(W), d(r), d(v), d(rr), d(spread), pos, k0, A, B, *par, **(dict(fine=d(fm[:-1]).reshape(h, w), fine_c=1.5) if fi else {}))
        report(f'frame_check {s}x {name}', wt, p, d(W))
        report('  weighted residual', wr, pr, np.zeros_like(pr))


for s in (1, 2):
    images(s)
    frames(s)
fine()
print('all steps agree' if not misses else f'{misses} MISSES')
sys.exit(bool(misses))
