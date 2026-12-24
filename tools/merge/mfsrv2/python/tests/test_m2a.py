# SPDX-License-Identifier: Apache-2.0
"""M2a corrections D57-D61: fine motion, shift across edges, demosaic fallback."""
import numpy as np
from scipy.ndimage import gaussian_filter

from gen import honest
from mfsrv2 import align, kernel, merge, metrics, noise, pipeline, robust, single


def _texture(h, w, seed):
    return 0.4 + 0.5 * gaussian_filter(np.random.default_rng(seed).normal(0, 1, (h + 40, w + 40)), 1.5)


def _tiles(v, n, T=16):
    f = np.broadcast_to(np.asarray(v, dtype=float), (n, n, 2)).copy()
    return align.TileFlow(f, T, 1, f, [], np.ones((n, n), bool))


def test_fine_motion_separates_two_motions_inside_a_tile():
    H = 96
    T = _texture(H, H, 1)
    ref = T[20:20 + H, 20:20 + H]
    mov = ref.copy()
    mov[:, 40:] = T[20:20 + H, 17:17 + H][:, 40:]                 # right of x = 40 the scene moved by +3 px
    tf = _tiles((0, 0), 6)
    tf.flow[:, 3:] = (3, 0)                                       # the tile at x 32..47 holds both and kept the left motion
    f, _ = align.fine_motion(tf, robust.flow_span(tf.flow), ref, mov, 1e-6)
    assert f.tile * f.grey_step == align.BLOCK and f.flow.shape == (24, 24, 2)
    assert np.abs(f.flow[2:-2, 2:8]).max() < 0.1                  # left side untouched
    assert np.abs(f.flow[2:-2, 12:] - (3, 0)).max() < 0.1         # right part of the mixed tile (x >= 48 is a tile of its own)
    assert (np.abs(f.flow[2:-2, 11] - (3, 0)).max(-1) < 0.1).mean() > 0.9


def test_fine_motion_keeps_the_tile_vector_on_noise():
    rng = np.random.default_rng(2)
    sd = 0.02
    tf = _tiles((0, 0), 6)
    tf.flow[...] = rng.uniform(-2, 2, tf.flow.shape)
    f, _ = align.fine_motion(tf, robust.flow_span(tf.flow), 0.3 + rng.normal(0, sd, (96, 96)), 0.3 + rng.normal(0, sd, (96, 96)), sd ** 2)
    own = np.repeat(np.repeat(tf.flow, 4, 0), 4, 1)
    assert (np.abs(f.flow - own).max(-1) < 1e-9).mean() > 0.95


def test_edge_shift_sees_only_the_shift_across():
    y, x = np.mgrid[:64, :64].astype(float)
    for angle in (0.0, 30.0, 75.0, 120.0):
        c, s = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        img = lambda dx, dy: 0.5 + 0.3 * np.tanh(((x - dx - 32) * c + (y - dy - 32) * s) / 1.5)
        across = robust.edge_shift(img(0, 0), img(0.4 * c, 0.4 * s), 1e-8)
        along = robust.edge_shift(img(0, 0), img(-2 * s, 2 * c), 1e-8)
        assert abs(across[32, 32] - 0.4) < 0.05 and along[8:-8, 8:-8].max() < 1e-3, angle
    rng = np.random.default_rng(3)
    n = robust.edge_shift(0.3 + rng.normal(0, 0.02, (128, 128)), 0.3 + rng.normal(0, 0.02, (128, 128)), np.full((128, 128), 4e-4))
    assert robust.edge_weight(n).mean() > 0.9                     # noise alone is not rejected


def test_demosaic_fallback_is_exact_on_flat_colours_without_white_balance():
    rgb = np.array([0.21, 0.4, 0.13])
    J = np.zeros((32, 32))
    J[0::2, 0::2], J[0::2, 1::2], J[1::2, 0::2], J[1::2, 1::2] = rgb[0], rgb[1], rgb[1], rgb[2]
    om = np.tile([0.5, 0.0, 0.5], (16, 16, 1))
    for s in (1, 2):
        assert np.abs(single.reconstruct(J, om, 1e-5, 1e-7, s) - rgb).max() < 1e-9


def test_demosaic_fallback_beats_the_kernel_mean():
    hr = honest.chart("siemens", 800, 800, seed=4) * np.array([0.5, 1.0, 0.6])       # unbalanced, as RAW is
    b = honest.make_burst(hr, 128, 128, 2, 4, K=4, s=2, noise="lapis_day")
    J = (b["raw"][0].astype(float) - 64) / 959
    a, c = honest.NOISE_PRESETS["lapis_day"]
    m = noise.NoiseModel([a] * 3, [c] * 3, floor=noise.quantisation_floor(1023, 64))
    om = kernel.kernel_map(J, m, noise.schedule(40.0), kernel.CONTEXT)
    acc = merge.Accumulator.empty(J.shape, 2)
    merge.accumulate_reference(acc, J, om, 1.0)
    old, new = (metrics.psnr(v, b["gt"], border=12) for v in (merge.divide(acc), single.reconstruct(J, om, a, c, 2)))
    assert new > old + 1.0, (old, new)


def test_burst_share_is_a_smooth_switch():
    Rc = np.tile(np.linspace(0, 10, 128), (32, 1))
    u = single.burst_share(Rc, 3.0, 2)
    assert u.shape == (64, 256) and u[:, :60].max() == 0 and u[:, 200:].min() == 1 and (np.diff(u, axis=1) >= -1e-12).all() and np.diff(u, axis=1).max() < 0.03


def test_frozen_defaults_and_pure_mode_have_no_m2a_choice():
    names = ("fine_motion", "flow_median", "edge_reject", "demosaic")
    for o in (pipeline.Options(), pipeline.pure()):
        assert not any(getattr(o, n) for n in names) and o.law == "threshold"
    o = pipeline.mfsrv2()
    assert all(getattr(o, n) for n in names) and o.law == kernel.CONTEXT
