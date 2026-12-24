# SPDX-License-Identifier: Apache-2.0
"""M1.7 gate: vectorised merge == Alg.4/11 as printed, invariants, Rc rule, and a real gain over one frame."""
import numpy as np

from gen import honest
from mfsrv2 import align, cfa, coords, kernel, merge, metrics, noise, pipeline


def _tf(flow, T=8, step=1):
    return align.TileFlow(flow, T, step, flow, [], None)


def _random_case(seed, n=3, H=16, W=24):
    rng = np.random.default_rng(seed)
    p = noise.schedule(20.0)
    J = [rng.random((H, W)) for _ in range(n)]
    om = [kernel.covariance(kernel.structure_tensor(rng.normal(0, 3, (H // 2, W // 2))), p) for _ in range(n)]
    fl = [_tf(rng.uniform(-3, 3, (H // 8, W // 8, 2))) for _ in range(n - 1)]
    return J, fl, om, [rng.random((H, W)) for _ in range(n - 1)]


def _vector(J, fl, om, rs, s, rmax):
    acc = merge.Accumulator.empty(J[0].shape, s)
    for a, f, o, r in zip(J[1:], fl, om[1:], rs):
        merge.accumulate(acc, a, f, o, r)
    few = merge.accumulate_reference(acc, J[0], om[0], rmax)
    return merge.divide(acc), few


def test_vectorised_equals_loop():
    J, fl, om, rs = _random_case(1)
    for s in (1, 2):
        for rmax in (None, 1.0):
            out, few = _vector(J, fl, om, rs, s, rmax)
            err = np.abs(out - merge.merge_loop(J, fl, om, rs, s, rmax)).max()
            assert err < 1e-12, (s, rmax, err)
            assert rmax is None or 0.1 < few.mean() < 0.9                # both branches exercised


def test_chunk_size_has_no_effect():
    J, fl, om, rs = _random_case(2)
    a, _ = _vector(J, fl, om, rs, 2, 1.0)
    keep, merge.ROWS = merge.ROWS, 5
    try:
        b, _ = _vector(J, fl, om, rs, 2, 1.0)
    finally:
        merge.ROWS = keep
    assert np.array_equal(a, b)


def test_constant_colour_is_exact():
    J, fl, om, rs = _random_case(3)
    rgb = np.array([0.2, 0.5, 0.8])
    flat = cfa.mosaic(np.broadcast_to(rgb, (16, 24, 3)))
    for s in (1, 2):
        for rmax in (None, 1.0, 99.0):
            out, _ = _vector([flat] * 3, fl, om, rs, s, rmax)
            assert np.abs(out - rgb).max() < 1e-12


def test_zero_robustness_is_reference_only():
    J, fl, om, rs = _random_case(4)
    a, _ = _vector(J, fl, om, [0 * r for r in rs], 2, None)
    b, _ = _vector(J[:1], [], om[:1], [], 2, None)
    assert np.array_equal(a, b)


def test_rmax_scaling():
    assert merge.r_max(20) == 8.0 and merge.r_max(8, scaled=False) == 8.0
    assert merge.r_max(8) < 7                         # an 8-frame burst can pass the scaled rule, not the literal one


def _honest(kind, n, s, seed=31, size=128, noise_name="lapis_day", **kw):
    hr = honest.chart(kind, size * 4 + 600, size * 4 + 600, seed=seed)
    b = honest.make_burst(hr, size, size, n, seed, K=4, s=s, noise=noise_name, S=4, **kw)
    a, c = honest.NOISE_PRESETS[noise_name]
    return b, [(r.astype(float) - 64) / 959 for r in b["raw"]], noise.NoiseModel([a] * 3, [c] * 3, floor=1e-7)


def test_burst_beats_one_frame():
    for name, s in (("lapis_day", 1), ("lapis_day", 2), ("lapis_dusk", 1), ("lapis_dusk", 2)):
        b, J, m = _honest("noise_texture", 8, s, noise_name=name)
        T = 16 if name == "lapis_day" else 32
        one = metrics.psnr(pipeline.merge_burst(J[:1], m, s=s, tile=T, rc_rule=False)[0], b["gt"], border=16)
        many = metrics.psnr(pipeline.merge_burst(J, m, s=s, tile=T)[0], b["gt"], border=16)
        print(f"    {name} {s}x: 1 frame {one:.2f} dB, 8 frames {many:.2f} dB")
        assert many > one + 1.0


def test_flow_sign_in_merge():
    """Negative control: merging with the flipped flow must lose quality."""
    b, J, m = _honest("noise_texture", 4, 1)
    p = noise.schedule(30.0)
    om = [kernel.kernel_map(j, m, p) for j in J]
    fl = [b["flows"][k].reshape(8, 16, 8, 16, 2).mean((1, 3)) for k in range(1, 4)]
    g, ones = b["gains"], [np.ones((128, 128))] * 3
    Jg = [j / x for j, x in zip(J, g)]
    psnr = [metrics.psnr(_vector(Jg, [_tf(q * f, 16) for f in fl], om, ones, 1, None)[0], b["gt"], border=16)
            for q in (1, -1)]
    print(f"    true flow {psnr[0]:.2f} dB, flipped {psnr[1]:.2f} dB")
    assert psnr[0] > psnr[1] + 3


def test_order1_gather_exact_on_a_linear_ramp():
    """B7: a linear ramp in each colour is reproduced exactly by the intercept (order 0 is biased near the border)."""
    from mfsrv2 import noise, pipeline
    H = W = 48
    y, x = np.mgrid[0:H, 0:W].astype(float)
    sh = [(0.0, 0.0), (0.4, 0.7), (1.3, 0.2), (0.8, 1.5), (1.6, 1.1), (0.2, 1.9)]      # sub-pixel spread of samples
    J = [0.2 + 0.004 * (x - dx) + 0.002 * (y - dy) for dx, dy in sh]                     # point p seen at p + v
    model = noise.NoiseModel([1e-5] * 3, [1e-7] * 3, floor=1e-9)
    flows = [align.TileFlow(np.broadcast_to(np.array(v), (3, 3, 2)).copy(), 16, 1, np.zeros((3, 3, 2)), [],
                            np.ones((3, 3), bool)) for v in sh[1:]]
    kw = dict(tile=16, flows=flows, rc_rule=False, robustness=False)
    o1, info = pipeline.merge_burst(J, model, s=2, gather_order=1, kappa=1e-9, **kw)
    gx, gy = np.meshgrid(coords.out_to_raw(np.arange(2 * W), 2), coords.out_to_raw(np.arange(2 * H), 2))
    truth = 0.2 + 0.004 * gx + 0.002 * gy
    assert info["order1_share"] > 0.9
    assert np.abs(o1[4:-4, 4:-4] - truth[4:-4, 4:-4, None]).max() < 1e-6
