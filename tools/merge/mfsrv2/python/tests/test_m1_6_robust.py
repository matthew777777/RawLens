# SPDX-License-Identifier: Apache-2.0
"""M1.6 gate: guide, local statistics, Dodgson warp, motion prior, r on noise / motion / corrupted flow, S.3."""
import numpy as np

from gen import honest
from mfsrv2 import align, coords, noise, robust

DAY = honest.NOISE_PRESETS["lapis_day"]


def _model(p=DAY):
    return noise.NoiseModel([p[0]] * 3, [p[1]] * 3, floor=1 / (12 * 959 ** 2))


def _flow(v, T=16, n=8):
    f = np.broadcast_to(np.asarray(v, float), (n, n, 2)).copy()
    return align.TileFlow(f, T, 1, f, [], np.ones((n, n), bool))


def _noisy(sig, p, rng):
    return p[0] * rng.poisson(np.maximum(sig, 0) / p[0]) + rng.normal(0, np.sqrt(p[1]), sig.shape)


def _burst(kind="noise_texture", n=2, size=256, seed=7, **kw):
    hr = honest.chart(kind, size * 4 + 400, size * 4 + 400, seed=seed)
    b = honest.make_burst(hr, size, size, n, seed, K=4, noise="lapis_day", S=4, **kw)
    return b, [(r.astype(float) - 64) / 959 for r in b["raw"]]


def _true_flow(b, k, T=16):
    n = b["raw"].shape[1] // T
    return _flow(0, T, n).__class__(b["flows"][k].reshape(n, T, n, T, 2).mean((1, 3)), T, 1, None, [], None)


def test_guide_and_stats_brute_force():
    J = np.random.default_rng(1).random((12, 14))
    g = robust.guide(J)
    m, s = robust.local_stats(g)
    for y in range(6):
        for x in range(7):
            assert np.allclose(g[y, x], [J[2 * y, 2 * x], (J[2 * y, 2 * x + 1] + J[2 * y + 1, 2 * x]) / 2, J[2 * y + 1, 2 * x + 1]])
            ys, xs = np.clip(np.arange(y - 1, y + 2), 0, 5), np.clip(np.arange(x - 1, x + 2), 0, 6)
            w = g[np.ix_(ys, xs)].reshape(9, 3)
            assert np.allclose(m[y, x], w.mean(0)) and np.allclose(s[y, x], w.std(0), atol=1e-7)


def test_dodgson_weights_and_linear_images():
    f = np.linspace(-0.5, 0.5, 21)
    for kind in ("approximating", "interpolating"):
        a, b, c = robust.dodgson_weights(f, kind)
        assert np.allclose(a + b + c, 1) and np.allclose(a[::-1], c)
    a, b, c = robust.dodgson_weights(np.array(0.0), "interpolating")
    assert np.allclose([a, b, c], [0, 1, 0])
    qy, qx = np.mgrid[0:10, 0:12].astype(float)
    img = np.stack([2 * qx - qy, qx, qy], -1)
    x, y = np.array([7.3, 10.9]), np.array([8.1, 5.0])
    u, v = coords.raw_to_quad(x), coords.raw_to_quad(y)
    assert np.allclose(robust.resample(img, x, y), np.stack([2 * u - v, u, v], -1))       # right position, no shift


def test_flow_span_brute_force():
    f = np.random.default_rng(2).normal(size=(5, 6, 2))
    M = robust.flow_span(f)
    for i in range(5):
        for j in range(6):
            w = f[max(i - 1, 0):i + 2, max(j - 1, 0):j + 2].reshape(-1, 2)
            assert np.isclose(M[i, j], np.hypot(*(w.max(0) - w.min(0))))


def test_flat_noise_is_kept_whatever_the_flow_says():
    """F6: arbitrary vectors on flat tiles trigger the motion prior (s = 2) but cost almost no weight."""
    rng = np.random.default_rng(3)
    for name in ("lapis_day", "lapis_night"):
        p = honest.NOISE_PRESETS[name]
        tab = noise.monte_carlo_guide(_model(p), L=100, trials=1500)
        for mu in (0.01, 0.3):
            J = [_noisy(np.full((256, 256), mu), p, rng) for _ in range(2)]
            tf = _flow(0, 16, 16)
            tf.flow = rng.uniform(-3, 3, (16, 16, 2))
            q = robust.robustness(robust.reference_stats(J[0]), J[1], tf, tab)
            assert (q.M > robust.M_TH).mean() > 0.95
            kept = q.r[8:-8, 8:-8].mean()
            raw = robust.robustness(robust.reference_stats(J[0]), J[1], tf, tab, noise_correct=False).r[8:-8, 8:-8].mean()
            print(f"    {name} mu {mu}: kept {kept:.3f}, without noise correction {raw:.3f}")
            assert kept > 0.98 and 1 - raw > 2 * (1 - kept)           # the correction removes most of the small loss


def test_static_texture_kept_uniform_error_partly_rejected():
    """A uniform flow error has no flow variation, so the prior stays at s = 12: large errors are only partly
    rejected and 1-2 px errors on soft texture not at all (finding F15, inherent to Eq.5-8). With the prior's
    s = 2 the same error is mostly rejected."""
    b, J = _burst()
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf = robust.reference_stats(J[0]), _true_flow(b, 1)
    g = b["gains"][1]
    c = (slice(16, -16),) * 2
    good = robust.robustness(ref, J[1], tf, tab, gain=g).r[c].mean()
    tf.flow = tf.flow + np.array([6.0, -5.0])
    bad = robust.robustness(ref, J[1], tf, tab, gain=g).r[c].mean()
    strict = robust.robustness(ref, J[1], tf, tab, gain=g, s_static=2.0).r[c].mean()
    print(f"    true flow r {good:.3f}, 8 px wrong everywhere r {bad:.3f}, same with s = 2 {strict:.3f}")
    assert good > 0.99 and bad < 0.75 * good and strict < 0.35


def test_corruption_curve_monotone():
    """Paper section 6.2: more corrupted tiles, less merged; intact tiles keep their weight."""
    b, J = _burst()
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf0 = robust.reference_stats(J[0]), _true_flow(b, 1)
    rng = np.random.default_rng(4)
    order, jump = rng.permutation(256).reshape(16, 16), rng.uniform(5, 9, (16, 16, 2)) * rng.choice([-1, 1], (16, 16, 2))
    mean, bad_r = [], []
    for share in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        bad = order < share * 256
        tf = _true_flow(b, 1)
        tf.flow = tf0.flow + jump * bad[..., None]
        r = robust.robustness(ref, J[1], tf, tab, gain=b["gains"][1]).r
        mean.append(r[16:-16, 16:-16].mean())
        if share:
            bad_r.append(r[np.kron(bad, np.ones((16, 16))) > 0].mean())
    print("    mean r " + " ".join(f"{m:.3f}" for m in mean) + " | corrupted tiles " + " ".join(f"{m:.3f}" for m in bad_r))
    assert all(x > y for x, y in zip(mean, mean[1:])) and max(bad_r) < 0.35


def test_moving_object_and_prior():
    hr = honest.chart("noise_texture", 256 * 4 + 600, 256 * 4 + 600, seed=107)
    b, J = None, None
    base = honest.chart("noise_texture", 256 * 4 + 600, 256 * 4 + 600, seed=8)
    b = honest.make_burst(base, 256, 256, 2, 8, K=4, noise="lapis_day", S=4,
                          objects=[{"centre": (128.0, 128.0), "radius": 40.0, "content": hr}], obj_velocity=[(12.0, 0.0)])
    J = [(r.astype(float) - 64) / 959 for r in b["raw"]]
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf = robust.reference_stats(J[0]), _true_flow(b, 1)
    on = robust.robustness(ref, J[1], tf, tab, gain=b["gains"][1]).r
    off = robust.robustness(ref, J[1], tf, tab, gain=b["gains"][1], prior=False).r
    occ, far = b["occlusion"][1], np.zeros((256, 256), bool)
    far[16:60, 16:-16] = True
    print(f"    occluded r {on[occ].mean():.3f} (no prior {off[occ].mean():.3f}), static r {on[far].mean():.3f}")
    assert on[occ].mean() < 0.4 and on[occ].mean() < 0.8 * off[occ].mean() and on[far].mean() > 0.99


def test_exposure_gain_needed():
    """A 3 % exposure step on bright flat areas must not look like motion (D34 applied to the guide)."""
    b, J = _burst("colour_patches", exposure_jitter=0.0, seed=21)
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf = robust.reference_stats(J[0]), _true_flow(b, 1)
    c = (slice(16, -16),) * 2
    base = robust.robustness(ref, J[1], tf, tab).r[c].mean()
    with_gain = robust.robustness(ref, 1.03 * J[1], tf, tab, gain=1.03).r[c].mean()
    without = robust.robustness(ref, 1.03 * J[1], tf, tab).r[c].mean()
    print(f"    same exposure {base:.3f}, +3 % with gain {with_gain:.3f}, without {without:.3f}")
    assert abs(with_gain - base) < 0.01 and without < 0.5 * base


def test_outside_frame_zero_without_erosion():
    rng = np.random.default_rng(5)
    J = [_noisy(np.full((128, 128), 0.3), DAY, rng) for _ in range(2)]
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    r = robust.robustness(robust.reference_stats(J[0]), J[1], _flow((-10.0, 0.0)), tab).r
    assert (r[:, :10] == 0).all() and r[:, 10:].mean() > 0.99


def test_s3_toggle():
    b, J = _burst("zoneplate", seed=21)
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf = robust.reference_stats(J[0]), _true_flow(b, 1)
    rng = np.random.default_rng(6)
    kw = dict(gain=b["gains"][1])
    L = robust.variance_loss(J[0], _model())
    smooth = robust.robustness(ref, J[1], tf, tab, **kw).r
    assert np.array_equal(smooth, robust.robustness(ref, J[1], tf, tab, s3=L, **kw).r)      # no flow variation: no effect
    tf.flow = tf.flow + rng.normal(0, 2, tf.flow.shape)
    a, c = robust.robustness(ref, J[1], tf, tab, **kw).r, robust.robustness(ref, J[1], tf, tab, s3=L, **kw).r
    hf = np.repeat(np.repeat(L > 0.8, 2, 0), 2, 1)
    print(f"    high-frequency area {hf.mean():.2f}: r {a[hf].mean():.3f} -> {c[hf].mean():.3f}")
    assert hf.mean() > 0.3 and c[hf].max() == 0 and a[hf].mean() > 0.1


def test_quad_grid_close_to_raw_grid():
    """D11 runtime candidate: r computed on the quad grid agrees with the raw-grid map."""
    b, J = _burst()
    tab = noise.monte_carlo_guide(_model(), L=100, trials=1500)
    ref, tf = robust.reference_stats(J[0]), _true_flow(b, 1)
    tf.flow[5:9, 5:9] += 7.0
    a = robust.robustness(ref, J[1], tf, tab, gain=b["gains"][1]).r
    q = robust.robustness(ref, J[1], tf, tab, gain=b["gains"][1], grid="quad").r
    d = np.abs(a - np.repeat(np.repeat(q, 2, 0), 2, 1))[16:-16, 16:-16]
    print(f"    mean |raw - quad| {d.mean():.4f}")
    assert q.shape == (128, 128) and d.mean() < 0.05


def test_cross_tile_hat_and_limits():
    """D44: no change where the neighbour agrees; at a border the lower of both sides, at the centre its own."""
    from mfsrv2 import align
    flow = np.zeros((4, 4, 2))
    flow[:, 2:] = 5.0                                          # right half moves
    tf = align.TileFlow(flow, 16, 1, flow, [], np.ones((4, 4), bool))
    r = np.ones((64, 64))
    true = np.where(np.arange(64) < 32, 0.0, 5.0)[None, :]                         # the scene: left still, right moves
    rob = lambda t, sp: np.where(np.abs(t.flow[..., 0] - true) < 1e-9, 1.0, 0.2)    # a wrong vector is rejected
    out = robust.cross_tile(r, tf, np.zeros((4, 4)), rob)
    assert np.allclose(out[:, :16], 1.0) and np.allclose(out[:, 48:], 1.0)         # tiles beside equal neighbours
    assert out[:, 31].max() < 0.3 and out[:, 32].max() < 0.3 and out[0, 23] > 0.95   # both sides low, centre ~own
    assert np.all(np.diff(out[5, 24:32]) <= 1e-12)                                 # falls monotonically to the border
