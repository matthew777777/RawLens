# SPDX-License-Identifier: Apache-2.0
"""M1.3 unit checks: noise model, burst fit, Monte-Carlo LUT (IPOL Alg.10), GAT (Eq.11), SNR schedule (Eq.22-24)."""
import math

import numpy as np

from gen import honest, table1
from mfsrv2 import cfa, noise

# E[std_ddof0 of 9 iid N(0,1)] and E[|mean9 - mean9'|] for N(0,1)
C_STD9 = math.sqrt(2 / 9) * math.gamma(4.5) / math.gamma(4.0)
C_D9 = math.sqrt(2 / math.pi) * math.sqrt(2 / 9)


def _noisy(clean_rggb, a, b, rng):
    h, w = clean_rggb.shape
    cm = cfa.channel_map("RGGB", h, w)
    A, B = np.asarray(a)[cm], np.asarray(b)[cm]
    return A * rng.poisson(np.maximum(clean_rggb, 0) / A) + rng.normal(0, 1, clean_rggb.shape) * np.sqrt(B)


def test_monte_carlo_matches_closed_form_unclipped():
    a, b = 1e-4, 1e-5
    t = noise.monte_carlo(a, b, L=20, trials=20000, seed=1)
    for i in (6, 10, 14):                       # 0.3 .. 0.7: no clipping
        s = math.sqrt(a * t.levels[i] + b)
        assert abs(t.sigma[i] / (C_STD9 * s) - 1) < 0.01, i
        assert abs(t.d[i] / (C_D9 * s) - 1) < 0.015, i


def test_monte_carlo_clipping_and_green_two_samples():
    a, b = 4e-4, 4e-5
    t1 = noise.monte_carlo(a, b, L=20, trials=20000, seed=2)
    t2 = noise.monte_carlo(a, b, L=20, trials=20000, seed=3, samples_per_pixel=2)
    s0 = math.sqrt(b)
    assert t1.sigma[0] < 0.8 * C_STD9 * s0 and t1.sigma[-1] < t1.sigma[-2]   # clipped at black and white
    s = math.sqrt(a * 0.5 + b)
    assert abs(t2.sigma[10] / (C_STD9 * s / math.sqrt(2)) - 1) < 0.01
    assert abs(t1.sigma_at(0.525) - 0.5 * (t1.sigma[10] + t1.sigma[11])) < 1e-12


def test_gat_unit_variance():
    rng = np.random.default_rng(4)
    a, b = 3e-4, 2e-5
    for y in (0.02, 0.1, 0.4, 0.8):
        z = a * rng.poisson(y / a, 200000) + rng.normal(0, math.sqrt(b), 200000)
        sd = noise.gat(z, a, b).std()
        assert abs(sd - 1) < 0.03, (y, sd)


def _fit_case(clean, a, b, nframes, seed):
    rng = np.random.default_rng(seed)
    frames = [_noisy(clean, a, b, rng) for _ in range(nframes)]
    return noise.fit_burst(frames)


def test_burst_fit_flat_steps():
    # bias check: enough samples that the statistical error is well below the 3 % criterion
    levels = np.linspace(0.03, 0.85, 16)
    clean = np.repeat(np.repeat(levels.reshape(4, 4), 128, 0), 128, 1)      # flat steps, 512 x 512
    a = np.array([5e-4, 3e-4, 6e-4])
    b = np.array([3e-5, 2e-5, 4e-5])
    m = _fit_case(clean, a, b, 8, 5)
    for c in range(3):
        v_true = a[c] * levels + b[c]
        v_fit = m.a[c] * levels + m.b[c]
        assert np.max(np.abs(v_fit / v_true - 1)) < 0.03, (c, m.a, m.b)


def _composite_chart(H, W, seed=1):
    """Text, Siemens star, slanted edge, colour patches + a flat sky-like quadrant (real scenes have flat areas)."""
    h2, w2 = H // 2, W // 2
    out = np.empty((H, W, 3))
    out[:h2, :w2] = honest.chart("text", h2, w2, seed)
    out[:h2, w2:] = honest.chart("siemens", h2, W - w2, seed)
    out[h2:, :w2] = honest.chart("slanted_edge", H - h2, w2, seed)
    cp = honest.chart("colour_patches", H - h2, W - w2, seed)
    sky = np.linspace(0.15, 0.6, H - h2)[:, None, None] * np.array([0.6, 0.8, 1.0])
    out[h2:, w2:] = np.where(np.arange(W - w2)[None, :, None] < (W - w2) // 2, cp, sky)
    return out


def test_burst_fit_textured_scene_with_flat_areas():
    h, w, K = 256, 320, 2
    hr = _composite_chart(h * K + 120, w * K + 120)
    a, b = 4e-4, 2.5e-5
    burst = honest.make_burst(hr, h, w, 6, seed=3, K=K, noise=(a, b), exposure_jitter=0.0, S=2,
                              black=0, white=65535)
    m = noise.fit_burst([r.astype(float) / 65535 for r in burst["raw"]])
    ys = np.linspace(0.05, 0.5, 10)
    for c in range(3):
        rel = np.abs((m.a[c] * ys + m.b[c]) / (a * ys + b) - 1)
        assert rel.max() < 0.10, (c, m.a[c], m.b[c], rel.max())


def test_burst_fit_grainy_content_is_upper_bound():
    """Kodak scans carry their own grain: the spatial fit must not under-estimate (safe side, ledger D22)."""
    gt = table1.load_rgb(table1.dataset("kodak", verify=False)[22][0])
    hr = honest.srgb_to_linear(gt)
    h, w, K = 200, 320, 2
    a, b = 4e-4, 2.5e-5
    burst = honest.make_burst(hr, h, w, 6, seed=3, K=K, noise=(a, b), exposure_jitter=0.0, S=2,
                              black=0, white=65535)
    m = noise.fit_burst([r.astype(float) / 65535 for r in burst["raw"]])
    ys = np.linspace(0.05, 0.4, 8)
    for c in range(3):
        assert np.all((m.a[c] * ys + m.b[c]) / (a * ys + b) > 0.95), (c, m.a[c], m.b[c])


def test_resolve_priority():
    a = np.array([5e-4, 3e-4, 6e-4]); b = np.array([3e-5, 2e-5, 4e-5])
    clean = np.repeat(np.repeat(np.linspace(0.03, 0.85, 16).reshape(4, 4), 128, 0), 128, 1)
    burst = _fit_case(clean, a, b, 4, 6)
    assert noise.resolve(None, burst) is burst
    good = noise.NoiseModel(a, b, "learned", n_samples=np.full(3, 1000.0))
    r = noise.resolve(good, burst)
    assert r.source == "learned+burst"
    bad = noise.NoiseModel(2 * a, 2 * b, "learned", n_samples=np.full(3, 1000.0))
    r2 = noise.resolve(bad, burst)
    assert r2.source.startswith("burst-fit") and np.allclose(r2.a, burst.a)


def test_snr_and_schedule():
    s = noise.schedule(6.0)
    assert s["k_detail"] == 0.33 and s["k_denoise"] == 5.0 and s["D_th"] == 0.81 and s["D_tr"] == 1.24 and s["T"] == 64
    s = noise.schedule(30.0)
    assert abs(s["k_detail"] - 0.25) < 1e-12 and s["k_denoise"] == 3.0 and abs(s["D_th"] - 0.71) < 1e-12 and s["T"] == 16
    assert noise.schedule(2.0)["k_detail"] == 0.33 and noise.schedule(99.0)["D_tr"] == 1.0
    assert abs(noise.schedule(18.0)["k_detail"] - 0.29) < 1e-12
    assert [noise.tile_size(x) for x in (13.9, 14, 22, 22.1)] == [64, 32, 32, 16]
    p = noise.schedule(6.0, noise.SCHEDULE_PAPER_RAW)
    assert p["D_th"] == 0.010 and p["D_tr"] == 0.020
    # SNR = b / sigma_t(b)
    t = noise.monte_carlo(1e-4, 1e-5, L=100, trials=4000, seed=1)
    J = np.full((10, 10), 0.4)
    v, bbar = noise.snr(J, t)
    assert abs(bbar - 0.4) < 1e-12 and abs(v - 0.4 / t.sigma_at(0.4)) < 1e-12


def test_noise_floor_quantisation():
    f = noise.quantisation_floor(1023, [64, 64, 64, 64])
    assert abs(f - 1 / (12 * 959 ** 2)) < 1e-18
    m = noise.NoiseModel([1e-4] * 3, [-1e-6] * 3, floor=f)
    assert m.var(0.0, 1) == f and m.var(0.5, 1) == 1e-4 * 0.5 - 1e-6
    t = noise.monte_carlo(1e-4, -1e-6, L=10, trials=2000, seed=1, floor=f)
    assert t.sigma[0] > 0 and np.all(np.isfinite(t.sigma))


def test_resolve_learned_weights():   # D90
    a = np.array([1.2e-5, 1.3e-5, 1.1e-5]); b = np.array([4e-7, 5e-7, 4.5e-7])
    strong = noise.NoiseModel(a, b, "burst-fit", a_se=0.002 * a, b_se=0.01 * b, n_samples=np.full(3, 5000.0))
    weak = noise.NoiseModel(a * 0.8, b * 0.8, "burst-fit", a_se=np.full(3, np.inf), b_se=np.full(3, np.inf), n_samples=np.full(3, 10.0))
    lm = noise.from_green(1.1 * a[1], 1.1 * b[1], strong, 300)
    assert np.allclose(lm.a / lm.a[1], a / a[1]) and np.allclose(lm.b / lm.b[1], b / b[1])     # R/B follow the burst ratios
    r = noise.resolve(lm, strong)
    assert r.source == "learned+burst" and np.allclose(r.a, a, rtol=0.01)                     # strong burst fit keeps its numbers
    r = noise.resolve(noise.from_green(1.1 * a[1], 1.1 * b[1], weak, 300), weak)
    assert r.source == "learned+burst" and np.allclose(r.a[1], 1.1 * a[1])                     # no burst precision -> learned
    far = noise.from_green(3 * a[1], 3 * b[1], strong, 300)
    assert noise.resolve(far, strong).source == "burst-fit (learned rejected)"


def test_line_fit_never_negative_in_the_dark():
    """D121: a two-tone chart gave b < 0 (noise below zero in the dark, then a NaN image); the fit is then the line through the origin."""
    x = np.array([0.1, 0.2, 0.4, 0.6])
    a, b, _, _ = noise._fit_line(x, 0.004 * x - 3e-4, np.full(4, 1e-4), "R")
    assert b == 0.0 and a > 0.0
    a, b, _, _ = noise._fit_line(x, 2e-4 * x + 1e-5, np.full(4, 1e-6), "R")
    assert abs(a - 2e-4) < 1e-9 and abs(b - 1e-5) < 1e-9
