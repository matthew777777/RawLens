# SPDX-License-Identifier: Apache-2.0
"""M1.4 unit checks: grey variants, block matching, ICA, flow convention, border handling, temporal noise."""
import numpy as np
from scipy.ndimage import gaussian_filter

from gen import honest
from mfsrv2 import align, cfa, grey, noise


def _texture(H, W, seed=0, blur=1.5):
    t = np.random.default_rng(seed).random((H, W))
    return gaussian_filter(t, blur, mode="wrap")


def _fourier_shift(img, tx, ty):
    """Periodic content translated by (tx, ty): out(p) = img(p - t). Sampling flow v = t (frame(p + t) = ref(p))."""
    H, W = img.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    return np.real(np.fft.ifft2(np.fft.fft2(img) * np.exp(-2j * np.pi * (fx * tx + fy * ty))))


# ---------------- grey variants (D6)

def test_grey_variants_dc_and_bayer_carrier():
    J = np.full((64, 64), 0.3)
    for v in grey.VARIANTS:
        g, st = grey.grey(J, v)
        expect = np.sqrt(0.3) if v == "sqrt_quad" else 0.3
        assert np.allclose(g, expect, atol=1e-12), v
        assert st == (2 if "quad" in v else 1)
    # Bayer carrier (pi, pi) and (0, pi), (pi, 0) are removed exactly by fft/fir/quad
    y, x = np.mgrid[0:64, 0:64]
    for carrier in ((-1.0) ** (x + y), (-1.0) ** x, (-1.0) ** y):
        J = 0.5 + 0.1 * carrier
        for v in ("quad", "fft", "fir"):
            g, _ = grey.grey(J, v)
            assert np.max(np.abs(g - 0.5)) < 1e-9, v
    h = grey.halfband_taps(5)
    assert abs(h.sum() - 1) < 1e-12
    k = np.arange(len(h)) - len(h) // 2
    assert abs(np.sum(h * (-1.0) ** k)) < 1e-12           # H(pi) = 0
    assert np.allclose(h[(k % 2 == 0) & (k != 0)], 0)      # half-band: even taps except centre vanish


def test_fft_grey_keeps_passband():
    """IPOL Alg.3: a frequency inside [-pi/2, pi/2) passes unchanged, one outside is removed."""
    y, x = np.mgrid[0:64, 0:64]
    lo = np.cos(2 * np.pi * 8 * x / 64)        # 1/8 cycle/px: inside
    hi = np.cos(2 * np.pi * 24 * x / 64)       # 3/8 cycle/px: outside
    g = grey.fft_lowpass(lo + hi)
    assert np.max(np.abs(g - lo)) < 1e-9


# ---------------- block matching + ICA

def test_block_match_integer_shifts_coarse_to_fine():
    """Large integer translations (beyond one level's +-4 search) are found exactly through the pyramid."""
    G1 = _texture(512, 512, seed=1, blur=2.0)
    for tx, ty in ((0, 0), (3, -2), (-17, 11), (40, -33)):
        Gn = np.roll(G1, (ty, tx), axis=(0, 1))           # content translated by t -> v = t
        u = align.block_match(align.pyramid(G1), align.pyramid(Gn), 32)
        inner = u[2:-2, 2:-2].reshape(-1, 2)
        assert np.all(inner == [tx, ty]), (tx, ty, np.unique(inner, axis=0))


def test_block_match_flat_and_partly_flat_do_not_drift():
    """Flat tiles tie everywhere: BM keeps zero innovation; masked borders never win with no samples."""
    G = np.zeros((256, 256))
    u = align.block_match(align.pyramid(G), align.pyramid(G), 16)
    assert np.all(u == 0)
    T = _texture(256, 256, seed=6, blur=2.0)
    T[:, 96:] = 0.5                                       # right part flat: textured left drives nothing there
    for edge in ("mask", "extend"):
        u = align.block_match(align.pyramid(T), align.pyramid(np.roll(T, (2, -3), (0, 1))), 16, edge=edge)
        assert np.all(u[1:-1, 1:5] == [-3, 2]), edge      # textured tiles exact; flat tiles are unobservable (F6)


def test_exposure_gain_compensation():
    """Text chart burst with +-3 % exposure jitter (the M1.4 harness failure): D34 + D35 on vs both off.

    With D35 alone the jumps are gone too (0.03-0.05 px); D34 then only adds precision (0.025-0.03 px).

    Not covered: pure brightness ramps fainter than the noise, where gain and shift are confounded (F7).
    Frame 3 also needs the dual chain (D35): single-chain BM locks one text line off (F8), checked below.
    """
    h = w = 512
    hr = honest.chart("text", h * 4 + 400, w * 4 + 400, seed=21)
    b = honest.make_burst(hr, h, w, 5, 21, K=4, noise="lapis_day", S=4, exposure_jitter=0.03)
    G = [grey.grey((r.astype(float) - 64) / 959, "fir")[0] for r in b["raw"]]
    med = {True: [], False: []}
    for k in range(1, 5):
        assert abs(align.exposure_gain(G[0], G[k], 16) / (b["gains"][k] / b["gains"][0]) - 1) < 0.01
        gt = b["flows"][k].reshape(32, 16, 32, 16, 2).mean((1, 3))
        for on in (True, False):
            tf = align.register(G[0], G[k], 16, 1, exposure=on, dual=on)
            med[on].append(np.median(np.hypot(*(tf.flow - gt).transpose(2, 0, 1))))
    assert max(med[True]) < 0.1, med
    assert max(med[False]) > 10.0, med                    # negative control: the failure is real
    gt = b["flows"][3].reshape(32, 16, 32, 16, 2).mean((1, 3))
    single = align.register(G[0], G[3], 16, 1, dual=False)                      # D34 on, D35 off
    assert np.median(np.hypot(*(single.flow - gt).transpose(2, 0, 1))) > 10.0     # F8 negative control


def test_dual_chain_decides_after_refinement():
    """Text chart, true shift near half a pixel: the wrong period wins at integer vectors, not after ICA (D35)."""
    h = w = 512
    hr = honest.chart("text", h * 4 + 400, w * 4 + 400, seed=23)
    b = honest.make_burst(hr, h, w, 2, 23, K=4, noise="lapis_day", S=4, exposure_jitter=0.03)
    G = [grey.grey((r.astype(float) - 64) / 959, "fir")[0] for r in b["raw"]]
    gt = b["flows"][1].reshape(32, 16, 32, 16, 2).mean((1, 3))
    miss = lambda v: (np.hypot(*(v - gt).transpose(2, 0, 1)) > 1.0).mean()
    after = miss(align.register(G[0], G[1], 16, 1).flow)
    Gn = G[1] / align.exposure_gain(G[0], G[1], 16)
    u, _ = align.block_match_dual(align.pyramid(G[0]), align.pyramid(Gn), 16)
    before = miss(align.ica(G[0], Gn, 16, u)[0])
    print(f"    tiles > 1 px: decided before ICA {before:.3f}, after {after:.3f}")
    assert before > 0.1 and after < 0.6 * before, (before, after)


def test_ica_subpixel_translation_converges():
    G1 = _texture(256, 256, seed=2, blur=2.0)
    for tx, ty in ((0.3, -0.45), (1.7, 2.25), (-3.5, 0.1)):
        Gn = _fourier_shift(G1, tx, ty)
        tf = align.register(G1, Gn, 32, 1)
        err = [np.abs(s[1:-1, 1:-1] - [tx, ty]).max() for s in tf.ica_steps]
        assert err[-1] < 0.02, (tx, ty, err)
        assert np.abs(tf.bm_flow - np.round([tx, ty])).max() <= 1


def test_flow_sign_convention_and_negative_control():
    """Honest burst: estimated tile flow matches the generator's sampling flow; the flipped sign does not."""
    h = w = 256
    hr = honest.chart("noise_texture", h * 4 + 400, w * 4 + 400, seed=5)
    b = honest.make_burst(hr, h, w, 3, seed=9, K=4, noise=None, exposure_jitter=0.0, sigma_px=3.0)
    J = [(r.astype(float) - 64) / (1023 - 64) for r in b["raw"]]
    G = [grey.grey(j, "fir")[0] for j in J]
    for k in (1, 2):
        tf = align.register(G[0], G[k], 32, 1)
        gt = b["flows"][k].reshape(8, 32, 8, 32, 2).mean((1, 3))
        e = np.hypot(*(tf.flow - gt).transpose(2, 0, 1))
        e_flip = np.hypot(*(-tf.flow - gt).transpose(2, 0, 1))
        assert np.median(e) < 0.05, np.median(e)
        assert np.median(e_flip) > 1.0


def test_border_tiles_mask_beats_extend():
    """Content leaving the frame: masked border handling keeps top-row tiles accurate (H5, ledger D29)."""
    big = _texture(320, 320, seed=3, blur=2.0)
    G1 = big[32:288, 32:288]                    # G1(p) = big(p + 32)
    Gn = big[27:283, 34:290]                    # frame(p) = big(p + (y 27, x 34))
    # frame(p + v) = G1(p) -> v = (x -2, y +5): the bottom tile row samples below the frame
    err = {}
    for edge in ("mask", "extend"):
        tf = align.register(G1, Gn, 32, 1, edge=edge)
        e = np.hypot(*(tf.flow - [-2.0, 5.0]).transpose(2, 0, 1))
        err[edge] = (np.max(e[-1]), np.median(e))
    assert err["mask"][1] < 0.02
    assert err["mask"][0] < 0.05 and err["mask"][0] < err["extend"][0], err


def test_ica_flat_tile_keeps_bm_vector():
    G1 = _texture(128, 128, seed=4)
    G1[:40, :40] = 0.5                                   # flat tile incl. its gradient support: zero Hessian
    tf = align.register(G1, np.roll(G1, (1, 2), (0, 1)), 32, 1)
    assert not tf.valid[0, 0]
    assert np.all(np.isfinite(tf.flow))
    assert np.allclose(tf.flow[0, 0], tf.bm_flow[0, 0])


# ---------------- burst fit stage 2 (temporal)

def _temporal_case(scene, seed):
    h = w = 384
    n = 8
    hr = honest.chart(scene, h * 2 + 300, w * 2 + 300, seed=8)
    a_true, b_true = 1.3e-3, 6e-6                         # lapis_dusk
    bb = honest.make_burst(hr, h, w, n, seed=seed, K=2, noise=(a_true, b_true), exposure_jitter=0.02,
                           sigma_px=1.5, black=0, white=65535)
    J = [r.astype(float) / 65535.0 for r in bb["raw"]]
    G = [grey.grey(j, "fir")[0] for j in J]
    flows = [align.register(G[0], G[k], 32, 1) for k in range(1, n)]
    v_true = a_true * 0.18 + b_true
    return noise.fit_burst_temporal(J[0], J[1:], flows), noise.fit_burst(J), v_true


def test_temporal_noise_fit_on_textured_scene():
    """All-texture scene (no flat patch anywhere): stage 1 is 4x high, stage 2 recovers the noise.

    Small burst (384^2, 8 frames: ~120-280 qualifying patches per channel) -> +-20 %; real 12 MP bursts
    have ~100x more pairs.
    """
    for seed in (3, 4):
        m_t, m_s, v_true = _temporal_case("noise_texture", seed)
        for c in range(3):
            rt = m_t.var(0.18, c) / v_true
            assert abs(rt - 1) < 0.20, (seed, c, rt)
            assert m_s.var(0.18, c) / v_true > 3.0 * rt     # stage 1 is the (loose) upper bound here


def test_temporal_noise_fit_bimodal_flat_scene():
    """Colour patches (bimodal planes, F4): patch-level fixed point keeps a, b within a few %."""
    m_t, _, v_true = _temporal_case("colour_patches", 3)
    for c in range(3):
        assert abs(m_t.var(0.18, c) / v_true - 1) < 0.05, (c, m_t.var(0.18, c) / v_true)
        assert abs(m_t.a[c] / 1.3e-3 - 1) < 0.08, (c, m_t.a[c])


def test_pair_tau_stats_closed_form():
    """d = z_i - z_j: tau / s^2 ~ 2 chi2(63); the mean below the 99 % cut is just under 2 * 63."""
    Q, M, S = noise._pair_tau_stats()
    assert 0.97 < M / (2 * 63) < 1.0
    from scipy.stats import chi2
    assert abs(Q / (2 * chi2.ppf(0.99, 63)) - 1) < 0.01


# ---------------- aperture-aware consensus (D43)

def test_grey_noise_variance():
    rng = np.random.default_rng(5)
    model = noise.NoiseModel([2e-4] * 3, [1e-5] * 3)
    J = 0.3 + rng.normal(0, np.sqrt(2e-4 * 0.3 + 1e-5), (512, 512))
    for v in grey.VARIANTS:
        g = grey.grey(J, v)[0]
        r = g[8:-8, 8:-8].var() / grey.noise_var(g, model, v).mean()
        assert abs(r - 1) < 0.05, (v, r)


def _tile_directions(deg, l1, l2, shape=(8, 8)):
    a = np.deg2rad(deg)
    n, t = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    return np.broadcast_to(l1 * np.outer(n, n) + l2 * np.outer(t, t), shape + (2, 2)).copy(), n, t


def test_consensus_fixes_sliding_and_keeps_the_measured_direction():
    H, n, t = _tile_directions(5.0, 1.0, 0.0)
    H[:, :2] = np.eye(2)                                   # two textured columns know the full motion
    true = np.array([0.4, -1.3])
    slide = np.random.default_rng(1).uniform(-20, 20, (8, 8))
    slide[:, :2] = 0
    v = align.consensus(true + slide[..., None] * t, H, 1e-6)
    e = v - true
    assert np.abs(e @ n).max() < 0.02 and np.abs((e @ t)[:, :4]).max() < 0.3
    assert np.abs(e @ t).max() < 0.1 * np.abs(slide).max()


def test_consensus_leaves_textured_tiles_and_motion_borders_alone():
    H, _, _ = _tile_directions(0.0, 1.0, 0.6)
    v0 = np.zeros((8, 8, 2))
    v0[2:5, 3:6] = (6.0, 2.0)                              # moving object, all tiles well textured
    v0 += np.random.default_rng(2).normal(0, 0.02, v0.shape)
    assert np.abs(align.consensus(v0, H, 1e-6) - v0).max() < 0.1


def test_consensus_on_a_rendered_edge():
    """Straight 5 degree edge: BM + ICA slides along it; the consensus flow makes 6 frames worth more than 1."""
    from mfsrv2 import metrics, pipeline
    b = honest.make_burst(honest.chart("slanted_edge", 1000, 1000), 160, 160, 6, 31, K=4, s=1, noise="lapis_day", S=4)
    J = [(r.astype(float) - 64) / 959 for r in b["raw"]]
    m = noise.NoiseModel([honest.NOISE_PRESETS["lapis_day"][0]] * 3, [honest.NOISE_PRESETS["lapis_day"][1]] * 3, floor=1e-7)
    off, on = (metrics.psnr(pipeline.merge_burst(J, m, tile=16, consensus=c)[0], b["gt"], border=16) for c in (False, True))
    print(f"    edge: without {off:.2f} dB, with {on:.2f} dB")
    assert on > off + 1.0


def test_global_affine_ignores_outliers_and_unseen_directions():
    ny, nx = 10, 12
    yy, xx = np.mgrid[0:ny, 0:nx].astype(float)
    true = np.stack([0.7 + 0.01 * (yy - yy.mean()), -1.2 - 0.01 * (xx - xx.mean())], -1)     # shift + small roll
    v = true.copy()
    v[2:5, 3:6] += (8.0, 0.0)                                                                # a moving object
    A, _, t = _tile_directions(30.0, 1.0, 0.0, (ny, nx))
    A[:, :3] = np.eye(2)
    A *= 1e3                                                                                  # realistic precision
    v += np.random.default_rng(3).uniform(-10, 10, (ny, nx))[..., None] * t * (np.arange(nx) >= 3)[None, :, None]
    assert np.abs(align.global_affine(v, A) - true).max() < 0.05


def test_camera_prior_fixes_period_jumps_but_keeps_movers():
    """Periodic stripes near Nyquist: a tile one period off fits the full-resolution grey about as well as the true
    shift; the blurred check puts it back. A moving patch keeps its own vector."""
    rng = np.random.default_rng(4)
    H, W, T = 128, 128, 16
    x = np.arange(W)[None, :]
    base = 0.4 + 0.2 * np.sin(2 * np.pi * x / 2.6) * np.ones((H, 1)) + gaussian_filter(rng.random((H, W)), 6) * 0.6
    t = (1.3, 0.4)
    mov = _fourier_shift(base, *t)
    v = np.broadcast_to(np.array(t), (H // T, W // T, 2)).copy()
    v[3, 4] += (2.6, 0.0)                                          # one period off
    A = np.broadcast_to(np.eye(2) * 1e3, v.shape + (2,)).copy()
    out, took = align.camera_prior(base, mov, T, v, A)
    assert np.abs(out[3, 4] - t).max() < 0.05 and took > 0
    v2 = v.copy()
    v2[3, 4] = t
    mov2 = mov.copy()
    mov2[48:64, 70:86] = base[48:64, 64:80]                        # tile (3, 4) really moves: 6 px right
    v2[3, 4] = (6.0, 0.0)
    out2, _ = align.camera_prior(base, mov2, T, v2, A)
    assert np.abs(out2[3, 4] - (6.0, 0.0)).max() < 1e-9


def _pn(sd, shape, var="fir"):
    return align.pyramid_noise(np.full(shape, sd * sd), lambda z: grey.grey(z, var)[0], var)


def test_noise_gate_keeps_blank_tiles_at_the_prediction():
    """D47: on pure noise the plain minimum wanders through the pyramid; gated tiles only
    move within the last, ungated +-4 px search."""
    rng = np.random.default_rng(8)
    J = [0.4 + 0.02 * rng.standard_normal((256, 256)) for _ in range(2)]
    G = [grey.grey(j, "fir")[0] for j in J]
    pn = _pn(G[0].std(), G[0].shape)
    free = align.register(G[0], G[1], 32, 1, exposure=False).flow
    held = align.register(G[0], G[1], 32, 1, exposure=False, noise=pn).flow
    assert np.hypot(*np.moveaxis(free, -1, 0)).max() > 40
    assert np.hypot(*np.moveaxis(held, -1, 0)).max() < 8


def test_noise_gate_still_finds_large_motion():
    """The gate is a margin, not a pull towards zero: a textured frame 23 px away is found as without it."""
    rng = np.random.default_rng(9)
    big = gaussian_filter(rng.random((400, 400)), 1.5) * 4
    G1, Gn = big[60:316, 60:316], big[60 - 17:316 - 17, 60 - 23:316 - 23]
    f = align.register(G1, Gn, 32, 1, exposure=False, noise=_pn(0.002, G1.shape)).flow[1:-1, 1:-1]
    assert np.abs(f - (23, 17)).max() < 0.05


def test_noise_fit_survives_a_scene_without_flat_areas():
    """D46: texture everywhere -> constant variance of the flattest patches, not an exception."""
    from mfsrv2 import noise
    rng = np.random.default_rng(10)
    J = [0.5 + 0.2 * rng.standard_normal((128, 128)) * np.linspace(0.2, 1, 128) for _ in range(2)]
    m = noise.fit_burst(J)
    assert np.all(np.isfinite(m.b)) and np.all(m.b >= 0)
