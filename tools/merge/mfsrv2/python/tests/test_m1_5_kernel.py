# SPDX-License-Identifier: Apache-2.0
"""M1.5 gate: structure tensor, kernel law (three forms), Omega fetch, behaviour on flat noise and edges."""
import numpy as np

from mfsrv2 import grey, kernel, noise


def _eig_reference(G, p, law):
    """IPOL Alg.5 as written: loops, numpy eigendecomposition, B^T diag B. Interior pixels only."""
    H, W = G.shape
    out = np.zeros((H, W, 3))
    g = lambda i, j: np.array([((G[i, j + 1] - G[i, j]) / 2 + (G[i + 1, j + 1] - G[i + 1, j]) / 2) / 2,
                               ((G[i + 1, j] - G[i, j]) / 2 + (G[i + 1, j + 1] - G[i, j + 1]) / 2) / 2])
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            M = sum(np.outer(v, v) for v in (g(i - 1, j - 1), g(i - 1, j), g(i, j - 1), g(i, j)))
            lam, V = np.linalg.eigh(M)
            l2, l1 = lam
            B = np.stack([V[:, 1], V[:, 0]])                      # rows: e1 (dominant), e2
            A = 1 + np.sqrt((l1 - l2) / (l1 + l2))
            D = max(min(1 - np.sqrt(l1) / p["D_tr"] + p["D_th"], 1), 0)
            if law == "threshold":
                f1, f2 = (1 / p["k_shrink"], p["k_stretch"]) if A > 1.9 else (1, 1)
            elif law == "linear":
                f1, f2 = (A - 1) / p["k_shrink"] + 2 - A, p["k_stretch"] * (A - 1) + 2 - A
            else:
                f1, f2 = 1 / (A * p["k_shrink"]), A * p["k_stretch"]
            k1 = p["k_detail"] * ((1 - D) * f1 + D * p["k_denoise"])
            k2 = p["k_detail"] * ((1 - D) * f2 + D * p["k_denoise"])
            O = B.T @ np.diag([k1 ** 2, k2 ** 2]) @ B
            out[i, j] = O[0, 0], O[0, 1], O[1, 1]
    return out


def _edge(h, w, deg, amp, width=1.0):
    """Soft edge whose gradient points along angle deg (x right, y down)."""
    y, x = np.mgrid[0:h, 0:w].astype(float)
    t = np.deg2rad(deg)
    s = (x - (w - 1) / 2) * np.cos(t) + (y - (h - 1) / 2) * np.sin(t)
    return amp * 0.5 * (1 + np.tanh(s / width))


def test_closed_form_matches_alg5_loop():
    rng = np.random.default_rng(1)
    G = rng.normal(0, 0.7, (24, 20)) + _edge(24, 20, 35, 12)
    for s in (6.0, 18.0, 30.0):
        p = noise.schedule(s)
        S = kernel.structure_tensor(G)
        for law in kernel.LAWS:
            err = np.abs(kernel.covariance(S, p, law) - _eig_reference(G, p, law))[1:-1, 1:-1].max()
            assert err < 1e-10, (s, law, err)


def test_roberts_cross_same_eigenvalues():
    """IPOL Eq.8-9: the diagonal operators give the same eigenvalues, basis turned by 45 degrees."""
    G = np.random.default_rng(2).normal(size=(16, 16))
    S = kernel.structure_tensor(G)
    c = 1 / (2 * np.sqrt(2))
    d1, d2 = c * (G[:-1, 1:] - G[1:, :-1]), c * (G[1:, 1:] - G[:-1, :-1])
    four = lambda v: v[:-1, :-1] + v[:-1, 1:] + v[1:, :-1] + v[1:, 1:]
    R = kernel.Tensor(four(d1 * d1), four(d1 * d2), four(d2 * d2))
    assert np.allclose(R.lam1, S.lam1[1:-1, 1:-1]) and np.allclose(R.lam2, S.lam2[1:-1, 1:-1])


def test_law_endpoints():
    p = noise.schedule(30.0)
    kd, kn, ks, kh = p["k_detail"], p["k_denoise"], p["k_stretch"], p["k_shrink"]
    for law in ("threshold", "linear"):
        assert np.allclose(kernel.shape_factors(np.array(1.0), ks, kh, law), (1, 1))
        assert np.allclose(kernel.shape_factors(np.array(2.0), ks, kh, law), (1 / kh, ks))
    # as printed: a flat region (A = 1) is stretched by k_stretch, the defect IPOL corrects (D2)
    assert np.allclose(kernel.shape_factors(np.array(1.0), ks, kh, "paper"), (1 / kh, ks))
    one = lambda xx, xy, yy: kernel.Tensor(*(np.array([float(v)]) for v in (xx, xy, yy)))
    big = 1e4
    assert np.allclose(kernel.covariance(one(big, 0, 0), p)[0], [(kd / kh) ** 2, 0, (kd * ks) ** 2])   # clean edge
    assert np.allclose(kernel.covariance(one(big, 0, big), p)[0], [kd ** 2, 0, kd ** 2])               # clean corner
    assert np.allclose(kernel.covariance(one(0, 0, 0), p)[0], [(kd * kn) ** 2, 0, (kd * kn) ** 2])     # nothing there


def test_edge_direction_every_angle():
    """The long kernel axis follows the edge; negative control: it does not follow the gradient."""
    p = noise.schedule(30.0)
    for deg in range(0, 180, 15):
        O = kernel.covariance(kernel.structure_tensor(_edge(33, 33, deg, 400.0, 2.0)), p)[16, 16]
        lam, V = np.linalg.eigh([[O[0], O[1]], [O[1], O[2]]])
        along = np.array([-np.sin(np.deg2rad(deg)), np.cos(np.deg2rad(deg))])
        assert abs(V[:, 1] @ along) > 0.999, deg
        assert abs(V[:, 0] @ along) < 0.05, deg
        assert np.allclose(np.sqrt(lam), [p["k_detail"] / p["k_shrink"], p["k_detail"] * p["k_stretch"]], rtol=1e-6)


def test_omega_positive_definite_and_bounded():
    rng = np.random.default_rng(3)
    G = rng.normal(0, 3, (64, 64)) * rng.uniform(0, 4, (64, 64))
    for s in (6.0, 14.0, 30.0):
        p = noise.schedule(s)
        for law in kernel.LAWS:
            O = kernel.covariance(kernel.structure_tensor(G), p, law)
            m, r = 0.5 * (O[..., 0] + O[..., 2]), np.hypot(0.5 * (O[..., 0] - O[..., 2]), O[..., 1])
            hi = max(p["k_denoise"], p["k_stretch"] * (2 if law == "paper" else 1)) * p["k_detail"]
            lo = p["k_detail"] / p["k_shrink"] / (2 if law == "paper" else 1)
            assert (m - r).min() >= lo ** 2 * (1 - 1e-9) and (m + r).max() <= hi ** 2 * (1 + 1e-9), (s, law)


def test_fetch_bilinear_centres_ramp_border():
    H, W = 6, 7
    iy, ix = np.mgrid[0:H, 0:W].astype(float)
    O = np.stack([1 + ix, 0.1 * iy, 2 + 0.5 * ix + iy], -1)
    qy, qx = np.mgrid[0:H, 0:W]
    assert np.allclose(kernel.fetch(O, 2 * qx + 0.5, 2 * qy + 0.5), O)        # quad centre = raw 2q + 1/2
    x, y = np.array([3.3, 7.9]), np.array([2.2, 8.1])
    u, v = (x - 0.5) / 2, (y - 0.5) / 2
    assert np.allclose(kernel.fetch(O, x, y), np.stack([1 + u, 0.1 * v, 2 + 0.5 * u + v], -1))
    assert np.allclose(kernel.fetch(O, np.array(-5.0), np.array(99.0)), O[-1, 0])
    assert np.allclose(kernel.fetch(O, np.array(3.4), np.array(1.6), "nearest"), O[1, 1])


def test_invert_and_weight():
    O = np.array([0.5, 0.2, 0.3])
    Oi = kernel.invert(O)
    M, Mi = np.array([[O[0], O[1]], [O[1], O[2]]]), np.array([[Oi[0], Oi[1]], [Oi[1], Oi[2]]])
    assert np.allclose(M @ Mi, np.eye(2))
    d = np.array([0.4, -0.7])
    assert np.isclose(kernel.weight(Oi, *d), np.exp(-0.5 * d @ np.linalg.inv(M) @ d))


def test_flat_noise_is_denoised_at_every_brightness():
    """Flat Poisson-Gaussian patches: the wide kernel wins, independent of brightness and at the border."""
    rng = np.random.default_rng(4)
    for (a, b), s in (((1.5e-5, 5e-7), 30.0), ((1.3e-3, 6e-6), 18.0), ((3.3e-3, 1e-6), 6.0)):
        p = noise.schedule(s)
        for mu in (0.02, 0.2, 0.7):
            y = a * rng.poisson(mu / a, (512, 512)) + rng.normal(0, np.sqrt(b), (512, 512))
            S = kernel.structure_tensor(grey.quad(noise.gat(y, a, b)))
            D = kernel.noise_weight(S, p["D_th"], p["D_tr"])
            rim = np.concatenate([D[0], D[-1], D[:, 0], D[:, -1]])
            print(f"    SNR {s:4.0f} mu {mu}: mean D {D.mean():.3f}, D = 1 on {(D == 1).mean():.3f}, "
                  f"p01 {np.quantile(D, 0.01):.2f}, rim mean {rim.mean():.3f}")
            assert D.mean() > 0.9, (s, mu, D.mean())
            assert abs(rim.mean() - D.mean()) < 0.05


def test_noisy_edge_keeps_direction():
    """Vertical edge in dusk noise: kernels on the edge are longer along it than across it."""
    rng = np.random.default_rng(5)
    a, b = 1.3e-3, 6e-6
    sig = 0.05 + _edge(256, 256, 0, 0.5, 1.0)
    y = a * rng.poisson(sig / a) + rng.normal(0, np.sqrt(b), sig.shape)
    O = kernel.covariance(kernel.structure_tensor(grey.quad(noise.gat(y, a, b))), noise.schedule(18.0))
    col = O[4:-4, 63:65]
    assert (col[..., 2] > 4 * col[..., 0]).mean() > 0.95, (col[..., 2] / col[..., 0]).min()


def test_context_law_stretches_only_straight_edges_and_denoises_only_flat_areas():
    p = dict(noise.schedule(40.0))
    rng = np.random.default_rng(5)
    H = W = 64
    flat = rng.normal(0, 0.5, (H, W))                                   # quad grey of pure noise: std 1/2
    step = np.where(np.arange(W)[None, :] < 32, 0.0, 60.0) + flat
    texture = flat + 12.0 * rng.normal(0, 1, (H, W))
    ratio = lambda G: (lambda o: np.sqrt(np.maximum.reduce([o[..., 0], o[..., 2]]) / np.minimum(o[..., 0], o[..., 2])))(
        kernel.covariance_context(kernel.structure_tensor(G), G, p))
    assert np.median(ratio(step)[8:-8, 31:33]) > 7.5                    # 4 x 2 on a straight edge, as the threshold law
    t = kernel.covariance(kernel.structure_tensor(texture), p)
    c = kernel.covariance_context(kernel.structure_tensor(texture), texture, p)
    assert np.sqrt(c[..., [0, 2]].max()) < 0.6 * np.sqrt(t[..., [0, 2]].max())       # no long strokes in texture
    q = dict(p, k_denoise=4.0)                                          # flat: narrower than the plain law (D103), wider than in texture
    f, u, x = (np.median(kernel.covariance_context(kernel.structure_tensor(g), g, q)[..., 0]) if k else np.median(kernel.covariance(kernel.structure_tensor(g), q)[..., 0])
               for g, k in ((flat, 1), (flat, 0), (texture, 1)))
    assert x < f < u, (x, f, u)


def test_brightness_noise_after_the_merge_goes_and_texture_stays():     # D103, D108
    from mfsrv2 import noise as nz, single
    rng = np.random.default_rng(7)
    m = nz.NoiseModel(np.full(3, 1e-4), np.full(3, 1e-6))
    Rc, sigma = np.full((128, 128), 7.0), 0.5
    from scipy.ndimage import gaussian_filter
    n = gaussian_filter(rng.normal(0, 1, (128, 128, 3)), (0.38, 0.38, 0))                                # a merged image's fine-grained noise
    n *= 0.4 * np.sqrt((1e-4 * 0.1 + 1e-6) / 8) / n.std()
    level = np.full((128, 128, 3), 0.1)
    eff = single.noise_from_motion([rng.uniform(-3, 3, (12, 12, 2)) for _ in range(7)], sigma, 1)
    assert np.all((eff > 0.5) & (eff < 2.0)), eff
    luma = lambda v: single.luma_dct(v, m, Rc, 1, sigma, eff, (1.0, 1.0), grain=0.0)
    Y = lambda v: v @ np.array([0.25, 0.5, 0.25])
    out = luma(level + n)
    assert Y(out).std() < 0.6 * Y(level + n).std() and abs(out.mean() - 0.1) < 1e-4, Y(out).std() / Y(level + n).std()
    tex = level * (1.0 + 0.2 * rng.normal(0, 1, (128, 128)))[..., None]
    out = luma(tex + n)
    a, b = Y(out) - Y(out).mean(), Y(tex) - Y(tex).mean()
    assert (a * b).sum() / (b * b).sum() > 0.98
