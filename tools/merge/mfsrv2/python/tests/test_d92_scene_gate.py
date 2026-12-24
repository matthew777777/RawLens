# SPDX-License-Identifier: Apache-2.0
"""D92 scene-change gate: carrier excess, NumPy CNN forward, upsampling, pipeline wiring."""
import numpy as np

from mfsrv2 import scene_gate as SG


def test_excess_recovers_a_pure_checker():
    H = W = 64
    yy, xx = np.mgrid[:H, :W]
    F = np.full((H, W, 3), 0.3)
    o = F + 0.02 * ((-1.0) ** (yy + xx))[..., None]
    E, C = SG.excess(o, F)
    assert np.allclose(E[0][16:-16, 16:-16], o[16:-16, 16:-16] - F[16:-16, 16:-16], atol=1e-6)    # checker carrier takes it all
    assert np.abs(E[1:, 16:-16, 16:-16]).max() < 1e-5                                             # zipper carriers see nothing (interior)
    assert np.allclose(np.abs(C[0][16:-16, 16:-16]), 0.02, atol=1e-6)


def test_conv_matches_direct_sum():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(3, 9, 11)).astype(np.float32)
    w = rng.normal(size=(2, 3, 3, 3)).astype(np.float32)
    b = rng.normal(size=2).astype(np.float32)
    y = SG._conv(x, w, b, d=2)
    xp = np.pad(x, ((0, 0), (2, 2), (2, 2)))
    i, j = 4, 5
    ref = b + np.einsum('oikl,ikl->o', w, xp[:, i:i + 5:2, j:j + 5:2])
    assert np.allclose(y[:, i, j], ref, atol=1e-5)


def test_bilinear2_keeps_constants_and_ramps():
    g = np.ones((1, 5, 7)) * 0.4
    assert np.allclose(SG._bilinear2(g), 0.4)
    r = np.tile(np.arange(7.0), (5, 1))[None]
    u = SG._bilinear2(r)
    assert np.allclose(u[0, 2, 2:12], 0.25 + 0.5 * np.arange(10) - 0.0, atol=1e-9) or np.allclose(np.diff(u[0, 2, 2:12]), 0.5)


def test_shipped_weights_give_a_valid_gate():
    wz = dict(np.load(SG.WEIGHTS))
    c = wz["inp.weight"].shape[1]
    g = SG.gate(np.random.default_rng(0).normal(size=(c, 12, 10)).astype(np.float32) * wz["sd"][:, None, None] + wz["mu"][:, None, None], wz)
    assert g.shape[1:] == (12, 10) and g.shape[0] in (3, 4)
    assert np.all((g >= 0) & (g <= 1))


def test_flat_burst_is_untouched():
    """No pattern excess -> no change, whatever the gate says."""
    rng = np.random.default_rng(2)
    H = W = 48
    o = np.full((H, W, 3), 0.25)
    J = [np.full((H, W), 0.25) + rng.normal(0, 1e-3, (H, W)) for _ in range(4)]
    r = [np.ones((H, W), np.float32) for _ in range(3)]
    use_b = "pool" in np.load(SG.WEIGHTS).files                          # shipped layout (pipeline picks the same way)
    out, g = (SG.apply_b if use_b else SG.apply)(J, o, o.copy(), r, 1e-4, 1e-6)
    assert np.allclose(out, o, atol=1e-9)


def test_up_even_hits_samples_and_holds_the_edge():
    a = np.arange(12, dtype=np.float64).reshape(1, 3, 4)
    for f in (2, 4):
        u = SG.up_even(a, f)
        assert u.shape == (1, 3 * f, 4 * f)
        assert np.allclose(u[:, ::f, ::f], a)                                   # samples at pixels f i
        assert np.allclose(u[:, -1, :], u[:, -f, :]) and np.allclose(u[:, :, -1], u[:, :, -f])   # past the last sample: held
        assert np.allclose(u[0, 0, 1], a[0, 0, 0] + (a[0, 0, 1] - a[0, 0, 0]) / f)            # linear between samples


def test_d92b_flat_burst_untouched_and_bin_layout():
    """D92b (apply_b): no pattern excess and no luma difference -> no change for any gate, pooled or not; bin = 5493 floats with pool."""
    rng = np.random.default_rng(3)
    H, W = 48, 40
    o = np.full((H, W, 3), 0.25)
    J = [np.full((H, W), 0.25) + rng.normal(0, 1e-3, (H, W)) for _ in range(4)]
    r = [np.ones((H, W), np.float32) for _ in range(3)]
    wz = dict(np.load(SG.WEIGHTS))
    wz.pop("feats", None)
    c = wz["inp.weight"]
    wz["inp.weight"] = np.concatenate([c, np.zeros((12, 14 - c.shape[1], 1, 1), np.float32)], 1)
    wz["mu"] = np.concatenate([wz["mu"], np.zeros(14 - len(wz["mu"]), np.float32)])
    wz["sd"] = np.concatenate([wz["sd"], np.ones(14 - len(wz["sd"]), np.float32)])
    import os
    import tempfile
    tmp = tempfile.mkdtemp()
    for pool in (1, 2):
        wz["pool"] = np.array(pool)
        p = os.path.join(tmp, f"w{pool}.npz")
        np.savez(p, **wz)
        out, g = SG.apply_b(J, o, o.copy(), r, 1e-4, 1e-6, p)
        assert np.allclose(out, o, atol=1e-9)
        assert g.shape[1:] == ((H // 2 + pool - 1) // pool, (W // 2 + pool - 1) // pool)
        flat = SG.export_bin(p)
        assert flat.size == 5493 and flat[-1] == pool
    import shutil
    shutil.rmtree(tmp)
