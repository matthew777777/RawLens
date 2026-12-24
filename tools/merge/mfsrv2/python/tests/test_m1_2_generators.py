# SPDX-License-Identifier: Apache-2.0
"""M1.2 unit checks: Table-1 protocol generator, honest generator, metrics."""
import numpy as np

from gen import honest, table1
from mfsrv2 import cfa, coords, metrics


# ---------------- Table-1 (a) ----------------

def test_table1_dataset_hashes_and_counts():
    k = table1.dataset("kodak")
    m = table1.dataset("mcmaster")
    assert len(k) == 24 and len(m) == 18
    gt = table1.load_rgb(k[0][0])
    assert gt.shape == (512, 768, 3) and gt.max() <= 1.0


def test_table1_offsets_protocol():
    t = np.concatenate([table1.offsets(s, i)[1:] for s in table1.SEEDS for i in range(42)])
    assert np.all(table1.offsets(1, 0)[0] == 0)
    assert abs(t.std() - 2.0) < 0.1 and abs(t.mean()) < 0.1            # N(0, 2^2) per axis
    assert np.array_equal(table1.offsets(2, 5), table1.offsets(2, 5))   # reproducible
    assert not np.array_equal(table1.offsets(2, 5), table1.offsets(3, 5))


def test_table1_nn_burst_is_integer_shift_mosaic():
    gt = np.random.default_rng(0).random((40, 50, 3))
    b = table1.make_burst(gt, 1, 0)
    assert b["frames"].shape == (15, 40, 50)
    assert np.array_equal(b["frames"][0], cfa.mosaic(gt))
    cm = cfa.channel_map("RGGB", 40, 50)
    for k in range(15):
        v = b["flows"][k]
        assert np.all(v == np.round(b["offsets"][k]))
        # sampling convention: reference point p appears in frame k at p + v
        sx, sy = int(v[0]), int(v[1])
        ys, xs = np.mgrid[10:30, 10:40]
        f = b["frames"][k][ys + sy, xs + sx]
        assert np.array_equal(f, gt[ys, xs, cm[ys + sy, xs + sx]])


def test_table1_bilinear_variant_fractional():
    gt = np.random.default_rng(0).random((30, 30, 3))
    f, v = table1.shift_bilinear(gt, (0.5, 0.0))
    assert np.allclose(f[5:25, 5:25], 0.5 * (gt[5:25, 4:24] + gt[5:25, 5:25]))


# ---------------- metrics ----------------

def test_metrics():
    a = np.random.default_rng(1).random((64, 64, 3))
    assert metrics.psnr(a, a) == np.inf and abs(metrics.ssim(a, a) - 1) < 1e-12
    b = np.clip(a + 0.01, 0, 1)
    mse = ((b - a) ** 2).mean()
    assert abs(metrics.psnr(b, a) - 10 * np.log10(1 / mse)) < 1e-9
    n = np.random.default_rng(2).normal(0, 1, a.shape)
    s1, s2 = metrics.ssim(a + 0.05 * n, a), metrics.ssim(a + 0.2 * n, a)
    assert 1 > s1 > s2
    assert metrics.psnr(a, a, border=8) == np.inf


# ---------------- honest (b) ----------------

def _flat(H, W, v=(0.2, 0.4, 0.3)):
    return np.ones((H, W, 3)) * np.asarray(v)


def test_honest_constant_scene_no_noise():
    h, w, K = 32, 32, 4
    hr = _flat(h * K + 200, w * K + 200)
    b = honest.make_burst(hr, h, w, 6, seed=3, K=K, exposure_jitter=0.0, black=0, white=65535)
    exp = cfa.mosaic(np.ones((h, w, 3)) * [0.2, 0.4, 0.3])
    for k in range(6):
        assert np.max(np.abs(b["clean"][k] - exp)) < 1e-12
    assert np.max(np.abs(b["gt"] - [0.2, 0.4, 0.3])) < 1e-12
    assert b["clamped_lookups"] == 0


def test_honest_ramp_box_integral_and_gt_grid():
    # linear ramp: box integral over any symmetric aperture = value at the centre
    h, w, K = 24, 24, 4
    margin = 60
    H, W = h * K + 2 * margin, w * K + 2 * margin
    hx = np.arange(W)[None, :].repeat(H, 0)
    raw_x = coords.out_to_raw(hx - margin, K)          # raw coordinate of each HR pixel centre
    hr = np.stack([0.1 + 0.01 * raw_x] * 3, -1)
    b = honest.make_burst(hr, h, w, 4, seed=1, K=K, sigma_px=1.0, exposure_jitter=0.0, black=0, white=65535,
                          margin=margin)
    xx = np.arange(w)[None, :].repeat(h, 0).astype(float)
    for k in range(4):
        # frame k pixel x sees scene point M^-1(x) = x - t (pure translation)
        tx = b["params"][k][0]
        assert np.max(np.abs(b["clean"][k] - (0.1 + 0.01 * (xx - tx)))) < 1e-9
    gx, _ = coords.out_grid(h, w, 2)
    assert np.max(np.abs(b["gt"][..., 0] - (0.1 + 0.01 * gx))) < 1e-9


def test_honest_flow_labels_consistent_with_frames():
    """Translation only, smooth scene: frame_k(p + v_k(p)) == reference_render(p) at fractional points."""
    h, w, K = 32, 32, 4
    hr = honest.chart("noise_texture", h * K + 240, w * K + 240, seed=2)
    hr = honest.gaussian_filter(hr, (3, 3, 0))                    # smooth -> bilinear exactness irrelevant
    b = honest.make_burst(hr, h, w, 5, seed=7, K=K, exposure_jitter=0.0, black=0, white=65535)
    # re-render: the value seen by frame k at x equals the scene integrated around M^-1(x)
    margin = honest.required_margin(h, w, K, 4 * 2.0)
    sc = honest.Scene(hr, K, margin)
    yy, xx = np.mgrid[0:h, 0:w].astype(float)
    cm = cfa.channel_map("RGGB", h, w)
    centre = ((w - 1) / 2, (h - 1) / 2)
    for k in range(5):
        rgb = honest.render(sc, [], b["params"][k], centre, [], xx, yy, 1.0)
        f = np.take_along_axis(rgb, cm[..., None], 2)[..., 0]
        assert np.max(np.abs(f - b["clean"][k])) < 1e-12
        # flow label: M_k(p) = p + v_k(p)
        mx, my = honest.forward(b["params"][k], centre, xx, yy)
        assert np.max(np.abs(mx - xx - b["flows"][k][..., 0])) < 1e-12
        assert np.max(np.abs(my - yy - b["flows"][k][..., 1])) < 1e-12


def test_honest_roll_inverse_roundtrip():
    rng = np.random.default_rng(0)
    P = honest.trajectory(8, rng, 2.0, 0.7, roll_deg=0.2)
    assert np.all(P[0] == 0)
    c = (100.0, 80.0)
    px, py = rng.random(1000) * 200, rng.random(1000) * 160
    for p in P:
        x, y = honest.forward(p, c, px, py)
        bx, by = honest.inverse(p, c, x, y)
        assert np.max(np.abs(bx - px)) < 1e-9 and np.max(np.abs(by - py)) < 1e-9


def test_honest_noise_statistics():
    h, w, K = 64, 64, 2
    hr = _flat(h * K + 200, w * K + 200, (0.25, 0.25, 0.25))
    a, bb = 4e-4, 2e-5
    b = honest.make_burst(hr, h, w, 12, seed=5, K=K, noise=(a, bb), exposure_jitter=0.0, S=2,
                          black=0, white=65535)
    y = b["raw"].astype(float) / 65535.0
    var = y.var()
    assert abs(var / (a * 0.25 + bb) - 1) < 0.03, var


def test_honest_exposure_jitter_and_object_occlusion():
    h, w, K = 48, 48, 2
    hr = _flat(h * K + 300, w * K + 300, (0.3, 0.3, 0.3))
    obj = {"centre": (24.0, 24.0), "radius": 6.0, "content": _flat(h * K + 300, w * K + 300, (0.6, 0.6, 0.6))}
    b = honest.make_burst(hr, h, w, 5, seed=2, K=K, sigma_px=0.5, objects=[obj], obj_velocity=[(1.5, 0.0)],
                          exposure_jitter=0.03, black=0, white=65535, S=4)
    assert b["gains"][0] == 1 and np.all(np.abs(b["gains"] - 1) <= 0.03)
    assert b["on_object"].sum() > 0
    # object pixels move by object velocity + camera; occlusion grows with frame index
    occ = [o.sum() for o in b["occlusion"]]
    assert occ[0] == 0 and occ[4] > occ[1] > 0
    k = 4
    on = b["on_object"]
    v = b["flows"][k][on] - b["flows"][k][~on].mean(axis=0)   # camera is pure translation here (roll 0)
    assert np.allclose(v, [1.5 * k, 0.0], atol=1e-9)


def test_charts_render():
    for kind in ("zoneplate", "siemens", "slanted_edge", "noise_texture", "colour_patches", "text"):
        c = honest.chart(kind, 64, 80, seed=1)
        assert c.shape == (64, 80, 3) and np.isfinite(c).all() and c.min() >= 0 and c.max() <= 1, kind
