# SPDX-License-Identifier: Apache-2.0
"""M1.1 unit checks: N1 (CFA, normalisation) and N2 (coordinates).

Run: python tests/run.py   (venv python; no pytest needed)
"""
import itertools

import numpy as np

from mfsrv2 import cfa, coords

TOL = 1e-12


def scene(c, x, y):
    """Smooth analytic scene, one function per channel, defined on continuous coordinates."""
    k = [(0.31, 0.17), (0.23, 0.29), (0.13, 0.37)][c]
    return 0.5 + 0.2 * np.sin(k[0] * x + 0.4 * c) * np.cos(k[1] * y - 0.3 * c) + 0.01 * c


def sensor_frame(pattern, h, w, t):
    """Sensor RAW (float) of a frame whose content is translated by t = (tx, ty): frame(X) = scene(X - t)."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    cm = cfa.channel_map(pattern, h, w)
    out = np.empty((h, w))
    for c in range(3):
        m = cm == c
        out[m] = scene(c, xx[m] - t[0], yy[m] - t[1])
    return out


# ---------------- N1: CFA ----------------

def test_crop_pattern_all():
    # cropping by (1,0) / (0,1) / (1,1) moves the phase; composing crops is additive mod 2
    assert cfa.crop_pattern("RGGB", 1, 0) == "GRBG"
    assert cfa.crop_pattern("RGGB", 0, 1) == "GBRG"
    assert cfa.crop_pattern("RGGB", 1, 1) == "BGGR"
    for p in cfa.PATTERNS:
        for a, b, c, d in itertools.product(range(3), repeat=4):
            assert cfa.crop_pattern(cfa.crop_pattern(p, a, b), c, d) == cfa.crop_pattern(p, a + c, b + d)


def test_to_rggb_every_pattern_and_odd_crop():
    for p in cfa.PATTERNS:
        for cx, cy in itertools.product(range(2), repeat=2):
            for h, w in [(10, 12), (11, 13)]:
                sensor = np.arange((h + 2) * (w + 2)).reshape(h + 2, w + 2)
                crop = sensor[cy:cy + h, cx:cx + w]
                pc = cfa.crop_pattern(p, cx, cy)
                img, (ox, oy) = cfa.to_rggb(crop, pc)
                assert cfa.crop_pattern(pc, ox, oy) == "RGGB"
                assert img.shape[0] % 2 == 0 and img.shape[1] % 2 == 0
                # bookkeeping: normalised (0,0) is sensor (cx+ox, cy+oy) and that sensor site is R
                assert img[0, 0] == sensor[cy + oy, cx + ox]
                assert p[cfa.site_index(cx + ox, cy + oy)] == "R"


def test_normalize_black_per_site_after_odd_crop():
    black = np.array([60.0, 64.0, 68.0, 72.0])      # per site of the sensor cell
    white = 1023.0
    h, w = 9, 11
    yy, xx = np.mgrid[0:h, 0:w]
    sites = cfa.site_index(xx, yy)
    level = 0.25
    raw = black[sites] + level * (white - black[sites])
    for cx, cy in itertools.product(range(2), repeat=2):
        crop = raw[cy:, cx:]
        pc = cfa.crop_pattern("GRBG", cx, cy)
        img, off = cfa.to_rggb(crop, pc)
        total = (cx + off[0], cy + off[1])
        n, sat, blk = cfa.normalize(img, black, white, offset=total)
        assert np.max(np.abs(n - level)) < TOL, (cx, cy)
        assert not sat.any() and not blk.any()
    # masks
    n, sat, blk = cfa.normalize(np.array([[1023, 500], [500, 600]]), 64, 1023)
    assert sat.tolist() == [[True, False], [False, False]]
    # black clipping = the measured floor, not "<= black": a clamping sensor piles up at black ...
    rng = np.random.default_rng(0)
    clamped = np.maximum(np.round(64 + rng.normal(0, 4, (64, 64))), 64)
    _, _, blk = cfa.normalize(clamped, 64, 1023)
    assert blk.sum() == (clamped == 64).sum() and blk.mean() > 0.4
    # ... an unclamped sensor keeps below-black noise: only the per-site minima are flagged
    free = np.round(64 + rng.normal(0, 4, (64, 64)))
    n, _, blk = cfa.normalize(free, 64, 1023)
    assert (n < 0).mean() > 0.4 and blk.mean() < 0.02    # below black kept unless clip=True


def test_mosaic_matches_channel_map():
    rgb = np.random.default_rng(1).random((6, 8, 3))
    m = cfa.mosaic(rgb, "RGGB")
    assert m[0, 0] == rgb[0, 0, 0] and m[0, 1] == rgb[0, 1, 1] and m[1, 0] == rgb[1, 0, 1] and m[1, 1] == rgb[1, 1, 2]


# ---------------- N2: coordinates ----------------

def test_out_grid_identity_and_roundtrip():
    x = np.linspace(-0.5, 20.5, 97)
    for s in (1, 2, 3):
        assert np.max(np.abs(coords.out_to_raw(coords.raw_to_out(x, s), s) - x)) < TOL
    assert np.max(np.abs(coords.out_to_raw(np.arange(7), 1) - np.arange(7))) < TOL


def test_s2_centre_alignment():
    # the s x s output pixels covering raw pixel k average to k; extents coincide
    for s in (2, 3):
        u = np.arange(10 * s)
        x = coords.out_to_raw(u, s)
        assert np.max(np.abs(x.reshape(10, s).mean(axis=1) - np.arange(10))) < TOL
        left = coords.out_to_raw(-0.5, s)
        right = coords.out_to_raw(10 * s - 0.5, s)
        assert abs(left + 0.5) < TOL and abs(right - 9.5) < TOL


def test_quad_grid():
    i = np.arange(6)
    assert np.max(np.abs(coords.raw_to_quad(coords.quad_to_raw(i)) - i)) < TOL
    assert np.max(np.abs(coords.quad_to_raw(i) - (2 * i + 0.5))) < TOL
    # both raw pixels of quad i map to quad i; area boundaries
    for k in range(12):
        assert coords.quad_index(k) == k // 2
    assert coords.quad_index(1.49) == 0 and coords.quad_index(1.5) == 1 and coords.quad_index(-0.5) == 0


def test_tiles():
    # 64 raw px, quad grid, T = 16 quads -> 2 tiles; raw grid T = 16 -> 4 tiles; partial tile counts
    assert coords.tile_count(64, 16, 2) == 2 and coords.tile_count(64, 16, 1) == 4
    assert coords.tile_count(70, 16, 2) == 3
    assert coords.tile_index(31, 16, 2) == 0 and coords.tile_index(32, 16, 2) == 1
    assert coords.tile_index(15, 16, 1) == 0 and coords.tile_index(16, 16, 1) == 1


def test_fractional_shift_all_phases():
    """0.25 px steps x 4 CFA phases x 4 sensor patterns, s = 1 and 2.

    For every output pixel and every gather candidate of the right channel, the frame-n
    sample value must equal the scene at reference coordinate p + d. This pins the sign of the
    flow, the sign of d, the crop/phase bookkeeping and the output-grid mapping together.
    """
    H, W = 40, 44
    steps = [0.0, 0.25, 0.5, 0.75, -0.25, 1.75]
    checked = 0
    for pattern in cfa.PATTERNS:
        for cx, cy in itertools.product(range(2), repeat=2):
            for tx, ty in itertools.product(steps, repeat=2):
                t = (tx, ty)
                sensor = sensor_frame(pattern, H, W, t)
                crop = sensor[cy:cy + H - 4, cx:cx + W - 4]
                img, (ox, oy) = cfa.to_rggb(crop, cfa.crop_pattern(pattern, cx, cy))
                X0, Y0 = cx + ox, cy + oy          # normalised (0,0) in sensor coordinates
                h, w = img.shape
                cm = cfa.channel_map("RGGB", h, w)
                for s in (1, 2):
                    x, y = coords.out_grid(h, w, s)
                    x, y = x[4 * s:-4 * s:3, 4 * s:-4 * s:3], y[4 * s:-4 * s:3, 4 * s:-4 * s:3]
                    qx, qy = x + tx, y + ty                     # v_n = t (sampling convention)
                    ix, iy, dx, dy = coords.nearest_3x3(qx, qy)
                    assert np.all(np.abs(dx) <= 1.5 + TOL) and np.all(np.abs(dy) <= 1.5 + TOL)
                    ok = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                    assert ok.all()
                    vals = img[iy, ix]
                    chans = cm[iy, ix]
                    for c in range(3):
                        m = chans == c
                        px = (x[..., None] + dx)[m] + X0    # reference coord p + d, sensor frame
                        py = (y[..., None] + dy)[m] + Y0
                        err = np.max(np.abs(vals[m] - scene(c, px, py)))
                        assert err < 1e-12, (pattern, cx, cy, t, s, c, err)
                        checked += int(m.sum())
                    # each 3x3 holds exactly: R 2-4 samples total with G 4-5, B 2-4 (RGGB lattice)
                    ng = (chans == 1).sum(axis=-1)
                    assert ng.min() >= 4 and ng.max() <= 5
    assert checked > 100000


def test_sign_convention_detects_flip():
    """Negative control: using q = p - t instead of p + t must fail the same check."""
    H, W = 24, 24
    t = (0.75, -0.25)
    img = sensor_frame("RGGB", H, W, t)
    cm = cfa.channel_map("RGGB", H, W)
    x, y = coords.out_grid(H, W, 1)
    x, y = x[4:-4, 4:-4], y[4:-4, 4:-4]
    ix, iy, dx, dy = coords.nearest_3x3(x - t[0], y - t[1])
    vals, chans = img[iy, ix], cm[iy, ix]
    m = chans == 1
    err = np.max(np.abs(vals[m] - scene(1, (x[..., None] + dx)[m], (y[..., None] + dy)[m])))
    assert err > 1e-3
