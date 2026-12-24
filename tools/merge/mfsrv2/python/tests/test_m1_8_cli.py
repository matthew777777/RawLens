# SPDX-License-Identifier: Apache-2.0
"""M1.8 gate: command line -> options, pure mode, noise estimation fallbacks, output files, end-to-end run."""
import importlib.util
import os
import pathlib
import tempfile

import numpy as np

from gen import honest
from mfsrv2 import imageio, noise, pipeline

_spec = importlib.util.spec_from_file_location("mfsrv2_cli", pathlib.Path(__file__).resolve().parents[1] / "mfsrv2.py")
cli = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cli)


def test_flags_map_to_options():
    opt, ch = cli.options(cli.parse(["x.dng"]))
    assert opt == pipeline.mfsrv2(s=1) and ch == []
    opt, ch = cli.options(cli.parse(["x.dng", "-s", "2", "--analytic-wronski"]))
    assert opt == pipeline.pure(s=2) and ch == []
    for flag, (field, _) in cli.SWITCHES.items():
        for mode in ([], ["--analytic-wronski"]):
            base, _ = cli.options(cli.parse(["x.dng"] + mode))
            on = getattr(base, field)
            opt, ch = cli.options(cli.parse(["x.dng", f"--{'no-' if on else ''}{flag}"] + mode))
            assert getattr(opt, field) is (not on) and ch == [field], flag


def test_noise_area_contains_the_crop():
    for start, size, full in ((0, 64, 3000), (2936, 64, 3000), (1500, 640, 3000), (100, 2000, 3000), (10, 64, 500), (0, 501 // 2 * 2, 501)):
        lo, hi = cli._widen(start, size, full)
        assert lo % 2 == 0 and 0 <= lo <= start and start + size <= hi <= full
        assert hi - lo >= min(max(size, cli.NOISE_AREA), full) // 2 * 2


def test_pure_mode_turns_every_choice_off():
    p = pipeline.pure()
    assert not p.noise_gate and not p.consensus and not p.camera_prior and not p.cross_check and (p.exposure, p.dual, p.edge, p.per_channel, p.rmax_scaled, p.s3, p.grey, p.law) == \
        (False, False, "zero", False, False, False, "fft", "threshold")
    assert p.robustness and p.prior and p.rc_rule            # published parts stay on


def test_tiff_round_trip():
    import tifffile
    a = np.random.default_rng(1).random((11, 17, 3)) * 1.2 - 0.1
    with tempfile.TemporaryDirectory() as d:
        imageio.write_tiff16(os.path.join(d, "a.tif"), a)
        b = tifffile.imread(os.path.join(d, "a.tif"))
    assert b.dtype == np.uint16 and b.shape == a.shape
    assert np.abs(b / 65535.0 - np.clip(a, 0, 1)).max() <= 0.5 / 65535 + 1e-12


def test_preview_keeps_white_neutral():
    m = np.array([[0.9, -0.3, -0.1], [-0.4, 1.2, 0.2], [0.0, 0.2, 0.6]])
    wb = np.array([2.0, 1.0, 1.5])
    grey_card = np.broadcast_to(0.4 / wb, (8, 12, 3))
    p = imageio.preview(grey_card, wb, m, flip=6, exposure=1.0)
    assert p.shape == (12, 8, 3) and np.ptp(p) == 0


def _burst(kind, seed, size=256, noise_name="lapis_day"):
    hr = honest.chart(kind, size * 4 + 400, size * 4 + 400, seed=seed)
    b = honest.make_burst(hr, size, size, 6, seed, K=4, noise=noise_name, S=4)
    J = [(r.astype(float) - 64) / 959 for r in b["raw"]]
    return J, [(r > 0) & (r < 1023) for r in b["raw"]]


def test_noise_estimate_without_whole_pixel_pairs():
    """Textured scene, pure translation: stage 1 alone is far too high, looser pairs bring it down (D42)."""
    fl = noise.quantisation_floor(1023, 64)
    for kind, seed in (("noise_texture", 22), ("text", 22)):
        J, M = _burst(kind, seed)
        a, b = honest.NOISE_PRESETS["lapis_day"]
        mu = float(np.median(J[0]))
        lv = lambda m: np.mean([m.var(mu, c) for c in range(3)]) / (a * mu + b + fl)
        first, m = noise.fit_burst(J, masks=M, floor=fl), pipeline.estimate_noise(J, M, fl)
        print(f"    {kind}: stage 1 x{lv(first):.1f}, final x{lv(m):.1f} ({m.source})")
        assert lv(m) < 0.5 * lv(first) and lv(m) > 0.8
        assert (m.a >= 0).all() and all(m.var(y, c) > 0 for y in (0.0, 0.5, 1.0) for c in range(3))


def test_constant_noise_limit_of_the_transform():
    J = np.linspace(0, 1, 101)
    g0, g = noise.gat(J, 0.0, 1e-4), noise.gat(J, 1e-9, 1e-4)
    assert np.abs(np.diff(g0) - np.diff(g)).max() < 1e-4 * np.diff(g0).max()


def test_synthetic_run_end_to_end():
    quiet = lambda *_: None
    one = cli.run(cli.parse(["--synthetic", "noise_texture", "--frames", "1"]), quiet)[1]["psnr"]
    a = cli.parse(["--synthetic", "noise_texture", "--frames", "6"])
    rgb, rep, _ = cli.run(a, quiet)
    lines = []
    pure = cli.run(cli.parse(["--synthetic", "noise_texture", "--frames", "6", "--analytic-wronski"]), lines.append)[1]
    print(f"    1 frame {one:.2f} dB, 6 frames {rep['psnr']:.2f} dB, pure with 6 frames {pure['psnr']:.2f} dB")
    assert rgb.shape == (256, 256, 3) and rep["psnr"] > one + 1.0
    assert pure["reference_only"] == 1.0 and any("WARNING" in s for s in lines)     # literal Rmax = 8 (D40)
