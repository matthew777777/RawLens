# SPDX-License-Identifier: Apache-2.0
"""Pixels up to the 7 series: plain sRGB matrices are replaced, everything else is left alone."""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "native"))
import pixel_colour  # noqa: E402


def _pixel4a():
    """The colour tags of a real Pixel 4a DNG."""
    srgb = [.4375, .3828125, .140625, .21875, .71875, .0625, .015625, .09375, .7109375]
    m = {50721: [1.7265625, -.8203125, -.265625, -.96875, 1.875, .0390625, .0390625, -.1484375, .7734375],
         50722: [2.8125, -1.9453125, -.4921875, -1.0703125, 2.1796875, -.0078125, .0546875, -.140625, 1.2421875],
         50723: np.diag([.46875, 1, .6640625]), 50724: np.diag([.6640625, 1, .34375]), 50964: srgb, 50965: srgb}
    return {272: (272, 2, 9, "Pixel 4a", True), 50778: (50778, 3, 1, 21, True), 50779: (50779, 3, 1, 17, True),
            **{c: pixel_colour._tag(c, v) for c, v in m.items()}}


def test_pixel_4a_gets_real_colours():
    new = pixel_colour.repair(_pixel4a())
    for cm, fm, white, want in ((50721, 50964, pixel_colour.DAYLIGHT, [.46875, 1, .6640625]), (50722, 50965, pixel_colour.LAMP, [.6640625, 1, .34375])):
        seen = pixel_colour._matrix(new[cm]) @ white
        assert np.allclose(seen / seen[1], want, atol=2e-3)                      # white balance once, not twice
        assert np.allclose(pixel_colour._matrix(new[fm]).sum(1), pixel_colour.D50, atol=3e-3)
    assert 50723 not in new and 50724 not in new
    assert pixel_colour.repair(new) is new


def test_real_matrices_and_other_cameras_stay():
    other = {**_pixel4a(), 272: (272, 2, 9, "SM-G950F", True)}
    assert pixel_colour.repair(other) is other
    real = {**_pixel4a(), 50964: pixel_colour._tag(50964, [.65, .15, .16, .26, .79, -.05, .03, -.48, 1.27])}
    assert pixel_colour.repair(real) is real
