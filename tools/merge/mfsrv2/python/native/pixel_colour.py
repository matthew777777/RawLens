# SPDX-License-Identifier: Apache-2.0
"""Pixels up to the 7 series write plain sRGB as the colour matrices of their DNGs, with the white balance in them twice, so a merge that
copies the tags comes out faded. repair() puts the camera's real colour into the tags that finish.source_tags read."""
import re

import numpy as np

SRGB_D50 = np.array([[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]])
BRADFORD = np.array([[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]])
D50 = np.array([0.96422, 1.0, 0.82521])
LAMP, DAYLIGHT = np.array([1.09850, 1.0, 0.35585]), np.array([0.95047, 1.0, 1.08883])
WHITE = {3: LAMP, 17: LAMP, 24: LAMP, 1: DAYLIGHT, 21: DAYLIGHT}
# White-balanced camera colour to linear sRGB. The 12 MP Sony IMX363 of the Pixel 3 to 6a, and the main camera of the newer ones.
IMX363 = np.array([[1.461, -.398, -.063], [-.147, 1.346, -.199], [.045, -.701, 1.656]])
MAIN_LAMP = np.array([[1.72, -.52, -.20], [-.34, 1.41, -.07], [-.05, -1.00, 2.05]])
MAIN_DAYLIGHT = np.array([[1.77, -.76, -.01], [-.17, 1.18, -.01], [.06, -.85, 1.79]])
WITH_IMX363 = re.compile(r"Pixel (3|3 XL|3a|3a XL|4|4 XL|4a|4a \(5G\)|5|5a|6a)")


def _matrix(tag):
    return (np.array(tag[3][0::2], float) / np.array(tag[3][1::2], float)).reshape(3, 3)


def _tag(code, m):
    return (code, 10, 9, tuple(int(x) for v in np.asarray(m).ravel() for x in (round(v * 1000000), 1000000)), True)


def repair(tags):
    """The same tags, or a copy with real colour matrices when the file is a Pixel's with plain sRGB ones."""
    model = tags[272][3] if 272 in tags else ""
    model = (model.decode("ascii", "replace") if isinstance(model, bytes) else str(model)).strip("\0 ")
    if not model.startswith("Pixel") or 50964 not in tags or np.abs(_matrix(tags[50964]) - SRGB_D50).max() > 0.01:
        return tags
    out = dict(tags)
    for light, cm, cc, fm in ((50778, 50721, 50723, 50964), (50779, 50722, 50724, 50965)):
        if light not in tags or cm not in tags:
            continue
        code = tags[light][3]
        code = int(code[0] if isinstance(code, (tuple, list)) else code)
        if code not in WHITE:
            return tags
        white, lamp = WHITE[code], WHITE[code] is LAMP
        real = IMX363 if WITH_IMX363.fullmatch(model) else MAIN_LAMP if lamp else MAIN_DAYLIGHT
        calibration = np.diag(_matrix(tags[cc])) if cc in tags else np.ones(3)
        neutral = calibration if max(abs(calibration[0] - 1), abs(calibration[2] - 1)) > 0.15 else _matrix(tags[cm]) @ white
        if neutral.min() <= 0.05:
            return tags
        to_d50 = np.linalg.inv(BRADFORD) @ np.diag((BRADFORD @ D50) / (BRADFORD @ white)) @ BRADFORD
        out[cm] = _tag(cm, np.diag(neutral / neutral[1]) @ np.linalg.inv(SRGB_D50 @ real) @ to_d50)
        out[fm] = _tag(fm, SRGB_D50 @ real)
        out.pop(cc, None)
    return out
