# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Develops DNGs to exposed scene-linear ACEScg (float16 .npy, half size) for the LTM prototype.

usage: python scenes.py OUT_DIR SAE_WEIGHTS.bin NAME=frame.dng [NAME=ref.dng,short.dng,...]
A comma list is a bracket: clipped reference pixels are rebuilt from the shorter frames (translation
aligned, no deghosting: prototype only). Exposure = the app's learned scene meter.
"""
import math
import os
import sys

import cv2
import numpy as np
import rawpy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../models/scene-ae"))
from camera import NIGHT_DEPTH, night_offset  # noqa: E402
from eval_real import exif  # noqa: E402
from features import features  # noqa: E402
from model_np import load, predict  # noqa: E402

AP0_TO_AP1 = np.array([[1.4514393161, -0.2365107469, -0.2149285693],
                       [-0.0765537734, 1.1762296998, -0.0996759264],
                       [0.0083161484, -0.0060324498, 0.9977163014]], np.float32)


sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../merge/mfsrv2/python"))
from mfsrv2.opcodes import gain_maps, gain_at  # noqa: E402


def shading(path, h, w):
    """(h, w, 3) lens shading gains from the DNG's OpcodeList2 GainMaps (rawpy ignores them), or None.
    Applied per channel after development: colour shading is a few %, so the camera-to-ACES mix of the
    three gains is a second-order error the LTM tests do not see."""
    maps = gain_maps(path)
    if not maps:
        return None
    if len(maps) >= 4:
        g = {((m["top"]) % 2, (m["left"]) % 2): gain_at(m, h, w) for m in maps[:4]}
        return np.stack([g[0, 0], .5 * (g[0, 1] + g[1, 0]), g[1, 1]], -1).astype(np.float32)
    m = maps[0]
    planes = [gain_at(dict(m, map=m["map"][min(i, len(m["map"]) - 1):][:1]), h, w) for i in range(3)]
    return np.stack(planes, -1).astype(np.float32)


def develop(path):
    rgb, raw = develop_raw(path)
    if os.environ.get("LTM_NO_SHADING") != "1":
        g = shading(path, *rgb.shape[:2])
        if g is not None:
            rgb = rgb * g
            print(f"  shading corner/centre {g[0, 0, 1] / g[g.shape[0] // 2, g.shape[1] // 2, 1]:.2f}")
    return rgb, raw


def develop_raw(path):
    with rawpy.imread(path) as r:
        rgb = r.postprocess(half_size=r.raw_pattern is not None, use_camera_wb=True, no_auto_bright=True,
                            gamma=(1, 1), output_bps=16, output_color=rawpy.ColorSpace.ACES, user_flip=0)
        raw = r.raw_image_visible.astype(np.float32)
        black, white = float(np.mean(r.black_level_per_channel[:3])), float(r.white_level)
    if raw.ndim == 3:
        raw = raw[..., 1]
        rgb = cv2.resize(rgb.astype(np.float32), None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    return rgb.astype(np.float32) / 65535, (raw - black) / (white - black)


def ev100(e):
    if not e.get("t") or not e.get("iso"):
        return None
    return math.log2((e.get("f") or 1.8) ** 2 / e["t"]) - math.log2(e["iso"] / 100)


def meter(layers, values, e):
    h, w = values.shape
    stride = max(1, values.size // 65536) | 1
    i = np.arange(0, values.size, stride)
    f = features(values.reshape(-1)[i], (i % w + .5) / w, (i // w + .5) / h, ev100=ev100(e), focus=None)
    scene = ev100(e) + f[97] - math.log2(.127) if ev100(e) is not None else 8.0
    return float(predict(layers, f)), -night_offset(scene) / NIGHT_DEPTH, scene


def shift(ref, img):
    """Translation img -> ref on log green (phase correlation)."""
    a, b = (np.log2(np.clip(x[..., 1], 2e-3, .8)).astype(np.float32) for x in (ref, img))
    (dx, dy), _ = cv2.phaseCorrelate(b, a, cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F))
    return dx, dy


def bracket(paths):
    ref, raw = develop(paths[0])
    e0 = exif(paths[0])
    out, clip = ref.copy(), 1.0
    for p in sorted(paths[1:], key=lambda q: -exif(q)["t"]):
        e = exif(p)
        k = e0["t"] * e0["iso"] / (e["t"] * e["iso"])
        s, _ = develop(p)
        s *= k
        dx, dy = shift(np.minimum(ref, 1), np.minimum(s, 1))
        s = cv2.warpAffine(s, np.float32([[1, 0, dx], [0, 1, dy]]), s.shape[1::-1], flags=cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        peak = cv2.dilate(out.max(-1), np.ones((5, 5)))
        w = np.clip((peak / clip - .80) / .15, 0, 1)
        w = cv2.GaussianBlur(w, (0, 0), 1.5)[..., None]
        out = out * (1 - w) + s * w
        print(f"  x{k:.1f} shift {dx:.1f},{dy:.1f} filled {w.mean() * 100:.2f} %")
        clip = k
    return out, raw, e0


def main():
    out, layers = sys.argv[1], load(sys.argv[2])
    for a in sys.argv[3:]:
        name, files = a.split("=", 1)
        files = files.split(",")
        if len(files) > 1:
            rgb, raw, e = bracket(files)
        else:
            rgb, raw = develop(files[0])
            e = exif(files[0])
        ev, night, scene = meter(layers, raw, e)
        rgb = (rgb @ AP0_TO_AP1.T) * 2 ** ev
        np.save(os.path.join(out, name + ".npy"), rgb.astype(np.float16))
        np.save(os.path.join(out, name + "_night.npy"), np.float32(night))
        y = rgb @ np.array([.2722287, .6740818, .0536895])
        p = np.log2(np.maximum(np.percentile(y, [.5, 2, 50, 98, 99.5, 99.99]), 1e-6) / .18)
        print(f"{name:12s} ev {ev:+.2f} EV100 {scene:.1f} night {night:.2f} EV vs grey p0.5/2/50/98/99.5/99.99", np.round(p, 1), flush=True)


if __name__ == "__main__":
    main()
