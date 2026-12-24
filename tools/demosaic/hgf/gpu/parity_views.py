# SPDX-License-Identifier: Apache-2.0
"""hgfu/views.h against views.py (interior), and what the correction is worth in the whole engine: parity_views.py VIEWS_HOST APP_HOST TMP"""
import os, subprocess, sys
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import test_set
from unified import cfa_index
from views import fix_views
vh, app, tmp = sys.argv[1:4]; bad = 0
im = [l(f)[:512, :768] for f, l in [t for t in test_set("kodak") if t[1](t[0]).shape[1] == 768][:6]]; g = np.concatenate([np.concatenate(im[i:i + 2], 1) for i in (0, 2, 4)], 0)[:1504, :1504].astype(np.float32); H, W = g.shape[:2]


def views(g, k):  # one sharp picture per pixel of a block, shifted: the picture itself is the truth
    s = (k - 1) / 2; m = np.empty_like(g)
    for a in (0, 1):
        for b in (0, 1): m[a::2, b::2] = cv2.warpAffine(g, np.float32([[1, 0, s * (2 * b - 1)], [0, 1, s * (2 * a - 1)]]), (W, H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT).clip(0, 1)[a::2, b::2]
    return m


for order in ("RGGB", "GRBG"):
    idx = cfa_index(H, W, 2, order)
    for k in (-1.5, -1, 0, 1):
        c = np.take_along_axis(views(g, k), idx[..., None], 2)[..., 0]; c = (c + np.random.default_rng(0).normal(size=c.shape) * np.sqrt(1e-4 * c + 1e-6)).astype(np.float32); c[600:640, 700:760] = 1.5
        c.tofile(tmp + "/v.f32"); s = subprocess.run([vh, tmp + "/v.f32", str(W), str(H), str(int(order[0] == "G")), "1e-4", "1e-6", tmp + "/v.out"], capture_output=True, text=True); assert s.returncode == 0, s.stderr
        o = np.fromfile(tmp + "/v.out", np.float32).reshape(H, W); r = fix_views(c, idx, 1e-4, 1e-6, clip=1.4); far = cv2.dilate((c >= 1.4).astype(np.uint8), np.ones((13, 13))) == 0; far[:16] = far[-16:] = 0; far[:, :16] = far[:, -16:] = 0
        d = np.abs(o - r)[far]; e = []
        u = np.clip(np.rint(c * np.array([.5, 1, .6], np.float32)[idx] * 960 + 63), 0, 1022).astype(np.uint16); u.tofile(tmp + "/v.u16")
        for off in ("1", None):
            env = {**os.environ, "NO_GAIN": "1", **({"NO_VIEWS": "1"} if off else {})}; t = subprocess.run([app, tmp + "/v.u16", str(W), str(H), "2", str(["RGGB", "GRBG"].index(order)), "63", "1023", "0", tmp + "/w.u16"], capture_output=True, text=True, env=env); assert t.returncode == 0, t.stdout
            w = (np.fromfile(tmp + "/w.u16", np.uint16).reshape(H, W).astype(np.float32) - 63) / 960; bi = cfa_index(H, W, 1, order); w /= np.array([.5, 1, .6], np.float32)[bi]
            e.append(1e3 * np.sqrt(((np.sqrt(w.clip(0)) - np.sqrt(np.take_along_axis(g, bi[..., None], 2)[..., 0])) ** 2)[far].mean()))
        ok = (d > 1e-5).mean() < 1e-3 and (e[1] < .75 * e[0] if k < 0 else e[1] < 1.005 * e[0]); bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {order} step {k:<4g} C++ differs from python in {100 * (d > 1e-5).mean():.2f} % of pixels | engine error to the true picture {e[0]:.1f} -> {e[1]:.1f} | {t.stdout.split()[-1]} reversed", flush=True)
sys.exit(bad > 0)
