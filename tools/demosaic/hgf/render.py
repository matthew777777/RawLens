# SPDX-License-Identifier: Apache-2.0
"""Crops of a real Bayer DNG: AMaZE (external program) next to checkpoints, same colour processing, no sharpening.
  render.py DNG OUT.png --ckpt A.pt B.pt --amaze EXE [--at x,y ...] [--size 160] [--zoom 4] [--auto N]"""
import argparse
import cv2, numpy as np, rawpy, torch
from common import to_srgb
from evaluate import amaze
from model import demosaic, load_net

a = argparse.ArgumentParser(); a.add_argument("dng"); a.add_argument("out"); a.add_argument("--ckpt", nargs="+"); a.add_argument("--amaze")
a.add_argument("--at", nargs="*", default=[]); a.add_argument("--size", type=int, default=160); a.add_argument("--zoom", type=int, default=4); a.add_argument("--auto", type=int, default=0); a = a.parse_args()
with rawpy.imread(a.dng) as r:
    v = r.raw_image_visible.astype(np.float32); pat = r.raw_pattern; bl = np.array(r.black_level_per_channel, np.float32); wb = np.array(r.camera_whitebalance, np.float32)
    col = r.raw_colors_visible; v = (v - bl[col]) / (r.white_level - bl.mean()); cm = r.color_matrix[:, :3].copy(); desc = r.color_desc
assert pat.shape == (2, 2), pat
wb = np.where(wb > 0, wb, wb[1]); v = v * (wb / wb[1])[col]
y0, x0 = [(y, x) for y in range(2) for x in range(2) if chr(desc[pat[y, x]]) == "R"][0]
v = v[y0:, x0:]; v = np.clip(v[:v.shape[0] // 2 * 2, :v.shape[1] // 2 * 2], -.05, 1)  # common white: no pink clipping
S = a.size; pts = [tuple(int(t) // 2 * 2 for t in p.split(",")) for p in a.at]
if a.auto:  # tiles where the first checkpoint and AMaZE disagree most, relative to brightness; spaced apart
    n0 = load_net(a.ckpt[0]); sc = []; T = 1008
    for y in range(0, v.shape[0] - T + 1, T):
        for x in range(0, v.shape[1] - T + 1, T):
            c = v[y:y + T, x:x + T].copy(); q = np.abs(np.sqrt(np.maximum(amaze(a.amaze, c), 0)) - np.sqrt(np.maximum(demosaic(n0, torch.from_numpy(c)).detach().numpy(), 0))).mean(2)
            for yy in range(S // 2, T - S - S // 2, S):
                for xx in range(S // 2, T - S - S // 2, S): sc.append((q[yy:yy + S, xx:xx + S].mean(), (x + xx) // 2 * 2, (y + yy) // 2 * 2))
    for _, x, y in sorted(sc, reverse=True):
        if len(pts) >= a.auto + len(a.at): break
        if all(abs(x - u) + abs(y - w) > 3 * S for u, w in pts): pts.append((x, y))
ex = v[::7, ::7]; gain = min(.18 / max(np.mean(np.maximum(ex, 0)), 1e-4), 6)
M = np.eye(3) if not np.any(cm) else cm / cm.sum(1, keepdims=True)
nets = [load_net(f) for f in a.ckpt]; rows = []
for x, y in pts:
    P = 32; y1, x1 = max(y - P, 0), max(x - P, 0); c = v[y1:y + S + P, x1:x + S + P].copy(); c = c[:c.shape[0] // 2 * 2, :c.shape[1] // 2 * 2]
    ims = [amaze(a.amaze, c)] + [demosaic(n, torch.from_numpy(c)).detach().numpy() for n in nets]; row = []
    for im in ims:
        im = im[y - y1:y - y1 + S, x - x1:x - x1 + S] @ M.T.astype(np.float32) * gain
        row.append(cv2.resize((np.clip(to_srgb(np.clip(im, 0, 1)), 0, 1) * 255).astype(np.uint8), None, fx=a.zoom, fy=a.zoom, interpolation=cv2.INTER_NEAREST)); row.append(np.full((S * a.zoom, 6, 3), 255, np.uint8))
    rows += [np.hstack(row[:-1]), np.full((6, row[0].shape[1] * len(ims) + 6 * (len(ims) - 1), 3), 255, np.uint8)]
cv2.imwrite(a.out, np.vstack(rows[:-1])[:, :, ::-1]); print(a.out, v.shape, "points", pts, "left to right: AMaZE", a.ckpt)
