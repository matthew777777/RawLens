# SPDX-License-Identifier: Apache-2.0
"""Lamp HDR score: python3 score.py OUT.f32 SYN_DIR HDR_WHITE"""
import sys, json, numpy as np
from scipy.ndimage import binary_erosion, binary_dilation, gaussian_filter
out, d, hw = sys.argv[1], sys.argv[2], float(sys.argv[3])
L = np.load(d + '/labels.npz')
gt = L['gt'].astype(np.float64)
gt = gt.reshape(gt.shape[0] // 2, 2, gt.shape[1] // 2, 2, 3).mean((1, 3))
lm = L['lamp'].reshape(gt.shape[0], 2, gt.shape[1], 2).any((1, 3))
n = gt.shape[0]
x = np.fromfile(out, 'f4').reshape(n, n, 3).astype(np.float64) * hw
pm = binary_dilation(L['masks'].any(0), iterations=4)
near = binary_dilation(lm, iterations=12)
stat = ~pm & ~near & (gt.max(-1) < 0.8)
stat[:8] = stat[-8:] = False; stat[:, :8] = stat[:, -8:] = False
sk = stat & (gt.min(-1) > 0.03)
gain = np.median(gt[sk] / np.maximum(x[sk], 1e-6), axis=0)
x = x * gain
psnr = 10 * np.log10(1 / ((x[stat] - gt[stat]) ** 2).mean())
core = binary_erosion(lm, iterations=2) if lm.any() else (Y0 := (gt @ np.array([0.25,0.5,0.25]))) > 1.0
core[:8]=core[-8:]=False; core[:,:8]=core[:,-8:]=False
Y = lambda v: np.maximum(v @ np.array([0.25, 0.5, 0.25]), 1e-4)
ly, lg = np.log2(Y(x)), np.log2(Y(gt))
e = (ly - lg)[core]
# detail: high-pass of log luma inside the lamp (LED dots + ramp), correlation with truth
hp = lambda v: v - gaussian_filter(v, 3)
hx, hg = hp(ly)[core], hp(lg)[core]
corr = float(np.corrcoef(hx, hg)[0, 1]) if hx.std() > 1e-9 else 0.0
# chroma inside the lamp: angle error of rgb vs truth, degrees
cx, cg = x[core], gt[core]
cos = (cx * cg).sum(-1) / np.maximum(np.linalg.norm(cx, axis=-1) * np.linalg.norm(cg, axis=-1), 1e-12)
ang = np.degrees(np.arccos(np.clip(cos, -1, 1)))
print(json.dumps(dict(hw=round(hw, 2), psnr_static=round(psnr, 2),
    lamp_peak_gt=round(float(Y(gt)[core].max()), 1), lamp_peak_out=round(float(Y(x)[core].max()), 1),
    within_halfEV=round(float((np.abs(e) < 0.5).mean()), 3), log2_rmse=round(float(np.sqrt((e ** 2).mean())), 2),
    detail_corr=round(corr, 3), chroma_deg=round(float(np.median(ang)), 1))))
