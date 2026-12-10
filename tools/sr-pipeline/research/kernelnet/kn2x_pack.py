# SPDX-License-Identifier: Apache-2.0
"""Pack one CLI dump (SRP_FRAMES_DUMP + SRP_R_DUMP of a synthetic scene merged at --scale 2) + the scene's 2x truth into a
compact fp16 sample for kn2x.py: frames.npy (K,H,W), r.npy (K-1,H/2,W/2), flow_NN files + meta.txt + wronski_cov.f32 kept,
gt.npy (2H,2W,3), noise_true.npy. usage: kn2x_pack.py DUMP_DIR LABELS_NPZ"""
import glob, os, sys
import numpy as np
d, lab = sys.argv[1], sys.argv[2]
m = dict(l.split(None, 1) for l in open(f'{d}/meta.txt').read().strip().split('\n'))
w, h = int(m['w']), int(m['h'])
fr = sorted(glob.glob(f'{d}/frame_*.f32'))
np.save(f'{d}/frames.npy', np.stack([np.fromfile(f, np.float32).reshape(h, w) for f in fr]).astype(np.float16))
rs = sorted(glob.glob(f'{d}/r_*_{w // 2}x{h // 2}.f32'))
np.save(f'{d}/r.npy', np.stack([np.fromfile(f, np.float32).reshape(h // 2, w // 2) for f in rs]).astype(np.float16))
L = np.load(lab)
np.save(f'{d}/gt.npy', L['gt'].astype(np.float16)); np.save(f'{d}/noise_true.npy', L['noise'])
for f in fr + rs + glob.glob(f'{d}/pre_*.f32') + glob.glob(f'{d}/accumulated_rejection*'):
    os.remove(f)
print(len(fr), 'frames packed')
