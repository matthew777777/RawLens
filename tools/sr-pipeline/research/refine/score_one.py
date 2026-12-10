# SPDX-License-Identifier: Apache-2.0
"""score_one.py MERGED_DIR SCENE_DIR TAG -> prints 'scene tag psnr detail' (refine.py metrics vs the 2x truth)."""
import os, sys, refine
d, sd, tag = sys.argv[1:4]
s = refine.load_full(d, sd); m = s['m'].float()[None]; g = s['gt'].float()[None]
print(os.path.basename(sd.rstrip('/')), tag, f'{refine.psnr(m, g):.3f}', f'{refine.sharp(m, g):.4f}', flush=True)
