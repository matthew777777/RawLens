# SPDX-License-Identifier: Apache-2.0
"""2x prior pairs with exact truth from align_bench/scenes.py bursts (foliage, fences, water, night, movers, ...).

One Lite run per 512 crop (one tile, trace): x = Lite's fit before the denoiser (trace 'hybrid'), c = the scene's
reference image through the lens (labels 'gt', output scale 2), ns = Lite's noise-scale map, noise = Lite's a.
y = Lite's default output (for reference). Same npz format as gen_pairs.py, so train_dn2 / train_unet2x read it.

  make_scene_pairs.py OUT_DIR SCENE_DIR [SCENE_DIR ...]
"""
import json, os, re, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LITE = os.path.join(HERE, '..', '..', 'build', 'host', 'lkrl_full_run')


def main():
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    n = len([f for f in os.listdir(out) if f.startswith('pair_')])
    for sd in sys.argv[2:]:
        lab = np.load(os.path.join(sd, 'labels.npz')); g = lab['gt'].astype(np.float32)   # 2S x 2S x 3
        with tempfile.TemporaryDirectory(dir=out) as td:
            pre = os.path.join(td, 't')
            r = subprocess.run([LITE, sd, os.path.join(td, 'o.dng'), '--s', '2', '--tile', '512', '--crop', '512', '512',
                                '--at', '64', '64'], capture_output=True, text=True, env=dict(os.environ, LKRL_TRACE_PREFIX=pre))
            hyb = pre + '_tile_0_0-hybrid.f32'
            if r.returncode != 0 or not os.path.exists(hyb): print(sd, 'lite failed', flush=True); continue
            m = json.load(open(pre + '_tile_0_0-meta.json'))
            x = np.fromfile(hyb, np.float32).reshape(3, 1024, 1024).transpose(1, 2, 0)
            y = np.fromfile(os.path.join(td, 'o.dng.f32'), np.float32).reshape(1024, 1024, 3)
            nsf = pre + '_tile_0_0-noise-scale.f32'
            ns = np.fromfile(nsf, np.float32).reshape(1024, 1024) if os.path.exists(nsf) else None
        c = g[128:1152, 128:1152]
        k = float((x * c).sum() / max((x * x).sum(), 1e-12))
        if abs(k - 1) > 0.1 or (c.max(-1) > 0.95).mean() > 0.01: print(sd, f'skipped (gain {k:.2f})', flush=True); continue
        np.savez(os.path.join(out, f'pair_{n:06}.npz'), x=x.astype(np.float16), y=y.astype(np.float16), c=c.astype(np.float16),
                 noise=np.float32(m['a']), **({'ns': ns.astype(np.float16)} if ns is not None else {}))
        print(f'{os.path.basename(sd)}: pair {n} (a {m["a"]:.2e})', flush=True); n += 1


if __name__ == '__main__':
    main()
