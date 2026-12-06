# SPDX-License-Identifier: Apache-2.0
"""Real-burst distillation pairs: the network learns the clean colour of Lite's default denoise on REAL noise.

  x = Lite's fit before the denoiser (trace 'hybrid', one 512 tile), y = Lite's default output of that tile
  (DCT denoise + colour cleanup). Same format as gen_pairs.py (x, y, noise a, ns), no clean plane: train_dn2.py
  then uses y itself as the target.

  make_dct_pairs.py OUT_DIR BURST_DIR [BURST_DIR ...] [--crops 8] [--s2 2] [--skip NAME ...]
"""
import argparse, os, re, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LITE = os.path.join(HERE, '..', '..', 'build', 'host', 'lkrl_full_run')


def lite(burst, out, s, at, td):
    env = dict(os.environ, LKRL_TRACE_PREFIX=os.path.join(td, 't'))
    cw = 512 // s
    r = subprocess.run([LITE, burst, out, '--s', str(s), '--tile', '512', '--crop', str(cw), str(cw), '--at', str(at[0]), str(at[1])],
                       capture_output=True, text=True, env=env)
    return r.returncode == 0, r.stdout + r.stderr


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('bursts', nargs='+')
    ap.add_argument('--crops', type=int, default=8); ap.add_argument('--s2', type=int, default=2, help='how many of the crops at 2x')
    ap.add_argument('--skip', nargs='*', default=['IMG_20260921_194618_520', 'IMG_20210228_133623'])
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rng = np.random.default_rng(11)
    n = len([f for f in os.listdir(a.out) if f.startswith('pair_')])
    for bd in a.bursts:
        name = os.path.basename(os.path.normpath(bd))
        if name in a.skip: continue
        size = None
        for k in range(a.crops):
            s = 2 if k < a.s2 else 1
            with tempfile.TemporaryDirectory(dir=a.out) as td:
                at = (0, 0) if size is None else (int(rng.integers(64, size[0] - 64 - 512 // s)) // 2 * 2,
                                                   int(rng.integers(64, size[1] - 64 - 512 // s)) // 2 * 2)
                if size is None:   # probe run for the sensor size, then real crops
                    ok, log = lite(bd, os.path.join(td, 'p.dng'), 1, (0, 0), td)
                    m = re.search(r'frames (\d+)x(\d+)', log)
                    if not ok or not m: print(name, 'skip: lite failed', flush=True); break
                    size = (int(m.group(1)), int(m.group(2)))
                    at = (int(rng.integers(64, size[0] - 64 - 512 // s)) // 2 * 2, int(rng.integers(64, size[1] - 64 - 512 // s)) // 2 * 2)
                for f in os.listdir(td):
                    if f.startswith('t'): os.remove(os.path.join(td, f))
                ok, log = lite(bd, os.path.join(td, 'o.dng'), s, at, td)
                hyb = os.path.join(td, 't_tile_0_0-hybrid.f32')
                ma = re.search(r' a ([0-9.e+-]+) b', log)
                if not ok or not os.path.exists(hyb) or not ma: print(name, 'crop failed', flush=True); continue
                x = np.fromfile(hyb, np.float32).reshape(3, 512, 512).transpose(1, 2, 0)
                y = np.fromfile(os.path.join(td, 'o.dng.f32'), np.float32).reshape(512, 512, 3)
                nsf = os.path.join(td, 't_tile_0_0-noise-scale.f32')
                ns = np.fromfile(nsf, np.float32).reshape(512, 512) if os.path.exists(nsf) else None
                if (y.max(-1) > 0.95).mean() > 0.01: print(name, 'clipped crop skipped', flush=True); continue
                np.savez(os.path.join(a.out, f'pair_{n:06}.npz'), x=x.astype(np.float16), y=y.astype(np.float16),
                         noise=np.float32(float(ma.group(1))), **({'ns': ns.astype(np.float16)} if ns is not None else {}))
                print(f'{name} s{s} at {at}: pair {n}', flush=True); n += 1


if __name__ == '__main__':
    main()
