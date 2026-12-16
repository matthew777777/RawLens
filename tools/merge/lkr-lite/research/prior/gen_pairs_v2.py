# SPDX-License-Identifier: Apache-2.0
"""Training pairs v2 for the bias-free in-loop UNet (2026-12-09, step 1 of the joint plan).

Like gen_pairs.py (Zurich photos -> synthetic raw bursts via lkr_synth_burst.py -> Lite), but each pair stores
exactly what the production network sees: the in-loop input z at every UNet step (LKRL_UNET_IN_DUMP, host path)
and the per-pixel noise scale ns of that step (frames the rejection kept), plus the clean truth aligned to Lite's
grid. Noise spans day to night in one set (the bias-free net is gain-equivariant; the range still matters for
the shape of the noise: shot vs read share).

Per pair, OUT/pair_NNNNNN.{z,ns,c}.npy (float16; z: S x 3 x H x W for S UNet steps, ns: S x H x W, c: H x W x 3)
and .meta.npy (noise a, b, frames, motion flag).

  gen_pairs_v2.py SOURCES_DIR TEMPLATE.dng OUT_DIR [--s 2] [--count 400] [--seed 1]
"""
import argparse, glob, os, shutil, subprocess, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gen_pairs import align_truth, SYN, LITE   # noqa: E402


def align_fast(x, g, scale):
    """align_truth (gen_pairs) but 1x searches +-0.375 px around the measured 1x offset instead of +-2 px
    (289 cubic shifts per pair -> 49). 2x keeps gen_pairs' measured window. Logs the offset found."""
    if scale == 2: return align_truth(x, g, 2)
    from scipy.ndimage import shift
    c = slice(32, -32); best = None
    for dy in np.arange(OFF1[0] - 0.375, OFF1[0] + 0.376, 0.125):
        for dx in np.arange(OFF1[1] - 0.375, OFF1[1] + 0.376, 0.125):
            ga = shift(g[..., 1], (dy, dx), order=3)
            k = (x[c, c, 1] * ga[c, c]).sum() / max((x[c, c, 1] ** 2).sum(), 1e-12)
            e = ((x[c, c, 1] * k - ga[c, c]) ** 2).mean()
            if best is None or e < best[0]: best = (e, dy, dx)
    print(f'offset {best[1]:.3f} {best[2]:.3f}', flush=True)
    return shift(g, (best[1], best[2], 0), order=3).astype(np.float32)


OFF1 = [float(v) for v in os.environ.get('GEN_OFF1', '0.875,-0.125').split(',')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('sources'); ap.add_argument('template'); ap.add_argument('out')
    ap.add_argument('--count', type=int, default=400); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--noise', type=float, nargs=2, default=[5e-6, 3e-3], help='noise a range (log-uniform), day .. night')
    ap.add_argument('--motion', type=float, default=0.5, help='share of scenes with a moving, non-rigid subject')
    ap.add_argument('--s', type=int, default=2)
    ap.add_argument('--min-free-gb', type=float, default=4.0)
    ap.add_argument('--min-bytes', type=int, default=1_000_000, help='min source photo size (primary pool)')
    ap.add_argument('--sources2', default='', help='second source pool (e.g. Open Images), mixed per pair')
    ap.add_argument('--frac2', type=float, default=0.5, help='share of pairs drawn from --sources2')
    ap.add_argument('--min-bytes2', type=int, default=20_000, help='min source photo size (second pool)')
    ap.add_argument('--read-max', type=float, default=0.1, help='max read-noise share b/a (uniform 0.02..this); night sensors run higher')
    a = ap.parse_args()
    a.sources, a.template, a.out = (os.path.abspath(os.path.expanduser(v)) for v in (a.sources, a.template, a.out))
    os.makedirs(a.out, exist_ok=True)
    srcs = sorted(glob.glob(os.path.join(a.sources, '**', '*.jpg'), recursive=True) +
                  glob.glob(os.path.join(a.sources, '**', '*.png'), recursive=True))
    srcs = [s for s in srcs if os.path.getsize(s) > a.min_bytes]
    print(len(srcs), 'source photos', flush=True)
    srcs2 = []
    if a.sources2:
        s2 = os.path.abspath(os.path.expanduser(a.sources2))
        srcs2 = sorted(glob.glob(os.path.join(s2, '**', '*.jpg'), recursive=True) +
                       glob.glob(os.path.join(s2, '**', '*.png'), recursive=True))
        srcs2 = [s for s in srcs2 if os.path.getsize(s) > a.min_bytes2]
        print(len(srcs2), f'second-pool photos (frac {a.frac2})', flush=True)
    rng = np.random.default_rng(a.seed)
    n = 0; T = 512; HR = T * a.s
    from PIL import Image
    while n < a.count:
        if shutil.disk_usage(a.out).free < a.min_free_gb * 1e9: print('disk low, stop', flush=True); break
        i = n + a.seed * 100000
        base = os.path.join(a.out, f'pair_{i:06d}')
        if os.path.exists(base + '.meta.npy'): n += 1; continue
        pool = srcs2 if (srcs2 and rng.random() < a.frac2) else srcs
        src = pool[rng.integers(len(pool))]
        W, H = Image.open(src).size
        if W < 1100 or H < 1100: continue
        sx, sy = int(rng.integers(0, W - 1024)), int(rng.integers(0, H - 1024))
        nl = float(np.exp(rng.uniform(np.log(a.noise[0]), np.log(a.noise[1]))))
        nb = nl * float(rng.uniform(0.02, a.read_max))   # read-noise share varies (sensors / ISO)
        frames = int(rng.choice([8, 12, 16]))
        moving = bool(rng.random() < a.motion)
        args = [sys.executable, '-I', SYN, a.template, src, None, '--frames', str(frames), '--size', str(T),
                '--src-at', str(sx), str(sy), '--no-clip', '--seed', str(i),
                '--tremor', f'{rng.uniform(1, 4):.2f}', '--blur', f'{rng.uniform(0.2, 0.5):.2f}',
                '--noise-a', f'{nl:.3g}', '--noise-b', f'{nb:.3g}']
        if moving:
            args += ['--person-speed', f'{rng.uniform(0.5, 4.0):.2f}', '--person-wobble', f'{rng.uniform(0.0, 1.0):.2f}',
                     '--person-level', f'{rng.uniform(0.04, 0.25):.2f}', '--person-stripes', f'{rng.choice([0.0, 5.0, 7.0, 11.0])}']
        else:
            args += ['--no-person', '--person-speed', '0']
        if rng.random() < 0.3:
            args += ['--rail-tilt', f'{rng.uniform(-6, 6):.2f}', '--rail-width', f'{rng.choice([1.0, 1.5, 2.0, 4.0, 8.0])}',
                     '--rail-period', f'{rng.uniform(14, 60):.1f}', '--rail-level', f'{rng.choice([0.05, 0.1, 0.5, 0.75])}']
        else:
            args += ['--no-rail']
        with tempfile.TemporaryDirectory() as td:
            ar = list(args); ar[5] = os.path.join(td, 'burst_noisy'); ar += ['--clean-out', os.path.join(td, 'burst_clean')]
            r = subprocess.run(ar, capture_output=True, text=True, cwd=td)
            if r.returncode != 0: print('synth failed', r.stderr[-300:], flush=True); n += 1; continue
            ok = True; zs = nss = xc = None
            for tag in ('noisy', 'clean'):
                burst = os.path.join(td, 'burst_' + tag)
                env = dict(os.environ, LKRL_TRACE_PREFIX=os.path.join(td, 't_' + tag), LKRL_UNET_HOST='1')
                if tag == 'noisy': env['LKRL_UNET_IN_DUMP'] = os.path.join(td, 'u')
                r = subprocess.run([LITE, burst, os.path.join(td, tag + '.dng'), '--s', str(a.s), '--hdr', '0', '--tile', str(T),
                                    '--crop', str(T), str(T), '--at', '1536', '1024', '--noise', f'{nl:.6g}', f'{nb:.6g}'],
                                   capture_output=True, text=True, env=env, cwd=td)
                hyb = os.path.join(td, f't_{tag}_tile_0_0-hybrid.f32')
                if r.returncode != 0 or not os.path.exists(hyb): print('lite failed', r.stderr[-200:], flush=True); ok = False; break
                if tag == 'noisy':
                    metas = sorted(glob.glob(os.path.join(td, 'u.s*.meta')), key=lambda f: int(f.split('.s')[-1][:-5]))
                    zs, nss = [], []
                    for f in metas:
                        hh, ww = (int(v) for v in open(f).read().split()[:2])
                        if (hh, ww) != (HR, HR): continue
                        zs.append(np.fromfile(f[:-5] + '.z', np.float32).reshape(3, HR, HR))
                        nf = f[:-5] + '.ns'
                        nss.append(np.fromfile(nf, np.float32).reshape(HR, HR) if os.path.exists(nf) else np.ones((HR, HR), np.float32))
                    if not zs: print('no unet input dumped', flush=True); ok = False; break
                else:
                    xc = np.transpose(np.fromfile(hyb, np.float32).reshape(3, HR, HR), (1, 2, 0))
                    g = np.load(os.path.join(burst, 'labels.npz'))['gt'].astype(np.float32)
                    if a.s == 1: g = g.reshape(T, 2, T, 2, 3).mean((1, 3))
            if not ok: n += 1; continue
            g = align_fast(xc, g, a.s)
            from scipy.ndimage import gaussian_filter as gf
            c = slice(64, -64)
            k = (xc[c, c] * g[c, c]).sum() / max(float((xc[c, c] ** 2).sum()), 1e-12); e = xc * k - g
            fine = float(np.sqrt(((e - gf(e, (2, 2, 0)))[c, c] ** 2).mean()) / max(float(g[c, c].mean()), 1e-6))
            if (g[c, c].max(-1) > 0.95).mean() > 0.002 or abs(k - 1) > 0.1 or fine > 0.25:
                print(f'rejected pair (gain {k:.2f}, fine error {fine:.3f})', flush=True); continue
            np.save(base + '.z.npy', np.stack(zs).astype(np.float16))
            np.save(base + '.ns.npy', np.stack(nss).astype(np.float16))
            np.save(base + '.c.npy', g.astype(np.float16))
            np.save(base + '.meta.npy', np.array([nl, nb, frames, float(moving)], np.float32))
        n += 1
        if n % 10 == 0: print(n, flush=True)
    print('GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
