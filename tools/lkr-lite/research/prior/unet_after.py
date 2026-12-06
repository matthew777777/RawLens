# SPDX-License-Identifier: Apache-2.0
"""Quick U-Net check without the runtime (overnight automation 2026-12-05): the trained 2x U-Net applied ONCE to
Lite's pre-denoise image (trace 'hybrid') vs Lite's default output (DCT), on
  - a synthetic scene with truth (labels.npz gt, PSNR + fine-edge error), and
  - the real 133623 birch twig tile (no truth: picture + grain number).
In-loop HQS needs the runtime (lkrl_prior) to run the U-Net; this is the "network after" lower bound.

  unet_after.py UNET.pt OUT_DIR --scene DIR --twig TRACE_PREFIX_DIR
"""
import argparse, glob, json, os, subprocess, sys, tempfile
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_unet2x import UNet2x

HERE = os.path.dirname(os.path.abspath(__file__))
LITE = os.path.join(HERE, '..', '..', 'build', 'host', 'lkrl_full_run')


def apply(m, x, a, ns):
    with torch.no_grad():
        xs = torch.from_numpy(np.sqrt(np.clip(x, 0, None)).transpose(2, 0, 1)[None].copy())
        s = torch.from_numpy((np.sqrt(0.18 * a) * ns)[None, None].astype(np.float32))
        return m(xs, s)[0].numpy().transpose(1, 2, 0).clip(0, None) ** 2


def trace(burst, args, td):
    pre = os.path.join(td, 't')
    subprocess.run([LITE, burst, os.path.join(td, 'o.dng')] + args, env=dict(os.environ, LKRL_TRACE_PREFIX=pre),
                   capture_output=True, check=True)
    m = json.load(open(pre + '_tile_0_0-meta.json'))
    n = int(round((os.path.getsize(pre + '_tile_0_0-hybrid.f32') / 12) ** 0.5))
    x = np.fromfile(pre + '_tile_0_0-hybrid.f32', np.float32).reshape(3, n, n).transpose(1, 2, 0)
    nsf = pre + '_tile_0_0-noise-scale.f32'
    ns = np.fromfile(nsf, np.float32).reshape(n, n) if os.path.exists(nsf) else np.ones((n, n), np.float32)
    y = np.fromfile(os.path.join(td, 'o.dng.f32'), np.float32)
    k = int(round((y.size / 3) ** 0.5))
    return x, ns, m['a'], y.reshape(k, k, 3)


def edge_err(a, g):
    from scipy.ndimage import sobel
    L = g.mean(-1); e = np.hypot(sobel(L, 0), sobel(L, 1)); msk = e > np.percentile(e, 90)
    return np.abs(a - g).mean(-1)[msk].mean() / g.mean() * 1000


def png(path, ims, top):
    from PIL import Image
    t = [(np.clip(i / top, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8) for i in ims]
    t = [np.pad(i, ((0, 4), (0, 4), (0, 0)), constant_values=255) for i in t]
    Image.fromarray(np.concatenate(t, 1)).resize((sum(i.shape[1] for i in t) * 2, t[0].shape[0] * 2), 0).save(path)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('pt'); ap.add_argument('out')
    ap.add_argument('--scene'); ap.add_argument('--twig', default=os.path.expanduser('~/Downloads/hdrplus_subset/IMG_20210228_133623'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    s = torch.load(a.pt, map_location='cpu'); m = UNet2x(tuple(int(v) for v in s['c'].split(','))); m.load_state_dict(s['state']); m.eval()
    tag = os.path.basename(a.pt)[:-3]; lines = [f'{tag} (step {s.get("step")})']
    if a.scene:
        with tempfile.TemporaryDirectory() as td:
            x, ns, na, y = trace(a.scene, ['--s', '2', '--crop', '512', '512', '--at', '64', '64', '--tile', '512'], td)
        g = np.load(os.path.join(a.scene, 'labels.npz'))['gt'][128:1152, 128:1152].astype(np.float32)
        u = apply(m, x, na, ns)
        psnr = lambda v: 10 * np.log10(g.max() ** 2 / np.mean((v - g) ** 2))
        for n, v in [('Lite pre-denoise', x), ('Lite default (DCT)', y), ('U-Net after', u)]:
            lines.append(f'  {os.path.basename(a.scene)} {n:20} PSNR {psnr(v):6.2f} dB  fine-edge err {edge_err(v, g):6.2f}')
        c = (slice(300, 428), slice(380, 508)); png(os.path.join(a.out, f'{tag}_scene.png'), [g[c], y[c], u[c]], np.percentile(g, 99.5))
    with tempfile.TemporaryDirectory() as td:
        x, ns, na, y = trace(a.twig, ['--s', '2', '--crop', '512', '512', '--at', '1004', '2358', '--tile', '512'], td)
    u = apply(m, x, na, ns)
    from scipy.ndimage import uniform_filter as uf
    for n, v in [('Lite default (DCT)', y), ('U-Net after', u)]:
        L = v.mean(-1); hp = L - uf(L, 5)
        lines.append(f'  133623 twig {n:20} grain {hp.std() / L.mean() * 100:.2f}% (all pixels)')
    wb = np.median(y.reshape(-1, 3), 0); wb = wb[1] / wb
    c = (slice(300, 556), slice(300, 556)); png(os.path.join(a.out, f'{tag}_twig.png'), [y[c] * wb, u[c] * wb], np.percentile(y * wb, 99))
    open(os.path.join(a.out, f'{tag}.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))


if __name__ == '__main__':
    main()
