# SPDX-License-Identifier: Apache-2.0
"""LiteRT (.tflite) export of the LK-R Lite priors for the MediaTek NPU test (research 2026-12-04).

Run with a TensorFlow venv (tf 2.22): torch weights are read from a .npz written by the torch venv (--dump).
Graph contract = the NNAPI prior: packed input [1, h, w, 13] (12 ch 2x2-packed sqrt RGB (x-0.5)*4 + 100 sigma),
output [1, h, w, 12] residual before depth-to-space; the host packs / unpacks (x + 0.1 * shuffle(out)).
Precisions: f32, f16 (fp16 weights), i8 (int8 weights + activations, float I/O), a16 (int16 act / int8 weights).

  torch venv: export_tflite.py --dump one_v1b.pt one_v1b.npz
  tf venv   : export_tflite.py OUT_DIR [--h 264] [--w 264] [--one one_v1b.npz] [--unet unet_small.npz ...]
"""
import argparse, os, sys
import numpy as np


def dump(pt, out):
    import torch
    s = torch.load(pt, map_location='cpu')
    np.savez(out, c=np.array(s.get('c', '')), **{k.replace('.', '_'): v.numpy() for k, v in s['state'].items()})


def d2s_perm(c):
    """torch pixel_shuffle reads channel k*4 + (i*2+j); tf depth_to_space reads (i*2+j)*c + k. perm[tf] = torch."""
    return np.array([k * 4 + q for q in range(4) for k in range(c)])


def build(kind, ch, h, w, wts=None, nopad=False, tconv=False):
    import tensorflow as tf
    L = tf.keras.layers
    convs = []

    def conv(x, co, k=3, stride=1, relu=True, name=None):
        if stride == 2 and not nopad: x = L.ZeroPadding2D(1)(x)
        l = L.Conv2D(co, k, strides=stride, padding='valid' if stride == 2 and not nopad else 'same',
                     activation='relu' if relu else None, name=name)
        convs.append((name, l)); return l(x)

    d2s = lambda t: L.Lambda(lambda u: tf.nn.depth_to_space(u, 2))(t)

    def up(x, co, name):   # 1x1 conv to 4 co + depth-to-space, or the identical 2x2 stride-2 transposed conv
        if not tconv: return d2s(conv(x, co * 4, 1, relu=False, name=name))
        l = L.Conv2DTranspose(co, 2, strides=2, name=name); convs.append((name, l)); return l(x)
    inp = tf.keras.Input((h, w, 13), batch_size=1)
    if kind == 'one':
        x = inp
        n = len([k for k in (wts or {}) if k.endswith('_weight')]) or 6
        for i in range(n - 1): x = conv(x, ch[0], name=f'net_{2 * i}')
        out = conv(x, 12, relu=False, name=f'net_{2 * (n - 1)}')
    else:
        c0, c1, c2 = ch
        f0 = conv(conv(inp, c0, name='e0_0'), c0, name='e0_2')
        f1 = conv(conv(f0, c1, stride=2, name='d1_0'), c1, name='d1_2')
        f2 = conv(conv(conv(f1, c2, stride=2, name='d2_0'), c2, name='d2_2'), c2, name='d2_4')
        g1 = conv(L.Add()([up(f2, c1, 'u2'), f1]), c1, name='m1_0')
        g0 = L.Add()([up(g1, c0, 'u1'), f0])
        out = conv(conv(g0, c0, name='m0_0'), 12, relu=False, name='m0_2')
    m = tf.keras.Model(inp, out)
    if wts is not None:
        for name, l in convs:
            wt, b = wts[name + '_weight'], wts[name + '_bias']          # torch O x I x k x k
            if isinstance(l, tf.keras.layers.Conv2DTranspose): l.set_weights([wt.transpose(2, 3, 1, 0), b]); continue   # torch I O k k
            wt = wt.transpose(2, 3, 1, 0)
            if name in ('u2', 'u1'):                                    # match torch pixel_shuffle channel order
                p = d2s_perm(wt.shape[-1] // 4); wt, b = wt[..., p], b[p]
            l.set_weights([wt, b])
    return m


def convert(m, prec, rep):
    import tensorflow as tf
    cv = tf.lite.TFLiteConverter.from_keras_model(m)
    if prec == 'f16':
        cv.optimizations = [tf.lite.Optimize.DEFAULT]; cv.target_spec.supported_types = [tf.float16]
    elif prec in ('i8', 'a16'):
        cv.optimizations = [tf.lite.Optimize.DEFAULT]; cv.representative_dataset = rep
        cv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8 if prec == 'i8' else
                                        tf.lite.OpsSet.EXPERIMENTAL_TFLITE_BUILTINS_ACTIVATIONS_INT16_WEIGHTS_INT8]
    return cv.convert()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--dump': return dump(sys.argv[2], sys.argv[3])
    ap = argparse.ArgumentParser(); ap.add_argument('out')
    ap.add_argument('--h', type=int, default=264); ap.add_argument('--w', type=int, default=264)
    ap.add_argument('--one', default=None, help='one_v1b.npz (24 ch x 6 packed conv stack)')
    ap.add_argument('--unet', nargs='*', default=[], help='trained U-Net .npz files')
    ap.add_argument('--random-unet', nargs='*', default=['8,16,32', '24,48,64'], help='untrained U-Nets (timing only)')
    ap.add_argument('--calib', default=None, help='.npy N x h x w x 13 packed inputs for int calibration')
    ap.add_argument('--prec', default='f32,f16,i8,a16')
    ap.add_argument('--variants', default='', help='comma list of nopad / tconv / nopad+tconv for the U-Nets')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    if a.calib: cal = np.load(a.calib).astype(np.float32)
    else:    # plausible ranges: packed (sqrt - 0.5) * 4 in [-2, 2], 100 sigma in [0, 4], smooth-ish image content
        base = rng.uniform(-2, 1.5, (16, a.h // 8, a.w // 8, 12)).repeat(8, 1).repeat(8, 2)
        cal = np.concatenate([base + rng.normal(0, 0.15, base.shape), rng.uniform(0, 4, (16, 1, 1, 1)) *
                              np.ones((16, a.h, a.w, 1))], -1).astype(np.float32)
    rep = lambda: ([cal[i:i + 1]] for i in range(len(cal)))
    jobs = []
    if a.one:
        w = dict(np.load(a.one)); jobs.append(('one_' + os.path.basename(a.one)[:-4], 'one', (w['net_0_weight'].shape[0],), w))
    for f in a.unet:
        w = dict(np.load(f)); c = tuple(int(v) for v in str(w['c']).split(','))
        jobs.append(('unet_' + os.path.basename(f)[:-4], 'unet', c, w, 'tconv' if w['u2_weight'].shape[-1] == 2 else ''))
    for c in a.random_unet:
        c = tuple(int(v) for v in c.split(',')); jobs.append(('unet_rand_' + '_'.join(map(str, c)), 'unet', c, None))
    for name, kind, ch, w, *_ in list(jobs):
        for v in filter(None, a.variants.split(',')):
            if kind == 'unet': jobs.append((name + '_' + v.replace('+', '_'), kind, ch, w, v))
    for name, kind, ch, w, *v in jobs:
        v = v[0] if v else ''
        m = build(kind, ch, a.h, a.w, w, nopad='nopad' in v, tconv='tconv' in v)
        macs = sum(np.prod(l.kernel.shape) * np.prod(l.output.shape[1:3]) for l in m.layers if hasattr(l, 'kernel'))
        for p in a.prec.split(','):
            fn = os.path.join(a.out, f'{name}_{p}.tflite')
            try: open(fn, 'wb').write(convert(m, p, rep))
            except Exception as e: print(f'{fn}: skipped ({str(e).splitlines()[-1][:90]})', flush=True); continue
            print(f'{fn}: {os.path.getsize(fn) / 1024:.0f} KB, {macs / (4 * a.h * a.w):.0f} MAC per 2x px', flush=True)


if __name__ == '__main__':
    main()
