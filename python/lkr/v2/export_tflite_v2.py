# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""LiteRT export of the LK-R Lite v2 prior core (lite_model.TinyUNet without its 2x2 shuffles) for the NPU.

Graph contract (tools/merge/lkr-v2 v2_ppack / v2_pull do the shuffles): input [1, hp, wp, 20] = pixel_unshuffle of
[z/m (3), gamma sigma/m, coverage s^2/K] (channel c * 4 + dy * 2 + dx), output [1, hp, wp, 12] = tail before
pixel_shuffle (channel c * 4 + dy * 2 + dx); x = z + alpha m shuffle(out). Ops: conv 3x3 (s1, s2 with explicit
1-px zero pad), transposed conv 2x2 s2, add, relu -- no DEPTH_TO_SPACE (never compiles on the MTK NPU).

  torch venv: export_tflite_v2.py dump CKPT OUT.npz [--calib N]   (weights + N calibration inputs from val bursts)
  tf venv   : export_tflite_v2.py build OUT.npz OUTDIR --hp 320 --wp 320    (f32 + a16w8 .tflite, error report)
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def dump(a):
    sys.path[:0] = [HERE]
    import glob
    import torch
    import lite_train as LT
    from lite_model import LiteV2
    run = os.path.dirname(a.ckpt)
    meta = json.load(open(os.path.join(run, 'meta.json')))
    m = LiteV2(meta['schedule'], meta['width'], meta['levels'])
    m.load_state_dict(torch.load(a.ckpt, map_location='cpu')['model'])
    m.eval()
    out = {k.replace('.', '_'): v.detach().numpy() for k, v in m.prior.state_dict().items()}
    # calibration: the prior's actual packed inputs at every P token of held-out bursts
    caps = []
    orig = m.prior.forward

    def hook(x):
        caps.append(torch.nn.functional.pixel_unshuffle(x, 2)[0].permute(1, 2, 0).numpy().astype(np.float32))
        return orig(x)
    m.prior.forward = hook
    paths = sorted(glob.glob(os.path.expanduser('~/RawLens-prior/data/zurich/*.jpg')))[-16:]
    sc = LT.Scenes(paths, cache=16, seed=9)
    g = torch.Generator().manual_seed(9)
    with torch.no_grad():
        while len(caps) < a.calib:
            bt = LT.make_burst(sc, meta['s'], a.h, g, torch.device('cpu'), train=False)
            m(bt['y'], bt['p0'], bt['z0'], meta['s'], bt['a'], bt['b'], bt['cfa'], bt['clip'])
    out['calib'] = np.stack(caps[:a.calib])                  # N x hp x wp x 20 (packed input)
    with torch.no_grad():                                    # torch reference outputs for the same inputs
        refs = []
        for c in out['calib']:
            x = torch.from_numpy(c).permute(2, 0, 1)[None]
            refs.append(core_torch(m.prior, x)[0].permute(1, 2, 0).numpy())
    out['calib_ref'] = np.stack(refs)
    out['meta'] = np.array(json.dumps(dict(meta, levels=m.prior.levels, width=meta['width'])))
    np.savez(a.out, **out)
    print('wrote', a.out, out['calib'].shape)


def core_torch(net, xp):
    """TinyUNet on an already packed input (no shuffles): the exact graph exported."""
    import torch.nn.functional as F
    x = net.head(xp)
    skips = []
    for e, d in zip(net.enc, net.down):
        x = e(x); skips.append(x); x = d(x)
    x = net.body(x)
    for u, d, s in zip(net.up, net.dec, reversed(skips)):
        x = d(u(x) + s)
    return net.tail(x)


def build(a):
    import tensorflow as tf
    L = tf.keras.layers
    z = np.load(a.npz)
    meta = json.loads(str(z['meta']))
    levels = int(meta['levels'])
    W = lambda n: z[n.replace('.', '_') + '_weight']
    def make(hp, wp):
        inp = tf.keras.Input((hp, wp, 20), batch_size=1)

        def conv(x, name, stride=1, relu=False):
            w = W(name)                                      # torch O x I x 3 x 3 -> TF 3 x 3 x I x O
            if stride == 2:
                x = L.ZeroPadding2D(1)(x)
            l = L.Conv2D(w.shape[0], 3, strides=stride, padding='valid' if stride == 2 else 'same', use_bias=False,
                         activation='relu' if relu else None)
            y = l(x); l.set_weights([w.transpose(2, 3, 1, 0)]); return y

        def tconv(x, name):
            w = W(name)                                      # torch I x O x 2 x 2 -> TF 2 x 2 x O x I
            l = L.Conv2DTranspose(w.shape[1], 2, strides=2, use_bias=False)
            y = l(x); l.set_weights([w.transpose(2, 3, 1, 0)]); return y

        def res(x, n):
            return L.Add()([x, conv(conv(x, n + '.a', relu=True), n + '.b')])

        x = conv(inp, 'head')
        skips = []
        for l in range(levels - 1):
            x = res(x, f'enc.{l}'); skips.append(x); x = conv(x, f'down.{l}', stride=2)
        x = res(x, 'body')
        for i in range(levels - 1):
            x = res(L.Add()([tconv(x, f'up.{i}'), skips[-1 - i]]), f'dec.{i}')
        return tf.keras.Model(inp, conv(x, 'tail'))

    model = make(a.hp, a.wp)
    os.makedirs(a.outdir, exist_ok=True)
    tag = f"prior_v2_s{meta['s']}_{a.hp}x{a.wp}"
    cal, ref = z['calib'], z['calib_ref']
    # f32 check on calibration crops that fit (crop to hp x wp from the top left)
    ch, cw = min(cal.shape[1], a.hp), min(cal.shape[2], a.wp)
    conv_f = tf.lite.TFLiteConverter.from_keras_model(model)
    f32 = conv_f.convert()
    p32 = os.path.join(a.outdir, tag + '_f32.tflite'); open(p32, 'wb').write(f32)
    from ai_edge_litert.interpreter import Interpreter

    def run(path, x):   # handles quantised (int16) I/O with the tensors' own scale / zero point
        it = Interpreter(model_path=path)
        di, do = it.get_input_details()[0], it.get_output_details()[0]
        it.allocate_tensors()
        if di['dtype'] != np.float32:
            sc, zp = di['quantization']
            info = np.iinfo(di['dtype'])
            x = np.clip(np.round(x / sc + zp), info.min, info.max).astype(di['dtype'])
        it.set_tensor(di['index'], x); it.invoke()
        o = it.get_tensor(do['index'])
        if do['dtype'] != np.float32:
            sc, zp = do['quantization']
            o = (o.astype(np.float32) - zp) * sc
        return o
    # keras vs torch at the calibration size (relative to the output scale)
    mc = make(cal.shape[1], cal.shape[2])
    errk = max(float(np.abs(mc(cal[i:i + 1]).numpy() - ref[i:i + 1]).max() / max(np.abs(ref[i]).max(), 1e-12))
               for i in range(min(4, len(cal))))
    # quantised a16w8, calibrated on the captured inputs (padded / tiled to the model size)
    from ai_edge_quantizer import quantizer, recipe
    def fit(c):
        o = np.zeros((a.hp, a.wp, 20), np.float32)
        reps = (-(-a.hp // c.shape[0]), -(-a.wp // c.shape[1]))
        t = np.tile(c, (reps[0], reps[1], 1))[:a.hp, :a.wp]
        o[:] = t; return o[None]
    q = quantizer.Quantizer(p32)
    q.load_quantization_recipe(recipe.static_wi8_ai16())
    sig = list(Interpreter(model_path=p32).get_signature_list().keys())[0]
    iname = Interpreter(model_path=p32).get_signature_list()[sig]['inputs'][0]
    data = {sig: [{iname: fit(c)} for c in cal]}
    pq = os.path.join(a.outdir, tag + '_a16w8.tflite')
    q.quantize(q.calibrate(data)).export_model(pq, overwrite=True)
    # error of each model vs keras f32 on held-out half of the captures, in units of the output's std
    rep = {}
    for nm, pth in (('f32', p32), ('a16w8', pq)):
        es = []
        for c in cal[len(cal) // 2:]:
            xin = fit(c)
            r = model(xin).numpy()
            o = run(pth, xin)
            es.append(float(np.sqrt(((o - r) ** 2).mean()) / max(np.sqrt((r ** 2).mean()), 1e-12)))
        it = Interpreter(model_path=pth)
        rep[nm] = dict(rel_rms_vs_keras=float(np.mean(es)), worst=float(np.max(es)), bytes=os.path.getsize(pth),
                       io=[str(it.get_input_details()[0]['dtype'].__name__), list(map(float, it.get_input_details()[0]['quantization'])),
                           str(it.get_output_details()[0]['dtype'].__name__), list(map(float, it.get_output_details()[0]['quantization']))])
    rep['keras_vs_torch_max'] = errk
    json.dump(rep, open(os.path.join(a.outdir, tag + '_report.json'), 'w'), indent=1)
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    d = sp.add_parser('dump'); d.add_argument('ckpt'); d.add_argument('out')
    d.add_argument('--calib', type=int, default=32); d.add_argument('--h', type=int, default=160)
    b = sp.add_parser('build'); b.add_argument('npz'); b.add_argument('outdir')
    b.add_argument('--hp', type=int, default=320); b.add_argument('--wp', type=int, default=320)
    a = ap.parse_args()
    dump(a) if a.cmd == 'dump' else build(a)


if __name__ == '__main__':
    main()
