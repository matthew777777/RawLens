# SPDX-License-Identifier: Apache-2.0
"""KernelNet trained for 2x SUPER-RESOLUTION against synthetic 2x truth (Eszdman: downscaled truth). Data (kn2x_pack.py): the real
pipeline's own dumps of synthetic align_bench scenes merged at --scale 2 (aligner flow, rejection r, normalised frames, Wronski cov)
+ gt.npy (reference through the lens at output scale 2). The merge is ss.gather (merge_app-style gather) evaluated at every 2x output
pixel for R, G and B with the covariance from the net; loss = L1 + edge L1 in the sqrt domain vs the truth.
Report: held-out PSNR / detail (HF energy ratio on textured truth) for Wronski, the shipped net and the trained net.
usage: kn2x.py DATA OUT [--init PT] [--s0 2] [--steps N] [--eval-only]"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn.functional as F
import kn, ss, kcompare
torch.set_grad_enabled(True)   # kcompare switches it off globally

DEV = kn.DEV
EPS = 1e-3
sq = lambda x: torch.sqrt(x.clamp_min(0) + EPS)


def load(d):
    m = dict(l.split(None, 1) for l in open(f'{d}/meta.txt').read().strip().split('\n'))
    w, h, T, ftx, fty = (int(m[k]) for k in ('w', 'h', 'tile', 'ftx', 'fty'))
    fr = np.load(f'{d}/frames.npy', mmap_mode='r'); K = fr.shape[0]
    flows = [np.fromfile(f'{d}/flow_{k:02}_{ftx}x{fty}.f32', np.float32).reshape(fty, ftx, 2) for k in range(K - 1)]
    cov = np.fromfile(f'{d}/wronski_cov.f32', np.float32).reshape(3, h // 2, w // 2).transpose(1, 2, 0)
    a = float(m['alpha'].split()[1]); b = float(m['beta'].split()[1])
    gt = np.load(f'{d}/gt.npy', mmap_mode='r')
    # truth units -> frame units: per-channel LS gain between the truth (2x2 box = sensor px, CFA-sampled) and frame 0
    g = torch.from_numpy(np.asarray(gt, np.float32)).permute(2, 0, 1)[None]
    lr = F.avg_pool2d(g, 2)[0].numpy(); f0 = np.asarray(fr[0], np.float32)
    sel = [(lr[0, 0::2, 0::2], f0[0::2, 0::2]), (np.concatenate([lr[1, 0::2, 1::2], lr[1, 1::2, 0::2]]), np.concatenate([f0[0::2, 1::2], f0[1::2, 0::2]])),
           (lr[2, 1::2, 1::2], f0[1::2, 1::2])]
    gain = []
    for t, f in sel:
        t, f = t[8:-8, 8:-8], f[8:-8, 8:-8]; ok = (f < 0.9) & (t > 0)
        gain.append(float((t[ok] * f[ok]).sum() / max((t[ok] ** 2).sum(), 1e-12)))
    return dict(name=os.path.basename(d), fr=fr, flows=flows, T=T, cov=torch.from_numpy(cov.copy()), noise=(a, b), K=K, n=h,
                gt=gt, gain=np.array(gain, np.float32), rpath=f'{d}/r.npy')


def crop(s, y0, x0, n):
    """ss.crop-compatible dict for a sensor crop (frames, per-pixel field, r with ones for the reference, cov half)."""
    K, T = s['K'], s['T']
    fields = [torch.zeros(n, n, 2)]
    for f in s['flows']:
        t = torch.from_numpy(f).permute(2, 0, 1)[None]
        U = F.interpolate(t, size=(t.shape[-2] * T, t.shape[-1] * T), mode='bilinear', align_corners=False)[0]
        fields.append(U[:, y0:y0 + n, x0:x0 + n].permute(1, 2, 0))
    r = np.load(s['rpath'], mmap_mode='r')
    rr = [torch.ones(n // 2, n // 2)] + [torch.from_numpy(np.asarray(r[k, y0 // 2:(y0 + n) // 2, x0 // 2:(x0 + n) // 2], np.float32)) for k in range(K - 1)]
    cfa = torch.from_numpy(np.asarray(s['fr'][:, y0:y0 + n, x0:x0 + n], np.float32))
    return dict(cfa=cfa.to(DEV), field=torch.stack(fields).to(DEV), r=torch.stack(rr).to(DEV),
                cov=s['cov'][y0 // 2:(y0 + n) // 2, x0 // 2:(x0 + n) // 2].to(DEV), noise=s['noise'], n=n, K=K)


def net_cov(c, net):
    g = kn.half_grey(c['cfa'][0]); an, bn = c['noise']; sc = g.mean().clamp_min(1e-3)
    cv = net(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(an * g.clamp_min(0) + bn) / torch.sqrt(sc) * 10, c['K'], 2)
    return kcompare.to_half(cv, g.shape)


def merge2x(c, cov, chunk=1 << 15):
    """(3, 2n, 2n) merge at the 2x output pixel centres (o + 0.5) / 2 sensor px, all frames, per channel."""
    n = c['n']; N = 2 * n
    oy, ox = torch.meshgrid(torch.arange(N, device=DEV), torch.arange(N, device=DEV), indexing='ij')
    q = torch.stack([(ox.flatten() + 0.5) / 2, (oy.flatten() + 0.5) / 2], -1).float()
    out, den = [], []
    keep = list(range(c['K']))
    for ch in range(3):
        v, d = [], []
        for i in range(0, q.shape[0], chunk):
            qq = q[i:i + chunk]
            a, b = ss.gather(c, cov, keep, qq, torch.full((qq.shape[0],), ch, device=DEV))
            v.append(a); d.append(b)
        out.append(torch.cat(v).reshape(N, N)); den.append(torch.cat(d).reshape(N, N))
    return torch.stack(out), torch.stack(den)


def truth(s, y0, x0, n):
    g = torch.from_numpy(np.asarray(s['gt'][2 * y0:2 * (y0 + n), 2 * x0:2 * (x0 + n)], np.float32)).permute(2, 0, 1)
    return (g * torch.from_numpy(s['gain'])[:, None, None]).clamp(max=1.0).to(DEV)


def loss_fn(p, g, den, border=8):
    sl = (slice(None), slice(border, -border), slice(border, -border))
    p, g, w = sq(p)[sl], sq(g)[sl], (den[sl] > 1e-2).float()
    gx = lambda t: t[..., :, 1:] - t[..., :, :-1]; gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    l = ((p - g).abs() * w).sum() / w.sum().clamp_min(1)
    return l + 0.5 * ((gx(p) - gx(g)).abs().mean() + (gy(p) - gy(g)).abs().mean())


def scores(p, g, border=16):
    p, g = p[:, border:-border, border:-border], g[:, border:-border, border:-border]
    psnr = float(10 * torch.log10(g.max() ** 2 / ((p - g) ** 2).mean().clamp_min(1e-12)))
    k = torch.tensor([[0., -1, 0], [-1, 4, -1], [0, -1, 0]], device=p.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    hp = lambda t: F.conv2d(t[None], k, groups=3)[0]
    hg = hp(g); m = hg.abs() > hg.abs().flatten().quantile(0.7)
    return psnr, float((hp(p)[m] ** 2).mean() / (hg[m] ** 2).mean())


EVAL = 320


def evaluate(data, fns, tile=160, pad=16):
    """whole test scenes in overlapping sensor tiles; fns: name -> (crop -> cov). Returns {name: [(scene, psnr, detail)]}."""
    res = {k: [] for k in fns}
    with torch.no_grad():
        for s in data:
            N0 = s['n']; n = min(EVAL, N0); o0 = (N0 - n) // 2 // 2 * 2     # central n x n sensor region
            outs = {k: torch.zeros(3, 2 * n, 2 * n, device=DEV) for k in fns}
            for ty in range(0, n, tile):
                for tx in range(0, n, tile):
                    y0, x0 = max(ty - pad, 0), max(tx - pad, 0); y1, x1 = min(ty + tile + pad, n), min(tx + tile + pad, n)
                    sz = max(y1 - y0, x1 - x0); y0, x0 = min(y0, n - sz), min(x0, n - sz)
                    c = crop(s, o0 + y0, o0 + x0, sz)
                    for k, fn in fns.items():
                        o, _ = merge2x(c, fn(c))
                        oy, ox = 2 * (ty - y0), 2 * (tx - x0); th = 2 * min(tile, n - ty); tw = 2 * min(tile, n - tx)
                        outs[k][:, 2 * ty:2 * ty + th, 2 * tx:2 * tx + tw] = o[:, oy:oy + th, ox:ox + tw]
                    if DEV == 'mps': torch.mps.empty_cache()
            g = truth(s, o0, o0, n)
            for k in fns: res[k].append((s['name'],) + scores(outs[k], g))
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out')
    ap.add_argument('--init', default=os.path.expanduser('~/RawLens-prior/kernelnet/q_ss3/kernelnet_ss2.pt'))
    ap.add_argument('--s0', type=int, default=2); ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--crop', type=int, default=96); ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--eval-only', action='store_true'); ap.add_argument('--max-test', type=int, default=36)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/results.txt', 'a')
    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
    ok = lambda d: os.path.exists(f'{d}/gt.npy') and os.path.exists(f'{d}/r.npy')
    train = [load(d) for d in sorted(glob.glob(f'{a.data}/train/*')) if ok(d)]
    test = [load(d) for d in sorted(glob.glob(f'{a.data}/test/*')) if ok(d)][:a.max_test]
    say(vars(a), f'{len(train)} train / {len(test)} test')
    base = kn.load_widened(a.init, s0=a.s0).to(DEV).eval()
    net = kn.load_widened(a.init, s0=a.s0).to(DEV)
    if not a.eval_only:
        opt = torch.optim.Adam(net.parameters(), lr=a.lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        rng = np.random.default_rng(0); run = 0.0; t0 = time.time()
        for step in range(a.steps):
            s = train[int(rng.integers(len(train)))]
            y0, x0 = (int(rng.integers(4, (s['n'] - a.crop) // 2 - 4)) * 2 for _ in range(2))
            c = crop(s, y0, x0, a.crop)
            p, den = merge2x(c, net_cov(c, net))
            loss = loss_fn(p, truth(s, y0, x0, a.crop), den)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
            run = 0.98 * run + 0.02 * float(loss.detach())
            if step % 200 == 0 or step == a.steps - 1:
                say(f'step {step} loss {run / (1 - 0.98 ** (step + 1)):.5f} ({time.time() - t0:.0f}s)')
                torch.save(net.state_dict(), f'{a.out}/kernelnet_2x.pt')
            if DEV == 'mps' and step % 50 == 0: torch.mps.empty_cache()
    net.eval(); torch.set_grad_enabled(False)
    res = evaluate(test, {'wronski': lambda c: c['cov'], 'kn_shipped': lambda c: net_cov(c, base), 'kn_2x': lambda c: net_cov(c, net)})
    say(f'{"held-out scene":22s}' + ''.join(f'{k + " PSNR":>18s}{k + " det":>16s}' for k in res))
    for i in range(len(test)):
        say(f'{test[i]["name"]:22s}' + ''.join(f'{res[k][i][1]:18.2f}{res[k][i][2]:16.3f}' for k in res))
    say(f'{"MEAN":22s}' + ''.join(f'{np.mean([r[1] for r in res[k]]):18.2f}{np.mean([r[2] for r in res[k]]):16.3f}' for k in res))
