# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: Apache-2.0
"""Stand-alone pretraining of the LiteV2 prior N (the Lite UNet recipe, plan §0.9 look target).

The unrolled trainer gives the prior ~3k slow steps (3 s each); Lite's UNet got 30k fast steps on (merged image,
truth) pairs and denoises far better. Here:
  harvest  run a frozen LiteV2 (its schedule, on synthetic bursts from lite_train.make_burst) and record the exact
           prior-pull inputs at every P step: z / m, sigma / m, coverage, plus truth / m and the truth mask.
  train    fit only the prior so that x = z + alpha_j (N m) matches truth: L1 on luma + chroma_w x chroma, 2 x
           high-pass L1 (sqrt domain), lfc x low-pass chroma; alpha_j, gamma_j frozen from the source model.
  install  write a checkpoint = source model with the new prior (and its meta) for export / unrolled fine-tune.

  prior_pretrain.py harvest SRC.pt OUTDIR --n 2000 [lite_train burst flags]
  prior_pretrain.py train OUTDIR SRC.pt DST_DIR --steps 30000
"""
import argparse, glob, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lite_train as LT
from lite_model import LiteV2, low_pass


def load_model(ck):
    meta = json.load(open(os.path.join(os.path.dirname(ck), 'meta.json')))
    m = LiteV2(meta['schedule'], meta['width'], meta['levels'], censor=meta.get('censor', False),
               lk_robust=float(meta.get('lk_robust', 0.0)), lowlock=int(meta.get('lowlock', 0)), rej=int(meta.get('rej', 0)),
               field_ridge=float(meta.get('field_ridge', 0.1)), field_max=float(meta.get('field_max', 1.0)))
    m.load_state_dict(torch.load(ck, map_location='cpu')['model'])
    return m.eval(), meta


def harvest(a):
    model, meta = load_model(a.src)
    LT.SEED, LT.WLEVEL, LT.HDR_P, LT.UNPROCESS = meta.get('seed', 'avg'), meta.get('wlevel', 'image'), a.hdr, 'ours'
    LT.POINTS_P, LT.LOCAL_P, LT.WIDE_WB, LT.NOISE_LO = a.points, a.local, a.wide_wb, a.noise_lo
    sc, _, nimg = LT.pool_scenes(a.images, 16, seed=7 + a.seed)
    print(f'{nimg} scene images', flush=True)
    os.makedirs(a.out, exist_ok=True)
    g = torch.Generator().manual_seed(5000 + a.seed)
    s, h = int(meta['s']), int(meta.get('h', 128))
    rec = []

    def pull(j, z, cov, aa, bb, K, s_, m):
        sig = (aa * z.mean(0, keepdim=True).clamp_min(0) + bb).sqrt()
        rec.append((j, (z / m).half(), (sig / m).half(), (cov.mean(0, keepdim=True) * (s_ * s_ / K)).half(), float(m)))
        return LiteV2.prior_pull(model, j, z, cov, aa, bb, K, s_, m) if a.with_prior else z
    model.prior_pull = pull
    t0, n = time.time(), 0
    with torch.no_grad():
        for i in range(a.n):
            bt = LT.make_burst(sc, s, h, g, 'cpu')
            rec.clear()
            model(bt['y'], bt['p0'], bt['z0'], s, bt['a'], bt['b'], bt['cfa'], bt['clip'], level=bt['level'], gain=bt['gain'])
            for j, zm, sg, cv, m in rec:
                torch.save(dict(j=j, z=zm, sig=sg, cov=cv, gt=(bt['gt'] / m).half(), gtm=bt['gtm'].half(), m=m),
                           os.path.join(a.out, f'{a.seed:02d}_{i:05d}_{j}.pt'))
                n += 1
            if (i + 1) % 100 == 0:
                print(f'{i + 1} bursts, {n} samples, {(time.time() - t0) / (i + 1):.2f} s/burst', flush=True)


def opp(t):          # (B,3,h,w) -> luma, R-G, B-G
    return torch.stack([(t[:, 0] + 2 * t[:, 1] + t[:, 2]) / 4, t[:, 0] - t[:, 1], t[:, 2] - t[:, 1]], 1)


def train(a):
    model, meta = load_model(a.src)
    if a.width and a.width != meta['width']:
        sys.exit('width change: build a new model first')
    prior = model.prior
    if a.scratch:
        for mod in prior.modules():
            if isinstance(mod, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                mod.reset_parameters()
        torch.nn.init.zeros_(prior.tail.weight)
    dev = torch.device(a.device)
    prior.to(dev)
    alpha = torch.sigmoid(model.logit_alpha).detach().to(dev)
    gamma = model.log_gamma.exp().detach()
    lowlock = a.lowlock
    files = sorted(glob.glob(os.path.join(a.data, '*.pt')))
    rng = np.random.default_rng(0)
    rng.shuffle(files)
    val, tr = files[:a.val], files[a.val:]
    print(f'{len(tr)} train / {len(val)} val samples, prior params {sum(p.numel() for p in prior.parameters())}', flush=True)
    cache = {}

    def get(f):
        if f not in cache:
            if len(cache) > a.cache:
                cache.pop(next(iter(cache)))
            cache[f] = torch.load(f)
        return cache[f]

    def batch(fs, crop):
        I, G, Mk, Z, J = [], [], [], [], []
        for f in fs:
            d = get(f)
            H, W = d['z'].shape[-2:]
            y0 = int(rng.integers(8, H - crop - 8 + 1)) if crop else 0
            x0 = int(rng.integers(8, W - crop - 8 + 1)) if crop else 0
            ch = crop or H
            cw = crop or W
            sl = (..., slice(y0, y0 + ch), slice(x0, x0 + cw))
            j = int(d['j'])
            I.append(torch.cat([d['z'][sl], gamma[j] * d['sig'][sl], d['cov'][sl]], 0).float())
            Z.append(d['z'][sl].float()); G.append(d['gt'][sl].float()); Mk.append(d['gtm'][sl[1:]].float()); J.append(j)
        return (torch.stack(I).to(dev), torch.stack(Z).to(dev), torch.stack(G).to(dev), torch.stack(Mk).to(dev),
                torch.tensor(J, device=dev))

    def predict(I, Z, J):
        N = prior(I)
        if lowlock:
            N = N - low_pass(N, lowlock)
        return Z + alpha[J][:, None, None, None] * N

    def loss_fn(X, G, Mk):
        sq = lambda t: (t.clamp_min(0) + 1e-3).sqrt()
        d = opp(sq(X) - sq(G))
        vm = Mk[:, None]
        nv = vm.sum().clamp_min(1)
        l1 = ((d[:, :1].abs() + a.chroma_w * 0.5 * d[:, 1:].abs().sum(1, keepdim=True)) * vm).sum() / nv
        hp = d - F.avg_pool2d(d, 3, 1, 1, count_include_pad=False)
        lh = (hp.abs().sum(1, keepdim=True) * vm).sum() / nv
        lo = F.avg_pool2d(d[:, 1:], 8, 8)
        ll = lo.abs().mean()
        return l1 + a.hp * lh + a.lfc * ll

    def evaluate():
        prior.eval()
        ps, p0, lv, l0 = [], [], [], []
        with torch.no_grad():
            for f in val:
                I, Z, G, Mk, J = batch([f], 0)
                X = predict(I, Z, J)
                lv.append(float(loss_fn(X, G, Mk))); l0.append(float(loss_fn(Z, G, Mk)))
                for P, out in ((X, ps), (Z, p0)):
                    e = (((P - G) ** 2) * Mk[:, None]).sum() / (Mk.sum() * 3)
                    out.append(float(10 * torch.log10(1.0 / e.clamp_min(1e-12))))   # relative PSNR (truth / m units)
        prior.train()
        print(f'  val loss {np.mean(lv):.5f} (input z {np.mean(l0):.5f}), median rel-PSNR {np.median(ps):.3f} (z {np.median(p0):.3f})', flush=True)
        return -float(np.mean(lv)), float(np.mean(p0))

    opt = torch.optim.Adam(prior.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps, eta_min=a.lr * 0.02)
    v, v0 = evaluate()
    print(f'step 0 val score {v:.5f}', flush=True)
    t0 = time.time(); run = None
    os.makedirs(a.dst, exist_ok=True)
    best = -1e9
    for step in range(a.steps):
        I, Z, G, Mk, J = batch([tr[int(k)] for k in rng.integers(0, len(tr), a.batch)], a.crop)
        if rng.random() < 0.5:                          # flips that keep the CFA phase are not needed: z is RGB
            I, Z, G, Mk = I.flip(-1), Z.flip(-1), G.flip(-1), Mk.flip(-1)
        L = loss_fn(predict(I, Z, J), G, Mk)
        opt.zero_grad(); L.backward()
        torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.0)
        opt.step(); sch.step()
        lf = float(L.detach())
        run = lf if run is None else 0.98 * run + 0.02 * lf
        if (step + 1) % 200 == 0:
            print(f'step {step + 1} loss {run:.5f} {(time.time() - t0) / (step + 1):.3f} s/step', flush=True)
        if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
            v, v0 = evaluate()
            print(f'step {step + 1} val score {v:.5f}', flush=True)
            if v > best:
                best = v
                meta2 = dict(meta, lowlock=lowlock, init=a.src, pretrain=dict(data=a.data, steps=step + 1, chroma_w=a.chroma_w,
                             hp=a.hp, lfc=a.lfc, scratch=a.scratch, val_rel_psnr=v, val_input=v0))
                model.lowlock = lowlock
                prior.to('cpu')
                torch.save(dict(model=model.state_dict(), step=0), os.path.join(a.dst, 'last.pt'))
                json.dump(meta2, open(os.path.join(a.dst, 'meta.json'), 'w'), indent=1)
                prior.to(dev)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    h = sp.add_parser('harvest')
    h.add_argument('src'); h.add_argument('out'); h.add_argument('--n', type=int, default=2000)
    h.add_argument('--seed', type=int, default=0)
    h.add_argument('--images', default='~/RawLens-prior/data/zurich', help="pools 'DIR_OR_LIST[:MS[:WEIGHT]],...'")
    h.add_argument('--hdr', type=float, default=0.3); h.add_argument('--points', type=float, default=0.15)
    h.add_argument('--local', type=float, default=0.4); h.add_argument('--wide-wb', type=float, default=0.3)
    h.add_argument('--noise-lo', type=float, default=-5.0)
    h.add_argument('--with-prior', type=int, default=1, help='1 = later P inputs follow the source prior (real trajectory)')
    t = sp.add_parser('train')
    t.add_argument('data'); t.add_argument('src'); t.add_argument('dst')
    t.add_argument('--steps', type=int, default=30000); t.add_argument('--batch', type=int, default=12)
    t.add_argument('--crop', type=int, default=128); t.add_argument('--lr', type=float, default=5e-4)
    t.add_argument('--chroma-w', type=float, default=2.0); t.add_argument('--hp', type=float, default=2.0)
    t.add_argument('--lfc', type=float, default=2.0); t.add_argument('--lowlock', type=int, default=0)
    t.add_argument('--scratch', type=int, default=1); t.add_argument('--width', type=int, default=0)
    t.add_argument('--val', type=int, default=200); t.add_argument('--cache', type=int, default=3000)
    t.add_argument('--eval-every', type=int, default=2000)
    t.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    a = ap.parse_args()
    torch.set_num_threads(4)
    harvest(a) if a.cmd == 'harvest' else train(a)


if __name__ == '__main__':
    main()
