# SPDX-License-Identifier: Apache-2.0
"""KernelNet (q layout, cin=4, s0=2) trained on the 10k Open Images set.

Clean JPEGs are the ground truth: each step takes a random crop, linearises it
(sRGB EOTF), rescales exposure, then simulates a burst through kn.merge_s --
per-frame global sub-pixel shift + smooth warp (true motion), per-tile
alignment error + tile rejection (what the merge is told), RGGB mosaicing and
shot/read noise sigma^2 = a*v + b with (a, b) log-uniform over the ranges seen
in the align_bench scenes / phone bursts. Scale alternates 1x / 2x per step
(run3.py recipe); at 2x the sensor frames are a 2x area-downsample of the
clean crop and the loss is against the full-res crop (Eszdman-style truth).

usage: oi10k.py OUT --data DIR --list image_list.txt [--steps 20000]
       [--init PT] [--baseline PT] [--resume CKPT] [--eval-every N]
"""
import argparse, os, time
from concurrent import futures

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

import kn

DEV = kn.DEV
APP = dict(kd=0.33 * 0.85, kn=5.0 * 1.3, dth=0.81, dtr=1.24, kst=3.0, ksh=2.0, kmin=0.64)
NAMES = ['kd', 'kn', 'dth', 'dtr', 'kst', 'ksh', 'kmin']


def eligible(path, min_dim):
    try:
        with Image.open(path) as im:
            w, h = im.size
        return min(w, h) >= min_dim
    except Exception:
        return False


def load_crop(path, size, rng, zurich=False, wb=False):
    """Random `size`x`size` crop -> linear-light (size,size,3) tensor on DEV, exposure rescaled.

    wb (or zurich): divide random WB gains (R U(1.8,2.4), B U(1.4,1.9), Brookes-style
    unprocessing as in lkr_synth_burst.unprocess) so R/B sit below G as in real raw.
    zurich additionally: exposure by median luminance, no-clip ceiling (Lecouat protocol).
    """
    with Image.open(path) as im:
        a = np.asarray(im.convert('RGB'))
    h, w = a.shape[:2]
    y0 = int(rng.integers(0, h - size + 1)); x0 = int(rng.integers(0, w - size + 1))
    c = a[y0:y0 + size, x0:x0 + size].astype(np.float32) / 255.0
    if rng.random() < 0.5: c = c[:, ::-1]
    if rng.random() < 0.5: c = c[::-1]
    c = np.rot90(c, int(rng.integers(0, 4)))
    c = np.ascontiguousarray(c)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    if zurich or wb:
        gains = np.array([rng.uniform(1.8, 2.4), 1.0, rng.uniform(1.4, 1.9)], dtype=np.float32)
        lin = lin / gains
    if zurich:
        lum = lin @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        med = float(np.median(lum))
        if med > 1e-6:
            lin = lin * (float(np.exp(rng.uniform(np.log(0.15), np.log(0.45)))) / med)
        p999 = float(np.percentile(lin.max(-1), 99.9))
        if p999 > 0.85:
            lin = lin * (0.85 / p999)
    else:
        mean = float((lin * [0.2126, 0.7152, 0.0722]).sum(-1).mean())
        target_mean = float(np.exp(rng.uniform(np.log(0.06), np.log(0.5))))
        if mean > 1e-6:
            lin = lin * (target_mean / mean)
    return torch.from_numpy(np.clip(lin, 0, 1)).to(DEV)


def _smooth(rng, n, gh, amp):
    g = torch.from_numpy(rng.standard_normal((1, 2, gh, gh)).astype(np.float32)) * amp
    return F.interpolate(g, size=(n, n), mode='bilinear', align_corners=False)[0].permute(1, 2, 0)


def _blur(scene4, sigma=0.35):
    ax = torch.arange(-2, 3, device=DEV, dtype=torch.float32)
    w1 = torch.exp(-ax ** 2 / (2 * sigma ** 2)); w1 = w1 / w1.sum()
    kern = (w1[:, None] * w1[None, :])[None, None].repeat(3, 1, 1, 1)
    return F.conv2d(F.pad(scene4, (2, 2, 2, 2), mode='replicate'), kern, groups=3)


EMPIRICAL_NOISE = [(2.05e-5, 1.4e-6),    # align_bench base profile
                   (1.2e-3, 1.2e-5),     # align_bench high-ISO profile
                   (8.21e-6, 1.61e-6),   # phone burst fit (docs/performance/lkrl-car)
                   (2.14e-5, 1.04e-6)]   # phone burst fit (docs/performance/lkrl-foliage-wall)


def make_burst(gt, rng, zurich=False, empirical=False):
    """gt (n,n,3) clean linear sensor-res image on DEV -> crop dict for kn.merge_s.

    zurich (Lecouat/lkr_synth_burst): frames sampled from a lens-blurred (sigma .35)
    scene with 2x2 sub-pixel integration; global affine rotation added to the motion;
    shot noise up to the paper range (a to 2e-3).
    empirical: (a,b) sampled jointly from measured phone/align_bench profiles, scaled
    by a common ISO gain^2 (preserves each sensor's b/a ratio), a capped at 2.5e-3 --
    instead of independent log-uniform a, b.
    """
    n = gt.shape[0]
    K = int(rng.integers(4, 9))
    if empirical:
        a0, b0 = EMPIRICAL_NOISE[int(rng.integers(len(EMPIRICAL_NOISE)))]
        g2 = float(np.exp(rng.uniform(np.log(0.5), np.log(64))))
        g2 = min(g2, 2.5e-3 / a0)
        a, b = a0 * g2, b0 * g2
    elif zurich:
        a = float(np.exp(rng.uniform(np.log(5e-6), np.log(2e-3))))
        b = float(np.exp(rng.uniform(np.log(3e-7), np.log(3e-5))))
    else:
        a = float(np.exp(rng.uniform(np.log(5e-6), np.log(6e-4))))
        b = float(np.exp(rng.uniform(np.log(5e-7), np.log(1.5e-5))))
        if rng.random() < 0.25:                  # ISO boost tail, like kn.degrade gain
            g2 = float(np.exp(rng.uniform(0, np.log(4)))) ** 2
            a *= g2; b *= g2
    yy, xx = torch.meshgrid(torch.arange(n, device=DEV).float(),
                            torch.arange(n, device=DEV).float(), indexing='ij')
    base = torch.stack([xx, yy], -1)             # (x, y) pixel-index coords
    gt4 = gt.permute(2, 0, 1)[None]
    if zurich:
        gt4 = _blur(gt4)
    ch = kn.channel_map(n, DEV)
    cfa = torch.empty(K, n, n, device=DEV)
    flow = torch.empty(K, n, n, 2, device=DEV)   # merge_s convention: sensor px, +0.5 centres
    vis = torch.ones(K, n, n, dtype=torch.bool, device=DEV)
    tile = 16; t = n // tile + 2
    for k in range(K):
        if k == 0:
            true_pos = base; est_pos = base; rej = torch.zeros(n, n, dtype=torch.bool, device=DEV)
        else:
            shift = torch.tensor(rng.uniform(-1.5, 1.5, 2), dtype=torch.float32, device=DEV)
            motion = shift + _smooth(rng, n, 5, 0.35).to(DEV)
            if zurich:
                ang = float(rng.uniform(-0.004, 0.004))
                rx, ry = base[..., 0] - n / 2, base[..., 1] - n / 2
                ca, sa = float(np.cos(ang)), float(np.sin(ang))
                motion = motion + torch.stack([(ca - 1) * rx - sa * ry, sa * rx + (ca - 1) * ry], -1)
            err_s = float(rng.uniform(0.05, 0.3))
            e = rng.standard_normal((t, t, 2)).astype(np.float32) * err_s
            tail = rng.random((t, t)) < 0.12
            e[tail] = rng.uniform(-0.9, 0.9, (int(tail.sum()), 2))
            eg = torch.from_numpy(e).permute(2, 0, 1)[None]
            err = F.interpolate(eg, size=(n, n), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).to(DEV)
            rej = torch.from_numpy(rng.random((t, t)) < 0.08).to(DEV)
            rej = rej.repeat_interleave(tile, 0).repeat_interleave(tile, 1)[:n, :n]
            true_pos = base + motion; est_pos = true_pos + err
        def sample(pos):
            grid = torch.empty(n, n, 2, device=DEV)
            grid[..., 0] = 2 * pos[..., 0] / max(n - 1, 1) - 1
            grid[..., 1] = 2 * pos[..., 1] / max(n - 1, 1) - 1
            return F.grid_sample(gt4, grid[None], mode='bilinear', padding_mode='border', align_corners=True)[0]

        if zurich:                             # 2x2 sub-pixel integration (sensor footprint)
            samp = sum(sample(true_pos + torch.tensor(o, device=DEV)) for o in
                       [(0.25, 0.25), (0.25, -0.25), (-0.25, 0.25), (-0.25, -0.25)]) / 4
        else:
            samp = sample(true_pos)
        samp = samp.permute(1, 2, 0)                                   # (n,n,3)
        v = torch.gather(samp, 2, ch[..., None].expand(n, n, 1)).squeeze(-1)
        v = v + torch.randn(v.shape, device=DEV) * torch.sqrt(a * v.clamp_min(0) + b)
        cfa[k] = v
        flow[k] = est_pos + 0.5
        vis[k] = ~rej & (true_pos[..., 0] >= 0) & (true_pos[..., 0] <= n - 1) \
                      & (true_pos[..., 1] >= 0) & (true_pos[..., 1] <= n - 1) \
                      & (est_pos[..., 0] >= -0.5) & (est_pos[..., 0] <= n - 0.5) \
                      & (est_pos[..., 1] >= -0.5) & (est_pos[..., 1] <= n - 0.5)
    return dict(cfa=cfa, flow=flow, vis=vis, noise=(a, b), frames=K, n=n)


def zurich_split(paths, eval_images):
    """Image-level split for Zurich files/tiles: group = source stem (_<i> tile suffix stripped)."""
    grp = lambda p: os.path.basename(p)[:-4].rsplit('_', 1)[0] if '_' in os.path.basename(p)[:-4] else os.path.basename(p)[:-4]
    sources = sorted(set(grp(p) for p in paths))
    test_src = set(sources[9::10])
    all_test = [p for p in paths if grp(p) in test_src]
    idx = np.linspace(0, len(all_test) - 1, min(eval_images, len(all_test))).round().astype(int)
    return ([p for p in paths if grp(p) not in test_src],
            [all_test[i] for i in idx], sources, test_src)


def evaluate(nets, test_files, crop1, crop2, say, zurich=False, wb=False, empirical=False):
    """nets: {name: fn(c, scale)->cov}. Deterministic held-out bursts, both scales."""
    app = [APP[k] for k in NAMES]
    for scale, crop in ((1, crop1), (2, crop2)):
        rows = {k: [] for k in nets}
        for i, path in enumerate(test_files):
            rng = np.random.default_rng(12345 + i)
            gt_hr = load_crop(path, crop * scale, rng, zurich, wb)
            gt = gt_hr if scale == 1 else F.avg_pool2d(gt_hr.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
            rng_b = np.random.default_rng(999 + i)
            c = make_burst(gt, rng_b, zurich, empirical)
            c['target'] = gt; c['target2'] = gt_hr
            tgt = gt if scale == 1 else gt_hr
            for name, fn in nets.items():
                with torch.no_grad():
                    out, den = kn.merge_s(c, fn(c, scale), scale)
                rows[name].append((kn.psnr(out, den, tgt, 8 * scale),
                                   kn.psnr_textured(out, tgt, 8 * scale),
                                   kn.sharpness_ratio(out, tgt, 8 * scale)))
        say(f'== held-out {scale}x ({len(test_files)} imgs): PSNR | textured | sharpness')
        for name in nets:
            m = np.mean(rows[name], 0)
            say(f'  {name:12s} {m[0]:7.2f} {m[1]:7.2f} {m[2]:6.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--data', required=True)
    ap.add_argument('--list', default=None)
    ap.add_argument('--zurich', action='store_true',
                    help='Lecouat/LK-R protocol: WB unprocess, blur+integration, affine, wide noise; '
                         'scans --data recursively for JPGs (tiles or full Zurich), splits by source image')
    ap.add_argument('--wb', action='store_true', help='random WB-gain division also in OpenImages mode (implies zurich WB)')
    ap.add_argument('--empirical-noise', action='store_true',
                    help='sample (a,b) jointly from measured profiles x ISO gain^2, instead of independent log-uniform')
    ap.add_argument('--mix-data', default=None,
                    help='Zurich tiles dir for mixed-replay steps: with probability --mix-frac a step is '
                         'drawn Zurich-mode from here, else from --data as usual (fine-tune without forgetting)')
    ap.add_argument('--mix-frac', type=float, default=0.7)
    ap.add_argument('--steps', type=int, default=20000)
    ap.add_argument('--crop1', type=int, default=192)
    ap.add_argument('--crop2', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-3)
    ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--init', default=None, help='warm-start weights (.pt)')
    ap.add_argument('--baseline', default=None, help='shipped net .pt to score in eval')
    ap.add_argument('--resume', default=None, help='last.pt checkpoint to resume from')
    ap.add_argument('--eval-every', type=int, default=2000)
    ap.add_argument('--save-every', type=int, default=500)
    ap.add_argument('--eval-images', type=int, default=16)
    ap.add_argument('--max-images', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    logf = open(f'{a.out}/results.txt', 'a')

    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); logf.write(m + '\n'); logf.flush()

    if a.zurich:
        import glob as _glob
        paths = sorted(_glob.glob(os.path.join(a.data, '**', '*.jpg'), recursive=True))
        say(f'{len(paths)} zurich images/tiles under {a.data}')
    else:
        if not a.list:
            ap.error('--list is required unless --zurich')
        ids = [l.strip().split('/')[-1] for l in open(a.list) if l.strip()]
        paths = [os.path.join(a.data, f'{i}.jpg') for i in ids]
        paths = [p for p in paths if os.path.exists(p)]
        say(f'{len(paths)} downloaded of {len(ids)} listed')
    min_dim = max(a.crop1, 2 * a.crop2)
    with futures.ThreadPoolExecutor(max_workers=8) as ex:
        ok = list(ex.map(lambda p: eligible(p, min_dim), paths))
    paths = [p for p, k in zip(paths, ok) if k]
    if a.zurich:   # hold out whole source images (tiles of a test image never train)
        train_files, test_files, sources, test_src = zurich_split(paths, a.eval_images)
        say(f'zurich sources {len(sources)}, test sources {len(test_src)}')
    else:
        test_files = paths[49::50][:a.eval_images]
        train_files = [p for i, p in enumerate(paths) if i % 50 != 49]
    if a.max_images:
        train_files = train_files[:a.max_images]
    say(f'{len(train_files)} train / {len(test_files)} eval images (min_dim>={min_dim}), device {DEV}')
    zurich_train, zurich_test = [], []
    if a.mix_data:
        import glob as _glob
        zpaths = sorted(_glob.glob(os.path.join(a.mix_data, '**', '*.jpg'), recursive=True))
        with futures.ThreadPoolExecutor(max_workers=8) as ex:
            zok = list(ex.map(lambda p: eligible(p, min_dim), zpaths))
        zpaths = [p for p, k in zip(zpaths, zok) if k]
        zurich_train, zurich_test, zsources, ztest_src = zurich_split(zpaths, a.eval_images)
        if a.max_images:
            zurich_train = zurich_train[:a.max_images]
        say(f'mix: {len(zurich_train)} zurich train / {len(zurich_test)} eval images '
            f'(frac {a.mix_frac}, sources {len(zsources)}/{len(ztest_src)})')

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    if a.init:
        net = kn.load_widened(a.init, cin=4, s0=2).to(DEV)
        say(f'init from {a.init}')
    else:
        net = kn.KernelNet(cin=4, s0=2).to(DEV)
    say(f'net params {sum(p.numel() for p in net.parameters())}')
    opt = torch.optim.Adam(net.parameters(), lr=a.lr)
    start = 0
    if a.resume:
        ck = torch.load(a.resume, map_location=DEV)
        net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); start = int(ck['step'])
        say(f'resumed at step {start} from {a.resume}')
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps)
    if a.resume:
        sched.load_state_dict(ck['sched'])

    def fwd(m, c, scale):
        return m(*kn.net_inputs(c), c['frames'], scale)

    def save(step):
        torch.save(net.state_dict(), f'{a.out}/kernelnet_oi.pt')
        tmp = f'{a.out}/last.pt.tmp'
        torch.save(dict(step=step, net=net.state_dict(), opt=opt.state_dict(),
                        sched=sched.state_dict()), tmp)
        os.replace(tmp, f'{a.out}/last.pt')

    def run_eval(tag):
        nets = {'net': lambda c, s: fwd(net, c, s),
                'wronski': lambda c, s: kn.wronski_cov(kn.half_grey(c['cfa'][0]), *[APP[k] for k in NAMES], unit=1.0)}
        if a.baseline:
            base = kn.load_widened(a.baseline, cin=4, s0=2).to(DEV).eval()
            nets['shipped'] = lambda c, s: fwd(base, c, s)
        net.eval(); say(f'-- eval {tag}')
        evaluate(nets, test_files, a.crop1, a.crop2, say, a.zurich, a.wb, a.empirical_noise)
        if a.mix_data:
            say('-- zurich held-out eval')
            evaluate(nets, zurich_test, a.crop1, a.crop2, say, True, True, a.empirical_noise)
        net.train()

    run = 0.0; t0 = time.time()
    net.train()
    for step in range(start, a.steps):
        scale = 1 + (step % 2)
        size = a.crop1 if scale == 1 else 2 * a.crop2
        use_z = bool(a.mix_data) and rng.random() < a.mix_frac
        if use_z:
            path = zurich_train[int(rng.integers(len(zurich_train)))]
            gt_hr = load_crop(path, size, rng, True, True)
        else:
            path = train_files[int(rng.integers(len(train_files)))]
            gt_hr = load_crop(path, size, rng, a.zurich, a.wb)
        gt = gt_hr if scale == 1 else F.avg_pool2d(gt_hr.permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
        c = make_burst(gt, rng, True if use_z else a.zurich, a.empirical_noise)
        c['target'] = gt; c['target2'] = gt_hr
        out, den = kn.merge_s(c, fwd(net, c, scale), scale)
        tgt = gt if scale == 1 else gt_hr
        l = kn.sharp_loss(out, tgt, 4 * scale, a.lam)
        opt.zero_grad(); l.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        run = 0.99 * run + 0.01 * float(l.detach())
        if step % 100 == 0 or step == a.steps - 1:
            el = time.time() - t0
            eta = el / max(step - start + 1, 1) * (a.steps - step - 1)
            say(f'step {step} loss {run / (1 - 0.99 ** (step - start + 1)):.5f} '
                f'({el:.0f}s, eta {eta / 60:.0f}m)')
        if (step + 1) % a.save_every == 0:
            save(step + 1)
        if a.eval_every and (step + 1) % a.eval_every == 0:
            run_eval(f'@ {step + 1}')
    save(a.steps)
    run_eval('@ final')
    say('done')


if __name__ == '__main__':
    main()
