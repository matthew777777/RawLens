# SPDX-License-Identifier: Apache-2.0
"""Post-merge refine net for MFSR 2x: merged.dng (production CLI) + rejection map + noise -> residual towards the 2x truth.
Data: synthetic align_bench scenes (labels.npz gt = reference through the lens at output scale 2, linear camera RGB) merged by
scripts/merge_all.sh. Works in a square-root (noise-flattening) domain; 2x2 pixel-unshuffle so convolutions run at sensor
resolution; residual output (zero net == merged image unchanged).
usage: refine.py MERGED_DIR SCENES_TRAIN SCENES_TEST OUT [--width 32] [--depth 6] [--steps N]"""
import argparse, glob, os, time
import numpy as np, tifffile, torch, torch.nn as nn, torch.nn.functional as F

DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
BLACK, WHITE = 4096.0, 65535.0
EPS = 1e-3


def fwd(x):  return torch.sqrt(x.clamp_min(0) + EPS)            # linear -> sqrt domain
def inv(y):  return (y * y - EPS).clamp_min(0)


def load_full(mdir, sdir):
    m = (tifffile.imread(f'{mdir}/merged.dng').astype(np.float32) - BLACK) / (WHITE - BLACK)
    if os.path.exists(f'{mdir}/gt.npy'):          # compact scenes (scripts/gen_more.sh): truth + noise kept beside the merge
        gt = np.load(f'{mdir}/gt.npy').astype(np.float32); a, b = (float(v) for v in np.load(f'{mdir}/noise.npy'))
    else:
        lab = np.load(f'{sdir}/labels.npz')
        gt = lab['gt'].astype(np.float32); a, b = (float(v) for v in lab['noise'])
    H, W = m.shape[:2]
    rj = glob.glob(f'{mdir}/dump/accumulated_rejection_*.f32')
    if rj:
        w, h = (int(v) for v in rj[0].rsplit('_', 1)[1][:-4].split('x'))
        r = np.fromfile(rj[0], np.float32).reshape(h, w)
        r = F.interpolate(torch.from_numpy(r)[None, None], size=(H, W), mode='bilinear', align_corners=False)[0, 0].numpy()
    else:
        r = np.zeros((H, W), np.float32)
    # exposure/units: per-channel least-squares gain truth -> merged on unclipped interior pixels (HDR brackets, white scaling)
    B = 32; mm, gg = m[B:-B, B:-B], gt[B:-B, B:-B]
    ok = (mm.max(2) < 0.9) & (gg.max(2) > 0)
    gain = np.array([(mm[..., c][ok] * gg[..., c][ok]).sum() / max((gg[..., c][ok] ** 2).sum(), 1e-12) for c in range(3)], np.float32)
    gt = np.minimum(gt * gain, 1.0)
    return dict(name=os.path.basename(mdir), m=torch.from_numpy(m.transpose(2, 0, 1)).half(), gt=torch.from_numpy(gt.transpose(2, 0, 1)).half(),
                r=torch.from_numpy(r).half(), noise=(a, b), gain=gain)


class MM:
    """memory-mapped fp16 array: slicing returns a torch tensor (only the crop is read from disk)."""
    def __init__(self, path): self.a = np.load(path, mmap_mode='r'); self.shape = self.a.shape
    def __getitem__(self, idx): return torch.from_numpy(np.ascontiguousarray(self.a[idx]))
    def float(self): return self[...].float()


def load(mdir, sdir):
    """cache once to mdir/cache_{m,gt,r}.npy (fp16, CHW) + cache_meta.npy, then memory-map (8 GB Mac: no full dataset in RAM).
    merged.dng (and gt.npy) are deleted after caching to save disk."""
    if not os.path.exists(f'{mdir}/cache_meta.npy'):
        s = load_full(mdir, sdir)
        np.save(f'{mdir}/cache_m.npy', s['m'].numpy()); np.save(f'{mdir}/cache_gt.npy', s['gt'].numpy()); np.save(f'{mdir}/cache_r.npy', s['r'].numpy())
        np.save(f'{mdir}/cache_meta.npy', np.array(list(s['noise']) + list(s['gain']), np.float64))
        for f in ('merged.dng', 'gt.npy'):          # reproducible (merge_all.sh / gen_more.sh); disk is tight
            if os.path.exists(f'{mdir}/{f}'): os.remove(f'{mdir}/{f}')
    meta = np.load(f'{mdir}/cache_meta.npy')
    return dict(name=os.path.basename(mdir), m=MM(f'{mdir}/cache_m.npy'), gt=MM(f'{mdir}/cache_gt.npy'), r=MM(f'{mdir}/cache_r.npy'),
                noise=(float(meta[0]), float(meta[1])), gain=meta[2:])


class Refine(nn.Module):
    """in: sqrt RGB (3) + rejection (1) + noise sigma in sqrt domain (1), unshuffled 2x2 -> 20 ch at sensor res."""
    def __init__(self, width=32, depth=6):
        super().__init__()
        self.head = nn.Conv2d(20, width, 3, 1, 1)
        self.body = nn.ModuleList([nn.Conv2d(width, width, 3, 1, 1) for _ in range(depth - 2)])
        self.tail = nn.Conv2d(width, 12, 3, 1, 1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)

    def forward(self, y, r, sig):
        x = F.pixel_unshuffle(torch.cat([y, r, sig], 1), 2)
        h = F.relu(self.head(x))
        for i, c in enumerate(self.body):
            h = F.relu(h + c(h)) if i % 2 else F.relu(c(h))
        return y + F.pixel_shuffle(self.tail(h), 2)

    def macs_per_sensor_px(self):
        return sum(p.numel() for n, p in self.named_parameters() if n.endswith('weight'))


class RefineUNet(nn.Module):
    """3-level U-Net at sensor res (after 2x2 unshuffle), 1/2 and 1/4; skips by concat; residual 12-ch output (zero init)."""
    def __init__(self, c1=32, c2=48, c3=64):
        super().__init__()
        C = lambda i, o, st=1: nn.Conv2d(i, o, 3, st, 1)
        self.e1a, self.e1b = C(20, c1), C(c1, c1)
        self.e2a, self.e2b = C(c1, c2, 2), C(c2, c2)
        self.e3a, self.e3b, self.e3c = C(c2, c3, 2), C(c3, c3), C(c3, c3)
        self.u2 = nn.Conv2d(c3, 4 * c2, 1); self.d2 = C(2 * c2, c2)
        self.u1 = nn.Conv2d(c2, 4 * c1, 1); self.d1 = C(2 * c1, c1)
        self.tail = nn.Conv2d(c1, 12, 3, 1, 1)
        nn.init.zeros_(self.tail.weight); nn.init.zeros_(self.tail.bias)

    def forward(self, y, r, sig):
        x = F.pixel_unshuffle(torch.cat([y, r, sig], 1), 2)
        H, W = x.shape[-2:]
        ph, pw = (-H) % 4, (-W) % 4
        x = F.pad(x, (0, pw, 0, ph), mode='replicate')
        a = F.relu(self.e1b(F.relu(self.e1a(x))))
        b = F.relu(self.e2b(F.relu(self.e2a(a))))
        c = F.relu(self.e3a(b)); c = F.relu(c + self.e3c(F.relu(self.e3b(c))))
        b = F.relu(self.d2(torch.cat([b, F.pixel_shuffle(self.u2(c), 2)], 1)))
        a = F.relu(self.d1(torch.cat([a, F.pixel_shuffle(self.u1(b), 2)], 1)))
        return y + F.pixel_shuffle(self.tail(a)[..., :H, :W], 2)

    def macs_per_sensor_px(self):
        m = 0
        for n, mod in self.named_children():
            w = mod.weight.numel(); m += w / (4 if n in ('e2a',) else 1) / (4 if n in ('e2b', 'd2', 'u1') else 1) / (
                16 if n in ('e3a', 'e3b', 'e3c', 'u2') else 1)
        return int(m)


def inputs(s, y0, x0, n, dev):
    m = s['m'][:, y0:y0 + n, x0:x0 + n].float().to(dev)[None]
    r = s['r'][y0:y0 + n, x0:x0 + n].float().to(dev)[None, None]
    a, b = s['noise']
    # sigma of one frame in the sqrt domain ~ sqrt(a)/2 (GAT): constant plane, scaled; the rejection map carries the frame count
    sig = torch.full_like(r, 10 * np.sqrt(a) / 2)
    return fwd(m), r, sig


HF_W = 0.0


def loss_fn(p, g):
    d = (p - g).abs().mean()
    gx = lambda t: t[..., :, 1:] - t[..., :, :-1]; gy = lambda t: t[..., 1:, :] - t[..., :-1, :]
    l = d + 0.5 * ((gx(p) - gx(g)).abs().mean() + (gy(p) - gy(g)).abs().mean())
    if HF_W > 0:   # one-sided: local fine-detail energy of the output must not fall below the truth's (no smoothing)
        hp = lambda t: t - F.avg_pool2d(F.pad(t, (1, 1, 1, 1), mode='replicate'), 3, 1)
        e = lambda t: F.avg_pool2d(hp(t) ** 2, 8, 8).sqrt()
        l = l + HF_W * F.relu(e(g) - e(p)).mean()
    return l


def psnr(p, g, border=32):
    p, g = p[..., border:-border, border:-border], g[..., border:-border, border:-border]
    return float(10 * torch.log10(g.max() ** 2 / ((p - g) ** 2).mean()))


def sharp(p, g, border=32):
    """high-frequency energy ratio where the truth is textured (1 = as sharp as truth)."""
    k = torch.tensor([[0., -1, 0], [-1, 4, -1], [0, -1, 0]], device=p.device).view(1, 1, 3, 3).repeat(3, 1, 1, 1)
    hp = lambda t: F.conv2d(t, k, groups=3)[..., border:-border, border:-border]
    hg = hp(g); m = hg.abs() > hg.abs().flatten().quantile(0.7)
    return float((hp(p)[m] ** 2).mean() / (hg[m] ** 2).mean())


def evaluate(net, data, dev, tile=512):
    rows = []
    with torch.no_grad():
        for s in data:
            H, W = s['m'].shape[1:]
            y, r, sig = inputs(s, 0, 0, H, dev)
            out = torch.zeros_like(y)
            for ty in range(0, H, tile):
                for tx in range(0, W, tile):
                    py0, px0 = max(ty - 16, 0), max(tx - 16, 0); py1, px1 = min(ty + tile + 16, H), min(tx + tile + 16, W)
                    o = net(y[..., py0:py1, px0:px1], r[..., py0:py1, px0:px1], sig[..., py0:py1, px0:px1])
                    out[..., ty:ty + tile, tx:tx + tile] = o[..., ty - py0:ty - py0 + tile, tx - px0:tx - px0 + tile]
            g = s['gt'].float().to(dev)[None]; m = s['m'].float().to(dev)[None]; pr = inv(out)
            rows.append((s['name'], psnr(m, g), psnr(pr, g), sharp(m, g), sharp(pr, g)))
    return rows


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('merged'); ap.add_argument('train'); ap.add_argument('test'); ap.add_argument('out')
    ap.add_argument('--width', type=int, default=32); ap.add_argument('--depth', type=int, default=6)
    ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--crop', type=int, default=192); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--init', default=None, help='resume from refine.pt'); ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--arch', default='plain'); ap.add_argument('--hf', type=float, default=0.0)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/results.txt', 'a')
    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
    def collect(set_, sroot):
        return [load(d, f'{sroot}/{os.path.basename(d)}') for d in sorted(glob.glob(f'{a.merged}/{set_}/*')) if os.path.exists(f'{d}/merged.dng') or os.path.exists(f'{d}/cache_meta.npy')]
    train, test = collect('train', a.train), collect('test', a.test)
    if os.path.isdir(f'{a.merged}/train2'): train += collect('train2', None)
    HF_W = a.hf
    net = (RefineUNet(a.width, a.width * 3 // 2, 2 * a.width) if a.arch == 'unet' else Refine(a.width, a.depth)).to(DEV)   # unet --width 32 = (32, 48, 64)
    if a.init: net.load_state_dict(torch.load(a.init, map_location=DEV))
    say(vars(a), f'{len(train)} train / {len(test)} test, {net.macs_per_sensor_px()} MAC per sensor px')
    opt = torch.optim.Adam(net.parameters(), lr=a.lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    rng = np.random.default_rng(0); run = 0.0; t0 = time.time()
    for step in range(a.steps):
        Y, R, S, G = [], [], [], []
        for _ in range(a.batch):
            s = train[int(rng.integers(len(train)))]
            H, W = s['m'].shape[1:]
            y0, x0 = (int(rng.integers(16, (L - a.crop - 16) // 2)) * 2 for L in (H, W))
            y, r, sg = inputs(s, y0, x0, a.crop, DEV)
            if rng.random() < 0.5: y, r, sg = y.flip(-1), r.flip(-1), sg.flip(-1); fl = True
            else: fl = False
            g = fwd(s['gt'][:, y0:y0 + a.crop, x0:x0 + a.crop].float().to(DEV)[None])
            Y.append(y); R.append(r); S.append(sg); G.append(g.flip(-1) if fl else g)
        p = net(torch.cat(Y), torch.cat(R), torch.cat(S))
        loss = loss_fn(p, torch.cat(G))
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step(); sch.step()
        run = 0.99 * run + 0.01 * float(loss)
        if step % 1000 == 0 or step == a.steps - 1:
            say(f'step {step} loss {run / (1 - 0.99 ** (step + 1)):.5f} ({time.time() - t0:.0f}s)')
            torch.save(net.state_dict(), f'{a.out}/refine.pt')
    net.eval()
    rows = evaluate(net, test, DEV)
    say(f'{"test scene":24s} {"PSNR merged":>12s} {"PSNR refined":>13s} {"sharp merged":>13s} {"sharp refined":>14s}')
    for r in rows: say(f'{r[0]:24s} {r[1]:12.2f} {r[2]:13.2f} {r[3]:13.3f} {r[4]:14.3f}')
    say(f'{"MEAN":24s} ' + ' '.join(f'{np.mean([r[i] for r in rows]):{w}.3f}' for i, w in ((1, 12), (2, 13), (3, 13), (4, 14))))
