# SPDX-License-Identifier: Apache-2.0
"""Self-supervised KernelNet fine-tune on REAL bursts (Bhat et al. ICCV 2023 idea, simplified): merge the burst without frame j,
predict frame j's raw samples from the merge at j's aligned positions, weighted MSE (j's noise is independent -> unbiased).
Data: SRP_FRAMES_DUMP + SRP_R_DUMP crops from the CLI (frame_NN, flow_NN (frame NN+1), r_NN, wronski_cov, meta).
usage: ss.py DATA_DIR OUT [--steps N] [--test NAME_SUBSTR...]"""
import argparse, glob, os, time
import numpy as np, torch, torch.nn.functional as F
import kn

DEV = kn.DEV


def load(d):
    m = dict(l.split(None, 1) for l in open(f'{d}/meta.txt').read().strip().split('\n'))
    w, h, T, ftx, fty = (int(m[k]) for k in ('w', 'h', 'tile', 'ftx', 'fty'))
    K = len(glob.glob(f'{d}/frame_*.f32'))
    fr = np.stack([np.fromfile(f'{d}/frame_{k:02}.f32', np.float32).reshape(h, w) for k in range(K)])
    flows = [np.zeros((h, w, 2), np.float32)]
    rs = [np.ones((h // 2, w // 2), np.float32)]
    yy, xx = np.meshgrid(np.arange(h) + 0.5, np.arange(w) + 0.5, indexing='ij')
    for k in range(1, K):
        f = torch.from_numpy(np.fromfile(f'{d}/flow_{k - 1:02}_{ftx}x{fty}.f32', np.float32).reshape(fty, ftx, 2)).permute(2, 0, 1)[None]
        # tile centres at (i + 0.5) T: bilinear upsample to pixels (align_corners False == centre convention)
        U = F.interpolate(f, size=(fty * T, ftx * T), mode='bilinear', align_corners=False)[0, :, :h, :w].numpy()
        flows.append(np.stack([U[0], U[1]], -1))
        rs.append(np.fromfile(f'{d}/r_{k - 1:02}_{w // 2}x{h // 2}.f32', np.float32).reshape(h // 2, w // 2))
    # sample position of frame k pixel p in reference coords: q = p - F(p) (field ~smooth), in kn.merge's convention (+0.5 centres)
    pos = np.stack([np.stack([xx - fl[..., 0], yy - fl[..., 1]], -1) for fl in flows])
    cov = np.fromfile(f'{d}/wronski_cov.f32', np.float32).reshape(3, h // 2, w // 2).transpose(1, 2, 0)
    a = float(m['alpha'].split()[1]); b = float(m['beta'].split()[1])
    return dict(name=os.path.basename(d), fr=torch.from_numpy(fr), pos=torch.from_numpy(pos.astype(np.float32)),
                field=torch.from_numpy(np.stack(flows)),
                r=torch.from_numpy(np.stack(rs)), cov=torch.from_numpy(cov), noise=(a, b), K=K, n=h, flows=flows)


def crop(s, y0, x0, n):
    sl = (slice(y0, y0 + n), slice(x0, x0 + n))
    p = s['pos'][:, sl[0], sl[1]].clone(); p[..., 0] -= x0; p[..., 1] -= y0
    return dict(cfa=s['fr'][:, sl[0], sl[1]].to(DEV), flow=p.to(DEV), field=s['field'][:, sl[0], sl[1]].to(DEV), r=s['r'][:, y0 // 2:(y0 + n) // 2, x0 // 2:(x0 + n) // 2].to(DEV),
                cov=s['cov'][y0 // 2:(y0 + n) // 2, x0 // 2:(x0 + n) // 2].to(DEV), noise=s['noise'], n=n, K=s['K'])


def merge_w(c, cov_half, keep):
    """kn.merge with per-sample robustness weights (r at the sample's reference position) over frames `keep`."""
    n = c['n']; dev = c['cfa'].device
    cov = F.interpolate(cov_half.permute(2, 0, 1)[None], size=(n, n), mode='bilinear', align_corners=False)[0]
    xx, xy, yy = cov[0].clamp_min(1e-4), cov[1], cov[2].clamp_min(1e-4)
    det = (xx * yy - xy * xy).clamp_min(1e-8)
    ixx, ixy, iyy = (yy / det).flatten(), (-xy / det).flatten(), (xx / det).flatten()
    ch = kn.channel_map(n, dev).flatten()
    num = torch.zeros(3 * n * n, device=dev); den = torch.zeros(3 * n * n, device=dev)
    for k in keep:
        q = c['flow'][k].reshape(-1, 2) - 0.5
        m = (q[:, 0] > -1) & (q[:, 1] > -1) & (q[:, 0] < n) & (q[:, 1] < n)
        q = q[m]; v = c['cfa'][k].flatten()[m]; cc = ch[m]
        hq = (q / 2).long().clamp(0, n // 2 - 1)
        rw = c['r'][k][hq[:, 1], hq[:, 0]]
        base = torch.floor(q).long()
        for oy in range(-kn.R + 1, kn.R + 1):
            for ox in range(-kn.R + 1, kn.R + 1):
                p = base + torch.tensor([ox, oy], device=dev)
                ok = (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < n) & (p[:, 1] < n)
                pi = (p[:, 1] * n + p[:, 0]).clamp(0, n * n - 1)
                d = p.float() - q
                e = ixx[pi] * d[:, 0] ** 2 + 2 * ixy[pi] * d[:, 0] * d[:, 1] + iyy[pi] * d[:, 1] ** 2
                w = torch.exp(-0.5 * e) * ok * rw
                idx = cc * n * n + pi
                num = num.index_add(0, idx, w * v); den = den.index_add(0, idx, w)
    return (num / (den + 1e-4)).reshape(3, n, n), den.reshape(3, n, n)


def gather(c, cov_half, keep, q, qch, R=3):
    """merge_app-style gather at arbitrary reference positions q (m, 2; +0.5 centres) for channels qch (m,): for every frame
    k in keep, the same-channel pixels of frame k in a (2R+1)^2 window around q + F_k(q), Gaussian weight with the
    covariance at q (bilinear of cov_half), times r_k(q). Returns value, weight sum."""
    n = c['n']; dev = q.device
    g = (q / n * 2 - 1)[None, None]                                            # (1, 1, m, 2)
    cv = F.grid_sample(cov_half.permute(2, 0, 1)[None], g, mode='bilinear', align_corners=False, padding_mode='border')[0, :, 0]
    xx, xy, yy = cv[0].clamp_min(1e-4), cv[1], cv[2].clamp_min(1e-4)
    det = (xx * yy - xy * xy).clamp_min(1e-8)
    ixx, ixy, iyy = yy / det, -xy / det, xx / det
    num = torch.zeros_like(xx); den = torch.zeros_like(xx)
    ar = torch.arange(-R, R + 1, device=dev)
    oy, ox = torch.meshgrid(ar, ar, indexing='ij'); oy = oy.flatten(); ox = ox.flatten()
    for k in keep:
        Fk = F.grid_sample(c['field'][k].permute(2, 0, 1)[None], g, mode='bilinear', align_corners=False, padding_mode='border')[0, :, 0]
        rk = F.grid_sample(c['r'][k][None, None], g, mode='bilinear', align_corners=False, padding_mode='border')[0, 0, 0]
        cx = q[:, 0] + Fk[0] - 0.5; cy = q[:, 1] + Fk[1] - 0.5                # frame-k position, pixel-index units
        bx = torch.round(cx).long(); by = torch.round(cy).long()
        px = bx[:, None] + ox[None]; py = by[:, None] + oy[None]                # (m, 25..49)
        ok = (px >= 0) & (py >= 0) & (px < n) & (py < n)
        pch = (py % 2) + (px % 2)
        ok = ok & (pch == qch[:, None])
        v = c['cfa'][k][py.clamp(0, n - 1), px.clamp(0, n - 1)]
        dx = px.float() - cx[:, None]; dy = py.float() - cy[:, None]
        e = ixx[:, None] * dx * dx + 2 * ixy[:, None] * dx * dy + iyy[:, None] * dy * dy
        w = torch.exp(-0.5 * e) * ok * rk[:, None]
        num = num + (w * v).sum(1); den = den + w.sum(1)
    return num / (den + 1e-6), den


def held_out_loss(c, cov, j, border=16):
    """Merge (gather) without frame j directly at frame j's sample positions and channels; r_j-weighted MSE."""
    n = c['n']
    q = c['flow'][j].reshape(-1, 2)
    qch = kn.channel_map(n, q.device).flatten()
    keep = [k for k in range(c['K']) if k != j]
    pred, den = gather(c, cov, keep, q, qch)
    hq = (q / 2).long().clamp(0, n // 2 - 1)
    wgt = c['r'][j][hq[:, 1], hq[:, 0]]
    inside = (q[:, 0] > border) & (q[:, 1] > border) & (q[:, 0] < n - border) & (q[:, 1] < n - border)
    wgt = wgt * inside * (den > 1e-2)
    e = (pred - c['cfa'][j].flatten()) ** 2
    return (e * wgt).sum() / wgt.sum().clamp_min(1), wgt.sum()


def held_out_loss_scatter(c, cov, j, border=16):
    """Merge without frame j, predict j's raw at its reference positions (bicubic), r_j-weighted MSE in the interior."""
    out, den = merge_w(c, cov, [k for k in range(c['K']) if k != j])
    n = c['n']
    q = c['flow'][j]                                    # (n, n, 2) reference px (+0.5 centres)
    grid = (q / n * 2 - 1)[None]
    pred_all = F.grid_sample(out[None], grid, mode='bicubic', align_corners=False, padding_mode='border')[0]   # (3, n, n)
    ch = kn.channel_map(n, out.device)
    pred = pred_all.gather(0, ch[None])[0]
    hq = (q / 2).long().clamp(0, n // 2 - 1)
    wgt = c['r'][j][hq[..., 1], hq[..., 0]]
    inside = (q[..., 0] > border) & (q[..., 1] > border) & (q[..., 0] < n - border) & (q[..., 1] < n - border)
    wgt = wgt * inside * (den.gather(0, ch[None])[0] > 1e-2)
    e = (pred - c['cfa'][j]) ** 2
    return (e * wgt).sum() / wgt.sum().clamp_min(1), wgt.sum()


def noise_floor(c, j, border=16):
    """Expected MSE contribution of frame j's own noise (a v + b), same weights: loss - floor ~ merge error."""
    a, b = c['noise']
    n = c['n']; q = c['flow'][j]
    hq = (q / 2).long().clamp(0, n // 2 - 1)
    wgt = c['r'][j][hq[..., 1], hq[..., 0]] * ((q[..., 0] > border) & (q[..., 1] > border) & (q[..., 0] < n - border) & (q[..., 1] < n - border))
    v = a * c['cfa'][j].clamp_min(0) + b
    return float((v * wgt).sum() / wgt.sum().clamp_min(1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('data'); ap.add_argument('out'); ap.add_argument('--steps', type=int, default=3000)
    ap.add_argument('--init', default=os.path.expanduser('~/RawLens-prior/kernelnet/r3/kernelnet_r3.pt'))
    ap.add_argument('--test', nargs='+', default=['IMG_20260919_184641', 'IMG_20210228_133623', 'Samsung'])
    ap.add_argument('--crop', type=int, default=256); ap.add_argument('--s0', type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    log = open(f'{a.out}/results.txt', 'a')
    def say(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); log.write(m + '\n'); log.flush()
    dirs = sorted(d for d in glob.glob(f'{a.data}/*') if os.path.exists(f'{d}/meta.txt') and os.path.exists(f'{d}/wronski_cov.f32'))
    data = [load(d) for d in dirs]
    test = [s for s in data if any(t in s['name'] for t in a.test)]; train = [s for s in data if s not in test]
    say(f'{len(train)} train crops / {len(test)} test crops')
    net = kn.load_widened(a.init, s0=a.s0).to(DEV)
    def net_cov(c, model):
        g = kn.half_grey(c['cfa'][0]); an, bn = c['noise']
        sc = g.mean().clamp_min(1e-3)
        return model(torch.sqrt(g.clamp_min(0) / sc), torch.sqrt(an * g.clamp_min(0) + bn) / torch.sqrt(sc) * 10, c['K'], 1)
    def evaluate(tag, fn):
        rows = []
        with torch.no_grad():
            for s in test:
                L = []; fl = []
                h = s['n'] // 2
                for y0 in (0, h):
                    for x0 in (0, h):
                        c = crop(s, y0, x0, h); cv = fn(c)
                        for j in range(1, s['K']):
                            l, _ = held_out_loss(c, cv, j); L.append(float(l)); fl.append(noise_floor(c, j))
                        if DEV == 'mps': torch.mps.empty_cache()
                rows.append((s['name'], np.mean(L), np.mean(fl)))
        return rows
    base = kn.load_widened(a.init).to(DEV); base.eval()
    R0 = {'wronski': evaluate('w', lambda c: c['cov']), 'net_r3': evaluate('n', lambda c: net_cov(c, base))}
    rng = np.random.default_rng(0)
    opt = torch.optim.Adam(net.parameters(), lr=3e-4); t0 = time.time(); run = 0.0
    for step in range(a.steps):
        s = train[int(rng.integers(len(train)))]
        y0, x0 = (int(rng.integers(0, (s['n'] - a.crop) // 2 + 1)) * 2 for _ in range(2))
        c = crop(s, y0, x0, a.crop); j = int(rng.integers(1, s['K']))
        l, wsum = held_out_loss(c, net_cov(c, net), j)
        if wsum < 100: continue
        fl = noise_floor(c, j)
        loss = l / max(fl, 1e-9)              # relative to the frame's own noise: crops of any brightness weigh alike
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        run = 0.99 * run + 0.01 * float(loss.detach())
        if step % 250 == 0 or step == a.steps - 1:
            say(f'step {step} rel loss {run / (1 - 0.99 ** (step + 1)):.4f} ({time.time() - t0:.0f}s)')
            torch.save(net.state_dict(), f'{a.out}/kernelnet_ss.pt')
    net.eval(); R0['net_ss'] = evaluate('s', lambda c: net_cov(c, net))
    say('held-out frame prediction, merge error = (MSE - noise floor) relative to the floor; lower is better:')
    say(f'{"crop":44s} {"wronski":>8s} {"net_r3":>8s} {"net_ss":>8s}')
    for i, (name, _, flo) in enumerate(R0['wronski']):
        say(f'{name:44s} ' + ' '.join(f'{(R0[k][i][1] - flo) / flo:8.4f}' for k in ('wronski', 'net_r3', 'net_ss')))
    say(f'{"MEAN":44s} ' + ' '.join(f'{np.mean([(r[1] - r[2]) / r[2] for r in R0[k]]):8.4f}' for k in ('wronski', 'net_r3', 'net_ss')))
