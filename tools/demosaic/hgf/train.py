# SPDX-License-Identifier: Apache-2.0
import argparse, time
import numpy as np, torch, torch.nn.functional as F
from common import test_set, mosaic, metrics, NAMES
from model import HGF, MISSING, cells, demosaic, pack, ssqrt

a = argparse.ArgumentParser()
a.add_argument("--tiles", nargs="+", help="FILE[:share] ..., shares default to file size"); a.add_argument("--out"); a.add_argument("--width", type=int, default=16); a.add_argument("--depth", type=int, default=4)
a.add_argument("--steps", type=int, default=20000); a.add_argument("--batch", type=int, default=16); a.add_argument("--crop", type=int, default=96)
a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--chroma", type=float, default=1.); a.add_argument("--noise", type=float, default=.3)
a.add_argument("--kind", default="full"); a.add_argument("--expand", type=int, default=0); a.add_argument("--prelu", action="store_true"); a.add_argument("--pattern", type=float, default=0., help="share of synthetic fine gratings / perforations"); a.add_argument("--hard", type=float, default=0., help="share of crops drawn from the most textured positions"); a.add_argument("--init"); a.add_argument("--blur", type=float, default=0., help="share with a lens-like blur on the truth"); a.add_argument("--ca", type=float, default=0., help="share with lateral colour fringing")
a.add_argument("--edge", type=float, default=0., help="weight of the Laplacian (edge) error of the full luma image")
a.add_argument("--keep", type=float, default=0., help="weight of the penalty for edge contrast below the truth"); a = a.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
SRC = []
for t in a.tiles:
    f, _, w = t.partition(":"); d = np.load(f, mmap_mode="r")[:int(open(f + ".n").read())]; SRC.append((d, float(w) if w else len(d)))
D = np.concatenate([d for d, _ in SRC]) if len(SRC) > 1 else SRC[0][0]
share = np.concatenate([np.full(len(d), w / len(d)) for d, w in SRC]); share = np.cumsum(share) / share.sum()
net = HGF(a.width, a.depth, a.kind, a.expand, a.prelu).to(dev)
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)["net"])
opt = torch.optim.Adam(net.parameters(), a.lr)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05, final_div_factor=100)
print("params", net.macs_per_pixel() * 4, "MAC/px", net.macs_per_pixel(), dev, "tiles", len(D), flush=True)
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
val = [(f, l(f)) for f, l in test_set("val")]


def pattern(C):
    """Two-colour grating or hole lattice up to 0.45 cycles/px in linear light; mostly near-neutral colours, as on real panels and fabrics."""
    yy, xx = np.mgrid[:C, :C].astype(np.float32); warp = rng.normal(0, 2e-4, 4) * (rng.random() < .5)
    def wave(th, f): return np.cos(2 * np.pi * f * ((xx + warp[0] * yy ** 2 + warp[1] * xx * yy) * np.cos(th) + (yy + warp[2] * xx ** 2 + warp[3] * xx * yy) * np.sin(th)) + rng.uniform(0, 6.28))
    th = rng.uniform(0, np.pi); f = rng.uniform(.08, .45); z = wave(th, f)
    if rng.random() < .6: z = (z + wave(th + np.pi / 2 + rng.normal(0, .3), f * np.exp(rng.normal(0, .2)))) / 2
    z = .5 + .5 * np.tanh(z * rng.uniform(.3, 2) + rng.uniform(-.5, .5)); k = .05 if rng.random() < .75 else .5
    b, d = rng.uniform(.15, .95), rng.uniform(.1, .9); p = b * np.exp(rng.normal(0, k, 3)); q = b * d * np.exp(rng.normal(0, k, 3))
    return np.clip(q + (p - q) * z[..., None], 0, 1).astype(np.float32)


tex = None
if a.hard:
    g = D[:, ::4, ::4, 1].astype(np.float32); tex = np.abs(np.diff(g, axis=1)).mean((1, 2)) + np.abs(np.diff(g, axis=2)).mean((1, 2)); tex = np.cumsum(tex) / tex.sum()


def batch():
    idx = np.minimum(np.searchsorted(share, rng.random(a.batch)), len(D) - 1)
    if a.hard:
        h = rng.random(a.batch) < a.hard; idx[h] = np.minimum(np.searchsorted(tex, rng.random(h.sum())), len(D) - 1)
    C = a.crop; T = D.shape[1]; o = np.empty((a.batch, C, C, 3), np.uint8)
    for i, j in enumerate(idx):
        y, x = rng.integers(0, T - C + 1, 2); t = D[j, y:y + C, x:x + C]
        if rng.random() < .5: t = t[::-1]
        if rng.random() < .5: t = t[:, ::-1]
        if rng.random() < .5: t = t.transpose(1, 0, 2)
        o[i] = t
    x = torch.from_numpy(o).to(dev).permute(0, 3, 1, 2).float() / 255
    x = torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    for i in np.flatnonzero(rng.random(a.batch) < a.pattern): x[i] = torch.from_numpy(pattern(C)).permute(2, 0, 1).to(dev)
    for i in np.flatnonzero(rng.random(a.batch) < a.blur):  # optics: the mosaic samples an already soft image
        s = rng.uniform(.3, .9); k = torch.exp(-torch.arange(-3., 4., device=dev) ** 2 / (2 * s * s)); k = k / k.sum()
        y = F.conv2d(F.pad(x[i:i + 1].transpose(0, 1), (3, 3, 0, 0), mode="reflect"), k.view(1, 1, 1, 7))
        x[i] = F.conv2d(F.pad(y, (0, 0, 3, 3), mode="reflect"), k.view(1, 1, 7, 1)).transpose(0, 1)[0]
    for i in np.flatnonzero(rng.random(a.batch) < a.ca):  # lateral CA: R and B scaled about a far-away centre
        C = x.shape[-1]; c0 = torch.tensor(rng.uniform(-4, 4, 2) * C, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(torch.arange(float(C), device=dev), torch.arange(float(C), device=dev), indexing="ij")
        for ch, sgn in ((0, 1), (2, -1)):
            e = sgn * rng.uniform(0, 4e-4); gx = (xx + (xx - c0[0]) * e) / (C - 1) * 2 - 1; gy = (yy + (yy - c0[1]) * e) / (C - 1) * 2 - 1
            x[i, ch] = F.grid_sample(x[i:i + 1, ch:ch + 1], torch.stack([gx, gy], -1).clamp(-1, 1)[None], align_corners=True)[0, 0]
    g = torch.exp(torch.randn(a.batch, 3, 1, 1, device=dev) * .2)  # residual white-balance error / cast
    return x * g / g.amax(1, keepdim=True)


@torch.no_grad()
def evaluate():
    net = HGF(a.width, a.depth, a.kind, a.expand, a.prelu).to(dev); net.load_state_dict(ema)
    return [float(v) for v in np.mean([metrics(demosaic(net, torch.from_numpy(mosaic(g)).to(dev)).cpu().numpy(), g) for _, g in val], 0).round(2)]


t0 = time.time(); run = 0.
for s in range(1, a.steps + 1):
    x = batch(); q = cells(x)  # N,4,3,h,w
    m = torch.stack([q[:, 0, 0], q[:, 1, 1], q[:, 2, 1], q[:, 3, 2]], 1)
    if a.noise:  # shot + read noise on part of the batch, clean target
        k = (torch.rand(a.batch, 1, 1, 1, device=dev) < a.noise).float() * 10 ** (torch.rand(a.batch, 1, 1, 1, device=dev) * 2.5 - 5)
        m = m + torch.randn_like(m) * torch.sqrt(k * m + k * .02)
    o = net(ssqrt(m)); gt = torch.stack([q[:, p, c] for p, c in MISSING], 1)
    e = torch.zeros(q.shape, device=dev); w = torch.sqrt(gt + 2e-4)
    d = o - w
    for i, (p, c) in enumerate(MISSING): e[:, p, c] = d[:, i]
    y = .25 * e[:, :, 0] + .6 * e[:, :, 1] + .15 * e[:, :, 2]
    ch = torch.stack([e[:, :, 0] - e[:, :, 1], e[:, :, 2] - e[:, :, 1]], 2)
    # log of each crop's own error (mean PSNR): noisy crops carry an irreducible error and must not own the gradient
    f = lambda v: (v ** 2).flatten(1).mean(1)
    l = f(d) + .5 * f(y) + a.chroma * .25 * f(ch)
    if a.edge or a.keep:  # full-resolution sqrt luma of output and truth; measured samples are exact in both
        full = lambda t: F.pixel_shuffle(t.permute(0, 2, 1, 3, 4)[:, :, [0, 1, 2, 3]].flatten(1, 2), 2)  # N,4,3,h,w -> N,3,H,W
        so = torch.sqrt(q.clamp(min=0) + 2e-4); sq = so.clone()
        for i, (p, c) in enumerate(MISSING): so[:, p, c] = o[:, i]
        lw = torch.tensor([.25, .6, .15], device=dev).view(1, 3, 1, 1)
        yo, yg = (full(so) * lw).sum(1, keepdim=True), (full(sq) * lw).sum(1, keepdim=True)
        lap = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=dev).view(1, 1, 3, 3)
        lo, lg = F.conv2d(yo, lap)[..., 2:-2, 2:-2], F.conv2d(yg, lap)[..., 2:-2, 2:-2]
        if a.edge: l = l + a.edge * f(lo - lg)
        if a.keep: ag = lg.abs().flatten(1).mean(1); l = l + a.keep * (F.relu(ag - lo.abs().flatten(1).mean(1)) / (ag + 1e-4)) ** 2
    loss = torch.log(l + 1e-5).mean() if s > 200 else l.mean() * 100
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); sch.step()
    with torch.no_grad():
        r = min(.998, s / (s + 10.))
        for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - r)
    if s % 2500 == 0 or s == a.steps or s == 500:
        print(s, round(time.time() - t0), dict(zip(NAMES, evaluate())), flush=True)
        torch.save(dict(net=ema, cfg=net.cfg, step=s), a.out)
