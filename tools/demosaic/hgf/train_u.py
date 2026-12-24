# SPDX-License-Identifier: Apache-2.0
"""Train HGF-U (unified.py): random Bayer / Quad / Nona layout, order and phase per crop; Poisson-Gaussian noise on
part of the batch with a clean target (joint demosaic + denoise). Tiles as in train.py (FILE[:share])."""
import argparse, time
import numpy as np, torch, torch.nn.functional as F
from common import test_set, metrics, NAMES
from unified import HGFU, cfa_index, masks, cell_inputs, demosaic_u, BASES

a = argparse.ArgumentParser()
a.add_argument("--tiles", nargs="+"); a.add_argument("--out"); a.add_argument("--init"); a.add_argument("--start", type=int, default=0, help="resume: --init is this run's checkpoint after START steps (EMA weights; Adam moments restart)")
a.add_argument("--width", type=int, default=24); a.add_argument("--depth", type=int, default=8); a.add_argument("--kind", default="g4")
a.add_argument("--expand", type=int, default=4); a.add_argument("--prelu", action="store_true")
a.add_argument("--steps", type=int, default=24000); a.add_argument("--batch", type=int, default=16); a.add_argument("--crop", type=int, default=96)
a.add_argument("--lr", type=float, default=2e-3); a.add_argument("--chroma", type=float, default=1.)
a.add_argument("--noise", type=float, default=.6, help="share of noisy crops")
a.add_argument("--mix", default=".4,.3,.3", help="share of bayer,quad,nona crops"); a.add_argument("--pattern", type=float, default=.12)
a.add_argument("--smooth", type=float, default=0., help="share of flat / gently shaded crops of any colour: without them a fixed CFA grid stays on smooth coloured areas (flat_u.py)")
a.add_argument("--hard", type=float, default=.3); a.add_argument("--blur", type=float, default=0.); a.add_argument("--ca", type=float, default=0.); a.add_argument("--keep", type=float, default=0., help="penalty for luma edge contrast below the truth (train.py --keep)"); a.add_argument("--grain", type=float, default=1., help="price of luma noise left in the output, relative to lost detail. 1 = plain squared error, which smears faint detail on noisy photos (detail_u.py). Below 1 every noisy crop is seen with two noise draws: what both outputs miss is lost detail (full price), what differs is noise")
a.add_argument("--colour", type=float, default=0., help="penalty for small coloured detail fading towards its surroundings (colour_u.py): squared error alone keeps ~75 % of it, AMaZE 93 %. Outside the log, so it is weighed against dB")
a.add_argument("--limit", type=float, default=0., help="with --grain: only noise up to LIMIT standard deviations of the input noise is cheap, the rest costs full price. Without it single black dots stay in dark areas (dots_u.py)")
a.add_argument("--dark", type=float, default=0., help="share of crops taken down to 1/30 exposure, with 10- or 12-bit steps: values at and below black")
a.add_argument("--clip", type=float, default=0., help="share of crops over-exposed and clipped, at one level or at each colour's own balanced level")
a.add_argument("--tail", type=float, default=0., help="share of noisy crops with a few much stronger noise samples, as real sensors have")
a.add_argument("--parallax", type=float, default=0., help="share of Quad / 4x4 crops whose 2x2 same-colour pixels share one lens: away from the focus distance their order inside the block shrinks, flips or stretches (step -2..2, 1 = plain mosaic; OnePlus 12 measured -1.5..1.6)")
a.add_argument("--told", type=float, default=0., help="with --grain: half of the noisy crops are told up to TOLD times their noise and pay more for what is left, up to the full price: the app's noise removal setting. Without it a 2x2 grid appears in dark areas when it is raised")
a.add_argument("--canon", action="store_true", help="layout always at phase 0 on RGGB (inference shifts the read origin)"); a = a.parse_args()
dev = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(a.start); rng = np.random.default_rng(a.start)
SRC = []
for t in a.tiles:
    f, _, w = t.partition(":"); d = np.load(f, mmap_mode="r")[:int(open(f + ".n").read())]; SRC.append((d, float(w) if w else len(d)))
class Tiles:  # stays on disk: the sets do not fit next to everything else in 8 GB
    first = np.cumsum([0] + [len(d) for d, _ in SRC]); shape = (int(first[-1]), *SRC[0][0].shape[1:])
    def __len__(self): return self.shape[0]
    def __getitem__(self, j): k = int(np.searchsorted(self.first, j, "right")) - 1; return SRC[k][0][j - self.first[k]]
D = Tiles()
share = np.concatenate([np.full(len(d), w / len(d)) for d, w in SRC]); share = np.cumsum(share) / share.sum()
mix = np.cumsum([float(v) for v in a.mix.split(",")]); mix /= mix[-1]
net = HGFU(a.width, a.depth, a.kind, a.expand, a.prelu).to(dev)
if a.init: net.load_state_dict(torch.load(a.init, map_location=dev)["net"])
opt = torch.optim.Adam(net.parameters(), a.lr)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05, final_div_factor=100)
for _ in range(a.start): sch.step()
print("MAC/px", net.collapse().macs_per_pixel(), dev, "tiles", len(D), flush=True)
ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
val = [g for _, g in [(f, l(f)) for f, l in test_set("val")[:16]]]
g = np.concatenate([np.asarray(d[i:i + 256, ::4, ::4, 1]) for d, _ in SRC for i in range(0, len(d), 256)]).astype(np.float32); tex = np.abs(np.diff(g, axis=1)).mean((1, 2)) + np.abs(np.diff(g, axis=2)).mean((1, 2)); tex = np.cumsum(tex) / tex.sum(); del g


def grating(C):
    yy, xx = np.mgrid[:C, :C].astype(np.float32)
    def wave(th, f): return np.cos(2 * np.pi * f * (xx * np.cos(th) + yy * np.sin(th)) + rng.uniform(0, 6.28))
    th = rng.uniform(0, np.pi); f = rng.uniform(.05, .45); z = wave(th, f)
    if rng.random() < .6: z = (z + wave(th + np.pi / 2 + rng.normal(0, .3), f * np.exp(rng.normal(0, .2)))) / 2
    z = .5 + .5 * np.tanh(z * rng.uniform(.3, 2) + rng.uniform(-.5, .5)); k = .05 if rng.random() < .75 else .5
    b, d = rng.uniform(.15, .95), rng.uniform(.1, .9); p = b * np.exp(rng.normal(0, k, 3)); q = b * d * np.exp(rng.normal(0, k, 3))
    return np.clip(q + (p - q) * z[..., None], 0, 1).astype(np.float32)


def smooth(C):
    """Any colour, saturated ones included, with none to gentle shading."""
    yy, xx = np.mgrid[:C, :C].astype(np.float32) / C - .5
    c = np.exp(rng.uniform(np.log(.03), 0, 3)); c = c / c.max() * rng.uniform(.3, 1)
    if rng.random() < .3: c = c.max() * (1 - (1 - c / c.max()) * rng.uniform(0, .4))  # nearly neutral
    k = rng.uniform(-.6, .6, 2) if rng.random() < .6 else (0, 0); z = 1 + k[0] * xx + k[1] * yy
    return np.clip(c * z[..., None], 0, 1).astype(np.float32)


def cubic(s):
    """7-tap cubic filter that reads the picture s pixels further on, |s| <= 2."""
    t = np.abs(np.arange(-3, 4) - s); k = np.where(t < 1, 1.25 * t ** 3 - 2.25 * t ** 2 + 1, np.where(t < 2, -.75 * (t ** 3 - 5 * t ** 2 + 8 * t - 4), 0))
    return torch.tensor(k, dtype=torch.float32, device=dev)


def layout(C):
    blk = 1 + int(np.searchsorted(mix, rng.random()))
    if a.canon: return cfa_index(C, C, blk)
    return cfa_index(C, C, blk, list(BASES)[rng.integers(4)], *rng.integers(0, 2 * blk, 2))


def batch():
    idx = np.minimum(np.searchsorted(share, rng.random(a.batch)), len(D) - 1)
    h = rng.random(a.batch) < a.hard; idx[h] = np.minimum(np.searchsorted(tex, rng.random(h.sum())), len(D) - 1)
    C = a.crop; T = D.shape[1]; o = np.empty((a.batch, C, C, 3), np.uint8)
    for i, j in enumerate(idx):
        y, x = rng.integers(0, T - C + 1, 2); t = D[j][y:y + C, x:x + C]
        if rng.random() < .5: t = t[::-1]
        if rng.random() < .5: t = t[:, ::-1]
        if rng.random() < .5: t = t.transpose(1, 0, 2)
        o[i] = t
    x = torch.from_numpy(o).to(dev).permute(0, 3, 1, 2).float() / 255
    x = torch.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    for i in np.flatnonzero(rng.random(a.batch) < a.pattern): x[i] = torch.from_numpy(grating(C)).permute(2, 0, 1).to(dev)
    sm = rng.random(a.batch) < a.smooth
    for i in np.flatnonzero(sm): x[i] = torch.from_numpy(smooth(C)).permute(2, 0, 1).to(dev)
    for i in np.flatnonzero(rng.random(a.batch) < a.blur):  # optics, as train.py
        s = rng.uniform(.3, .9); k = torch.exp(-torch.arange(-3., 4., device=dev) ** 2 / (2 * s * s)); k = k / k.sum()
        y = F.conv2d(F.pad(x[i:i + 1].transpose(0, 1), (3, 3, 0, 0), mode="reflect"), k.view(1, 1, 1, 7))
        x[i] = F.conv2d(F.pad(y, (0, 0, 3, 3), mode="reflect"), k.view(1, 1, 7, 1)).transpose(0, 1)[0]
    for i in np.flatnonzero(rng.random(a.batch) < a.ca):  # lateral CA, as train.py
        c0 = torch.tensor(rng.uniform(-4, 4, 2) * C, device=dev, dtype=torch.float32); yy, xx = torch.meshgrid(torch.arange(float(C), device=dev), torch.arange(float(C), device=dev), indexing="ij")
        for ch, sgn in ((0, 1), (2, -1)):
            e = sgn * rng.uniform(0, 4e-4); gx = (xx + (xx - c0[0]) * e) / (C - 1) * 2 - 1; gy = (yy + (yy - c0[1]) * e) / (C - 1) * 2 - 1
            x[i, ch] = F.grid_sample(x[i:i + 1, ch:ch + 1], torch.stack([gx, gy], -1).clamp(-1, 1)[None], align_corners=True)[0, 0]
    gn = torch.exp(torch.randn(a.batch, 3, 1, 1, device=dev) * .2); x = x * gn / gn.amax(1, keepdim=True)
    x = x * torch.exp(torch.rand(a.batch, 1, 1, 1, device=dev) * -1.6)  # exposure: dim crops get relatively more noise
    seen = x  # what each photosite sees; differs from the picture only with parallax
    if a.parallax:
        seen = x.clone()
        for i in np.flatnonzero(rng.random(a.batch) < a.parallax):
            s = (rng.uniform(-2, 2) - 1) / 2; s = (s * rng.uniform(.4, 1), s) if rng.random() < .5 else (s, s * rng.uniform(.4, 1)); v = []
            soft = torch.exp(-torch.arange(-3., 4., device=dev) ** 2 / (2 * (.3 * abs(2 * max(s, key=abs) + 1) + 1e-3) ** 2)) if abs(max(s, key=abs)) > .1 else cubic(0); soft = soft / soft.sum()  # out of focus is also blurred, the more the larger the step
            x[i] = F.conv2d(F.conv2d(F.pad(x[i:i + 1].transpose(0, 1), (3, 3, 3, 3), mode="reflect"), soft.view(1, 1, 1, 7)), soft.view(1, 1, 7, 1))[:, 0]; seen[i] = x[i]
            for p, q in ((0, 0), (0, 1), (1, 0), (1, 1)):
                ky, kx = cubic(s[0] * (2 * p - 1)), cubic(s[1] * (2 * q - 1)); t = F.pad(x[i:i + 1].transpose(0, 1), (3, 3, 3, 3), mode="reflect")
                v.append(F.conv2d(F.conv2d(t, kx.view(1, 1, 1, 7)), ky.view(1, 1, 7, 1))[:, 0].clamp(min=0)); seen[i, :, p::2, q::2] = v[-1][:, p::2, q::2]
            x[i] = sum(v) / 4  # a pixel with its own lens sees all four views at once
    dk = (torch.rand(a.batch, 1, 1, 1, device=dev) < a.dark).float(); e = 10 ** (-1.5 * dk * torch.rand_like(dk)); x, seen = x * e, seen * e
    ov = (torch.rand(a.batch, 1, 1, 1, device=dev) < a.clip).float() * (1 - dk); top = torch.full((a.batch, 3, 1, 1), 1e3, device=dev)
    if a.clip:
        own = 1 + (torch.rand(a.batch, 1, 1, 1, device=dev) < .5).float() * torch.rand(a.batch, 3, 1, 1, device=dev) * 1.6; own[:, 1] = 1
        e = torch.exp(ov * (.3 + 1.7 * torch.rand_like(ov))); top = torch.where(ov > 0, own, top); x, seen = torch.minimum(x * e, top), torch.minimum(seen * e, top)
    M = masks(torch.from_numpy(np.stack([layout(C) for _ in range(a.batch)])).to(dev))
    na = (torch.rand(a.batch, device=dev) < a.noise).float() * 10 ** (torch.rand(a.batch, device=dev) * 2.5 - 4.5)
    nb = na * 10 ** (torch.rand(a.batch, device=dev) * 1.7 - 3)
    mos = (seen * M).sum(1, keepdim=True)
    sd = torch.sqrt((na.view(-1, 1, 1, 1) * mos + nb.view(-1, 1, 1, 1)).clamp(min=0)); two = torch.nonzero(na > 0)[:, 0] if a.grain < 1 else na[:0].long()
    heavy = (torch.rand(a.batch, 1, 1, 1, device=dev) < a.tail).float()
    def draw():
        z = torch.randn_like(mos); z = z * (1 + heavy * (torch.rand_like(mos) < .004) * 3) if a.tail else z; v = mos + z * sd
        if a.dark: st = torch.where(torch.rand_like(dk) < .5, 1 / 960., 1 / 3840.); v = torch.where(dk > 0, torch.round(v / st) * st, v)
        return torch.minimum(v, (top * M).sum(1, keepdim=True)) if a.clip else v
    mos = torch.cat([draw(), draw()[two]])  # second noise draws at the end
    return two, x, M, mos, na, nb, torch.from_numpy(np.where(sm, 1e-7, 1e-5).astype(np.float32)).to(dev)


@torch.no_grad()
def evaluate():
    n = HGFU(**net.cfg).to(dev); n.load_state_dict(ema); n = n.collapse().eval(); r = {}
    raw = [float(v) for v in a.mix.split(",")]
    for kind, blk in [(k, b) for k, b in (("bayer", 1), ("quad", 2), ("nona", 3), ("hexa", 4)) if b <= len(raw) and raw[b - 1] > 0]:  # only trained layouts
        for na in (0., 1e-3):
            v = []
            for gt in val:
                H, W = gt.shape[0] // 24 * 24, gt.shape[1] // 24 * 24; gt = gt[:H, :W]; idx = cfa_index(H, W, blk); M = masks(idx).numpy()
                mos = (gt.transpose(2, 0, 1) * M).sum(0)
                if na: mos = mos + np.random.default_rng(1).normal(size=mos.shape).astype(np.float32) * np.sqrt(na * np.maximum(mos, 0) + na * .01)
                out = demosaic_u(n, torch.from_numpy(mos.astype(np.float32)).to(dev), blk, a=na, b=na * .01).cpu().numpy()
                v.append(metrics(out, gt)[1])
            r[f"{kind}{'_n' if na else ''}"] = round(float(np.mean(v)), 2)
    return r


bad = 0; t0 = time.time(); lw = torch.tensor([.25, .6, .15], device=dev).view(1, 3, 1, 1)
for s in range(a.start + 1, a.steps + 1):
    two, x, M, mos, na, nb, eps = batch(); n1 = len(x); al = torch.cat([torch.arange(n1, device=dev), two]); x, M, na, nb = x[al], M[al], na[al], nb[al]
    grain = a.grain; k = torch.ones(n1, device=dev)
    if a.told: u = torch.rand(n1, device=dev) * (torch.rand(n1, device=dev) < .5); k = a.told ** u; grain = (a.grain + (1 - a.grain) * u)[two]
    xi, m, sn = cell_inputs(mos, M, na * k[al], nb * k[al])
    o = F.pixel_shuffle(net(xi, m, sn), 2)  # N3HW sqrt
    o, x, M = (t[..., 16:-16, 16:-16] for t in (o, x, M))  # loss on the interior only: inference pads with real image (demosaic_u pad=32), crop edges are zero-padded and the masked prior differs there
    tg = torch.sqrt(x.clamp(min=0))  # plain sqrt: a bias-free (exposure-equivariant) net cannot fit a constant offset, and dimmed crops would magnify one
    d = o - tg
    dl = d * (1 - M) + (d * M).detach()  # luma/chroma/edge terms train only the missing values: measured ones must not bend to cancel them (train.py has them fixed)
    y = (dl * lw).sum(1); ch = torch.stack([dl[:, 0] - dl[:, 1], dl[:, 2] - dl[:, 1]], 1)
    f = lambda v: (v ** 2).flatten(1).mean(1)
    l = f(d) + .5 * f(y) + a.chroma * .25 * f(ch)
    if len(two):
        # v = half the difference of the two outputs: 2 v^2 estimates the noise power, so this takes (1 - grain) of the luma noise out of the error
        q = l[:n1].index_put((two,), (l[two] + l[n1:]) / 2)
        vm = (d[two] - d[n1:]).mean(1) / 2; vy = (y[two] - y[n1:]) / 2
        cheap = lambda v: f(v)
        if a.limit:  # noise of one input sample on the sqrt scale, at the true level; v holds half its variance
            lv = x[two].mean(1).clamp(min=0); va = na[two].view(-1, 1, 1) * lv + nb[two].view(-1, 1, 1); cap = a.limit * torch.minimum(torch.sqrt(va / (4 * lv + 1e-9)), va ** .25) * .7071
            cheap = lambda v: f(torch.minimum(v.abs(), cap))
        q = q.index_add(0, two, -2 * (1 - grain) * (cheap(vm) + .5 * cheap(vy))); l = torch.maximum(q, .02 * q.detach().abs())
    if a.keep:
        lap = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]], device=dev).view(1, 1, 3, 3)
        lo = F.conv2d(((o * (1 - M) + (o * M).detach()) * lw).sum(1, keepdim=True), lap)[..., 2:-2, 2:-2]; lg = F.conv2d((tg * lw).sum(1, keepdim=True), lap)[..., 2:-2, 2:-2]
        lo, lg = lo[:n1], lg[:n1]; ag = lg.abs().flatten(1).mean(1); l = l + a.keep * (F.relu(ag - lo.abs().flatten(1).mean(1)) / (ag + 1e-4)) ** 2
    fade = 0.
    if a.colour:
        # share of the true colour-difference detail present in the output, at about 3-9 and 9-25 px; 1 = none lost, false colour does not count
        ct = torch.stack([tg[:, 0] - tg[:, 1], tg[:, 2] - tg[:, 1]], 1); co = ct + ch; bx = lambda v, k: F.avg_pool2d(v, k, 1, 0) if k > 1 else v
        for lo, hi in ((3, 9), (7, 25)):
            e = (hi - lo) // 2; bp = lambda v: bx(v, lo)[..., e:-e, e:-e] - bx(v, hi); t = bp(ct); k = (bp(ch) * t).flatten(1).mean(1) / ((t * t).flatten(1).mean(1) + 1e-5)
            fade = fade + a.colour * .5 * (k ** 2).mean()
    loss = fade + torch.log(l + eps).mean() if s > 200 else l.mean() * 100  # per-crop log loss, as in train.py
    opt.zero_grad(); loss.backward()
    if torch.isfinite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)): opt.step(); bad = 0
    else:  # one invalid step would spoil every weight for good (v5_noisy, 2026-12-23)
        bad += 1; print(s, "skipped: invalid gradient", flush=True)
        if bad > 20: raise SystemExit("20 invalid steps in a row")
    sch.step()
    with torch.no_grad():
        r = min(.998, s / (s + 10.))
        for k, v in net.state_dict().items(): ema[k].lerp_(v, 1 - r)
    if s % 3000 == 0 or s == a.steps or s == 500 or s == 2500:
        if not all(torch.isfinite(v).all() for v in ema.values()): raise SystemExit(f"{s}: invalid weights, not saved")
        print(s, round(time.time() - t0), "val sRGB dB", evaluate(), flush=True)
        torch.save(dict(net=ema, cfg=net.cfg, step=s), a.out); torch.save(dict(net=ema, cfg=net.cfg, step=s), a.out[:-3] + f"_{s}.pt")
