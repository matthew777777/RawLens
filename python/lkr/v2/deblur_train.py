# SPDX-License-Identifier: Apache-2.0
"""LK-R v2 lens / merge deblur network (plan B, 2026-12-19; docs/refactor/results/pkn-deblur-notes.md).

Procedural Kernel Networks (Wronski 2021, section 4.2) on v2's output: a small CNN at half resolution predicts per area the
coefficients of a cubic polynomial in a fixed Gaussian blur B (sigma SB output px),
    out = a L + b BL + c B^2 L + d B^3 L,  a = 1 - (b + c + d),
applied to luma only (colour untouched: no fringes), then clamped to the 3 x 3 range of the input plus a margin (no halos).
Extra inputs beyond the paper: the local noise level and the position on the lens (radius r in 0..1 of the half diagonal, cos and
sin of the angle) and the lens's measured softness there (per-lens profile, 0 = unknown), so the network can sharpen soft corners more than the sharp centre, but only where the noise allows.
The output layer starts at the constants that reproduce the fixed sigma-0.6 inverse polynomial (user's base, 2026-12-18), so an
untrained network gives today's look.
Training pairs (Open Images only, Apache-clean): truth = an image patch at half size, linearised; input = truth blurred by v2's own
softness (sigma 0.4-0.8 output px, measured 0.55 median on the 18 test scenes) and a lens blur (sagittal / tangential Gaussian,
growing with r^2, random strength per patch), plus noise shaped like v2's leftover noise.
  deblur_train.py --out runs/db1 [--steps 20000] [--device mps]
"""
import argparse, glob, json, math, os, random, time
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F

LENS = [0.0, 0.3, 0.6, 1.0, 1.4]   # corner softness choices (px); --lens-max widens (user 2026-12-20: phone lenses really blurry)
SB = 0.9          # B's sigma (output px): the strongest look the user accepted (2026-12-18)
BASE = 0.6        # sigma of the fixed polynomial the network starts from
P = 192           # training patch (output px)


def gauss_resp(s, f):
    return np.exp(-2 * math.pi ** 2 * s * s * f * f)


def base_coeffs(base=BASE, sb=SB):
    """b, c, d with B = sigma sb whose response best matches 4 - 6 g + 4 g^2 - g^3 of a sigma-base Gaussian g (f in 0..0.5)."""
    f = np.linspace(0, 0.5, 256); g = gauss_resp(base, f); t = 4 - 6 * g + 4 * g * g - g ** 3; h = gauss_resp(sb, f)
    A = np.stack([h - 1, h * h - 1, h ** 3 - 1], 1)          # out = 1 + b (h - 1) + c (h^2 - 1) + d (h^3 - 1)
    w = np.sqrt(np.exp(-((f / 0.35) ** 4)))                     # weight away from Nyquist, where the merge has little left
    return np.linalg.lstsq(A * w[:, None], (t - 1) * w, rcond=None)[0]


def gk(s, dev):
    r = max(1, int(math.ceil(3 * s))); x = torch.arange(-r, r + 1, dtype=torch.float32, device=dev)
    k = torch.exp(-x * x / (2 * s * s)); return k / k.sum()


def blur(x, s):   # separable Gaussian, x (N, C, H, W), reflect padding
    if s <= 0: return x
    k = gk(s, x.device); r = (k.numel() - 1) // 2; C = x.shape[1]
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode='reflect'), k.view(1, 1, 1, -1).repeat(C, 1, 1, 1), groups=C)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode='reflect'), k.view(1, 1, -1, 1).repeat(C, 1, 1, 1), groups=C)


def aniso(x, s1, s2, th):
    """Anisotropic Gaussian (sigmas s1 along angle th, s2 across), x (1, C, H, W)."""
    r = max(1, int(math.ceil(3 * max(s1, s2, 0.3)))); y, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float64)
    u = xx * math.cos(th) + y * math.sin(th); v = -xx * math.sin(th) + y * math.cos(th)
    k = np.exp(-u * u / (2 * max(s1, 1e-3) ** 2) - v * v / (2 * max(s2, 1e-3) ** 2)); k /= k.sum()
    kt = torch.tensor(k, dtype=torch.float32, device=x.device).view(1, 1, 2 * r + 1, 2 * r + 1).repeat(x.shape[1], 1, 1, 1)
    return F.conv2d(F.pad(x, (r,) * 4, mode='reflect'), kt, groups=x.shape[1])


LUMA = (0.299, 0.587, 0.114)


def luma(x): return LUMA[0] * x[:, 0:1] + LUMA[1] * x[:, 1:2] + LUMA[2] * x[:, 2:3]


class Net(nn.Module):
    """PKN-style: 3x3 convs at half resolution, < 20k parameters, 1x1 head -> b, c, d in [-8, 8] (the sigma-0.6 start needs -5.6)."""
    def __init__(s, w=16, depth=5):
        super().__init__()
        L = [nn.Conv2d(6, w, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2): L += [nn.Conv2d(w, w, 3, padding=1), nn.ReLU()]
        s.body = nn.Sequential(*L); s.head = nn.Conv2d(w, 3, 1)
        c0 = torch.tensor(base_coeffs(), dtype=torch.float32).clamp(-7.9, 7.9)
        nn.init.zeros_(s.head.weight); s.head.bias.data = torch.atanh(c0 / 8)

    def coeffs(s, L, nsd, pos):
        """L (N,1,H,W) luma, nsd (N,1,1,1) noise std, pos (N,4) r, cos, sin, lens sigma here (per-lens profile; 0 = unknown) -> (N,3,H,W) b, c, d."""
        h = F.avg_pool2d(L, 2); m = h.mean((2, 3), keepdim=True).clamp_min(1e-3)
        f = [h / m, (nsd / m).expand_as(h)] + [pos[:, i].view(-1, 1, 1, 1).expand_as(h) for i in range(4)]
        c = 8 * torch.tanh(s.head(s.body(torch.cat(f, 1))))
        return F.interpolate(c, size=L.shape[-2:], mode='bilinear', align_corners=False)


def apply(L, c, margin=0.03):
    B1 = blur(L, SB); B2 = blur(B1, SB); B3 = blur(B2, SB)
    b, cc, d = c[:, 0:1], c[:, 1:2], c[:, 2:3]
    o = (1 - b - cc - d) * L + b * B1 + cc * B2 + d * B3
    lo = -F.max_pool2d(-F.pad(L, (2,) * 4, mode='replicate'), 5, 1); hi = F.max_pool2d(F.pad(L, (2,) * 4, mode='replicate'), 5, 1)   # 5 x 5 (2026-12-20)
    rng = hi - lo
    lo3 = -F.max_pool2d(-F.pad(L, (1,) * 4, mode='replicate'), 3, 1)   # darkening stops at the 3 x 3 min (2026-12-20: speck halos)
    return torch.minimum(torch.maximum(o, torch.maximum(lo3, 0.7 * L) - 1e-4), hi + margin * rng + 1e-4)


class Data:
    def __init__(s, lst, val=16, seed=1):
        p = []   # 'a.txt,dir,...': lists of paths or folders of JPEGs (2026-12-20: clean Wikimedia photos = sharper truth)
        for it in lst.split(','):
            it = os.path.expanduser(it)
            p += sorted(l.strip() for l in open(it) if l.strip()) if it.endswith('.txt') else sorted(glob.glob(os.path.join(it, '*.jpg')))
        random.Random(3).shuffle(p); s.tr, s.va = p[:-val], p[-val:]; s.rng = random.Random(seed)

    def patch(s, path, rng):
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None or min(im.shape[:2]) < 2 * P + 8: return None
        im = cv2.resize(im, (im.shape[1] // 2, im.shape[0] // 2), interpolation=cv2.INTER_AREA)   # half size: cleaner truth
        if min(im.shape[:2]) < P: return None
        y, x = rng.randrange(im.shape[0] - P + 1), rng.randrange(im.shape[1] - P + 1)
        t = (im[y:y + P, x:x + P, ::-1].astype(np.float32) / 255.0) ** 2.2                       # linear-ish
        return t * rng.uniform(0.3, 1.0)

    def sample(s, n, dev, val=False, rng=None):
        rng = rng or s.rng; T, X, N, POS = [], [], [], []
        src = s.va if val else s.tr
        while len(T) < n:
            t = s.patch(src[rng.randrange(len(src))] if not val else src[len(T) % len(src)], rng)
            if t is None: continue
            tt = torch.tensor(t, device=dev).permute(2, 0, 1)[None]
            r = math.sqrt(rng.random()); th = rng.uniform(-math.pi, math.pi)
            lens = rng.choice(LENS) * rng.uniform(0.5, 1.0)                       # corner softness (px)
            s_t, s_s = 0.05 + lens * r * r, 0.05 + 0.6 * lens * r * r                                  # tangential softer than sagittal
            x = aniso(tt, s_t, s_s, th + math.pi / 2)
            x = blur(x, rng.uniform(0.4, 0.8))                                                         # v2's own softness
            a = 10 ** rng.uniform(-4.5, -2.5); K = rng.choice([2, 4, 8, 16])
            sd = torch.sqrt((a * x.clamp_min(0) + a * 0.02) / K)
            nz = blur(torch.randn_like(x) * sd, 0.5) * 1.6                                             # leftover noise, smooth-ish
            X.append(x + nz); T.append(tt); N.append(float(sd.mean())); POS.append([r, math.cos(th), math.sin(th), s_t if rng.random() < 0.8 else 0.0])   # 20 %: lens unknown
        return (torch.cat(X), torch.cat(T), torch.tensor(N, device=dev).view(-1, 1, 1, 1), torch.tensor(POS, device=dev))


def run(net, X, N, POS):
    L = luma(X); c = net.coeffs(L, N, POS); Lo = apply(L, c); return X + (Lo - L), c


def evaluate(net, data, dev):
    rng = random.Random(7); X, T, N, POS = data.sample(16, dev, val=True, rng=rng)
    with torch.no_grad():
        Y, _ = run(net, X, N, POS); ref = Net().to(dev); Y0, _ = run(ref, X, N, POS)
    ps = lambda y: float(10 * torch.log10(1 / F.mse_loss(luma(y), luma(T))))
    return {'net': ps(Y), 'base06': ps(Y0), 'input': ps(X)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--steps', type=int, default=20000); ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--device', default='mps' if torch.backends.mps.is_available() else 'cpu')
    ap.add_argument('--images', default=os.path.expanduser('~/RawLens-prior/data/oi10k_clean.txt')); ap.add_argument('--resume', action='store_true')
    ap.add_argument('--lens-max', type=float, default=1.4, help='strongest corner softness (px) in training')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); dev = torch.device(a.device)
    global LENS; LENS = [0.0] + [float(v) for v in np.linspace(0.3, a.lens_max, 5)]
    net = Net().to(dev); opt = torch.optim.Adam(net.parameters(), lr=a.lr); data = Data(a.images); st = 0
    ck = os.path.join(a.out, 'last.pt')
    if a.resume and os.path.exists(ck):
        d = torch.load(ck, map_location=dev); net.load_state_dict(d['net']); opt.load_state_dict(d['opt']); st = d['step']
    print(json.dumps({'params': sum(p.numel() for p in net.parameters()), 'base_coeffs': base_coeffs().tolist(), **vars(a)}), flush=True)
    t0 = time.time()
    while st < a.steps:
        X, T, N, POS = data.sample(a.batch, dev)
        Y, c = run(net, X, N, POS)
        loss = F.l1_loss(luma(Y), luma(T)) + 0.5 * F.l1_loss(luma(Y) - blur(luma(Y), 1.0), luma(T) - blur(luma(T), 1.0))
        opt.zero_grad(); loss.backward(); opt.step(); st += 1
        if st % 100 == 0: print(f'step {st} loss {float(loss):.5f} {(time.time() - t0) / 100:.2f} s/step', flush=True); t0 = time.time()
        if st % 1000 == 0 or st == a.steps:
            torch.save({'net': net.state_dict(), 'opt': opt.state_dict(), 'step': st}, ck)
            print(json.dumps({'step': st, 'eval': evaluate(net, data, dev)}), flush=True)



def export(ckpt, out):
    """v2_deblur.cpp format: int 'DBL1', width, depth, in channels; then every layer's weight and bias (torch order)."""
    sd = torch.load(ckpt, map_location='cpu')['net']; net = Net(); net.load_state_dict(sd)
    convs = [m for m in net.body if isinstance(m, nn.Conv2d)] + [net.head]
    with open(out, 'wb') as f:
        np.array([0x314C4244, convs[0].out_channels, len(convs), convs[0].in_channels], np.int32).tofile(f)
        for m in convs:
            m.weight.detach().numpy().astype(np.float32).tofile(f); m.bias.detach().numpy().astype(np.float32).tofile(f)


if __name__ == '__main__':
    import sys
    if len(sys.argv) == 4 and sys.argv[1] == '--export': export(sys.argv[2], sys.argv[3])
    else: main()
