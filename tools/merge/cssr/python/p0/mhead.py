# SPDX-License-Identifier: Apache-2.0
"""P0d: tiny learned "accept + correct" motion head (ours; pattern = cheap measured features -> very small net).

Per moving frame and raw pixel, features from plain code:
  - two dense LK candidates (window sigma 2 and 4, no gate), each as its correction to the tile flow (dx, dy)
  - for each candidate, the merge-validation statistics of d_val (p0c.validate): z = D / sd, log S / s^2,
    log local r_c^2 / s^2 (the error left after that correction)
  - log local r_t^2 / s^2 (error at the tile flow), structure of the reference grey (anisotropy, orientation,
    log gradient energy / noise), log noise variance
The net predicts the correction to the tile flow (dx, dy). Label: true flow - tile flow (synthetic wind).

  mhead.py data N_BURSTS [seed0]   -> out/mhead/data_<seed0>.npz (float16 patches)
  mhead.py train                   -> out/mhead/head.pt
  mhead.py eval scenes noises amps -> merge dB vs MFSRv2 and vs the true-flow oracle
"""
import glob, os, sys, time
import numpy as np
from scipy.ndimage import gaussian_filter
from common import OI, OUT, PHOTOS, Dense, Hook, honest, normalised, noise_model, scene_burst, scores, wind_burst
from p0c import box2, cfa_predict, lk_refine, luma_of, validate

DIR = os.path.join(OUT, "mhead")
NF = 15
PATCH, PER_FRAME = 48, 3
LOSS = os.environ.get("LOSS", "mse")
HEAD = os.environ.get("HEAD", "head.pt")


def features(Jk, G0, merged, vt, nvar_raw, nvar0):
    """(H, W, NF) features for one moving frame. Jk: frame mosaic / gain; G0: reference grey (box2);
    merged: base merge RGB (raw grid); vt: tile flow (H, W, 2); nvar_raw: per-pixel raw noise variance of Jk."""
    g = lambda z, s: gaussian_filter(z, s, mode="nearest")
    Gk = box2(Jk)
    Pt = cfa_predict(merged, vt)
    rt = Jk - Pt
    out = []
    for sw in (2.0, 4.0):
        v, _ = lk_refine(Gk, G0, vt, 2 * nvar0, sigma_w=sw, gate_k=1e-6)
        dv = v - vt
        Pc = cfa_predict(merged, v)
        rc, dl = Jk - Pc, Pc - Pt
        s2 = np.maximum(nvar_raw, g(rc * rc, 2.0))
        D = g(rt * rt - rc * rc, 2.0)
        S = g(dl * dl, 2.0)
        sd = np.sqrt(4 * g(s2 * dl * dl, 2.0 / np.sqrt(2)) / (4 * np.pi * 4.0) + 1e-30)
        out += [dv[..., 0], dv[..., 1], np.clip(D / sd, -20, 20), np.log(S / nvar_raw + 1e-6), np.log(s2 / nvar_raw)]
    out.append(np.log(g(rt * rt, 2.0) / nvar_raw + 1e-6))
    gy, gx = np.gradient(G0)
    a, b, d = g(gx * gx, 2.0), g(gx * gy, 2.0), g(gy * gy, 2.0)
    tr = a + d + 1e-12
    out += [(a - d) / tr, 2 * b / tr, np.log(tr / nvar0 + 1e-6), np.log(nvar_raw)]
    f = np.stack(out, -1).astype(np.float32)
    assert f.shape[-1] == NF
    return f


def _nvar(m, J):
    a1, b1 = float(np.asarray(m.a).ravel().mean()), float(np.asarray(m.b).ravel().mean())
    return lambda X: np.maximum(a1 * np.clip(X, 0, None) + b1, max(a1 * 1e-3, 1e-8))


def burst_frames(J, m, s=1):
    """Base merge (tile flow) + per moving frame (k, vt, features). Yields after the base merge."""
    nv = _nvar(m, J)
    G0 = box2(J[0]); nvar0 = nv(G0)
    with Hook() as h:
        gains = {}

        def grab(k, vt, tf, Jm):
            gains[k] = tf.gain
            return vt
        base = h.run(J, m, s, flow=grab)[0]   # base merge; records tile flows + exposure gains
        for k in sorted(h.used):
            Jk = J[k] / gains[k]
            yield k, h.used[k], features(Jk, G0, base, h.used[k], nv(Jk), nvar0), base


# ---------------------------------------------------------------- data

def make_data(n, seed0):
    os.makedirs(DIR, exist_ok=True)
    rng = np.random.default_rng(seed0)
    gate = set(PHOTOS.values())
    files = [f for f in sorted(glob.glob(f"{OI}/*.jpg")) if os.path.basename(f)[:-4] not in gate]
    X, Y, Gw = [], [], []
    t0 = time.time()
    for i in range(n):
        pday = float(os.environ.get("DATA_DAY", "0.5"))
        nz = rng.choice(["day", "dusk", "night"], p=[pday, (1 - pday) * 0.7, (1 - pday) * 0.3])
        amp = 0.0 if rng.random() < float(os.environ.get("DATA_P0", "0.2")) else float(rng.uniform(0.1, 0.8))
        corr = float(rng.uniform(2, 6)); mask = rng.choice(["lower", "all"])
        seed = int(rng.integers(1 << 30))
        try:
            if rng.random() < 0.15:
                K = 4; mg = 2 * honest.required_margin(256, 256, K, 20)
                hr = honest.chart("noise_texture", 256 * K + mg, 256 * K + mg, seed=seed)
            else:
                K = 2; hr = honest.load_still(files[int(rng.integers(len(files)))])
            z = wind_burst(hr, K, 256, 256, 8, seed, 1, nz, amp, corr, mask)
        except ValueError:
            continue
        J = normalised(z["raw"]); m = noise_model(J, z["raw"])
        cl = z["clean0"].astype(float)
        gy, gx = np.gradient(luma_of(cl))
        for k, vt, f, _ in burst_frames(J, m):
            y = (z["flows"][k] - vt).astype(np.float32)
            for _ in range(PER_FRAME):
                r, c = rng.integers(16, 256 - 16 - PATCH, 2)
                X.append(f[r:r + PATCH, c:c + PATCH]); Y.append(y[r:r + PATCH, c:c + PATCH])
                Gw.append(np.stack([gx, gy], -1)[r:r + PATCH, c:c + PATCH].astype(np.float32))
        print(f"burst {i + 1}/{n} {nz} amp {amp:.2f}  ({time.time() - t0:.0f} s)", flush=True)
    np.savez_compressed(f"{DIR}/data_{seed0}.npz", X=np.array(X, np.float16), Y=np.array(Y, np.float16), G=np.array(Gw, np.float16))


# ---------------------------------------------------------------- net

def net(gate=False):
    import torch
    import torch.nn as nn

    class Head(nn.Module):
        """1x1 in -> 2 residual depthwise 3x3 + 1x1 blocks -> 1x1 out (dx, dy). ~1.5k weights."""
        def __init__(self, c=24):
            super().__init__()
            self.gate = gate
            self.inp = nn.Conv2d(NF, c, 1)
            self.blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(c, c, 3, padding=1, groups=c), nn.Conv2d(c, c, 1), nn.ReLU()) for _ in range(2)])
            self.out = nn.Conv2d(c, 3 if gate else 2, 1)
            self.act = nn.ReLU()

        def forward(self, x):
            h = self.act(self.inp(x))
            for b in self.blocks:
                h = h + b(h)
            o = self.out(h)
            if self.gate:                       # trust output: correction x sigmoid(trust), so "leave it alone" is exact
                return o[:, :2] * torch.sigmoid(o[:, 2:3])
            return o
    return Head()


def train(epochs=40):
    import torch
    fs = sorted(glob.glob(f"{DIR}/data_*.npz"))
    # low memory (8 GB Mac): one preallocated float32 copy per array in NCHW, normalised in place
    sizes = [np.load(f)["Y"].shape[0] for f in fs]
    n = sum(sizes)
    X = torch.empty((n, NF, PATCH, PATCH)); Y = torch.empty((n, 2, PATCH, PATCH)); G = torch.empty((n, 2, PATCH, PATCH))
    i = 0
    for f, c in zip(fs, sizes):
        z = np.load(f)
        for name, T in (("X", X), ("Y", Y), ("G", G)):
            T[i:i + c] = torch.from_numpy(z[name].transpose(0, 3, 1, 2).astype(np.float32))
        del z; i += c
    mu = X.mean((0, 2, 3)).numpy(); sd = X.std((0, 2, 3)).numpy() + 1e-6
    X.sub_(torch.from_numpy(mu)[None, :, None, None]).div_(torch.from_numpy(sd)[None, :, None, None])
    Y.clamp_(-1.5, 1.5)
    G.div_(float(torch.sqrt((G ** 2).sum(1).mean())))
    n = len(X); idx = np.random.default_rng(0).permutation(n); nv = max(1, n // 10)
    va, tr = idx[:nv], idx[nv:]
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    gate = bool(os.environ.get("HEAD_GATE"))
    model = net(gate).to(dev); opt = torch.optim.Adam(model.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    def loss_of(xb, yb, gb):
        e = model(xb) - yb
        ge = (gb * e).sum(1)                    # intensity error the flow error causes (what the merge sees)
        per = ge ** 2 + 0.1 * (e ** 2).sum(1)
        if LOSS in ("log", "logtail"):          # PSNR-like: log of each patch's error, so a small false correction on a
            l = torch.log(per.mean((1, 2)) + 1e-4).mean()      # still patch costs as much as a big miss in the wind
            if LOSS == "logtail":               # + each patch's worst 2 % of pixels: rare big false corrections on edges
                top = torch.topk(per.flatten(1), per[0].numel() // 50, dim=1).values
                l = l + 0.5 * torch.log(top.mean(1) + 1e-4).mean()
            return l
        return per.mean()
    def loss_of_tile(yb, gb):                   # the same loss for the tile flow (zero correction)
        per = (gb * yb).sum(1) ** 2 + 0.1 * (yb ** 2).sum(1)
        if LOSS == "mse":
            return per.mean()
        l = torch.log(per.mean((1, 2)) + 1e-4).mean()
        if LOSS == "logtail":
            l = l + 0.5 * torch.log(torch.topk(per.flatten(1), per[0].numel() // 50, dim=1).values.mean(1) + 1e-4).mean()
        return l
    for ep in range(epochs):
        model.train(); rng = np.random.default_rng(ep); p = rng.permutation(tr)
        for i in range(0, len(p), 64):
            b = p[i:i + 64]
            xb, yb, gb = X[b].to(dev), Y[b].to(dev), G[b].to(dev)
            opt.zero_grad(); l = loss_of(xb, yb, gb); l.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            lv = float(loss_of(X[va].to(dev), Y[va].to(dev), G[va].to(dev)))
            y0 = Y[va].to(dev); e0 = float(loss_of_tile(y0, G[va].to(dev)))
        print(f"epoch {ep + 1}  val {lv:.4f}  (tile flow {e0:.4f})", flush=True)
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "gate": gate}, f"{DIR}/{HEAD}")


def predict_fn(ck):
    import torch
    model = net(ck.get("gate", False)); model.load_state_dict(ck["state"]); model.eval()
    mu, sd = ck["mu"], ck["sd"]

    def run(f, vt):
        x = torch.from_numpy(((f - mu) / sd).astype(np.float32).transpose(2, 0, 1)[None])
        with torch.no_grad():
            d = model(x)[0].numpy().transpose(1, 2, 0)
        return vt + np.clip(d, -1.5, 1.5)
    return run


def evaluate(scenes, noises, amps):
    import torch
    ck = torch.load(f"{DIR}/{HEAD}", weights_only=False)
    run = predict_fn(ck)
    for sc in scenes:
        for nz in noises:
            for amp in map(float, amps):
                z = scene_burst(sc, nz, 1, amp, 3.0)
                J = normalised(z["raw"]); gt = z["gt"].astype(float); m = noise_model(J, z["raw"])
                nv = _nvar(m, J); G0 = box2(J[0]); nvar0 = nv(G0)
                with Hook() as h:
                    base = h.run(J, m, 1, flow=lambda k, vt, tf, Jm: vt)[0]
                    b = scores(base, gt, split=gt.shape[0] // 2)

                    shrink = float(os.environ.get("HEAD_SHRINK", "0")); vk = os.environ.get("HEAD_VAL")

                    def fn(k, vt, tf, Jm):
                        Jk = J[k] / tf.gain
                        v = run(features(Jk, G0, base, vt, nv(Jk), nvar0), vt)
                        if shrink > 0:                     # soft threshold: tiny corrections are where static errors live
                            d = v - vt; r = np.hypot(d[..., 0], d[..., 1])[..., None]
                            v = vt + d * np.clip(r - shrink, 0, None) / (r + 1e-9)
                        if vk:                             # alias-proof check against the base merge (p0c d_val, error after correction)
                            os.environ["VAL_EMP"] = "2"
                            vv, _ = validate(Jk, base, vt, v, nv(Jk), k=float(vk))
                            big = float(os.environ.get("HEAD_VAL_BIG", "0"))   # only corrections above this size are checked
                            if big > 0:
                                r = np.hypot(*(v - vt).transpose(2, 0, 1))
                                w = gaussian_filter(np.clip((r - big) / big, 0, 1), 1.0, mode="nearest")[..., None]
                                vv = v + w * (vv - v)
                            v = vv
                        return v
                    if os.environ.get("DENSE"):            # our flow drives MFSRv2's rejection too (common.Dense)
                        h.fn = h.flow = h.sig = None
                        ident = bool(os.environ.get("DENSE_ID"))   # control: MFSRv2's own field per pixel (mode cost alone)
                        with Dense(lambda k, vt, tf, Gn: vt if ident else fn(k, vt, tf, None)) as dn:
                            o = dn.run(J, m, 1)[0]; used = dn.used
                    else:
                        o = h.run(J, m, 1, flow=fn)[0]; used = h.used
                    q = scores(o, gt, split=gt.shape[0] // 2)
                    hh = gt.shape[0] // 2
                    epe = np.median(np.concatenate([np.hypot(*(used[k] - z["flows"][k]).transpose(2, 0, 1))[hh + 16:-16, 16:-16].ravel() for k in used]))
                    t = h.run(J, m, 1, flow=z["flows"].astype(float))[0]
                    qt = scores(t, gt, split=gt.shape[0] // 2)
                ow = qt["wind"] - b["wind"]
                print(f"{os.environ.get('HEAD_TAG', ''):10s}{sc:8s} {nz:5s} amp {amp:.2f}  head: psnr {q['psnr'] - b['psnr']:+.2f} static {q['static'] - b['static']:+.2f} "
                      f"wind {q['wind'] - b['wind']:+.2f}  epe wind {epe:.3f}  | oracle wind {ow:+.2f}"
                      + (f"  = {100 * (q['wind'] - b['wind']) / ow:.0f} % of oracle" if ow > 0.2 else ""), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        make_data(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif cmd == "train":
        train(int(sys.argv[2]) if len(sys.argv) > 2 else 40)
    elif cmd == "eval":
        evaluate(*(a.split(",") for a in sys.argv[2:5]))
