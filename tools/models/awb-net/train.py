# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Train / cross-validate the AWB net on darktable-measured labels.

usage: train.py DATA.pkl RATIOS.tsv OUT.pt [--folds 5] [--epochs 80]
 DATA: extract.py output; RATIOS: dt_wb_labels.py output.
 --folds K: grouped (by folder) K-fold CV report, then train on all and save.

Augmentation (on the fly): random crops of the cell grid, exposure shifts
(EV100 follows), metadata dropout (time, EV, the camera's AWB), and
relighting: cells x (new light / labelled light) in canonical RGB with the
new light drawn from the Planckian/daylight locus (with tint), fluorescent
and LED offsets and sodium; relit samples carry no metadata (the light no
longer matches the capture time or the camera's AWB).
"""
import argparse
import math
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dng_io  # noqa: E402
from features import N_META, angular_deg, histograms, meta_vector, uv, uv_to_rgb  # noqa: E402
from model import AwbNet  # noqa: E402


def cct_xy(t):
    t = float(np.clip(t, 1667, 25000))
    if t <= 4000:
        x = -0.2661239e9 / t ** 3 - 0.2343589e6 / t ** 2 + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / t ** 3 + 2.1070379e6 / t ** 2 + 0.2226347e3 / t + 0.240390
    if t <= 2222:
        y = -1.1063814 * x ** 3 - 1.34811020 * x ** 2 + 2.18555832 * x - 0.20219683
    elif t <= 4000:
        y = -0.9549476 * x ** 3 - 1.37418593 * x ** 2 + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * x ** 3 - 5.87338670 * x ** 2 + 3.75112997 * x - 0.37001483
    return x, y


def random_light(rng):
    k = rng.random()
    if k < 0.08:  # high-pressure sodium street light
        x, y = 0.53 + rng.normal(0, 0.015), 0.415 + rng.normal(0, 0.01)
        rgb = dng_io.xy_to_canonical(x, y)
        tint = 0.0
    else:
        mired = rng.uniform(1e6 / 12000, 1e6 / 1900)
        rgb = dng_io.xy_to_canonical(*cct_xy(1e6 / mired))
        tint = rng.normal(0, 0.025)
        if k > 0.85:  # fluorescent / cheap LED green or magenta offset
            tint += rng.choice([-1, 1]) * rng.uniform(0.02, 0.07)
    u, v = uv(rgb)
    return uv_to_rgb(np.array(u + tint), np.array(v + tint))


def load(data, ratios, exclude=(), max_log_ratio=0.5):
    rows = pickle.load(open(data, "rb"))
    by = {r["path"]: r for r in rows}
    out = []
    for line in open(ratios):
        p, r, g, b, px = line.rstrip("\n").split("\t")
        row = by.get(p)
        if row is None or row["as_shot"] is None or not np.all(np.isfinite(row["as_shot"])):
            continue
        ratio = np.array([float(r), float(g), float(b)])
        # darktable's "as shot" fails on some DNGs (iPhone 11): absurd ratios, not taste.
        if any(x in p for x in exclude) or np.abs(np.log(ratio)).max() > max_log_ratio:
            continue
        label = row["as_shot"] / ratio
        out.append(dict(row, label=label / label[1], ratio=ratio, group=os.path.dirname(p)))
    return out


def sample(ex, rng, relight_p=0.5, train=True):
    c, cl = ex["canon"], ex["clipped"]
    label = ex["label"]
    ev, hour, doy, flash, hal = ex["ev"], ex["hour"], ex["doy"], ex["flash"], ex["as_shot"]
    if train:
        h, w = c.shape[:2]
        sh, sw = int(h * rng.uniform(0.6, 1)), int(w * rng.uniform(0.6, 1))
        y0, x0 = rng.integers(0, h - sh + 1), rng.integers(0, w - sw + 1)
        c, cl = c[y0:y0 + sh, x0:x0 + sw], cl[y0:y0 + sh, x0:x0 + sw]
        s = rng.uniform(-2, 1)
        c = c * 2.0 ** s
        cl = cl | (c.max(-1) > dng_io.CLIP)
        if ev is not None and math.isfinite(ev):
            ev = ev - s
        if rng.random() < relight_p:
            new = random_light(rng)
            c = c * (new / label)
            label = new
            ev = hour = doy = flash = hal = None
        else:
            if rng.random() < 0.2:
                hour = doy = None
            if rng.random() < 0.1:
                ev = None
            if rng.random() < 0.5:
                hal = None
            if rng.random() < 0.3:
                flash = None
    hist = histograms(c, cl)
    m = meta_vector(ev, hour, doy, flash, hal)
    lu, lv = uv(np.asarray(label, np.float64))
    return hist, m, np.array([lu, lv], np.float32)


def batch(exs, rng, n, train=True, mode=None):
    hs, ms, ys = [], [], []
    for _ in range(n) if train else range(len(exs)):
        ex = exs[rng.integers(len(exs))] if train else exs[_]
        h, m, y = sample(ex, rng, train=train)
        if mode == "nohal":
            m[9:12] = 0
        elif mode == "imageonly":
            m[:] = 0
        hs.append(h)
        ms.append(m)
        ys.append(y)
    return torch.tensor(np.array(hs)), torch.tensor(np.array(ms)), torch.tensor(np.array(ys))


def fit(exs, epochs, seed=0, steps=60, bs=128):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = AwbNet()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=epochs * steps)
    for _ in range(epochs):
        for _ in range(steps):
            h, m, y = batch(exs, rng, bs)
            o = net(h, m)
            d2 = ((o[:, :2] - y) ** 2).sum(1)
            lv = o[:, 2].clamp(-12, 4)
            loss = (0.5 * torch.exp(-lv) * d2 + lv).mean() + 2.0 * d2.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net


def predict(net, exs, mode):
    rng = np.random.default_rng(1)
    h, m, y = batch(exs, rng, 0, train=False, mode=mode)
    with torch.no_grad():
        o = net(h, m).numpy()
    return uv_to_rgb(o[:, 0], o[:, 1]), uv_to_rgb(y[:, 0].numpy(), y[:, 1].numpy())


def evaluate(net, exs, mode, preds=None, idx=None):
    p, y = predict(net, exs, mode)
    if preds is not None:
        preds[mode][idx] = p
    return angular_deg(p, y)


def stats(e):
    e = np.asarray(e)
    return f"mean {e.mean():.2f} med {np.median(e):.2f} p90 {np.percentile(e, 90):.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("ratios")
    ap.add_argument("out")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--exclude", action="append", default=[], help="skip label paths containing this")
    ap.add_argument("--dump", help="write held-out predictions (canonical RGB per mode) to this TSV")
    a = ap.parse_args()
    exs = load(a.data, a.ratios, a.exclude)
    groups = sorted({e["group"] for e in exs})
    corrected = np.array([np.abs(np.log(e["ratio"])).max() > 0.02 for e in exs])
    night = np.array([e["ev"] is not None and math.isfinite(e["ev"]) and e["ev"] < 6 for e in exs])
    print(f"{len(exs)} labelled, {corrected.sum()} corrected by hand, {night.sum()} night/dim (EV100<6), "
          f"{len(groups)} folders")
    hal = np.array([angular_deg(e["as_shot"] / e["as_shot"][1], e["label"]) for e in exs])
    gw = []
    for e in exs:
        ok = ~e["clipped"]
        g = e["canon"][ok].reshape(-1, 3).mean(0)
        gw.append(angular_deg(g, e["label"]))
    gw = np.array(gw)
    if a.folds > 1:
        rng = np.random.default_rng(0)
        order = rng.permutation(len(groups))
        fold_of = {groups[g]: i % a.folds for i, g in enumerate(order)}
        res = {k: np.zeros(len(exs)) for k in ("full", "nohal", "imageonly")}
        preds = {k: np.zeros((len(exs), 3)) for k in res}
        for f in range(a.folds):
            tr = [e for e in exs if fold_of[e["group"]] != f]
            te_idx = [i for i, e in enumerate(exs) if fold_of[e["group"]] == f]
            net = fit(tr, a.epochs, seed=f)
            for k in res:
                res[k][te_idx] = evaluate(net, [exs[i] for i in te_idx], k, preds, te_idx)
            print("fold", f, "done", flush=True)
        for name, sel in (("all", np.ones(len(exs), bool)), ("corrected", corrected), ("night", night)):
            if sel.sum() == 0:
                continue
            print(f"[{name} n={sel.sum()}] camera AWB {stats(hal[sel])} | gray-world {stats(gw[sel])}")
            for k in res:
                print(f"    net {k:9s} {stats(res[k][sel])}")
        if a.dump:
            with open(a.dump, "w") as f:
                for i, e in enumerate(exs):
                    cols = [e["path"]] + [",".join(f"{x:.5f}" for x in preds[k][i]) for k in res]
                    f.write("\t".join(cols) + "\n")
    net = fit(exs, a.epochs, seed=0)
    torch.save(net.state_dict(), a.out)
    print("saved", a.out, sum(p.numel() for p in net.parameters()), "params")


if __name__ == "__main__":
    main()
