# SPDX-FileCopyrightText: 2026 RawLens contributors
# SPDX-License-Identifier: GPL-3.0-or-later
"""Train the scene-referred AE MLP and export it for SceneExposureModel.kt.

usage: python -I train.py TRAIN.npz VAL.npz OUT_WEIGHTS.bin [--hidden 48,32]
       [--real REAL.npz --real-labels LABELS.tsv --real-weight 20 --real-folds 5]
--real mixes the user's real captures (eval_all.py features, dt_labels.py
labels) into training; --real-folds reports cross-validated real error with
whole shooting folders held out, so bursts of one scene never leak.
--real-aug adds exposure-shifted copies (real_aug.py); in CV they follow
their capture's folder.
Weights file (little-endian float32): magic 'SAE1', n_in, n_layers, then per
layer (rows, cols, W row-major, b); input mean/std folded into layer 0.
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import N_FEATURES  # noqa: E402

EV_MIN, EV_MAX = -5.0, 6.0
# The net predicts a residual on "geometric mean to middle grey": the
# exposure-follows-level part is exact by construction, the net only learns
# the scene-dependent offset (keeps flat / out-of-distribution frames sane).
GEO_INDEX = 97          # features: frame geometric-mean log2
MIDDLE_GREY_LOG2 = -2.473931188332412


def baseline(x):
    return MIDDLE_GREY_LOG2 - x[:, GEO_INDEX]


def build(n_in, hidden, dropout=0.0):
    layers, prev = [], n_in
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout > 0 else [])
        prev = h
    layers += [nn.Linear(prev, 1)]
    return nn.Sequential(*layers)


def fit(x, y, w, hidden, epochs, wd, dropout, seed=0, log=None):
    """x raw features, y residual targets, w per-row weights."""
    mean, std = x.mean(0), x.std(0)
    std[std < 1e-6] = 1.0
    torch.manual_seed(seed)
    net = build(N_FEATURES, hidden, dropout).double()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.tensor((x - mean) / std)
    Y = torch.tensor(y, dtype=torch.float64)
    W = torch.tensor(w, dtype=torch.float64)
    loss_fn = nn.HuberLoss(delta=0.5, reduction="none")
    n = len(X)
    for epoch in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            loss = (loss_fn(net(X[b]).squeeze(1), Y[b]) * W[b]).sum() / W[b].sum()
            loss.backward()
            opt.step()
        sched.step()
        if log and (epoch % 10 == 9 or epoch == epochs - 1):
            log(epoch + 1, net, mean, std)
    net.eval()
    return net, mean, std


def apply(net, mean, std, x):
    with torch.no_grad():
        r = net(torch.tensor((x - mean) / std)).squeeze(1).numpy()
    return np.clip(r + baseline(x), EV_MIN, EV_MAX)


def load_real(npz, tsv):
    d = np.load(npz)
    lab = {}
    for line in open(tsv):
        p, ev = line.rstrip("\n").split("\t")[:2]
        lab[p] = float(ev)
    idx = [i for i, p in enumerate(d["path"]) if str(p) in lab]
    x = d["x"][idx].astype(np.float64)
    y = np.clip(np.array([lab[str(d["path"][i])] for i in idx]), EV_MIN, EV_MAX)
    groups = np.array([os.path.dirname(str(d["path"][i])) for i in idx])
    return x, y, groups, d["old"][idx]


def report(name, pred, y, meta, kinds):
    err = pred - y
    print(f"{name}: MAE {np.abs(err).mean():.3f}  RMSE {np.sqrt((err**2).mean()):.3f}  "
          f"|err|>0.5 {np.mean(np.abs(err) > 0.5)*100:.1f}%  |err|>1 {np.mean(np.abs(err) > 1)*100:.1f}%")
    rows = []
    for k, kind in enumerate(kinds):
        m = meta[:, 0] == k
        if m.any():
            rows.append((kind, np.abs(err[m]).mean(), err[m].mean(), m.sum()))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("train")
    ap.add_argument("val")
    ap.add_argument("out")
    ap.add_argument("--hidden", default="48,32")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--real")
    ap.add_argument("--real-labels")
    ap.add_argument("--real-aug")
    ap.add_argument("--label-col", type=int, default=-1, help="-1 = y, k = yw[:, k] (gen.py WHITE_ALTS)")
    ap.add_argument("--real-weight", type=float, default=20.0)
    ap.add_argument("--real-folds", type=int, default=0)
    args = ap.parse_args()
    tr, va = np.load(args.train), np.load(args.val)
    ycol = (lambda d: d["y"]) if args.label_col < 0 else (lambda d: d["yw"][:, args.label_col])
    x, y = tr["x"].astype(np.float64), np.clip(ycol(tr), EV_MIN, EV_MAX)
    xv, yv = va["x"].astype(np.float64), np.clip(ycol(va), EV_MIN, EV_MAX)
    assert x.shape[1] == N_FEATURES
    hidden = [int(h) for h in args.hidden.split(",")]
    w = np.ones(len(x))
    if args.real:
        xr, yr, gr, oldr = load_real(args.real, args.real_labels)
        print(f"real labelled captures: {len(yr)} in {len(set(gr))} folders")
        if args.real_aug:
            ra = np.load(args.real_aug)
            xa, ya = ra["x"].astype(np.float64), np.clip(ra["y"], EV_MIN, EV_MAX)
            ga = np.array([os.path.dirname(str(p)) for p in ra["path"]])
            print(f"exposure-shifted copies: {len(ya)}")
        else:
            xa, ya, ga = np.zeros((0, x.shape[1])), np.zeros(0), np.zeros(0, str)
        if args.real_folds > 1:
            folders = sorted(set(gr))
            rng = np.random.default_rng(0)
            rng.shuffle(folders)
            fold_of = {f: k % args.real_folds for k, f in enumerate(folders)}
            fk = np.array([fold_of[g] for g in gr])
            fa = np.array([fold_of.get(g, -1) for g in ga], int)
            cv = np.zeros(len(yr))
            for k in range(args.real_folds):
                tr_m = fk != k
                ta = fa != k
                xx = np.concatenate([x, xr[tr_m], xa[ta]])
                yy = np.concatenate([y, yr[tr_m], ya[ta]])
                ww = np.concatenate([w, np.full(tr_m.sum(), args.real_weight), np.full(ta.sum(), args.real_weight)])
                net, mean, std = fit(xx, yy - baseline(xx), ww, hidden, args.epochs, args.wd, args.dropout)
                cv[~tr_m] = apply(net, mean, std, xr[~tr_m])
                print(f"  fold {k}: held-out MAE {np.abs(cv[~tr_m] - yr[~tr_m]).mean():.3f}", flush=True)
            e = cv - yr
            print(f"REAL CV  MAE {np.abs(e).mean():.3f}  bias {e.mean():+.3f}  |e|>1 {np.mean(np.abs(e) > 1)*100:.1f}%")
            np.save(os.path.splitext(args.out)[0] + "_realcv.npy", cv)
        eo = oldr - yr
        print(f"REAL OLD MAE {np.abs(eo).mean():.3f}  bias {eo.mean():+.3f}  |e|>1 {np.mean(np.abs(eo) > 1)*100:.1f}%")
        x = np.concatenate([x, xr, xa])
        y = np.concatenate([y, yr, ya])
        w = np.concatenate([w, np.full(len(yr) + len(ya), args.real_weight)])

    def log(ep, net, mean, std):
        print(ep, f"val MAE {np.abs(apply(net, mean, std, xv) - yv).mean():.3f}", flush=True)
    net, mean, std = fit(x, y - baseline(x), w, hidden, args.epochs, args.wd, args.dropout, log=log)
    pv = apply(net, mean, std, xv)
    kinds = [str(k) for k in va["kinds"]]
    new_rows = report("NEW", pv, yv, va["meta"], kinds)
    old_rows = report("OLD", va["old"], yv, va["meta"], kinds)
    print(f"{'scene':26s} {'newMAE':>7s} {'newBias':>8s} {'oldMAE':>7s} {'oldBias':>8s} {'n':>5s}")
    for a, b in zip(new_rows, old_rows):
        print(f"{a[0]:26s} {a[1]:7.3f} {a[2]:+8.3f} {b[1]:7.3f} {b[2]:+8.3f} {a[3]:5d}")
    np.save(os.path.splitext(args.out)[0] + "_valpred.npy", pv)

    # ---- export: fold normalisation into layer 0 --------------------------
    linears = [m for m in net if isinstance(m, nn.Linear)]
    with open(args.out, "wb") as f:
        f.write(b"SAE2")  # SAE2 = residual on MIDDLE_GREY_LOG2 - features[GEO_INDEX]
        f.write(struct.pack("<ii", N_FEATURES, len(linears)))
        for li, lin in enumerate(linears):
            w = lin.weight.detach().numpy().astype(np.float64)
            bias = lin.bias.detach().numpy().astype(np.float64)
            if li == 0:
                bias = bias - (w * (mean / std)[None, :]).sum(1)
                w = w / std[None, :]
            f.write(struct.pack("<ii", *w.shape))
            f.write(w.astype("<f4").tobytes())
            f.write(bias.astype("<f4").tobytes())
    print("wrote", args.out, sum(p.numel() for p in net.parameters()), "params")


if __name__ == "__main__":
    main()
