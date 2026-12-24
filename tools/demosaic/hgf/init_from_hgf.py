# SPDX-License-Identifier: Apache-2.0
"""HGF checkpoint -> HGF-U checkpoint that computes the same Bayer demosaic on the canonical RGGB phase.
Head and skip inputs move to the masked channels of their colour; the body is copied; the missing-value rows of
tail and skip are copied, minus the prior (a fixed 3x3-cell box mean on canonical Bayer), measured rows are zero
(copy), and the noise channel starts with zero weights.  init_from_hgf.py HGF.pt OUT.pt"""
import sys
import torch
from model import HGF, MISSING, MEASURED
from unified import HGFU

src, out = sys.argv[1:]
z = torch.load(src, map_location="cpu"); h = HGF(**z["cfg"]); h.load_state_dict(z["net"])
u = HGFU(**z["cfg"]); sd = u.state_dict()
for k, v in h.state_dict().items():
    if k.startswith(("body.", "gate.")): sd[k] = v.clone()
COL = [c for _, c in MEASURED]  # colour of cell position p on canonical RGGB
with torch.no_grad():
    hw = h.head.weight  # W,4,3,3 (expanded form: rebuild as a plain conv in the expanded pair)
    if "head.a.weight" in sd:  # expanded: a (E*W,4,3,3) -> (E*W,13,3,3); b unchanged
        a = z["net"]["head.a.weight"]; na = torch.zeros(a.shape[0], 13, 3, 3)
        for p in range(4): na[:, COL[p] * 4 + p] = a[:, p]
        sd["head.a.weight"] = na; sd["head.b.weight"] = z["net"]["head.b.weight"].clone()
    else:
        nh = torch.zeros(hw.shape[0], 13, 3, 3)
        for p in range(4): nh[:, COL[p] * 4 + p] = hw[:, p]
        sd["head.c.weight"] = nh
    tw = h.tail.weight; sw = h.skip.weight  # 8,W,1,1 / 8,4,3,3
    nt = torch.zeros(12, tw.shape[1], 1, 1); ns = torch.zeros(12, 13, 3, 3)
    for i, (p, c) in enumerate(MISSING):
        nt[c * 4 + p] = tw[i]
        for q in range(4): ns[c * 4 + p, COL[q] * 4 + q] = sw[i, q]
        same = [q for q in range(4) if COL[q] == c]  # prior = mean of the 9*len(same) same-colour samples of the 3x3 cells
        for q in same: ns[c * 4 + p, c * 4 + q] -= 1 / (9 * len(same))
    sd["tail.c.weight"] = nt; sd["skip.c.weight"] = ns
u.load_state_dict(sd)
torch.save(dict(net=u.state_dict(), cfg=u.cfg, step=0, init=src), out); print("saved", out)
