# SPDX-License-Identifier: Apache-2.0
"""Deepen an HGF-U checkpoint (expanded training form) with the same function: new blocks are inserted spread over
the body, each an exact identity at the start (last 1x1 factor zero, gate slope 1), so training begins at the old
quality.  deepen_u.py IN.pt OUT.pt DEPTH"""
import sys
import torch
from unified import HGFU

src, out, D2 = sys.argv[1], sys.argv[2], int(sys.argv[3])
z = torch.load(src, map_location="cpu"); cfg = z["cfg"]; D1 = cfg["depth"]
assert cfg["expand"] and D2 > D1
torch.manual_seed(0); new = HGFU(**{**cfg, "depth": D2}).state_dict(); old = z["net"]
# new block positions: spread evenly, old blocks keep their order
ins = {round((i + 1) * D2 / (D2 - D1 + 1)) - 1 for i in range(D2 - D1)}
assert len(ins) == D2 - D1, ins
src_of = {}; j = 0
for i in range(D2):
    if i not in ins: src_of[i] = j; j += 1
for k in new:
    if not k.startswith("body."):
        new[k] = old[k].clone(); continue
    _, i, rest = k.split(".", 2); i = int(i)
    if i in src_of:
        new[k] = old[f"body.{src_of[i]}.{rest}"].clone()
    elif rest == "gate.s":
        new[k].fill_(1.)
    elif rest.startswith("f.1.b"):  # last factor of the block's 1x1 mix: zero -> f(x) = 0, gate(x + 0) = x
        new[k].zero_()
torch.save(dict(net=new, cfg={**cfg, "depth": D2}, step=0), out)
print("new blocks at", sorted(ins))
