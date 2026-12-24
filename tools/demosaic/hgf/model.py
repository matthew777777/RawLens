# SPDX-License-Identifier: Apache-2.0
"""HGF: homogeneous gated filters.

y -> sqrt(y) -> bias-free conv/ReLU network on packed 2x2 Bayer cells -> 8 missing values -> square.
Without additive constants the network N is positively homogeneous, N(a*y) = a*N(y), so for a fixed activation
pattern every output is a linear filter of the mosaic, and the whole map commutes with exposure. The four
measured values per cell are copied, never estimated.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# order inside a 2x2 cell: (0,0) (0,1) (1,0) (1,1); measured channel is R G G B
MISSING = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 2), (3, 0), (3, 1)]
MEASURED = [(0, 0), (1, 1), (2, 1), (3, 2)]


class Lin(nn.Module):
    """Linear (grouped) convolution. expand > 0 trains it as conv -> wide 1x1; the pair is one convolution at inference."""
    def __init__(self, i, o, k, groups=1, expand=0):
        super().__init__()
        self.g = groups
        if expand:
            self.a = nn.Conv2d(i, expand * max(i, o), k, padding=k // 2, groups=groups, bias=False)
            self.b = nn.Conv2d(expand * max(i, o), o, 1, groups=groups, bias=False)
        else:
            self.c = nn.Conv2d(i, o, k, padding=k // 2, groups=groups, bias=False)

    @property
    def weight(self):
        if hasattr(self, "c"): return self.c.weight
        g = self.g; a, b = self.a.weight, self.b.weight
        a = a.view(g, -1, *a.shape[1:]); b = b.view(g, b.shape[0] // g, -1)
        return torch.einsum("gom,gmikl->goikl", b, a).flatten(0, 1)

    def forward(self, x):
        w = self.weight
        return F.conv2d(x, w, padding=w.shape[-1] // 2, groups=self.g)


class Gate(nn.Module):
    """x>0 ? x : s*x with learned s per channel. Positively homogeneous like ReLU, but keeps both signs."""
    def __init__(self, w, learned):
        super().__init__()
        self.s = nn.Parameter(torch.full((w,), .2)) if learned else None

    def forward(self, x):
        return F.relu(x) if self.s is None else F.prelu(x, self.s)


class Block(nn.Module):
    """One GPU pass. full: 3x3 conv. g4: 3x3 conv inside groups of four channels, then a 1x1 mix. dw: depthwise 5x5, then 1x1."""
    def __init__(self, w, kind, expand, prelu):
        super().__init__()
        c = lambda k, g: Lin(w, w, k, g, expand)
        self.f = {"full": lambda: nn.Sequential(c(3, 1)), "g4": lambda: nn.Sequential(c(3, w // 4), c(1, 1)),
                  "dw": lambda: nn.Sequential(c(5, w), c(1, 1))}[kind]()
        self.gate = Gate(w, prelu)

    def forward(self, x):
        return self.gate(x + self.f(x))


class HGF(nn.Module):
    def __init__(self, width=16, depth=4, kind="full", expand=0, prelu=False):
        super().__init__()
        self.head = Lin(4, width, 3, 1, expand)
        self.gate = Gate(width, prelu)
        self.body = nn.Sequential(*(Block(width, kind, expand, prelu) for _ in range(depth)))
        self.tail = Lin(width, 8, 1)
        self.skip = Lin(4, 8, 3)  # one global linear demosaic
        self.cfg = dict(width=width, depth=depth, kind=kind, expand=expand, prelu=prelu)
        nn.init.zeros_(self.tail.c.weight)
        with torch.no_grad():  # start from same-colour cell means
            self.skip.c.weight.zero_()
            for i, (_, ch) in enumerate(MISSING):
                src = [j for j, (_, m) in enumerate(MEASURED) if m == ch]
                for j in src:
                    self.skip.c.weight[i, j, 1, 1] = 1 / len(src)

    def forward(self, p):  # p: N4hw packed sqrt mosaic -> N8hw
        return self.skip(p) + self.tail(self.body(self.gate(self.head(p))))

    def macs_per_pixel(self):
        return sum(m.weight.numel() for m in self.modules() if isinstance(m, Lin)) / 4

    def collapse(self):
        """Same function with every expanded pair folded into one convolution."""
        n = HGF(**{**self.cfg, "expand": 0}).to(self.tail.weight.device, self.tail.weight.dtype)
        with torch.no_grad():
            for a, b in zip([m for m in n.modules() if isinstance(m, Lin)], [m for m in self.modules() if isinstance(m, Lin)]):
                a.c.weight.copy_(b.weight)
            for a, b in zip([m for m in n.modules() if isinstance(m, Gate)], [m for m in self.modules() if isinstance(m, Gate)]):
                if a.s is not None: a.s.copy_(b.s)
        return n


def load_net(path, device="cpu"):
    z = torch.load(path, map_location=device); sd = z["net"]
    if "head.weight" in sd:  # first-generation files
        sd = {k.replace(".weight", ".c.weight"): v for k, v in sd.items()}
    n = HGF(**z["cfg"]).to(device); n.load_state_dict(sd); return n.collapse().eval()


def ssqrt(x):
    return torch.sign(x) * torch.sqrt(torch.abs(x) + 1e-12)


def pack(c):  # NHW -> N4hw
    return torch.stack([c[:, 0::2, 0::2], c[:, 0::2, 1::2], c[:, 1::2, 0::2], c[:, 1::2, 1::2]], 1)


def cells(rgb):  # N3HW -> N,4 positions,3 channels,h,w
    return torch.stack([rgb[:, :, 0::2, 0::2], rgb[:, :, 0::2, 1::2], rgb[:, :, 1::2, 0::2], rgb[:, :, 1::2, 1::2]], 1)


def demosaic(net, cfa, pad=32):
    """cfa: HW float tensor, RGGB, linear. Returns HW3 linear. Reflecting by an even pad keeps the CFA phase
    only with numpy-style 'reflect' on even sizes, so cells are mirrored sample-exactly here."""
    c = F.pad(cfa[None, None], (pad,) * 4, mode="reflect")[0]
    o = net(ssqrt(pack(c)))[0]
    q = pad // 2
    o = o[:, q:-q, q:-q] if q else o
    o = torch.clamp(o, min=0) ** 2
    h, w = cfa.shape
    out = torch.empty(h, w, 3, device=cfa.device, dtype=cfa.dtype)
    off = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for p, ch in MEASURED:
        a, b = off[p]; out[a::2, b::2, ch] = cfa[a::2, b::2]
    for i, (p, ch) in enumerate(MISSING):
        a, b = off[p]; out[a::2, b::2, ch] = o[i]
    return out
