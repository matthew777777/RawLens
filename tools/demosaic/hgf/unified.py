# SPDX-License-Identifier: Apache-2.0
"""HGF-U: one small network for Bayer, Quad (2x2 blocks) and Nona (3x3 blocks) mosaics, with joint denoising.

Clean-room take on the idea of Tedla et al., "Examining Joint Demosaicing and Denoising for Single-, Quad-, and
Nona-Bayer Patterns" (ICCP 2025): one set of weights for every pattern, with the colour layout given as an input. No
code or weights from that work are used (they are CC BY-NC-SA). Size and the exposure-equivariant design come from
HGF (model.py).

Input per 2x2 cell: 12 channels (colour c, cell position p; channel c*4+p) holding sqrt(sample) where that colour was
measured and 0 elsewhere, so the layout reaches the network through which channels are present, multiplicatively.
A 13th channel is sqrt(noise std) of the cell. With no additive constants the map stays positively homogeneous:
scaling exposure (and the noise std with it) scales the output. Any layout whose period is even (2, 4, 6) and
any phase works; the cell grid needs no alignment with the colour blocks.

Output: all 12 values per cell (measured ones are denoised too), as
    out = M * x + (1 - M) * prior + net,
prior = per-colour mean of the measured samples in the 3x3-cell (6x6 px) window; net is zero at initialisation.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from model import Lin, Gate, Block, ssqrt

BASES = {"RGGB": (0, 1, 1, 2), "GRBG": (1, 0, 2, 1), "GBRG": (1, 2, 0, 1), "BGGR": (2, 1, 1, 0)}
KINDS = {"bayer": 1, "quad": 2, "nona": 3, "hexa": 4}


def cfa_index(h, w, block=1, order="RGGB", oy=0, ox=0):
    """HW int map, colour index 0/1/2 per pixel; colour blocks of block x block, offset (oy, ox) pixels."""
    b = np.array(BASES[order]).reshape(2, 2)
    y = ((np.arange(h) + oy) // block) % 2; x = ((np.arange(w) + ox) // block) % 2
    return b[y[:, None], x[None, :]]


def masks(idx):  # (N)HW int -> (N)3HW float
    idx = torch.as_tensor(idx)
    return torch.stack([(idx == c).float() for c in range(3)], -3)


def box3(t):  # 3x3-cell box sum
    return F.avg_pool2d(t, 3, 1, 1, count_include_pad=False) * 9


class HGFU(nn.Module):
    def __init__(self, width=24, depth=8, kind="g4", expand=0, prelu=False):
        super().__init__()
        self.head = Lin(13, width, 3, 1, expand)
        self.gate = Gate(width, prelu)
        self.body = nn.Sequential(*(Block(width, kind, expand, prelu) for _ in range(depth)))
        self.tail = Lin(width, 12, 1)
        self.skip = Lin(13, 12, 3)
        self.cfg = dict(width=width, depth=depth, kind=kind, expand=expand, prelu=prelu)
        nn.init.zeros_(self.tail.c.weight); nn.init.zeros_(self.skip.c.weight)

    @staticmethod
    def prior(x, m):
        """x, m: N12hw (sqrt samples, 0/1 masks). Per-colour mean of the measured samples in the 3x3-cell window."""
        n = x.shape[0]; h, w = x.shape[-2:]
        xs = box3(x.view(n * 3, 4, h, w).sum(1, keepdim=True)); ms = box3(m.view(n * 3, 4, h, w).sum(1, keepdim=True))
        return (xs / ms.clamp(min=1)).view(n, 3, 1, h, w).expand(n, 3, 4, h, w).reshape(n, 12, h, w)

    def forward(self, x, m, s):
        """x: N12hw sqrt samples (0 where not measured), m: N12hw masks, s: N1hw sqrt(noise std) -> N12hw sqrt values."""
        z = torch.cat([x * m, s], 1)
        base = m * x + (1 - m) * self.prior(x * m, m)
        return base + self.skip(z) + self.tail(self.body(self.gate(self.head(z))))

    def macs_per_pixel(self):
        return sum(mm.weight.numel() for mm in self.modules() if isinstance(mm, Lin)) / 4

    def collapse(self):
        n = HGFU(**{**self.cfg, "expand": 0}).to(self.tail.weight.device, self.tail.weight.dtype)
        with torch.no_grad():
            for a, b in zip([q for q in n.modules() if isinstance(q, Lin)], [q for q in self.modules() if isinstance(q, Lin)]):
                a.c.weight.copy_(b.weight)
            for a, b in zip([q for q in n.modules() if isinstance(q, Gate)], [q for q in self.modules() if isinstance(q, Gate)]):
                if a.s is not None: a.s.copy_(b.s)
        return n


def load_u(path, device="cpu"):
    z = torch.load(path, map_location=device)
    n = HGFU(**z["cfg"]).to(device); n.load_state_dict(z["net"]); return n.collapse().eval()


def cell_inputs(mos, M, a, b):
    """mos: N1HW linear mosaic (noisy), M: N3HW masks, a/b: N tensors (var = a*y + b).
    Returns x, m (N12hw) and s (N1hw) for the network."""
    x = F.pixel_unshuffle(ssqrt(mos) * M, 2); m = F.pixel_unshuffle(M, 2)
    mean = F.pixel_unshuffle(mos, 2).mean(1, keepdim=True).clamp(min=0)
    std = torch.sqrt(a.view(-1, 1, 1, 1) * mean + b.view(-1, 1, 1, 1))
    return x, m, torch.sqrt(std)


ORDER_SHIFT = {"RGGB": (0, 0), "GRBG": (0, 1), "GBRG": (1, 0), "BGGR": (1, 1)}


def canon_offset(blk, order="RGGB", oy=0, ox=0):
    """Pixel offset (oy', ox') with colour(y, x) = canonical RGGB block layout at (y + oy', x + ox')."""
    dy, dx = ORDER_SHIFT[order]; P = 2 * blk
    return (oy + dy * blk) % P, (ox + dx * blk) % P


def phase_clamp(i, n, P):
    """Index into [0, n) keeping i mod P (colour phase): out-of-range indices step by whole periods."""
    i = np.asarray(i)
    i = np.where(i < 0, i + P * ((-i + P - 1) // P), i)
    return np.where(i >= n, i - P * ((i - n + P) // P), i)


def demosaic_u(net, cfa, blk=1, order="RGGB", oy=0, ox=0, a=0., b=0., pad=32):
    """cfa: HW linear mosaic with colour layout (blk, order, oy, ox) as in cfa_index. Returns HW3 linear, all values
    estimated (measured ones denoised). The network always sees the canonical phase: canonical row Y = y + oy',
    processed from the even row E - pad, E = oy' & ~1 (cells stay aligned); borders repeat whole colour periods.
    Same layout of reads as gen_u.py."""
    dev = cfa.device; H, W = cfa.shape; P = 2 * blk; (cy, cx) = canon_offset(blk, order, oy, ox)
    ys = np.arange(-(cy & 1) - pad, H + 2 + pad - (cy & 1))[: (H + 2 * pad + 2) // 2 * 2]
    xs = np.arange(-(cx & 1) - pad, W + 2 + pad - (cx & 1))[: (W + 2 * pad + 2) // 2 * 2]
    c = cfa[torch.as_tensor(phase_clamp(ys, H, P), device=dev)][:, torch.as_tensor(phase_clamp(xs, W, P), device=dev)]
    M = masks(torch.as_tensor(cfa_index(len(ys), len(xs), blk, "RGGB", (ys[0] + cy) % P, (xs[0] + cx) % P), device=dev))[None]
    t = lambda v: torch.tensor([float(v)], device=dev)
    o = F.pixel_shuffle(net(*cell_inputs(c[None, None], M, t(a), t(b))), 2)[0]
    y0, x0 = -int(ys[0]), -int(xs[0])
    return (torch.clamp(o[:, y0:y0 + H, x0:x0 + W], min=0) ** 2).permute(1, 2, 0)
