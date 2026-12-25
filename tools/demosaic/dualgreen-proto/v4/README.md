# DualGreen v4 (shipped in vf_dualgreen.comp + vf_mhcyuv.comp)

The experiments behind the version of DualGreen that the app uses, including its guard against false colours.

Research scripts, kept as they were used (they expect the author's test photos).

- Green: `gH(..., **KH['y1'])` in `ge2.py`. Colour: `wgeo` (`gm.py`) / `fcol` (`fin.py`).
- False-colour guard: `guardN(..., **GN['k3'])` in `gn.py`: each site's log colour
  ratio is held between the 3rd lowest and 3rd highest of its 3x3 same-colour cells.
- Downscale: `dsq.py` (2:1), `ds3.py` (3:2) score the real shader; `dsp*.py` pick the footprint.
  2:1 takes use five sites, 3:2 takes four; each rejects one odd site.
- Quad Bayer simulation: `qb.py`, `qe.py`. Five-way crops: `crops_five_way.py`.

| | clean photo zipper % | panel false colour | tree specks % |
|---|---|---|---|
| RCD | 4.49 | .0124 | 2.49 |
| v3 | ~5.1 | .0163 | 0.00 (greys and tints foliage) |
| v4 | 4.68 | .0139 | 1.50 |
| v4 + guard | 4.53 | .0129 | 0.05 |

Shader checks: `tools/gpu/shader-analysis/parity/mhcyuv_parity.cpp`
(`A.spv B.spv full greenA.spv greenB.spv dg allpathB`): take pipelines against the general one.
