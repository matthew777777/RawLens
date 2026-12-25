# burst-ref

A small reference in plain NumPy for burst reconstruction. It makes artificial raw bursts and calculates the losses described in the papers DBSR, BIPNet, FBAnet, KBNet, QMambaBSR and BurstMamba. The Kotlin tests and the Python experiments use it so that both work from the same numbers.

It doesn't train anything and contains no weights from those papers. Every formula in the code names the paper section it comes from.

| File | What it does |
|---|---|
| `synth.py` | Turns an ordinary picture into a raw burst: undoes the processing, shifts the frames, lowers the resolution, adds noise and the Bayer pattern |
| `losses.py` | Aligned L1 (DBSR, section 5.2), CoBi-lite and gradient-weighted L1 (FBAnet) |
| `loaders.py` | Reads the folder layouts of BurstSR, SyntheticBurst and RealBSR |

The same seed always gives the same result: every random step takes its seed as an argument.

Check that it works:

```bash
python3 synth.py && python3 losses.py && python3 loaders.py
```

Licence: GPL-3.0-or-later.
