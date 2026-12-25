# scene-ae: learned scene-referred auto exposure

Trains the network that decides how bright a finished photo should be. It learns
from computer-made scenes with realistic light levels. In the app it is called
`SceneExposureModel`. [The design](../../../docs/refactor/scene-ae-v2.md) explains
how it was made and checked.

Python: `mfsr-refs/venv` (numpy, torch, tifffile, rawpy). Run everything
with `nice -n 15` and 4 workers so the Mac stays usable.

```sh
P=../../../mfsr-refs/venv/bin/python; S=/tmp/sae   # any scratch dir
nice -n 15 $P -I gen.py $S/val.npz 5000 7 --workers 4 --h 192 --w 256
nice -n 15 $P -I gen.py $S/train.npz 30000 1 --workers 4 --h 192 --w 256
# + extra batches of the hard types (append with numpy, see docs):
#   --kinds sun_glare,indoor_lamp (7000)   --kinds plain_surface (4000)
nice -n 15 $P -I train.py $S/train.npz $S/val.npz $S/sae.bin        # prints NEW vs OLD per scene type
$P -I export_kotlin.py $S/sae.bin ../../../app/src/main/java/com/matthew/rawlens/exposure/SceneExposureWeights.kt
# real DNG test set + Kotlin parity fixture (the fixture must be rebuilt after every retrain)
nice -n 15 $P -I make_dngs.py $S/dng 60 5 --weights $S/sae.bin \
    --parity ../../../app/src/test/resources/scene-ae/parity.bin
nice -n 15 $P -I eval_real.py $S/sae.bin $S/real.png /path/to/*.dng   # new vs old on real captures + contact sheet
```

| file | role |
|---|---|
| `scenes.py` | 23 scene types (append new types at the end; indices are stored in datasets) in grey-card units with an absolute key EV100 |
| `camera.py` | phone capture simulation (AE, program, noise, merges, HDR) + `oracle_ev` |
| `features.py` | meter features; **must match `SceneExposureModel.features`** |
| `old_meter.py` | replica of the removed 2.4.67 meter, kept for A/B |
| `gen.py` / `train.py` | dataset and MLP training (Huber; normalisation folded into layer 0) |
| `model_np.py` | NumPy twin of the Kotlin MLP (SAE2 = residual on geo-mean→middle grey) |
| `make_dngs.py` | DNG test scenes + `labels.csv` + the parity fixture |
| `eval_real.py` | new vs old meter on real DNGs (no labels; prints both) |

If you change a feature, change `features.py`, `SceneExposureModel.kt` and
`N_FEATURES` together, then regenerate, retrain, re-export and rebuild the
fixture. `SceneExposureTest.featuresMatchPython` catches any drift.
