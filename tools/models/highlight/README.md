# Highlight recovery network

This small network helps RawLens repair blown highlights: skies, clouds, lamps, white walls in the sun.

## How it works

1. The photo is looked at in small, as at most 256 × 256 blocks.
2. For the clipped pixels of each block two answers are made and averaged:
   - the **network** (152,092 weights) chooses which nearby colours to trust;
   - a **plain rule** takes the mean colour of the bright neighbours.
3. Every clipped channel is then rebuilt from the channels of the same pixel that did not clip. The network never paints pixels, so
   all detail is measured detail. Where all three channels clipped there is no detail left; that area gets a calm colour and level.

The app code is `app/src/main/cpp/highlight` (all merges and the CPU path) and `app/src/main/assets/shaders/raw/highlight_net.glsl`
(normal photos). The weights are `app/src/main/assets/models/highlight/hlnet.bin`. Without them the app uses the older methods.
The viewfinder shows a cheap version without the network (`vfHl` in `VfGpuImport.kt`).

## Results

Raw photos were brightened until they clipped, then repaired and compared with the original. 16 raws that were never used for training
or tuning, 31 cases, mean error in stops (lower is better):

| Method | +0.5 stop: level / colour | +1.5 stops: level / colour |
|---|---|---|
| Inpaint opposed | 0.021 / 0.020 | 0.161 / 0.113 |
| LK-R's own method | 0.026 / 0.024 | 0.136 / 0.098 |
| Network + rule | **0.019 / 0.017** | **0.082 / 0.066** |

At +0.5 stop the methods are nearly equal, and inpaint opposed has a slightly lower per-pixel error (0.040 against 0.046).

The table was measured before four changes to large blown areas (all in `recover` in `net.py`): the extra level starts at zero beside
surviving pixels, which removed grey dots in noisy skies; the neighbours' colour fades out slowly, which removed grey patches in coloured
skies; the plain rule trusts the brightest neighbours most, which removed a beige glow beside rocks; and the light goes on growing inside
the blown area as it did just outside, which removed a ring around it. The errors stayed about the same.
The scores do not show such faults well, so always look at skies at full size too.

Known limits: a cloud that is blown in all three colours becomes a smooth bright area, because the sensor recorded no detail there. There can be
a trace of warm tint next to bright rocks.

## Files

- `net.py`: network, plain rule and pixel rule. `recover` is what the app does.
- `train.py NAME MINUTES [START]`: training. Paths at the top point to a local photo folder.
- `bench.py`, `methods.py`: the test above and the older methods. The raw photos are not in the repository.
- `export.py NAME.pt hlnet.bin`: writes the app file.

## Training data

- 6,970 photos of Open Images (CC BY 2.0), listed in `data-manifest.txt`, turned back into linear sensor values with random clipping.
- 15 raw photos: 9 of the project owner and 6 of the HDR+ burst photography dataset (Hasinoff et al., CC BY-SA 4.0,
  https://hdrplusdata.org).
