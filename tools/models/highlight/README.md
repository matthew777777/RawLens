# Highlight recovery network

This small network helps RawLens repair blown highlights: skies, clouds, lamps, white walls in the sun.

## How it works

1. The photo is looked at in small, as at most 256 × 256 blocks.
2. A **plain rule** takes the mean colour of the bright neighbours, and notes how much those neighbours disagree.
3. The **network** (153,174 weights) sees the blocks and the plain rule's answer. For every block it votes on the colour: nearby colours
   at six distances, the whole photo, white, or the plain rule.
4. The colours are smoothed between blocks whose clipped pixels hold the same values. This removes spots of another colour in skies.
5. Every clipped channel is then rebuilt from the channels of the same pixel that did not clip. The network never paints pixels, so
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
| Network, first version | **0.019 / 0.017** | **0.082 / 0.066** |

At +0.5 stop the methods are nearly equal, and inpaint opposed has a slightly lower per-pixel error (0.040 against 0.046).

The network of today was trained again with more white things beside strong colours, more sunsets and more large areas of one colour,
because the first version tinted white cloth and paper pink. Same 16 raws, +1.5 stops, mean over the photos:

| | First version | Today |
|---|---|---|
| Colour error | 0.074 | **0.056** |
| Error per pixel | 0.252 | **0.224** |
| Visible patches | 0.115 | 0.115 |

Colour is better on 13 of the 16 raws and slightly worse on 3. On 100 photos that were kept out of the training, the share of white areas
with a visible tint fell from 4.6 % to 0.6 %. The scores do not show patches and rings well, so always look at skies at full size too.

Known limits: a yellow surface where both red and green are blown can turn peach, because nothing in the photo tells yellow from white there. A cloud that is blown in all three colours becomes a smooth bright area, because the sensor recorded no detail there. There can be
a trace of warm tint next to bright rocks.

## Files

- `net.py`: network, plain rule and pixel rule. `recover` is what the app does.
- `train.py NAME MINUTES [START]`: training. Paths at the top point to a local photo folder.
- `bench.py`, `methods.py`: the test above and the older methods. The raw photos are not in the repository.
- `export.py A.pt [B.pt] hlnet.bin`: writes the app file. The app's weights are the average of the last two training runs, the second
  one started from the first: the average did better than either on skies and white things together.

## Training data

- 9,817 photos of Open Images (CC BY 2.0), listed in `data-manifest.txt`, turned back into linear sensor values with random clipping.
- 15 raw photos: 9 of the project owner and 6 of the HDR+ burst photography dataset (Hasinoff et al., CC BY-SA 4.0,
  https://hdrplusdata.org).
