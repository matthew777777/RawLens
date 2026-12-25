# How burst merging works

A phone sensor is small, so each photo has noise. It also sees only one colour at each pixel, red, green or blue, and has to guess the other two. A burst helps with both problems. Between two frames your hand moves a tiny bit, so the same spot of the scene lands on different pixels. Put the frames together and you have more light and fewer guesses.

RawLens has two methods that use this to build a full-colour picture directly from the raw frames. Both can also make a picture with twice the width and height.

| | MFSR v2 | LK-R v2 |
|---|---|---|
| The idea | Collect samples from all frames and blend them, guided by the edges in the picture | Guess the picture, work out what the sensor would have seen, correct the guess, repeat |
| Speed | Faster | Slower |
| Best for | Fine detail in most scenes | Bright lamps, 50 MP and Quad Bayer sensors |

The third method, HDR+, works differently. It lines up the frames and averages them where they agree. That lowers noise but adds no new detail, and it is the quickest.

## MFSR v2

MFSR stands for multi-frame super-resolution. It follows the work of Wronski and others (2019), later described step by step in the journal IPOL (2023).

1. It finds how each small part of the picture moved from frame to frame, to a fraction of a pixel.
2. It looks at the scene around each output pixel. Along an edge it blends in the direction of the edge; in flat areas it blends more widely, to remove noise.
3. Where a frame doesn't fit, because someone walked through, it counts less or not at all.

Very fine patterns, such as a fence far away, can fool any method like this and turn into a false checkerboard. In **Auto**, a small neural network spots such places and uses a safer merge there. **RGB** keeps the detailed merge everywhere. **CFA RAW** saves an ordinary raw file at sensor size instead.

If the phone has too little memory or a 32-bit system, LK-R v2 takes over.

Code: [app](../app/src/main/java/com/matthew/rawlens/merge/mfsr/Mfsrv2Merge.kt) · [engine and command line](../tools/merge/mfsrv2/README.md) · [the earlier MFSR, now desktop only](../tools/merge/sr-pipeline/README.md)

## LK-R v2

LK-R v2 is based on "Lucas-Kanade Reloaded" by Lecouat, Ponce and Mairal (2021). In the settings you will also see its full name, LK-R Lite v2.

1. A small neural network turns one frame into a first picture.
2. The method calculates what every raw frame would look like if that picture were right, and compares it with the real frames.
3. It corrects the picture and the measured movement, and repeats this several times.
4. Parts that moved don't match the picture and are left out. How strict it is depends on the noise measured in your burst, so real detail isn't mistaken for movement.

Zoom and size are separate: you can fill a normal-size photo with the middle of the scene, built at double resolution.

[Compare results in your browser](https://matthew777777.github.io/RawLens/) · Code: [app](../app/src/main/java/com/matthew/rawlens/merge/lkr/LkrMerge.kt) · [solver and command line](../tools/merge/lkr-v2/README.md) · [alignment and tiling](../tools/merge/lkr-lite/README.md) · [original research](https://bruno-31.github.io/lkburst2/index.html)
