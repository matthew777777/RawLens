# Multi-frame RAW reconstruction

RawLens offers two distinct approaches to reconstructing full RGB images directly from Bayer RAW bursts. Both support native-resolution (1×) and 2× linear-resolution output, subject to device memory and capture settings.

| | MFSR v2 | LK-R Lite v2 |
|---|---|---|
| Reconstruction | Adaptive spatial kernel fusion | Iterative sensor-model fitting |
| Motion | Tile search, sub-pixel refinement, tracking through the burst, soft rejection | Affine and local subpixel refinement |
| GPU | Vulkan | Vulkan |

## MFSR v2

Based on Wronski et al. (2019) and its IPOL description (2023), written from the papers for mobile GPUs. Motion is measured per tile and followed through the whole burst, kernels follow the local structure and the noise measured in the burst, and frames that disagree are left out softly. In **Auto** output a small network swaps in a safer merge where a fine pattern would show a checker or zipper; **RGB** keeps the detailed merge everywhere; **CFA RAW** saves a clean Bayer RAW at sensor size. Bursts it cannot merge (32-bit phones, too little memory) go to LK-R Lite v2.

It replaced the earlier MFSR in the app on 2026-12-23. That engine remains as a desktop tool.

[MFSR v2 and its command line](../tools/merge/mfsrv2/README.md) · [Android integration](../app/src/main/java/com/matthew/rawlens/merge/mfsr/Mfsrv2Merge.kt) · [Earlier desktop MFSR CLI](../tools/merge/sr-pipeline/README.md)

## LK-R Lite v2

Inspired by Lucas–Kanade Reloaded (Lecouat, Ponce and Mairal, ICCV 2021). RawLens uses its own standalone, mobile-oriented Vulkan solver rather than the earlier full LK-R engine. It fits an RGB image to the RAW measurements using a sensor forward model, affine and local motion refinement, and robust iterative reconstruction. Independent zoom controls allow centre-crop reconstruction at 2× while retaining sensor-sized output.

A small learned demosaic gives the start image; no other network is used. Every frame is then tested against the current solve and the reference frame, with limits taken from the noise measured in the burst, so moving things are left out while still detail stays. Noise removal works per detail size with the same measured noise. The settings page's **LK-R Lite v2 Lab** and the CLI's `--tune` share one table of strengths.

[Interactive research comparisons](https://matthew777777.github.io/RawLens/) · [LK-R Lite v2 solver and CLI](../tools/merge/lkr-v2/README.md) · [front end shared with LK-R Lite](../tools/merge/lkr-lite/README.md) · [Android integration](../app/src/main/java/com/matthew/rawlens/merge/lkr/LkrMerge.kt) · [Original research](https://bruno-31.github.io/lkburst2/index.html)
