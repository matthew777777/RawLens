# Multi-frame RAW reconstruction

RawLens offers two distinct approaches to reconstructing full RGB images directly from Bayer RAW bursts. Both support native-resolution (1×) and 2× linear-resolution output, subject to device memory and capture settings.

| | MFSR | LK-R (LK-R Lite) |
|---|---|---|
| Reconstruction | Adaptive spatial kernel fusion | Iterative sensor-model fitting |
| Motion | Regularized continuous flow and soft rejection | Affine and local subpixel refinement |
| GPU | Vulkan | Vulkan |

## MFSR

Based on Wronski et al. (2019), with a Jamy-L-derived steerable-kernel implementation. The Android merge uses noise-adaptive Wronski kernels, continuous motion estimation, smooth robustness sampling and soft motion rejection. Colour-difference reconstruction helps suppress Bayer zipper artifacts; optional two-band reconstruction and native-resolution retexturing provide additional detail controls. The desktop CLI exposes additional experimental reconstruction variants; KernelNet has been removed.

[Android implementation](../app/src/main/java/com/matthew/rawlens/MfsrMerge.kt) · [Desktop MFSR CLI](../tools/merge/sr-pipeline/README.md)

## LK-R (LK-R Lite)

Inspired by Lucas–Kanade Reloaded (Lecouat, Ponce and Mairal, ICCV 2021). RawLens uses its own standalone, mobile-oriented Vulkan solver rather than the earlier full LK-R engine. It fits an RGB image to the RAW measurements using a sensor forward model, affine and local motion refinement, and robust iterative reconstruction. The 2× path supports phase-correlation initialization. Independent zoom controls allow centre-crop reconstruction at 2× while retaining sensor-sized output.

Denoising is separate from the core reconstruction: colour DCT, optional shadow-luma DCT and learned denoising with NPU support are available, as is a no-denoising mode.

[Interactive research comparisons](https://matthew777777.github.io/RawLens/) · [LK-R Lite implementation and CLI](../tools/merge/lkr-lite/README.md) · [Android integration](../app/src/main/java/com/matthew/rawlens/LkrMerge.kt) · [Original research](https://bruno-31.github.io/lkburst2/index.html)
