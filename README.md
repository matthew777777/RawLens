# LK-R Lite research website

This branch is reserved for the static RawLens project page. It does not contain or change Android application code.

## Publish
In the repository's **Settings → Pages**, choose **Deploy from a branch**, select **gh-pages**, folder **/ (root)**, and save. Expected URL: https://matthew777777.github.io/RawLens/ (once Pages deploys successfully). If an existing Pages configuration serves another site, preserve it and decide where to host this page before switching.

## Add real results
1. Upload full-resolution PNGs into `samples/<scene-id>/`. Use the same field of view, orientation, crop, exposure rendering and comparable finishing.
2. Add a scene object to `window.LKRL_SAMPLES` in `samples.js`. The commented example shows the schema. Each scene needs at least two methods; set `defaultRight` to the zero-based index of the preferred right method.
3. Include the real device, lens, burst size, scale and processing settings when known. Do not invent missing metadata. If the baseline uses fewer pixels, keep that fact visible; avoid pre-upsampling solely for the viewer.
4. Commit to gh-pages. The original PNG links allow inspection outside the viewer.

Open index.html locally to preview; the local file comparison never uploads images. No external scripts or frameworks are required. The viewers use full PNGs in browser memory, not a tiled Deep Zoom pyramid; very large images may require a smaller preview or future tiled support.

The benchmark table is historical, sourced from tools/lkr-lite/README.md on the app branch. Update only with measured, documented results. Original research: Lecouat, Ponce and Mairal, ICCV 2021, https://arxiv.org/abs/2104.06191.
