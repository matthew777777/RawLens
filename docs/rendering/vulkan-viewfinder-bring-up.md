# Zero-copy Vulkan viewfinder: bring-up notes, 2026-09-20

> Repository context: [current source state](../CURRENT_STATE.md). This note records its original scope; it does not describe current app behavior.

The first viewfinder copied RAW rows on the CPU (3.0 FPS, 149.5 ms). These notes record how the
zero-copy GPU path was found on a Mali-G615 phone and what failed on the way.

## EGL import (verified on Xiaomi 25080RABDG / MT6878)

Zero-copy EGL import is **infeasible on this HAL** (hard evidence):

- `ImageReader` (4-arg, CPU usage) buffers: `eglCreateImageKHR`
  (`EGL_NATIVE_BUFFER_ANDROID`) fails with `EGL_BAD_ALLOC (0x3003)`.
  `eglGetNativeClientBufferANDROID` succeeds; strides are packed
  (`pixelStride=2 rowStride=8160 w=4080 h=3060`); ESSL 3.00 Bayer program
  compiles/links (`VF GPU program ready`).
- Adding `USAGE_GPU_SAMPLED_IMAGE` to the RAW reader (5-arg overload)
  **starves the reader completely**: session configures, zero RAW images
  delivered, ZSL + VF + RAW histogram all dead. Reverted; see comment at the
  `ImageReader.newInstance` call site in `RawCameraController`.

Landed instead (all green, stream healthy):

- `VfEglImport` + `app/src/main/cpp/viewfinder/vf_egl_jni.cpp` (lib `rawLensVfEgl`):
  minimal NDK bridge for the hidden EGL import entry points. Fails soft.
- `VfGpuImport` (pure, unit-tested by `VfGpuImportTest`): eligibility rules,
  quad-offset mapping, CPU/GPU fragment shaders composed from shared pieces
  (WYSIWYG parity by construction).
- `RawViewfinder`: `offer()` tries GPU first, falls back to CPU per frame
  (`VF CPU fallback: <reason>`), sticky after 3 consecutive import failures
  (`sticking to CPU copy for session`), re-probed each session. Debug overlay
  shows `GPU`/`CPU` path. No `Image` is ever retained (only a short-lived
  `HardwareBuffer` ref); ImageReader slot accounting untouched.
- Fallback behavior verified on-device: 3× `egl-import` probe → sticky CPU →
  live VF at CPU-bound FPS with `CPU` badge. The GPU path auto-enables on any
  HAL where the import succeeds — no code change needed.

Open decision for 30 Hz: with direct EGL import blocked, the remaining options are
(a) full-frame PBO/`glTexImage2D` upload + GPU downsample (upload-bound, not
zero-copy), (b) NEON-vectorized CPU sampler via JNI, or (c) accept ~3 FPS CPU.
Vulkan, below, settled it.

## Vulkan probe outcome (2026-09-20, same device) — ZERO-COPY VIABLE

`vf_vulkan_probe.cpp` (one-shot, first GPU frame per session) proves Vulkan
imports the exact HAL buffers EGL rejects:

- `buffer 4080x3060 layers=1 format=32 usage=131123 stride=4080`
  (format 32 = `HAL_PIXEL_FORMAT_RAW16`; usage = CPU_READ + MTK vendor bit,
  **no** `GPU_SAMPLED_IMAGE` — Vulkan does not need it, EGL does)
- `device Mali-G615 MC2 api=1.3.247`, `ext external-memory=1 ahb=1`
- `allocationSize=25067520 memoryTypeBits=0x2 vkFormat=74 ...`
  (`vkFormat=74` = `VK_FORMAT_R16_UINT`: driver maps RAW16 AHB directly,
  no `externalFormat` path needed)
- `IMPORT+BIND OK tiling=OPTIMAL` → `VF vulkan probe: OK:vkformat:OPTIMAL`

Reference flow (ncnn AHB doc, verified on Mali + the Vulkan spec): query
`VkAndroidHardwareBufferFormatPropertiesANDROID` via
`vkGetAndroidHardwareBufferPropertiesANDROID`, create the image with the
reported `VkFormat` (or `VK_FORMAT_UNDEFINED` + `VkExternalFormatANDROID`),
dedicated-allocate with `VkImportAndroidHardwareBufferInfoANDROID`, bind.
Cache allocator+pipeline by AHB pointer (reader cycles a small pool; per-frame
pipeline create costs ~24 ms). NDK note: the entry point is
`vkGetAndroidHardwareBufferPropertiesANDROID` (no `Memory` infix).

A memcpy-based design (no AHB import) does full-frame `memcpy` into a coherent mapped
`VkBuffer` + compute + swapchain present. Still a useful shape reference for
the compute/present side, but our import works where a memcpy fallback would be.

Implied architecture: Vulkan owns import + superpixel/tonemap compute;
present via Vulkan swapchain on the `SurfaceView`, or export via
`vkGetMemoryAndroidHardwareBufferANDROID` into an app-allocated AHB that GL
imports (proven: own-buffer EGL import works).

## Vulkan VF landed (2026-09-20) — TRUE 30 Hz ZERO-COPY

Result: **29.8–30.5 FPS / 5–6 ms** (from 3.0 FPS / 149.5 ms), `GPU` badge,
correct scene on 1× (4080×3060) and 0.7× (3264×2448), JPG toggle + lens
switch live, no recovery/uniform warnings, ZSL ring untouched.

Architecture (as built): Vulkan compute (import HAL RAW as **storage buffer**
→ `vf_superpixel.comp` → RGBA8 export AHB) + existing GL present (EGL-import
the export buffer → unchanged tonemap shader → SurfaceView). `vkQueueWaitIdle`
per frame for cross-API correctness (timeline-semaphore export = follow-up).

Critical lessons (each cost a debugging round, all verified on-device):

1. Image imports of HAL buffers sample SKEWED even when bind succeeds:
   driver reports `rowPitch=8192 (4096 px)` for a packed 4080-px buffer
   (allocationSize exactly fits 4096×3060×2; CPU plane says 8160). Both
   OPTIMAL and LINEAR tilings stripe. Fix: import input as
   `VK_BUFFER_USAGE_STORAGE_BUFFER` with explicit `(y*pitch+x)` addressing,
   pitch from the Image plane (the CPU path's ground truth).
2. Output chain proven by a gradient-grid shader swap before touching input.
3. Export AHB usage: `SAMPLED_IMAGE | DATA_BUFFER | COLOR_OUTPUT` imports as
   Vulkan STORAGE and re-imports to EGL cleanly.
4. Push-constant layout is triple-locked: `.comp` source comment,
   `static_assert(sizeof==72)` in C++, `VfVulkanTest` packing test.
5. SPIR-V is precompiled (`glslangValidator -V --target-env vulkan1.1`,
   Vulkan 1.1 for minSdk 30) and shipped in `assets/shaders/vf/` with the
   `.comp` source + regen command in its header. glslang 16.6.0 via Homebrew.

Files: `vf_vulkan_vf.cpp` (device/import/compute), `VfVulkan.kt` (bridge +
pure packing), `vf_superpixel.comp/.spv`, `RawViewfinder` tiers
(Vulkan → EGL-direct → CPU), `VfVulkanTest`. Fallback chain per frame with
per-tier session stickiness; overlay `GPU`/`CPU` badge is the status string.
