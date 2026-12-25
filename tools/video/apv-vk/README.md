# apv-vk: APV 422-10 encoder in Vulkan compute (Mac prototype)

APV is a video format made for editing. This is our encoder for it, which runs on the GPU. The app uses the same code, and this folder also lets you test it on a Mac.

Intra-only APV encoder ([RFC 9924](https://www.rfc-editor.org/rfc/rfc9924)),
profile 422-10, fixed QP. Written from the RFC; no FFmpeg or OpenAPV code.

| File | Role |
|---|---|
| `apv_ref.h/.cpp` | CPU reference: integer DCT, dead-zone quant, h(v) entropy coder, RFC 6.3 reconstruction, frame/tile/AU writer |
| `encode.comp` | The encoder in one pass: DCT, quantiser and entropy coding per (tile, component) job, straight into the job's output slot. `-DLEVELS_IN`: the coding half only (two-pass shape) |
| `dct_quant.comp` | First pass of the two-pass shape: DCT + quant, 4 threads per 8x8 block; column-major int16 levels + 64-bit nonzero mask |
| `apv_vk.cpp` | Host for Mac (KosmicKrisp or MoltenVK) and Android (NDK, run over adb); `APV_PASSES=1/2` forces the shape |
| `build_spv.sh`, `check.sh` | SPIR-V build; build + parity checks |
| `summarize.py` | Compact table from `tools/gpu/shader-analysis` reports |

Design: no serial chain. Every block's context (PrevDC, PrevDcDiff,
Prev1stAcLevel) is derived from neighbouring blocks, so bit counting and
writing are per-block parallel.

## Two shapes, chosen by GPU (2026-12-22)

Both write the same bytes. `apv_encoder.cpp` uses two passes on Arm Mali and
one pass everywhere else. Each job writes into its own slot (16 words per block,
grown on overflow); the host writes the headers and gathers the slots.

- One pass wins alone and on Adreno: no coefficients in RAM. Two passes were
  ~10 % slower on Adreno 840, and the Adreno 830 driver computes them wrong.
- Two passes win on Mali **while other GPU work runs**, which is every
  recording. Lapis (G615), 4K, GPU time one encode really costs beside the
  demosaic: old encoder 17 ms, one pass 23 ms, two passes 8-10 ms (noisy QP 20:
  31 / 36 / 21). Alone, one pass looks 20 % faster than the old one: never judge
  a Mali shader by a solo run.

Adreno 830 driver bug: the last value of a sum carried through a loop is lost
when read after the loop (all tiles came out empty). `encode.comp` writes
`jobs[j].x` inside the loop for this reason. The host rejects impossible sizes.

In the app, old encoder vs this one:

| Take | old | new |
|---|---|---|
| Lapis 4K30, 90 s | 18.4 fps | 24.2 fps (at QP +3..5 from the first pace control; ~21 fps at preset quality) |
| Lapis 1440p30, 4 x 12 s | 123 frames dropped | 44 dropped |
| S26 4K noise QP 20, GPU | 26.7 ms | 4.7 ms |
| Pixel 9 Pro 4K noise QP 20, 2 encoders | 31.6 fps | 52.1 fps |

4K60 for 120 s: S26 no drops; S25U 452 of 7131 dropped once the GPU throttled to
about a third of its speed (demosaic 4.9 -> 14.7 ms). The demosaic is now the
larger part of the frame on Lapis and the S25U.

Checks (`./check.sh`): GPU `.apv` is byte-identical to the CPU reference, and
`ffmpeg` (APV decoder, 8.0+) decodes it bit-exactly to our reconstruction.
Passed on Apple M1 at 1918×1082 (partial tiles), QP 12/30/50, and 4K noisy
content at QP 4/24.

Encoder choices (the RFC leaves them open): HEVC-style forward transform
(shifts 4/9) and quantiser (171/512 intra dead zone), flat q-matrix,
tiles of max(16, wMbs/20) × max(8, hMbs/20) MBs, edge-replicated padding,
level_idc 180, one primary-frame PBU (group_id 1) per AU.

## Beside the recorder (2026-12-24, Lapis G615, 4K30, 10 s takes through the app)

The GPU is full in a 4K take: 1300 MHz (its maximum) throughout, three frames always
queued. 4K30 does not hold on this chip; 1440p30 does (300 of 300 frames).

- The encode is submitted behind the demosaic's sync fence and waits on the GPU.
- Recorder (demosaic) at LOW queue priority on Arm, APV takes only: 43-47 lost frames -> 23-36.
- Encoder at HIGH priority: 29-49 -> 19-30 lost, but the UI froze 0.4-3.2 s. Off.
- Pipelines come from a cache file: 297 ms -> 3 ms when the encoder opens.

Tried and dropped: int8 levels between the two passes (rare high bytes in a second
plane; same output bytes). Half the RAM traffic, but the DCT pass then needs 64
registers instead of 32; total time beside a demosaic load only ~1 % better. One
encoder instead of two: no difference.

## History: fused entropy pass (2026-12-19, superseded)

GPU ms/frame per stage, Mali-G615 MC2 (Lapis), 4K, QP 24, 6 repeats,
interleaved runs (the phone is shared and clocks vary; first runs can be 2-3x
slower). Output byte-identical between paths and to the CPU reference.

| Content | old: dct + count + layout + zero + write | fused: dct + entropy | entropy | frame |
|---|---|---|---:|---:|
| 4K noise (`in4k`) | 9.4 + 11.1 + 0.0 + 0.9 + 17.6 | 9.4 + 26.6 | −11 % | 39.4 → 36.1 |
| 4K real photo (`real4k`) | 7.1 + 4.3 + 0.0 + 0.5 + 5.3 | 7.1 + 8.9 | −11 % | 17.1 → 16.0 |

Apple M1, 4K ±64 noise: QP 20 12.9 → 10.1 ms, QP 4 16.5 → 11.7 ms.
On Mali the fused shader runs at 50 % occupancy (53 registers, like the old
count pass) while the old write pass ran at 100 %, which eats much of the
gain; on Adreno (AOC a650-a840) it needs 8 register units, so more is
expected there. Tried without gain on the G615: workgroups of 128/64
(slower), a two-level scan with 2 barriers per scan instead of 16 (LS 105 ->
77 offline, no faster on the phone): the per-block walks dominate, not the
barriers.

Adreno, Firebase Test Lab 2026-12-19 (`ApvVulkanSpeedDeviceTest`, 4K, app
encoder, fused path): with the CPU check on, the start-up self-test and every
per-take check matched the CPU reference on Adreno 830 (S25U) and 840 (S26).
Speed is unchanged on noise: S26 noisy QP 20 GPU 26.5 ms, 1 encoder 31-34 fps,
2 encoders 36-37 fps (before: ~27 ms, 34.7 / 36.2 fps); S25U 25.3-25.7 ms,
2 encoders 37-39 fps. Smooth content zero-copy: S26 1 encoder 362 fps (was
323), S25U 535 fps. On Adreno the noise time is therefore not in the passes
the fusion removed; a per-stage profile there is the next thing to measure.

## Rate control (2026-12-19)

The app now picks QP per frame (`ApvRateControl.kt`): the preset QP is the
best quality used, the preset's bits per pixel (`Quality.bpp`, the same rate
as the hardware APV path) caps each frame. Model bytes ~ C * 2^(-QP/6),
re-estimated from every frame; up at once, down 1 QP per frame. Normal
footage stays under the cap and keeps the preset QP. Lapis, 4K noise
(`in4k`), fused path, GPU ms:

| QP | bytes/frame | GPU | dct | entropy |
|---:|---:|---:|---:|---:|
| 20 | 7.1 MB | 40.5 | 9.4 | 31.1 |
| 24 | 5.5 MB | 36.3 | 9.6 | 26.6 |
| 28 | 4.2 MB | 29.4 | 9.2 | 20.2 |
| 31 | 3.1 MB | 23.9 | 8.8 | 15.1 |
| 34 | 1.9 MB | 18.7 | 8.1 | 10.5 |
| 37 | 1.1 MB | 14.2 | 7.0 | 7.2 |

Entropy time follows the bits; the DCT stays at 7-9 ms on the G615. High
(3.7 bpp = 3.84 MB per 4K frame) lands this noise near QP 30-31. Size falls
more slowly than 2x per 6 QP here (QP 20 -> 28: x0.59); the controller
re-estimates C every frame, so it still converges (unit test covers it).

## Mobile results (2026-12-02)

GPU ms/frame, Mali-G615 MC2 (Lapis, MT6878), output byte-identical to the
CPU reference in every run:

| Content | v1 (serial entropy) | parallel v2 | optimised |
|---|---:|---:|---:|
| 1080p test pattern QP 30 | — | 9.3 | 7.6–8.8 |
| 4K real photo QP 20 (≈580 Mbps @30) | — | — | 21–22 |
| 4K noise QP 24 (≈2.6 Gbps, worst case) | — | 68.7 | 39–41 |

v1 was 45–68 ms/frame on the M1 alone. Offline reports (Mali G615/G720,
Adreno a650/a750/a840) are under ignored `build/shader-analysis/apv-before`
and `apv-after`. All 25 after-analyses pass.

Lessons: dynamic vector-component writes to shared memory compile to branchy
store paths on Mali (LS 32 -> 109 cycles; the DCT got 2x slower), so use scalar
shared arrays. GPU `sqrt` is inexact on Mali (an inverse zigzag via sqrt caused
DEVICE_LOST); bias + integer fix-up. `[[dont_unroll]]` in dct_quant tripped an
A840 AOC internal assertion and did not lower registers; removed.

Open: entropy_count (52 regs, 50 % occupancy on Mali; scans) and entropy_write
dominate dense content; dct_quant is 64 regs / 50 % on Mali but still faster
than the 32-reg 8-thread version. Adreno device timing (offline only so far),
rate control, colour description, MP4 `apv1` muxing, app wiring.
