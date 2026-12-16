# apv-vk: APV 422-10 encoder in Vulkan compute (Mac prototype)

Intra-only APV encoder ([RFC 9924](https://www.rfc-editor.org/rfc/rfc9924)),
profile 422-10, fixed QP. Written from the RFC; no FFmpeg or OpenAPV code.

| File | Role |
|---|---|
| `apv_ref.h/.cpp` | CPU reference: integer DCT, dead-zone quant, h(v) entropy coder, RFC 6.3 reconstruction, frame/tile/AU writer |
| `dct_quant.comp` | Pass 1: partial-butterfly DCT + quant, 4 threads per 8×8 block; column-major int16 levels + 64-bit nonzero mask |
| `entropy.comp` | `-DMODE_COUNT` per (tile, comp) contexts, bit counts, prefix sums; `-DMODE_ZERO` clears only OR-target words; `-DMODE_WRITE` one thread per block writes bits + tile headers |
| `layout.comp` | Pass 3: tile offsets and job byte starts (one workgroup) |
| `apv_vk.cpp` | Host for Mac (MoltenVK) and Android (NDK, run over adb); GPU timestamps per pass |
| `build_spv.sh`, `check.sh` | SPIR-V build; build + parity checks |
| `summarize.py` | Compact table from `tools/gpu/shader-analysis` reports |

Design: no serial chain. Every block's context (PrevDC, PrevDcDiff,
Prev1stAcLevel) is derived from neighbouring blocks, so bit counting and
writing are per-block parallel. The GPU output is the finished frame body;
the host only prepends the AU/PBU/frame headers.

Checks (`./check.sh`): GPU `.apv` is byte-identical to the CPU reference, and
`ffmpeg` (APV decoder, 8.0+) decodes it bit-exactly to our reconstruction.
Passed on Apple M1 at 1918×1082 (partial tiles), QP 12/30/50, and 4K noisy
content at QP 4/24.

Encoder choices (the RFC leaves them open): HEVC-style forward transform
(shifts 4/9) and quantiser (171/512 intra dead zone), flat q-matrix,
tiles of max(16, wMbs/20) × max(8, hMbs/20) MBs, edge-replicated padding,
level_idc 180, one primary-frame PBU (group_id 1) per AU.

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
