# CineForm (CFHD) on Vulkan — design

Goal: record GoPro CineForm the way we record APV: our own Vulkan compute
encoder, CPU reference, byte-identical GPU == CPU, decoder-verified
reconstruction, start-up self-test, picker entry beside HEVC / APV.

Source: https://github.com/gopro/cineform-sdk (Apache-2.0 OR MIT). Unlike APV
(RFC-only, FFmpeg is LGPL) we may port SDK code directly; keep the SDK
copyright + licence header on ported files and add it to the licence index.

## M0 findings (2026-12-19, verified against SDK streams)

- Intra progressive = 3 levels of the SAME spatial 2/6 (horizontal, then
  vertical); level 1 is only tagged "frame wavelet" (type 5). Level 2 has the
  10-bit prescale: low = (a + b + 3) >> 2, highs from (x + 3) >> 2. All
  shifts are floor (`>>`), also at the borders. Quantizer:
  ((|v| + q/2 - 1) * (65536 / q)) >> 16, sign restored.
- Channel order is Y, Cr, Cb (ffmpeg's encoder writes this, its decoder reads
  it; the SDK's YU64 input has Cr in the first chroma slot).
- Codes: codeset cs17 (cubic companding, magnitudes to 1023), dumped to
  cfhd_tables.h; value index = clamp(v, -1023, 1023) & 2047; band end = 26 bits.
- Quant tables fixed per quality (cfhd_ref.cpp kQuantY / kQuantC).
- Zero runs closed every 4096 coefficients: +0.3-0.5 % size, decode identical.
- The SDK is x86-only (build with CMAKE_OSX_ARCHITECTURES=x86_64, Rosetta)
  and its decoder is not deterministic there (first rows differ run to run):
  ffmpeg is the decode reference.
- Sizes: width multiple of 16, height multiple of 8 for now (padding later).
- Band rows are coded at the SDK's 16-byte pitch: ceil(w / 8) * 8 coefficients,
  the gap after the last column as zeros (`codedRow`). Only there when the frame
  width is not a multiple of 64. Missing until 2026-12-26: takes at such widths
  (4080, 2704, 1904, 1440 ...) decoded sheared in the SDK and ffmpeg. The parity
  sizes were all multiples of 64, and 272x200 was only compared GPU with CPU.
- SDK parity checked for every multiple of 16 from 144 to 1024, and 1440 to 4080. At 64 and 128 the SDK's own
  streams differ and decode worse than ours (32 / 40 dB against 51 / 52 dB).

## M1 state (2026-12-19, Mac / MoltenVK, Apple M1)

GPU sample == `cfhd_ref` sample at chunk 4096, byte for byte: 1080p, 720p,
512x256, 4K noise, 272x200 (one-column border tiles) x qualities 1, 4, 6;
3-frame GPU .mov decodes in ffmpeg identical to the CPU .mov. Validation
layer clean. `check.sh` runs all of it (`CFHD_NO_GPU=1` skips the GPU part).

Files: `wavelet.comp` (one level of one channel per dispatch, 16x16 lowpass
tile, 38x38 input tile: halo 4 before / 2 after, because the right/bottom
border high reads x[n-6..n-1]), `entropy.comp` (modes count / scan / zero /
lowpass / write), `cfhd_encoder.{h,cpp}` (Vulkan library), `cfhd_vk.cpp`
(CLI), `build_spv.sh`. `cfhd_ref` now has `writeHeaders()`: every tag word
from the band body sizes; the CPU encoder and the GPU host both use it, so
headers cannot drift. The GPU writes the lowpass data and band bodies at
their final offsets (scan computes them from host-precomputed empty-body
offsets), the host copies the sample once and writes the tags around them,
then checks GPU offsets/total == host layout.

Entropy per 4096-coefficient chunk = one workgroup of 256 threads x 16
coefficients. The zero run before a thread's first nonzero is coded by that
thread (its length = back to the previous nonzero: shared-memory prefix max);
the chunk's trailing run by the last thread. Per-thread bit offsets =
shared-memory exclusive sum. Words wholly inside a thread's range are
stored, edge words atomicOr'd after a zero pass over the chunk's words (no
full-buffer clear).

M1 GPU ms (Mac, noisy shared machine): 512x256 ~0.9, 1080p 3.4-7.6,
4K noise 12-14 (count + write ~ 60 % at 1080p).

## M2 Mac part (2026-12-19): memory + Mali load/store, parity kept

check.sh ALL OK after every step (also P210 input 1080p/4K and the grow path).
- Coefficients and LL planes are int16 pairs (no 16-bit storage extension,
  like APV), rows padded to 8 values (since 2026-12-26 the padding is coded,
  see M0; before that rows were padded to an even width).
- Output buffer starts at 3 bytes/pixel + headers (4K noise q6 = 2.43 B/px,
  the worst content seen); a larger sample grows it to the 31-bit bound and
  the frame is encoded again (`EncoderConfig::initialCapBytes`, `CFHD_CAP`
  in the CLI to test). GPU memory at 4K ~105 MB (was ~190 MB): src 33,
  coef 33, LL 11, out 25, per-thread info 4. src goes away with the AHB
  import in M3.
- Entropy: the chunk is staged in shared memory with coalesced uvec4 loads;
  the count pass stores each thread's bit offset + leading run (and the
  chunk's trailing run beside its bit count), so the write pass has no scans,
  no prefix max, no barriers after staging.
- Wavelet: one dispatch per level for all three channels (3 dispatches,
  3 barriers, was 9). Global input loads are uvec4 (8 samples; LL rows padded
  to 8 values), the horizontal pass makes 4 columns from 3 shared uvec4 loads,
  the vertical pass 2 columns per thread from 6; shared data are int16 pairs;
  quantizer multipliers come from the host (no GPU integer division).
- Count: run length -> bits lookup table (one load instead of the greedy
  run-code loop), double-buffered shared-memory scans (one barrier per step),
  threads whose 16 coefficients are all zero skip their loop (also in write).
- P210 input (`-DINPUT_P210` wavelet build, `uploadP210`): the app's staging
  frame read directly; CPU side `cfhd_cli enc ... p210` converts to planar.

Not done: fusing levels 2 + 3. With one dispatch per level the only cost left
is two barrier drains, and levels 2 + 3 are ~6 % of the wavelet work; a fused
version would recompute level-2 halos (~1.9x of level 2). Revisit only if
phone timestamps show the barriers.

malioc Mali-G615 (cycles per thread; LS-bound everywhere):

    shader    regs/occupancy   A / LS
    wavelet   58 / 50 %        9.9 / 24 longest, per 2 outputs (M1: 32 / 100 %, 10.1 / 49 per output)
    count     28 / 100 %       44 LS shortest (M1: 53)
    write     32 / 100 %       6 LS shortest, 40 total (M1: 97 total)
    scan      32 / 100 %       19 LS (one workgroup)

## M2 phone (2026-12-19, Lapis Mali-G615 MC2, `phone.sh`)

GPU samples == Mac CPU reference on the phone: 1080p, 272x200, 4K noise x
q1/4/6 and 4K P210 q4 (PHONE PARITY OK). GPU ms/frame, 10 repeats, best of
interleaved runs (the phone is shared; runs vary +-15 %):

    case                 L1    L2   L3   count  write  other  total   (M2 Mac-part build)
    4K testsrc2 P210 q4  8.5   2.2  0.6  6.2    6.2    0.5    ~25     (34)
    4K noise q4          10.2  2.3  0.6  8.1    10.0   1.5    ~34     (40)
    1080p q4             2.1   0.6  0.2  1.7    1.9    0.1    ~6.7    (8.9)

APV on the same phone: ~21 ms at 4K. 4K30 fits (33 ms) but takes ~75 % of
the GPU; the record shader shares it in the app.

Tried on the phone, kept out:
- Constant quantizers (wavelet at 32 registers / 100 % occupancy): wavelet
  15.8 -> 19.8 ms, slower. Occupancy is not the limit.
- Raking scan in count (4 barriers instead of 32): 9.8 -> 11.8 ms; the
  serial 16-thread walk with dependent table loads is latency bound.
- Concatenated run codes (one put per run) in write: no change.
- 128 / 64 threads per chunk (`-DWGS`, bytes identical at any size): count
  even or worse, write 6.5 -> 7.4 / 10.7 ms.
- Probes: staging a chunk alone costs 2.5 ms at 4K (33 MB, ~13 GB/s), write
  without emitting 2.5 ms; L1 moves ~66 MB in ~9 ms (~7 GB/s).

Next ideas (not done): read P210 chroma once for both Cr and Cb (L1 reads the
interleaved UV rows twice, ~17 MB); fuse count + write into per-chunk slots
plus a GPU gather (saves one 33 MB coefficient read, needs APV-style slot
overflow fallback); Adreno 830/840 on FTL.

## Format facts that shape the design

- Wavelet intra codec. Per channel: 3 levels of the 2/6 wavelet (low = pair
  sum, high = pair difference + correction from neighbouring lows). Integer
  adds and shifts only, no DCT, no sqrt.
- Intra only: `gop_length = 1` (SDK `CFHD_ENCODING_FLAGS_YUV_2FRAME_GOP` off).
  The 2-frame temporal GOP is not worth it for us.
- Highpass bands: fixed per-subband quant divisors per quality level
  (`quantize.c` LumaQuality / ChromaQuality, LOW..FILMSCAN3). Constant quality,
  no rate control needed. Lowpass band stored unquantized.
- Entropy: each highpass band is ONE bitstream: zero runs (`PutZeroRun`, run
  codebook) + signed magnitude VLC (codeset cs9), band-end code, 32-bit
  aligned. Zero runs carry across rows (`EncodeQuantizedCoefficients`).
- Header and band headers: 16-bit tag + 16-bit value pairs.
- Encoded formats: YUV 4:2:2 (10-bit), RGB 4:4:4 (12-bit), RGBA, Bayer RAW
  (log, 12-bit).
- Container: QuickTime MOV, sample entry `CFHD`. media3 MP4 muxer cannot carry
  it, so we need our own MOV writer.

## Pipeline (YUV 4:2:2 10-bit, first target)

Input = the same P210 staging buffer APV uses (true 4:2:2, see
apv-true-422), zero-copy import as in ApvVideoEncoder.

1. `wavelet_l1.comp`: per channel, horizontal + vertical 2/6 on a workgroup
   tile with a 2-pixel halo in shared memory; writes LL1 (int16) and
   quantized LH/HL/HH (int16) straight to the band buffers. One dispatch for
   Y, U, V (spec constant / push constant for the plane).
2. `wavelet_l23.comp`: levels 2 and 3 on LL1 (1/4 then 1/16 size) fused in
   one dispatch per tile; writes quantized bands + final lowpass.
3. Entropy, count / scan / write (the APV legacy shape, not the fused-slot
   one: band chunks end at arbitrary bit positions, so a host gather would
   need bit shifts):
   - Bands are cut into fixed chunks (e.g. 2048 coefficients). A zero run is
     closed at each chunk end. Split runs are decoder-transparent (the decoder
     only appends zeros), cost a few bits, and make every chunk independent.
     The CPU reference uses the same chunking, so GPU == CPU byte-exact.
   - `cf_count.comp`: bits per chunk (run codes + VLC lengths from cs9 tables
     in an SSBO generated from `codebooks.c`).
   - `cf_scan.comp`: shared-memory prefix sum per band, then band offsets with
     tag headers + band-end + 32-bit padding. No subgroup scans (Adreno 750
     undercount lesson from APV) unless the subgroup size is pinned.
   - `cf_write.comp`: each chunk writes its bits at its offset; only the two
     edge words of a chunk need atomicOr. Header tags written by the same pass
     or the host (small).
4. Host: one fence per frame, no vkQueueWaitIdle on the copy workers, two
   encoder instances like APV.

Expected cost vs APV: the transform is cheaper than DCT (APV DCT 7-9 ms 4K on
G615), entropy similar or cheaper (most highpass coefficients are zero at
FILMSCAN quant). Output is bigger: CineForm is 4:1..10:1, so roughly
400-700 Mbit/s at 4K30 10-bit 4:2:2. Storage write speed must be checked per
phone, and a lower-quality preset may be needed for 4K60.

## Verification (check.sh, same pattern as apv-vk)

- CPU reference: cfhd_ref.cpp, chunked runs (chunk 0 = SDK-identical).
- GPU bitstream == CPU bitstream, byte for byte (odd sizes 1918x1082, 4K
  noise, every quality level).
- Decode with `ffmpeg -c:v cfhd` (the SDK decoder is unreliable under Rosetta).
- MOV opens in ffprobe / ffplay, then Resolve / Premiere by hand once.
- App: start-up GPU self-test (synthetic frame vs CPU ref), loud failure;
  optional "CFHD selfcheck" frame 0 + every 300 like APV.

## App wiring

- `tools/video/cfhd-vk/`: shaders, `cfhd_ref.*`, `cfhd_encoder.*`, Mac
  (KosmicKrisp from the Vulkan SDK) / NDK host, `check.sh`, `build_app_spv.sh`.
- `app/src/main/cpp/cfhd/`: JNI. `CfhdVideoEncoder.kt` mirrors
  `ApvVideoEncoder` (open, encode(HardwareBuffer), times, stageSummary).
- `VideoCodec.CINEFORM`, quality picker = SDK levels (default FILMSCAN1).
- MOV writer (mov_writer.h exists, video only; app needs audio + crash safety):
  `CFHD` video + existing AAC audio + `colr` nclx (709 / our log curve),
  `fiel` progressive. Needed by phases after M1; also usable for APV later.

## M3 app state (2026-12-19)

- `VideoCodec.CINEFORM` ("CineForm 4:2:2 10-bit (.mov)"), quick tile, HUD
  "CFHD", Settings → Video "CineForm quality" (SDK levels, default Film Scan
  1, `cfhd_quality`). Take file `.mov`, `video/quicktime`. No stabilized copy
  (Android has no CFHD decoder to warp from): status "NO STAB COPY FOR CINEFORM".
- Recorder: the APV path (copy-worker encode into pooled buffers, ordered
  samples, drain thread); fused takes stage P210 (true 4:2:2), others P010
  (wavelet flag 4 repeats chroma rows, `EncoderConfig::chroma420`). Height
  rounded down to a multiple of 8. Zero-copy AHB input as APV.
- `CfhdVideoEncoder.kt` + `app/src/main/cpp/cfhd/cfhd_jni.cpp` (two encoder
  slots, perf window "CFHD perf" once a second, start-up self-test: 512x256
  synthetic P210/P010 frame GPU == CPU at q1 and q6, once per process).
- `MovTakeMuxer.kt`: QuickTime writer (64-bit mdat, moov at stop): `CFHD` +
  `fiel`/`colr` nclc (709 1/1/1, HLG 9/18/9, S-Log3 2/2/1) /`pasp`, AAC
  (`mp4a` v0 + `esds`) or PCM (`sowt`), empty edit for the later track,
  rotation matrix, `©xyz` location. `TakeMuxer` wraps Media3 for MP4 takes.
  Not crash-safe (no moov until stop), same as the Media3 MP4 path.
- Licence index: "GoPro CineForm SDK" (Apache-2.0 OR MIT).
- `CfhdRecordDeviceTest` (`-PcfhdCheck`, package .cfhdcheck): headless takes,
  `-e rawlensCfhd true [-e codec APV] [-e only p210|p010] [-e pcm true]`.

Lapis G615 takes (headless, indoor, Film Scan 1, 30 fps requested):

    take                 graded/acq   per frame   file rate   note
    1080p P210 + AAC     159/161      1.56 MB     ~375 Mb/s   real time
    1080p P010 PCM HLG   102/102      1.74 MB     ~420 Mb/s   real time
    4K P210              81/142       6.4 MB      ~1.5 Gb/s   ~13.5 fps
    4K APV (same rig)    102/151      3.2 MB      -           ~17 fps, QP raised to 32

ffprobe / ffmpeg decode both 1080p files (video + audio), colour tags right,
frames look right. In the app the encode GPU time is ~40 ms at 4K (25 ms
alone): the record shader, camera and the second encoder slot share the GPU.
4K30 is not real time on the Lapis for either of our GPU codecs.

## Phases

- M0 Mac: DONE 2026-12-19. cfhd_ref (C++) channel data byte-identical to the
  SDK (3 sizes x 6 qualities + 4K noise), ffmpeg decodes our .mov, check.sh.
- M1 Mac: DONE 2026-12-19. Shaders, GPU == CPU byte-identical, check.sh.
- M2: DONE 2026-12-19 on Mac + Lapis G615 (int16, cap + grow, staged
  entropy, 3 wavelet dispatches, uvec4 wavelet, run-bits LUT, P210, phone.sh:
  4K real ~25 ms). Adreno 830/840 on FTL still open.
- M3 app: wired 2026-12-19 (see "M3 app state"); phone UI take still open.
- M4 optional: CineForm RAW (Bayer, log 12-bit) from the RAW video path, and
  RGB 4:4:4 12-bit. Check NLE support for Bayer CFHD before building it.

## Speed (2026-12-20, Lapis Mali-G615 MC2)

- Early staging-slot release: each frame is two submits; part A (host
  barrier, external acquire, wavelet L1) signals `onInputConsumed`, which
  counts down the recorder's `job.done`, so the camera can reuse the slot
  while levels 2/3 and entropy run. The grow re-run (`submitTail`) never
  touches the input.
- Fused count + emit: count codes each chunk in shared memory and writes
  the bits over the chunk's own coefficients when they fit in 16 bits per
  coefficient (even band width only), flagged by chunkBits bit 31; write then
  only shifts the words into place (edge words atomicOr). Chunks that do not
  fit (noise) fall back to the old coded write. Phone 4K testsrc2 q4:
  count+write 12.7 -> 11.3 ms, total 25.5 -> 24.4 ms; 4K noise unchanged.
  Plain stores for owned shared words gave nothing.
- Takes are GPU-bound, not pipeline-bound: GED gpu_utilization field 1 (busy
  %) is 98-100 % at 1.3 GHz (top OPP) during 4K and 1440p CineForm takes.
  The 4K DualGreen record shader alone is 24.5 ms/frame (green 10.7 + main
  13.8, HEVC take with no other compute) and a 4K HEVC take is already ~90 %
  busy, so ~32 ms busy + encoder ~25 ms = ~57 ms -> ~17.5 fps ceiling
  (measured 15-18). 4K30 CineForm cannot fit on this GPU with DualGreen.
  The ~7 ms beyond the record shader is NOT viewfinder work: the headless
  test has no monitor view (monitor shown=0) and no VF device; it is GED
  busy time the shader timestamps do not cover (dispatch tails, barriers).
  In the app the take monitor is already cheap: a quarter-size
  P010/P210 -> RGBA8 box downscale of the encoder's input
  (VfRecordPreview), every other frame above 30 fps.
- Dead ends: one encoder slot vs two (16 vs 17 fps); uncached
  (CPU_READ_RARELY) P210 staging (no change); Cr+Cb in one wavelet workgroup
  (slower). Two encoder processes at once share the GPU well (21 ms/frame
  pair vs 27.5 solo), so context contention is not the cost.
- Result: 1440p FS1 now real time (330/336 graded, was 314/329); 1080p real
  time; 4K ~16-17 fps.
- Stage timestamps taken while other GPU work overlaps (record + two encoder
  slots) are inflated and unusable for per-stage cost; measure standalone.

## Adreno (Firebase Test Lab, 2026-12-20)

CfhdRecordDeviceTest, 4K30 Film Scan 1, 10 s, P210 (fused record) + P010
(fallback), Android 16:

| Device | GPU | graded | encoder GPU ms (wavelet / count / write) | record ms |
| --- | --- | --- | --- | --- |
| S26 (m1q) | Adreno 840 | 292/292, 294/294 | ~4.5 (2.7 / 1.6 / 0.1) | 5.8 |
| S25 Ultra (pa3q) | Adreno 830 | 292/292, 293/293 | ~4.6 (1.7 / 2.7 / 0.1) | 5.3 |

Self-tests (P210, P010) passed, all frames zero-copy, no output grows.
