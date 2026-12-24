# MFSRv2 M2 report (2026-12-17)

The whole pipeline runs natively, RAW in and linear RGB out: C++ (double and FP32) and Vulkan compute. Inputs are the RAW
frames, black and white level, and the mode; noise model, tables, parameters, motion and merge are computed. This is the frozen
FP32 reference for the speed work that follows. It is not tuned: FP32 buffers, every full-size intermediate kept.

## Does it match the Python draft?

Ten test bursts (edge, texture, moving object, wall photo, night photo; paper mode and our mode), 8 frames, 2x.

| Check | CPU double | CPU FP32 | Mac GPU (KosmicKrisp) | Mali-G615 phone | Adreno 830 / 840 (Test Lab) |
|---|---|---|---|---|---|
| Every node, tolerances of D49 | pass | pass | pass | pass | pass |
| Alignment | pass | pass | pass | pass | pass |
| Noise model | pass (1e-11) | – | pass | pass | not run |
| RAW to RGB, lowest of the ten | 101 dB | 101 dB | 101 dB | 101 dB | pass, draft's noise model |

The 101 dB case (night) is the draft's own spread: it differs by the same amount from itself with another random seed for the noise
tables (F33). The next lowest is 114 dB.

Beyond the fixtures, a full-width strip (4080 x 256, two bursts) was compared with the C++ double version: 126–172 dB, no loss
towards the right edge. One tile there decided a threshold the other way (0.50001 against 0.49999 px, F36).

**Not fully repeated at the end:** the last RAW-to-RGB pass on the Mali phone completed for six of ten bursts. The memory guard
stopped the four real-photo runs because the phone had too little free memory. All four passed on that phone earlier the same day,
before the guard was added; shaders and maths are unchanged since. Test Lab ran before three shaders switched from vec2 to float
arrays (same memory layout) and before the native noise fit.

## Time on the Mali-G615, 8 frames (not tuned)

| | 1024 x 1024, 1x (night / day) | 768 x 768, 2x (day) |
|---|---|---|
| noise fit | 1196 / 1181 ms | 748 ms |
| noise tables (CPU) | 989 / 968 ms | 1025 ms |
| alignment | 748 / 858 ms | 552 ms |
| merge | 525 / 522 ms | 536 ms |
| **total, with loading and start-up** | **4302 / 4111 ms** | **3185 ms** |

Single runs. The phone was under load from other apps, so read them as rough. GPU work per megapixel of RAW, 8 frames at 1x:
about 0.24 s merge and 0.58 s alignment, so about 10 s for a 12.5 MP burst before any tuning (an extrapolation, not a measurement).

**Full-frame timing is missing.** The FP32 layout needs 2–3 GB at 12.5 MP. On the 8 GB phone that made Android close apps and
the home screen (F35), so a memory guard now refuses it. The Test Lab run was refused for quota.

## Where the time goes

All shaders are limited by loads and stores on every Mali checked, none by arithmetic. Largest GPU items at 1x (night): fine matching
273 ms, robustness 96, refinement 86, coarse matching 84, blur 56, residual 52, merge 49, erosion 39. The noise tables are a fixed second
on the CPU whatever the image size.

## Left out of M2

- **Halide CPU aligner (M2.4):** not started. The GPU aligner fills the same contract; decide after the speed work.
- **Hardware counter capture (M2.2):** not done; offline compiler reports only (`shader-reports/`).
- **Table 1 on the native build:** not rerun; paper mode is covered by the fixtures.

## Findings

F30–F36 in `python/DEVIATIONS.md`. The ones that constrain the speed work: positions must stay whole pixel + offset, the noise transform
must be clamped (Mali), weight sums need FP32, pairs must not be stored as vec2 arrays (Adreno 840 offline compiler).

## Reproduce

`host/build_host.sh`, `host/build_android.sh`, then `python -I python/native/check_nodes.py --drivers kosmickrisp,android` and the same
with `--backends cpu64,cpu32,vk --compose --native`. Fixtures: `python/fixtures/make_fixtures.py` (hashes in `manifest.json`).
