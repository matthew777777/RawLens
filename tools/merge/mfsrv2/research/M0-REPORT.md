# MFSRv2 M0 report (2026-12-16), for owner approval before M1

Plan: `~/.opencode/plan/rawlens-mfsrv2-plan.md` rev 2. It was reordered to Python-first; the rev-1 backup is
`rawlens-mfsrv2-plan.2026-12-14.bak.md`.

## Status per step

| Step | State | Output |
|---|---|---|
| M0.1 spec study | done | plan §16: D1–D15 + P1–P7 (Wroński v1/v2 + IPOL'23 read in full) |
| M0.2 current-MFSR baseline | **done for Mali-G615** (Redmi lapis); Adreno-730 class still open | `research/baseline/BASELINE.md` |
| M0.3 gate set | done | `gate-set/manifest.json` (`make_manifest.py --verify` OK) |
| M0.4 data + licences | done (measurement + design; licence decisions open) | `research/data/datasets-and-licences.md` |
| M0.5 PhotonCamera study | done | `research/photoncamera-study.md` |
| M0.6 M1 manifest | done | `python/M1-MANIFEST.md` |

Parked from the rev-1 session (M2 material, untouched since):
- the plain-Vulkan framework (`src/main/cpp/framework`, no Kompute) + the S1 stub spike. It passed on MoltenVK
  M1 (max rel err 1.9e-6, 0.77 ms wall).
- the first-cut toolchain pin with two representative shaders (malioc v2026.5.0, AOC 7.0.26).

## Main findings

1. **The paper's kernel law is wrong as printed.** IPOL Eq.13–15 corrects it, and the paper's motion-prior s1/s2
   are swapped. Parity uses the IPOL forms, and the paper-as-printed form stays a toggle (D2, D4).
2. **IPOL publishes no Table-1 numbers.** The ±0.3 dB target is against the paper's own 42.86 / 41.26 dB.
   - The protocol has blanks, now pinned as P1–P6. Kodak has 24 images, not 25.
   - NN at native resolution means integer shifts, so the test mostly measures CFA-phase diversity.
   - If no pinned variant reaches ±0.3 dB, the gap is reported, not hidden.
3. **Gate set:** 20 real bursts. Categories (counts):
   - wall 2, edges 2, foliage 3, water 3, night/dusk 4, repetitive 2, saturated 1, motion 1, indoor
     low-light 1, flat 1.
   - **No real test-chart burst exists.** The railing slats stand in, and procedural charts (zone plate,
     Siemens star, slanted edge) go into the honest generator.
4. **The local Open Images copy is downscaled** (98.5 % at 1024 px) and 25 % are JPEG q<90. With q≥90,
   hf≥0.03 and short side ≥512, about 5.4k images are usable. Zurich full-res is soft per pixel and NC-licensed.
5. **PhotonCamera ESD4D is a warp-then-1×-temporal-mean, not a Wroński gather.**
   - KernelNet v3: rejected for reuse. It is conditioned on noise σ only and regresses free-form (σ1,σ2,ρ).
   - PC's noise fallback is `SENSOR_NOISE_PROFILE`: rejected (§8).
   - Adopted as ideas:
     - the three-statistic effective-count t-test as B6;
     - √-quad grey (D6);
     - overlap + vector median as §5 H6/H7;
     - double-buffered upload, module-hash pipeline-cache keys, a device parity check after spirv-opt.
   - The fork tip (`7fd91a8`, Rapid/Phased merges) stays out until M2.6+.

6. **Current-MFSR baseline on G615 (12.5 MP, async, warm):**
   - 1×8: 8.0 s; 2×8: 13.2 s; 1×16: 12.3 s; 2×16: 21.3 s.
   - Peak PSS: +1.13 GB at 1×, +1.77 GB at 2×.
   - No thermal slowdown over 6 back-to-back 2×16 merges; output is bit-deterministic.
   - Per frame: about 42 ms/MP (paper: 7.8 on Adreno 630). The fixed part is about 3.9 s.
   - Largest passes: merge_app (1.4 s at 1×, 4.2 s at 2×), then KernelNet, flow_cand, decode.
   - These are the §11 targets to beat.

## Owner decisions (2026-12-16)

- NC training data for shipped weights: **yes** (Zurich, DIV2K, MFIR teacher).
- Source licence: **Apache-2.0** (`tools/merge/mfsrv2/NOTICE`).
- M0 approved; M1 started.

## Open questions for the maintainer (as asked)

1. **Training-data licence:** may weights that ship be trained on Zurich / DIV2K (NC) data, or on MFIR-teacher
   (CC BY-NC-SA) labels? Default until you decide: Open Images CC BY + own bursts only.
2. **mfsrv2 source licence:** GPL-3.0-or-later or Apache-2.0 (like lkr-lite)?
3. **KosmicKrisp:** installing the LunarG Vulkan SDK 1.4.363.1 was blocked by the permission check. It is needed
   at M2.1 (framework gate), not for M1.
4. **Adreno-730-class phone** for the second half of M0.2 (Mali-G615 is done). This can run in parallel with M1.

## Proposed next step (after approval)

M1.1: coordinates + CFA (N1, N2) with the 0.25 px × 4-phase test. After that, M1.2, one step at a time per
`python/M1-MANIFEST.md`.
