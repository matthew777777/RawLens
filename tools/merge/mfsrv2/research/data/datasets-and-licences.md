# MFSRv2 M0.4: datasets, licences, local-copy quality (2026-12-16)

Measured by `measure_stills.py` (600-image random sample per pool, seed 1; all of Kodak, McMaster and Zurich).
The raw numbers are in `stills_2026-12-16.{csv,json}` next to this file (statistics only, no images).
- `hf_frac` = the fraction of luma spectral energy above half-Nyquist, on a Hann-windowed centre crop (≤1024²).
  This is the band a 2× SR target must contain.
- `jpeg_q` = the IJG-equivalent quality from the luma quantisation table.

**Owner decision 2026-12-16:** shipped weights may be trained on all pools below, NC ones included.
Each shipped weight file gets a data manifest (pools + IDs).

## 1. Source and licence table

| Pool | Role | Local copy | Licence (as found) | Can feed shipped weights? |
|---|---|---|---|---|
| Kodak (kodim01–24) | Table-1 parity gate only | `mfsrv2-data/kodak`, 24 × 768×512 PNG | Kodak release for unrestricted use (r0k.us mirror); the paper says "25", the set has 24 (P1) | gate only |
| McMaster (McM 1–18) | Table-1 parity gate only | `mfsrv2-data/mcmaster/McM`, 18 × 500×500 TIF | free for research; cite Zhang, Wu, Buades, Li, JEI 2011 | gate only |
| Open Images 10K (train IDs) | simulator HR content | `RawLens-prior/data/oi10k`, 10,000 JPG, **≤1024 px long side**, 2.9 GB | CC BY 2.0 as listed; Google gives no per-image warranty | **yes (default)**, with an ID + attribution manifest |
| Zurich RAW-to-RGB | real sensor statistics | `RawLens-prior/data/zurich`, 168 full-res Canon JPG (6720×4480), 2.0 GB; *not* the 48k RAW/RGB patch set | CC BY-NC-SA 4.0 (per PyNET-PyTorch README; no primary page found) | research only, pending owner |
| DIV2K / Flickr2K | simulator HR content | not downloaded | "academic research only", copyright with owners | research only, pending owner |
| MFIR deep-rep (Bhat ICCV'21) teacher | offline oracle | not downloaded | © Huawei, CC BY-NC-SA 4.0, academic only | evaluation only; distillation blocked pending owner |
| Own RawLens bursts | holdout self-supervision, gate slices | `~/Downloads/...` (gate set: 20 bursts in `gate-set/manifest.json`) | maintainer's own | yes |

## 2. Measured quality

| Pool | n | long side p50 | short p50 | JPEG q p10 / p50 / ≥90 | lapvar p50 | hf_frac p10 / p50 / p90 |
|---|---|---|---|---|---|---|
| Kodak | 24 | 768 | 512 | PNG | 0.0129 | 0.070 / 0.116 / 0.227 |
| McMaster | 18 | 500 | 500 | TIF | 0.0077 | 0.024 / 0.044 / 0.104 |
| Open Images (local) | 600 | 1024 (98.5 % exactly 1024) | 686 | 74.8 / 94.0 / 75 % | 0.0072 | 0.012 / 0.058 / 0.174 |
| Zurich (full-res) | 168 | 6720 | 4480 | 97.5 / 97.5 / 100 % | 0.0038 | 0.011 / 0.022 / 0.053 |

Findings:
1. **The local Open Images copy is a downscaled set**: 98.5 % have a long side of exactly 1024. Downscaling
   *raised* its high-frequency content per pixel: the median hf_frac is 0.058, against 0.022 for full-res Zurich.
   So these are usable as **HR content at their stored size**. A 2× simulator on a 1024-px image gives ≤512-px
   LR bursts, which is small but fine for training crops (256–384).
2. **About a quarter of Open Images is visibly JPEG-degraded** (q < 90 for 25 %, p10 = 75). Blocking at 8-px
   periods would be learned as "detail". Filter: q ≥ 90.
3. **Sharpness spread is wide** (hf_frac p10 0.012 = blurred/flat). Keep-rate on the sample, with short side ≥ 512:
   - q ≥ 90 & hf ≥ 0.03 → **54 %** (~5,400 of 10k)
   - q ≥ 90 & hf ≥ 0.07 (Kodak p10) → **33 %** (~3,300)
4. **Zurich full-res is soft per pixel** (Canon JPEG at 6720 px; hf_frac p50 0.022). As HR content it needs a
   ×2–×3 area downscale first. Downscaling the Kodak way would put it around Kodak's band. It is also NC-licensed
   (table above).
5. Kodak is the sharpest pool (hf p50 0.116). Table-1 parity is measured on the sharpest content, so parity
   numbers will not transfer to Open Images-trained conditions. That is expected and reported, not tuned around.

Not done (needs owner input or later steps): per-image licence verification of Open Images IDs, and dedupe of
Open Images against the gate sets (Kodak/McMaster are classic and unlikely to collide; run a perceptual-hash check
at M3 before training).

## 3. Conditioning design for §7 (written down, no training)

- **Content pool for anything that ships:** Open Images, q ≥ 90, short side ≥ 512, hf_frac ≥ 0.03. That leaves
  ~5.4k images. Stratify by hf_frac tercile so flat content is not under-represented: KernelNet must learn the
  k_denoise regime too. Plus own bursts, through holdout self-supervision.
- **Research-only pools (labelled as such in every result):** Zurich ×2 area-downscaled, DIV2K. They are used to
  measure whether the shipping pool loses quality, never to train shipped weights unless the maintainer rules otherwise.
- **Simulator (M1.2b defines it; M3 uses it):** aperture-integrated box sampling at the LR pixel, a continuous
  random flow (gyro-like trajectory + local-motion objects), Bayer mosaic, Poisson–Gaussian noise drawn from **our**
  model family (σ²=a·y+b over the a,b range of the learned RawLens model), clipping, ±exposure jitter. NN
  resampling (paper Table-1 style) is used only for the parity benchmark.
- **Conditioning planes fed to the net (§7):** scale s ∈ {1,2} (head or model selector); noise σ plane from
  (a,b) at the guide intensity; per-site coverage n_eff from the gather accumulators (Σw against the expected Σw,
  the definition adapted from the PC study §4); frame count N; structure-tensor features (λ1, λ2, A, D); and
  robustness features (mean R̂, min R̂).
- **Splits:** by image ID (hash-mod-10: 0 = val, 1 = test, the rest train), and by burst for own data. Gate-set
  bursts are never in training.
- **Ablation required at M3:** the same net without each conditioning plane, so the "conditioning is the point"
  claim is measured rather than assumed.
