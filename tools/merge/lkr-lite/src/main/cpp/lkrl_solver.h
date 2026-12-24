// SPDX-License-Identifier: Apache-2.0
#pragma once

// LK-R Lite tile solver: a few Jacobi-preconditioned merge steps (J) alternated with
// Gauss-Newton motion steps (G) against the merge, robust weights computed against the
// reference-only start image once per geometry. See ../../../README.md.

#include <deque>
#include <string>
#include <vector>

#include "lkrl_gpu.h"
#ifdef LKRV2_APACHE   // Apache-only v2 build: LiteSolver is declared but never built
namespace lkrl { struct UnetGpuLayer; }
#else
#include "lkrl_unet.h"
#endif

namespace lkrl {

struct LiteParams {
  // Block-CFA add-on: the reference tile as Bayer (remosaiced) for the start image only; the frames
  // passed to the solve keep their original block-CFA samples. nullptr = start from frame 0 (Bayer).
  const float* start_ref = nullptr;
  bool direct_rgb = false;  // Enough distinct Bayer shifts to fit the three planes independently.
  int s = 2;
  // Empty = by scale: 1x GGGJJJ; 2x GGGJJJJJJJJ (8 merge steps: grain / detail of LK-R's 24 data
  // steps at 2x). 3 motion steps match LK-R better than 5 (car 1x 59.93 -> 60.20 dB, worst block
  // 36.7 -> 38.4; IMG_20210228_133623 2x 52.31 -> 52.46) and save 2 jac / jacblk passes + round trips.
  std::string debug_prefix; // optional per-tile stage audit, supplied by MergeFull
  std::string dense_field_path;  // Optional per-tile research replay.
  std::string schedule;   // G = motion step + weight refresh, J = merge step; leading G align to the reference-only image
  float noise_a = 0, noise_b = 0;     // our own fit: var = a y + b (normalised raw units)
  float unet_gain = 1.0f;             // in-loop UNet pull multiplier from the scene SNR (2026-12-08)
  float clip = 0.98f;
  std::vector<float> exposure;   // HDR: per-frame exposure / reference's (SolveParams::exposure); empty = equal
  float robust_k = 3.0f, robust_pow = 1.0f, robust_tau = 0.1f;
  int robust_spread = 3;
  // Reference-guide confidence (LK-R --guide): > 0 = strength (LK-R default 2). Needs even h, w.
  float guide = 2.0f;
  int guide_mode = 1;
  float guide_residual = 0.0f;   // > 0: w = min(guide, residual^a) (LK-R guide_residual)
  bool prior_gpu = false;        // learned prior on the GPU (prior_conv.comp): Network on, no usable NPU
  // LK-R's exact weight chain (shaders/lkr, verbatim): temporal gate vs the reference-only image
  // (detail term, dark-wide window) x reference guide, min spread; recomputed per geometry.
  // Needs guide > 0 (LK-R --guide); false = Lite's own residual test (guide_mode).
  bool lkr_weights = true;
  // Refresh rejection with geometry. Reusing the first weights saves work but
  // admits moved edges and leaves static wall samples rejected after alignment.
  bool lkr_weights_once = false;
  // DCT x-step after the merge (LK-R's dct_x shaders, one pass on the final z): x = denoise(z).
  int chroma_from_avg = 5;   // 1: chroma of the 'A' average, fit continues from it; 2: fit restarts from the start image   // schedule with 'A': output chroma from the average, luma from the fit
  bool dct = false;
  bool dct_fallback = false;   // shrink only the excess noise of lost frames (noise map sqrt(ns^2 - 1))
  float dct_sigma = 0.0f;                      // noise level handed to the shrinkage (LK-R: sigma_t * prior_gain)
  float dct_grain = 0.0f;
  float dct_luma_floor = 0.0f;
  float dct_luma_cap = 1.0f;     // with dct_grain: most share of luma noise variance removed anywhere   // with dct_grain: least share of luma noise variance removed everywhere
  bool dct_chroma_all = false;   // colour passes use the total merged noise everywhere (not only lost frames)   // see lkrl_api.h; push slot = grain^2 (dct_x.glsl)
  float dct_luma = 1.0f, dct_chroma = 2.0f;   // thresholds, multiples of the noise level
  float dct_grain_rel = 0.0f, dct_grain_rho = 0.15f, dct_grain_tilt = 0.0f, dct_grain_sub = 0.0f;   // night grain mode (lkrl_api.h SolveParams)
  bool dct_chroma_norm = false;
  float dct_wiener = 0.0f;   // lkrl_api.h SolveParams::dct_wiener
  float dct_dark_level = 0.02f, dct_dark_cap = 8.0f, dct_dark_luma = 0.25f;
  float wb[3] = {1.0f, 1.0f, 1.0f};
  bool robust = true;
  float temporal_k = 3.0f, temporal_tau = 0.6f, temporal_detail = 4.0f, temporal_dark_level = 0.02f;
  bool temporal_dark_wide = true;   // 0: guide replaces the residual weight (LK-R); 1: min(guide, residual)
  int local_block = 16;               // must be 16 (jacblk workgroup)
  float local_lambda = 0.1f;   // before the noise scaling (auto_local_lambda)
  float local_floor = 0.02f;   // upper bound; actual Hessian floor follows block noise energy
  bool auto_local_lambda = true;   // lambda * max(1, (sigma(0.18) / 0.0025)^2), cap 5 (LK-R)
  // Motion-step sample weights: 0 = robust weights (computed with the CURRENT, possibly wrong,
  // geometry: rejects exactly the samples that would fix it), 1 = validity only.
  int gn_weights = 1;
  // Motion v2 (SolveParams::align2): informs nothing here but the fields below; the patch seed and the 8 px
  // offsets come from the tile preparation (lkrl_patchseed.h).
  bool align2 = false;
  bool fine_allowed = false;           // the 8 px merge field may be built without own offsets (finelk refines it)
  const float* local_fine = nullptr;   // K x nb8 vec2 (8 px blocks): own offset, >= 1e8 = the 16 px field after the motion steps
  // 2x: below this share of the burst's expected coverage the green step is the local mean (no comb in
  // moving water). 0 = off.
  float support_step = 0.0f;
  // Jacobi damping delta = jacobi_damp * K / s^2 (a fully covered pixel has ~K / s^2 per channel
  // share): 0 = plain Jacobi.
  float jacobi_damp = -1.0f;   // < 0: by scale (0 at 1x and 2x: 0.1 at 2x lowered the HR checker but cost
                               // fine foliage detail vs LK-R, detail ratio 0.87 -> 0.96 at 0)
  // Start image: share of the coherent MHC demosaic (1), rest bilinear (0). MHC is sharper but
  // leaves a Bayer maze on fine foliage that a few merge steps cannot fit away (1x).
  // Coverage floor of the merge step, fraction of the channel's expected coverage: holds HR pixels
  // where most frames were rejected near the current image (false colour / maze from sparse samples).
  float cov_floor = 0.0f;   // unused (kept for A/B notes): replaced by lkr_steps
  // LK-R step response: N data steps of LK-R's global step 1.8 / L, L = lkr_l * K / (2 s^2)
  // (the green plane's expected coverage). 0 = plain Jacobi.
  int cov_smooth = -1;   // coverage box radius in the merge step; < 0: by scale (1x 0, 2x 1)
  float lkr_steps = 24.0f, lkr_l = -1.0f;   // lkr_steps: LK-R data steps over the whole schedule (T 8 x 3);   // lkr_l < 0: by scale, LK-R's L = max(U^T 1) measured 1.4-1.5x (1x) / 1.6-1.9x (2x) of K / (2 s^2)   // AppDefaults: T 8 x 3 z-steps
  float mhc_mix = -1.0f;   // < 0: by scale (1x 0.75: foliage checker and detail at LK-R level, 2x 1)
  // Bayer-period notch on the start image (LR grid, before upsampling): the checker and row /
  // column alternations of the luminance, estimated over a (2r+1)^2 box and removed from all
  // three planes. MHC on fine foliage leaves a maze the few merge steps cannot fit away.
  int start_notch = 0;   // box radius in LR px; 0 = off               // start image: coherent MHC of the reference (else bilinear)
  bool profile = false;
};

struct LiteStats {
  double ms_total = 0, ms_gpu = 0, ms_host = 0, ms_prior = 0;
  int submits = 0, prior_calls = 0;
  size_t nonfinite = 0;   // output pixels the NaN safety net replaced (0 in a healthy merge)
  std::string profile;
};

class LiteSolver {
 public:
  explicit LiteSolver(Gpu* gpu);
  ~LiteSolver();
  bool ok() const { return ok_; }
  std::string profileNames() const;   // pipeline address -> shader name (Gpu::profileReport)
  // frames: K x h x w RGGB-normalised, frame 0 = reference. p: K x 6 affine start (in/out).
  // dloc: K x nb x 2 local offsets start (in/out, may be empty = zero). z_out: 3 x sH x sW.
  // noise_scale (optional): LK-R's per-HR-pixel noise factor min(sqrt(max(0.8 / rho, 1)), sqrt(K)),
  // rho = weighted / plain coverage over the three planes (FinishLook notch / fallback input).
  bool solve(const float* frames, int K, int h, int w, std::vector<float>& p, std::vector<float>& dloc,
             const LiteParams& prm, std::vector<float>* z_out, LiteStats* st, std::string* err,
             std::vector<float>* noise_scale = nullptr, std::vector<float>* resid_out = nullptr,
             std::vector<float>* weights_out = nullptr, std::vector<float>* x_out = nullptr);
  bool denoiseDct(const std::vector<float>& fit, int H, int W, const LiteParams& prm,
                  const std::vector<float>* noise_scale, std::vector<float>* x_out,
                  LiteStats* st, std::string* err);
  // FinishLook default path on the GPU (fin.comp): notch, luma notch where frames were lost, clip
  // halo, grain, highlight desaturation. x in/out (3 H W planar camera RGB).
  struct FinishArgs { float wb[3]; float clip, grain, eq_strength; bool notch, desat; float hl_ratio[3]; bool hl_rec; };
  bool finish(const float* z, std::vector<float>* x, int H, int W, const FinishArgs& fa,
              const std::vector<float>* noise_scale, std::string* err);   // final residual vs z (K x h x w, 0 = invalid), final weights

 private:
  struct Entry { Buffer buf; size_t bytes = 0; bool host_read = false; };
  std::deque<Entry> cache_, dcache_;
  std::deque<Entry> fcache_;   // finish() buffers   // per-solver buffers, reused across tiles (deque: stable references)
  Gpu* gpu_;
  bool ok_ = false;
  Pipeline nes_, ne_apply_, ne_zupd_;
  // In-loop UNet zero copy (Android): packed in / residual out on AHardwareBuffers shared with the LiteRT NPU.
  void* uz_ahb_[4] = {nullptr, nullptr, nullptr, nullptr};
  Buffer uz_buf_[4];
  size_t uz_npk_ = 0;
  Buffer wnw_, wnq_;                    // learned rejection net (LKRL_WNET): fp32 biases, fp16 packed weights
  std::string wn_file_; int wn_c_ = 0, wn_off_[4] = {}, wn_boff_[4] = {}, wn_nt_[4] = {9, 9, 9, 9}; bool wn_half_ = false;
  Buffer ugw_[2], ugq_[2];              // Vulkan UNet per scale (1x, 2x): fp32 biases, fp16 packed weights
  std::vector<UnetGpuLayer> ugl_[2];
  bool ugw_failed_[2] = {false, false};
  bool uz_failed_ = false;
  bool unet_safe_ = false;   // unet_conv_ is the UNET_SAFE build (1 px / thread): Gpu::vkNetUnsafe
  Pipeline hqs_, unet_pack_, unet_unpack_, unet_conv_, wnet_feat_, wnet_floor_, local_search_, upfine_, finelk_, perpix_, rescue_e_, rescue_apply_, adj_cubic_, jac_cubic_, jacblk_cubic_, kresid_cubic_;
  Pipeline resid_, werr_, wavg_, wminh_, wminv_, adj_, adj_s1_, adj_s2_, zupd_, jac_, jacblk_, solveblk_, gstats_, wguide_, wvalid_,
      kresid_, ktdet_, kth_, kt_, ktv_, ktd_, kguide_, kminh_, kmin_, kdy_, kdu_, kdv_, kdyuv_, kdyo_, kduo_, kdvo_, hyb_, adjwg_, fin_, edgeshift_, cdupd_, cdrow_, le_tensor_, le_blur_, le_apply_, dln_apply_, axn_apply_, gcf_apply_, canc_apply_, rcd_start_, prior_conv_;
};

// AI denoiser strength (in-loop UNet mu) for the next merges; <= 0 = default. App slider (2026-12-06).
void SetUnetStrength(float mu);
}  // namespace lkrl
