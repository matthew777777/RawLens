// SPDX-License-Identifier: Apache-2.0
// JNI for LK-R Lite v2 (app: com.matthew.rawlens.LkrBridge): Lite's front end with the v2 tile solver (tools/merge/lkr-v2). Drop-in port of tools/lkr-pipeline
// lkr_jni.cpp (2026-11-14): same symbols and stats layout; lkr:: -> lkrl::.
//
// nativeMerge takes the caller's direct uint16 RAW buffers as-is (no Java
// heap copies; BurstMergeRunner allocates them with HdrPlusVulkan.allocBuffer)
// and returns a malloc'd direct ByteBuffer of interleaved float RGB in sensor
// coordinates, freed with SrpBridge.nativeFreeDirect (std::free), the same
// contract as MfsrMerge.MfsrResult. One Gpu + prior per call: the Vulkan
// device lives only for the merge.
#include <jni.h>
#include <chrono>
#include <cstdarg>
#include <cstdio>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "lkrl_capture_gate.h"
#include "lkrl_progress.h"
#include "lkrl_full.h"
#include "lkrl_pack.h"
#include "lkrl_prior.h"
#include "lkrl_unet.h"
#include "lkrl_tuning.h"
#include "lkrl_resample.h"
#include "lkrl_sharpness.h"
#include "noise_model.h"   // app/src/main/cpp/noise: learned per-device noise model

#include <cmath>

#ifdef __ANDROID__
#include <android/log.h>
#include <thread>
#include <sys/system_properties.h>
#define LKR_PLATFORM_LOG(text) __android_log_write(ANDROID_LOG_INFO, "RawLensLkr", text)
#else
#include <cstdio>
#define LKR_PLATFORM_LOG(text) std::fprintf(stderr, "%s\n", text)
#endif

namespace {

// The app reads this on the same thread immediately after Merge. OEM logd may
// omit native lines, so retain a bounded copy for Kotlin's in-process file tee.
thread_local std::string g_last_profile;
void LkrLog(const char* format, ...) {
  va_list args;
  va_start(args, format);
  va_list count_args;
  va_copy(count_args, args);
  const int size = std::vsnprintf(nullptr, 0, format, count_args);
  va_end(count_args);
  if (size >= 0) {
    std::vector<char> line(size_t(size) + 1);
    std::vsnprintf(line.data(), line.size(), format, args);
    LKR_PLATFORM_LOG(line.data());
    if (g_last_profile.size() + size_t(size) + 1 <= 64 * 1024) {
      g_last_profile.append(line.data(), size_t(size));
      g_last_profile += '\n';
    }
  }
  va_end(args);
}

// debug.lkr.env / debug.lkr.env2 = "LKRV2_X=1,LKRL_Y=0" (headless A/B; LKRL_* and LKRV2_* only; most are read once per process), also at app prewarm.
static void ApplyLkrEnvProps() {
  char v[PROP_VALUE_MAX] = {0};
  for (const char* key : {"debug.lkr.env", "debug.lkr.env2"}) {
    if (__system_property_get(key, v) <= 0 || !v[0] || v[0] == '-') continue;
    std::string all(v);
    for (size_t pos = 0; pos < all.size();) {
      size_t end = all.find(',', pos);
      if (end == std::string::npos) end = all.size();
      const std::string kv = all.substr(pos, end - pos);
      const size_t eq = kv.find('=');
      if (eq != std::string::npos && (kv.compare(0, 5, "LKRL_") == 0 || kv.compare(0, 6, "LKRV2_") == 0)) setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
      pos = end + 1;
    }
  }
}

#define LKR_LOG(...) LkrLog(__VA_ARGS__)

// Learned per-device noise model for the NEXT merge on this thread
// (nativeSetNoiseModel, consumed by Merge): store path + ISO, empty = none.
struct NoiseModelRef {
  std::string path;
  float iso = 0;
};
thread_local NoiseModelRef g_noise_model;
// HDR bracket exposures for the NEXT merge on this thread (nativeSetExposures, consumed by Merge):
// one value per frame in frame order (frame 0 = reference), empty = normal merge.
thread_local std::vector<float> g_exposure;
thread_local bool g_npu_denoise = false;
thread_local bool g_no_prior = false;
// Local-colour highlight recovery (Settings -> Merge -> LK-R). Default on; debug.lkr.hlrec=0 still forces it off.
thread_local bool g_highlight_rec = true;
thread_local bool g_highlight_later = false;   // leave clipped pixels as measured: the app rebuilds them on the whole picture
// The phone's Battery Saver is on (nativeSetBatterySaver): see FullParams::battery_saver.
thread_local bool g_battery_saver = false;
// Block-CFA add-on for the NEXT merge on this thread (nativeSetCfaBlock): the sensor's own Quad (2) /
// 4x4 (4) samples per frame, same layout / packing as the merge's frames (which are then Bayer views).
thread_local int g_cfa_block = 1;
thread_local std::vector<std::pair<const uint16_t*, jlong>> g_originals;

// stats layout (float[16]): tiles, sigma, a, b, ms_noise, ms_coarse, ms_tiles,
// ms_gpu, ms_prior, ms_total, prior_calls, out_w, out_h, backend (0 none,
// 4 DCT x-step), hdr_white (1 = normal merge), reserved...
jobject Merge(JNIEnv* env, jobjectArray frames, jint w, jint h, jint row_stride_px, jintArray cfa_j,
              jfloatArray black_j, jfloat white, jfloatArray wb_j, jint s, jint tile, jint overlap,
              jintArray crop_j, jboolean dct, jfloatArray stats_j, jfloatArray tuning_j, jint out_w_req,
              jint out_h_req, jint packed_bits = 0) {
  g_last_profile.clear();
  const bool npu_denoise = std::exchange(g_npu_denoise, false);
  const bool no_prior = std::exchange(g_no_prior, false);
  const bool highlight_rec = std::exchange(g_highlight_rec, true);
  const bool highlight_later = std::exchange(g_highlight_later, false);
  const int cfa_block = std::exchange(g_cfa_block, 1);
  const auto originals = std::exchange(g_originals, {});
  const jsize K = env->GetArrayLength(frames);
  std::vector<lkrl::RawFrame> fr, orig;
  for (jsize k = 0; k < K; ++k) {
    jobject b = env->GetObjectArrayElement(frames, k);
    void* p = b ? env->GetDirectBufferAddress(b) : nullptr;
    const jlong cap = b ? env->GetDirectBufferCapacity(b) : 0;
    const jlong need = packed_bits > 0 ? jlong(lkrl::PackedBytes(row_stride_px, h, packed_bits))
                                       : jlong(row_stride_px) * h * 2;
    if (!p || cap < need || packed_bits < 0 || packed_bits > 15) {
      LKR_LOG("frame %d: not a direct buffer or too small", int(k));
      return nullptr;
    }
    fr.push_back({static_cast<const uint16_t*>(p), row_stride_px, packed_bits});
    env->DeleteLocalRef(b);
  }
  bool block_on = cfa_block > 1 && originals.size() == size_t(K);
  if (cfa_block > 1 && !block_on) LKR_LOG("block CFA %d: %d originals for %d frames, merging the Bayer views", cfa_block, int(originals.size()), int(K));
  if (block_on) {
    const jlong need = packed_bits > 0 ? jlong(lkrl::PackedBytes(row_stride_px, h, packed_bits)) : jlong(row_stride_px) * h * 2;
    orig.reserve(size_t(K));   // fr[k].original points into it: no reallocation after this
    for (jsize k = 0; k < K && block_on; ++k) {
      if (!originals[size_t(k)].first || originals[size_t(k)].second < need) block_on = false;
      else orig.push_back({originals[size_t(k)].first, row_stride_px, packed_bits});
    }
    if (block_on) for (jsize k = 0; k < K; ++k) fr[size_t(k)].original = &orig[size_t(k)];
    else LKR_LOG("block CFA %d: an original buffer is too small, merging the Bayer views", cfa_block);
  }
  int cfa[4], crop[4] = {-1, -1, 0, 0};
  float black[4], wbv[3];
  env->GetIntArrayRegion(cfa_j, 0, 4, cfa);
  env->GetFloatArrayRegion(black_j, 0, 4, black);
  env->GetFloatArrayRegion(wb_j, 0, 3, wbv);
  if (crop_j && env->GetArrayLength(crop_j) >= 4) env->GetIntArrayRegion(crop_j, 0, 4, crop);
  lkrl::Gpu gpu;
  if (!gpu.ok()) {
    LKR_LOG("no Vulkan device");
    return nullptr;
  }
  lkrl::FullParams prm = lkrl::AppDefaults();
  prm.solve.npu_denoise = npu_denoise;
  prm.solve.no_prior = no_prior;
  prm.solve.highlight_recovery = highlight_rec && !highlight_later;
  if (highlight_later) prm.solve.highlight_desat = false;
  // x2 buffers are large and a third worker gains about 3 % on Mali (measured); debug.lkr.workers still overrides.
  if (s >= 2) {
    prm.workers = std::min(prm.workers, 2);
    prm.min_workers = 2;
    // LK-R v2 at this scale (2026-12-19, lapis day 2x): its tiles wait on the NPU prior, a third worker keeps the GPU busy
    // meanwhile (13.0 -> 12.1 s, peak 0.99 -> 1.09 GB, still under Lite's); the solver budget below still caps it.
    int hook_tile = 0, hook_align = 0;
    lkrl::TileSolverShape(s, &hook_tile, &hook_align);
    if (hook_tile > 0) prm.workers = 3;
  }
  prm.battery_saver = g_battery_saver;
  prm.solver_budget_mb = 768;   // fewer workers for long bursts; output and frames are on top of this
#ifdef __ANDROID__
  {
    char v[PROP_VALUE_MAX] = {0};
    // Digits only: a "cleared" prop (setprop x "''" leaves the two quote characters) read as 0 = one worker.
    if (__system_property_get("debug.lkr.workers", v) > 0 && v[0] >= '0' && v[0] <= '9') prm.workers = std::atoi(v);
    if (__system_property_get("debug.lkr.tilelk", v) > 0 && v[0] == '0') prm.tile_lk = false;
    if (__system_property_get("debug.lkr.phaseseed", v) > 0 && (v[0] == '0' || v[0] == '1')) prm.phase_seed = v[0] == '1';
    // A/B of the colour-difference fit: debug.lkr.cdfit = D radius, -1 = the old independent fit (read once per process).
    if (__system_property_get("debug.lkr.cdfit", v) > 0 && v[0]) setenv("LKRL_CDFIT", v, 0);
    if (__system_property_get("debug.lkr.chromasupport", v) > 0 && v[0]) setenv("LKRL_CHROMA_SUPPORT", v, 0);
    // Learned post-fit network A/B: debug.lkr.network = 1 / 0 overrides the app setting (read once per process).
    // (debug.lkr.prior is the DCT shadow-luma switch below.)
    if (__system_property_get("debug.lkr.network", v) > 0 && v[0]) setenv("LKRL_PRIOR", v, 0);
    // Long-straight-edge smoothing A/B (research): debug.lkr.longedge=1.
    if (__system_property_get("debug.lkr.longedge", v) > 0 && v[0]) setenv("LKRL_LONGEDGE", v, 0);
    // Prior device A/B: debug.lkr.priordev = NNAPI device name part ("mdla"), "none" = force the Vulkan fallback.
    if (__system_property_get("debug.lkr.priordev", v) > 0 && v[0]) setenv("LKRL_PRIOR_DEVICE", v, 0);
    // Network check: debug.lkr.priordump = file prefix (first tile's input / output / meta).
    if (__system_property_get("debug.lkr.priordump", v) > 0 && v[0]) setenv("LKRL_PRIOR_DUMP_PREFIX", v, 0);
    // A/B of the cooperative DCT prior: debug.lkr.dctold = 1 runs the previous one-block-per-invocation shaders.
    if (__system_property_get("debug.lkr.dctold", v) > 0 && v[0]) setenv("LKRL_DCT_OLD", v, 0);
    // A/B of the per-scale adjoint: debug.lkr.adjgen = 1 runs the generic (pc.s) adj build.
    if (__system_property_get("debug.lkr.adjgen", v) > 0 && v[0]) setenv("LKRL_ADJ_GENERIC", v, 0);
    // A/B of the tile-preparation prefetch: debug.lkr.noprefetch = 1 restores prepare-then-solve.
    if (__system_property_get("debug.lkr.noprefetch", v) > 0 && v[0] == '1') setenv("LKRL_NO_PREFETCH", "1", 0);
    // 2026-11-19 zipper / dots fixes A/B: debug.lkr.zipfix=0 turns all off (MHC start, no tdet gate, no dln /
    // axn / gcf); single switches debug.lkr.rcd (2 GPU, 1 CPU, 0 MHC), .tdgate, .dln, .axn, .gcf.
    if (__system_property_get("debug.lkr.zipfix", v) > 0 && v[0] == '0') {
      setenv("LKRL_RCD", "0", 0); setenv("LKRL_TDGATE", "0", 0); setenv("LKRL_DLN", "0", 0); setenv("LKRL_GCF", "0", 0); setenv("LKRL_CANC", "0", 0);
    }
    if (__system_property_get("debug.lkr.rcd", v) > 0 && v[0]) setenv("LKRL_RCD", v, 0);
    if (__system_property_get("debug.lkr.align2", v) > 0 && v[0] && v[0] != '-') setenv("LKRL_ALIGN2", v, 1);
    else unsetenv("LKRL_ALIGN2");
    if (__system_property_get("debug.lkr.tdgate", v) > 0 && v[0]) setenv("LKRL_TDGATE", v, 0);
    if (__system_property_get("debug.lkr.tdresid", v) > 0 && v[0]) setenv("LKRL_TDRESID", v, 0);
    if (__system_property_get("debug.lkr.dln", v) > 0 && v[0]) setenv("LKRL_DLN", v, 0);
    if (__system_property_get("debug.lkr.axn", v) > 0 && v[0]) setenv("LKRL_AXN", v, 0);
    if (__system_property_get("debug.lkr.gcf", v) > 0 && v[0]) setenv("LKRL_GCF", v, 0);
    if (__system_property_get("debug.lkr.canc", v) > 0 && v[0]) setenv("LKRL_CANC", v, 0);
    if (__system_property_get("debug.lkr.wien", v) > 0 && v[0]) setenv("LKRL_WIEN", v, 0);
    if (__system_property_get("debug.lkr.geq", v) > 0 && v[0]) setenv("LKRL_GEQ", v, 0);
    if (__system_property_get("debug.lkr.sched", v) > 0 && v[0] && v[0] != '-') setenv("LKRL_SCHEDULE", v, 1);
    else unsetenv("LKRL_SCHEDULE");
    // Speed A/B (2026-11-20): debug.lkr.coarsethr = coarse alignment threads ("-" = default).
    if (__system_property_get("debug.lkr.coarsethr", v) > 0 && v[0] && v[0] != '-') setenv("LKRL_COARSE_THR", v, 1);
    // Generic A/B (headless benchmarks): debug.lkr.env / debug.lkr.env2 = "LKRL_X=1,LKRL_Y=0" (overrides; LKRL_* only).
    ApplyLkrEnvProps();
    // Blown-highlight neutralise A/B: debug.lkr.hlold=1 = the old all-channels-clipped rule (pink / yellow).
    if (__system_property_get("debug.lkr.hlold", v) > 0 && v[0] == '1') setenv("LKRL_HL_OLD", "1", 0);
    // A/B for GPU-specific output (Adreno 650 pink LK-R, 2026-11-27): 1 = CPU finish (FinishLook).
    if (__system_property_get("debug.lkr.fincpu", v) > 0 && v[0] == '1') setenv("LKRL_FIN_CPU", "1", 0);
    // Highlight reconstruction A/B: debug.lkr.hlrec = 0 off (read once per process).
    if (__system_property_get("debug.lkr.hlrec", v) > 0 && v[0]) setenv("LKRL_HL_REC", v, 0);
    // A/B of the DCT look: debug.lkr.fb = 0 no DCT pass; debug.lkr.prior = 1 / 0 forces shadow-luma denoise on / off.
    if (__system_property_get("debug.lkr.fb", v) > 0 && v[0]) setenv("LKRL_FB", v, 0);
    // A/B of the coarse LK iteration cap: debug.lkr.coarseit = 40 restores the old cap.
    if (__system_property_get("debug.lkr.coarseit", v) > 0 && v[0]) setenv("LKRL_COARSE_IT", v, 0);
  }
#endif
  const NoiseModelRef noise_model = g_noise_model;
  g_noise_model = {};
  if (!noise_model.path.empty() && noise_model.iso > 0) {
    // Same mix as HDR+ (RawNoiseModel.combineNoise): model prior, this burst's fit as evidence.
    prm.noise_refine = [noise_model](float* a, float* b, int bins) {
      const auto model = rawlens_noise::fit(rawlens_noise::loadSamples(noise_model.path));
      if (!model.supports(noise_model.iso)) {
        LKR_LOG("noise: learned model untrained at ISO %.0f, burst fit a=%.3g b=%.3g", noise_model.iso, *a, *b);
        return false;
      }
      const bool ok = std::isfinite(*a) && std::isfinite(*b) && *a >= 0 && *b >= 0;
      const auto c = rawlens_noise::combine(model, noise_model.iso, *a, *b, bins, ok);
      if (!(std::isfinite(c.a) && std::isfinite(c.b) && c.a >= 0 && c.b >= 0)) return false;
      LKR_LOG("noise: burst a=%.3g b=%.3g (%d bins) + learned (ISO %.0f, %d samples) -> a=%.3g b=%.3g w=%.2f",
              *a, *b, bins, noise_model.iso, model.samples, c.a, c.b, c.w);
      *a = c.a;
      *b = c.b;
      return true;
    };
  }
  prm.s = s;
  if (block_on) {
    prm.cfa_block = cfa_block;
    LKR_LOG("block CFA %d: fitting the sensor's own samples (%d frames)", cfa_block, int(K));
  }
  prm.exposure.swap(g_exposure);
  g_exposure.clear();
  if (!prm.exposure.empty() && prm.exposure.size() != size_t(K)) {
    LKR_LOG("hdr: %d exposures for %d frames, ignored", int(prm.exposure.size()), int(K));
    prm.exposure.clear();
  }
  prm.solve.dct_prior = dct;
#ifdef __ANDROID__
  {   // A/B: debug.lkr.prior = 1 / 0 forces the shadow-luma DCT denoise on / off
    char pv[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.lkr.prior", pv) > 0 && pv[0]) prm.solve.dct_prior = pv[0] == '1';
  }
#endif
  prm.tile = tile;
  prm.overlap = overlap;
#ifdef __ANDROID__
  {   // A/B: debug.lkr.tile = LR tile edge (overlap unchanged)
    char tv[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.lkr.tile", tv) > 0 && std::atoi(tv) >= 128) prm.tile = std::atoi(tv);
    if (__system_property_get("debug.lkr.overlap", tv) > 0 && std::atoi(tv) >= 8) prm.overlap = std::atoi(tv);
  }
#endif
  prm.crop_x = crop[0];
  prm.crop_y = crop[1];
  prm.crop_w = crop[2];
  prm.crop_h = crop[3];
  if (tuning_j) {   // LK-R Lite v2 Lab (Settings -> Merge): finite entries override the defaults
    std::vector<float> tv(size_t(env->GetArrayLength(tuning_j)));
    if (!tv.empty()) env->GetFloatArrayRegion(tuning_j, 0, jsize(tv.size()), tv.data());
    lkrl::ApplyTuning(tv.data(), int(tv.size()), &prm);
    int n = 0;
    for (float f : tv) n += std::isfinite(f) ? 1 : 0;
    if (n) LKR_LOG("LK-R Lite v2 Lab: %d overridden setting(s)", n);
  }
#ifdef __ANDROID__
  {  // A/B switches for device benchmarks: adb shell setprop debug.lkr.gather 1
    char v[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.lkr.gather", v) > 0 && v[0] == '1') prm.solve.gather = true;
    if (__system_property_get("debug.lkr.tk", v) > 0) prm.solve.temporal_k = float(std::atof(v));
    if (__system_property_get("debug.lkr.mp", v) > 0) prm.solve.mean_preserve = std::atoi(v);
    if (__system_property_get("debug.lkr.rgather", v) > 0) prm.solve.robust_gather = v[0] != '0';
    if (__system_property_get("debug.lkr.mev", v) > 0) prm.solve.motion_every = std::atoi(v);
    if (__system_property_get("debug.lkr.pack", v) > 0) prm.solve.pack_taps = v[0] != '0';
    if (__system_property_get("debug.lkr.half", v) > 0) prm.solve.half_taps = v[0] != '0';
    if (__system_property_get("debug.lkr.quad", v) > 0) prm.solve.quad = v[0] != '0';
    if (__system_property_get("debug.lkr.korder", v) > 0) prm.solve.frame_inner = std::atoi(v);
    if (__system_property_get("debug.lkr.tdet", v) > 0) prm.solve.temporal_det_once = v[0] != '0';
    if (__system_property_get("debug.lkr.wskip", v) > 0) prm.solve.weight_skip = v[0] != '0';
    if (__system_property_get("debug.lkr.jfuse", v) > 0) prm.solve.jac_fuse = v[0] != '0';
    if (__system_property_get("debug.lkr.rob", v) > 0 && v[0] == '0') prm.solve.robust = false;
    if (__system_property_get("debug.lkr.guide", v) > 0) prm.solve.guide_confidence = float(std::atof(v));   // 0 = residual confidence
    if (__system_property_get("debug.lkr.eq", v) > 0 && v[0] == '0') prm.solve.equalize_noise = false;
    if (__system_property_get("debug.lkr.loc", v) > 0 && v[0] == '0') prm.solve.local_block = 0;
  }
#endif
  LKR_LOG("adjoint: %s", prm.solve.gather ? "gather" : "scatter");
#ifdef __ANDROID__
  {
    char v[PROP_VALUE_MAX] = {0};
    // On by default so field logs (devices without adb) show where GPU time goes:
    // two timestamps per dispatch, results unchanged. "0" switches it off.
    if (!(__system_property_get("debug.lkr.profile", v) > 0 && v[0] == '0')) gpu.profile(true);
  }
#endif

  const float backend = !no_prior && prm.solve.dct_prior ? 4.f : 0.f;
  float* direct = nullptr;
  prm.out_alloc = [&](int oww, int ohh) -> float* {
    if (out_w_req > 0 && out_h_req > 0 && (out_w_req != oww || out_h_req != ohh)) return nullptr;   // 1.5x resamples
    return direct = static_cast<float*>(std::calloc(size_t(oww) * ohh * 3, sizeof(float)));
  };
  const lkrl::PriorFactory make;
  std::vector<float> rgb;
  int ow = 0, oh = 0;
  lkrl::FullStats st;
  std::string err;
  // A GPU hang (Gpu::submit 20 s cap) abandons that device; the merge reruns once on a fresh one, where the UNet /
  // learned-rejection convs take the UNET_SAFE build (Gpu::vkNetUnsafe after a hang). Never DCT instead.
  const int hangs0 = lkrl::Gpu::HangCount();
  std::unique_ptr<lkrl::Gpu> fresh;
  lkrl::Gpu* g = &gpu;
  bool merged = false;
  for (int attempt = 0; attempt < 2 && !merged; ++attempt) {
    merged = lkrl::MergeFull(g, fr, w, h, cfa, black, white, {wbv[0], wbv[1], wbv[2]}, prm, make, &rgb, &ow, &oh, &st, &err);
    if (merged || attempt > 0 || lkrl::Gpu::HangCount() == hangs0) break;
    LKR_LOG("merge hit a GPU hang (%s): retrying on a fresh device with the safe UNet build", err.c_str());
    std::free(direct); direct = nullptr; rgb.clear(); ow = oh = 0; st = lkrl::FullStats(); err.clear();
    fresh.reset(new lkrl::Gpu);
    if (!fresh->ok()) break;
    if (gpu.profiling()) fresh->profile(true);
    g = fresh.get();
  }
  if (!merged) {
    LKR_LOG("merge failed: %s", err.c_str());
    std::free(direct);
    return nullptr;
  }
  // Zoom 1.5x: the x2 solve of the crop is larger than the requested output
  // (sensor size): exact area-average down to it.
  if (out_w_req > 0 && out_h_req > 0 && (out_w_req != ow || out_h_req != oh)) {
    std::vector<float> small;
    lkrl::AreaResampleRgb(rgb, ow, oh, out_w_req, out_h_req, &small);
    LKR_LOG("resampled %dx%d -> %dx%d", ow, oh, int(out_w_req), int(out_h_req));
    rgb.swap(small);
    ow = out_w_req;
    oh = out_h_req;
  }
  const size_t bytes = direct ? size_t(ow) * oh * 12 : rgb.size() * 4;
  void* out = direct;
  if (!out) {
    out = std::malloc(bytes);
    if (!out) return nullptr;
    std::memcpy(out, rgb.data(), bytes);
    std::vector<float>().swap(rgb);
  }
  if (stats_j && env->GetArrayLength(stats_j) >= 15) {
    const float sv[15] = {float(st.tiles), st.sigma, st.a, st.b, float(st.ms_noise), float(st.ms_coarse),
                          float(st.ms_tiles), float(st.ms_gpu), float(st.ms_prior), float(st.ms_total),
                          float(st.prior_calls), float(ow), float(oh), backend, st.hdr_white};
    env->SetFloatArrayRegion(stats_j, 0, 15, sv);
  }
  if (st.hdr_white > 1.0f) LKR_LOG("hdr: white %.3f (output level of the clip)", st.hdr_white);
  if (!st.gpu_profile.empty())
    LKR_LOG("gpu profile (sum of %d workers, ms): %s", st.workers, st.gpu_profile.c_str());
  LKR_LOG("mode: %s", backend != 0.0f ? "DCT x-step" : "no prior");
  LKR_LOG("look: prior %.2f grain %.2f (sigma %.5f)", st.prior_gain, st.grain, st.sigma);
  LKR_LOG("merge %dx%d s=%d K=%d tiles %d: noise %.0f coarse %.0f tiles %.0f (gpu %.0f prior %.0f) total %.0f ms",
          ow, oh, s, int(K), st.tiles, st.ms_noise, st.ms_coarse, st.ms_tiles, st.ms_gpu, st.ms_prior, st.ms_total);
  LKR_LOG("reference frame %d (sharpest)", st.ref_index);
  LKR_LOG("workers %d, tile sums: solve %.0f (gpu %.0f prior %.0f init %.0f finish %.0f other %.0f) prep %.0f (load %.0f) blend %.0f | setup %.0f wait %.0f ms",
          st.workers, st.ms_solve, st.ms_gpu, st.ms_prior, st.ms_init, st.ms_finish,
          st.ms_solve - st.ms_gpu - st.ms_prior - st.ms_init - st.ms_finish, st.ms_prep, st.ms_load, st.ms_blend, st.ms_setup, st.ms_wait);
  const auto& gs = st.gpu_stats;
  LKR_LOG("GPU host totals: alloc %llu (%.1f MiB cumulative, %.1f MiB summed peaks) %.1f ms; pipelines %llu %.1f ms; sets %llu %.1f ms",
          (unsigned long long)gs.allocations, gs.allocated_bytes / 1048576.0, gs.peak_bytes / 1048576.0, gs.alloc_ms,
          (unsigned long long)gs.pipelines, gs.pipeline_ms, (unsigned long long)gs.sets, gs.sets_ms);
  LKR_LOG("GPU work totals: submissions %llu dispatches %llu copies %llu; record %.1f queue %.1f fenceWait %.1f coherency %.1f query %.1f ms",
          (unsigned long long)gs.submissions, (unsigned long long)gs.dispatches, (unsigned long long)gs.copies,
          gs.record_ms, gs.queue_ms, gs.wait_ms, gs.coherency_ms, gs.query_ms);

  jobject buf = env->NewDirectByteBuffer(out, jlong(bytes));
  if (!buf) std::free(out);
  return buf;
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL Java_com_matthew_rawlens_LkrBridge_nativeLastProfile(
    JNIEnv* env, jclass) {
  const std::string profile = std::move(g_last_profile);
  g_last_profile.clear();
  return env->NewStringUTF(profile.c_str());
}

extern "C" JNIEXPORT jdouble JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSharpness(
    JNIEnv* env, jclass, jobject src, jint w, jint h, jint stride, jintArray cfa_j, jfloatArray black_j) {
  const auto* raw = src ? static_cast<const uint16_t*>(env->GetDirectBufferAddress(src)) : nullptr;
  if (!raw || w < 4 || h < 4 || stride < w ||
      env->GetDirectBufferCapacity(src) < (jlong(stride) * (h - 1) + w) * 2 ||
      !cfa_j || env->GetArrayLength(cfa_j) != 4 || !black_j || env->GetArrayLength(black_j) != 4)
    return NAN;
  int cfa[4]; float black[4];
  env->GetIntArrayRegion(cfa_j, 0, 4, cfa);
  env->GetFloatArrayRegion(black_j, 0, 4, black);
  return lkrl::RawSharpness(raw, w, h, stride, cfa, black);
}

extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_LkrBridge_nativeMerge(
    JNIEnv* env, jclass, jobjectArray frames, jint w, jint h, jint row_stride_px, jintArray cfa, jfloatArray black,
    jfloat white, jfloatArray wb, jint s, jint tile, jint overlap, jintArray crop, jboolean dct,
    jfloatArray stats, jfloatArray tuning,
    jint out_w, jint out_h) {
  return Merge(env, frames, w, h, row_stride_px, cfa, black, white, wb, s, tile, overlap, crop, dct, stats, tuning, out_w,
               out_h);
}

// Settings -> Merge -> "Network" (learned post-fit prior on the NPU). Turning it on compiles the NPU
// model in the background so the next merge does not wait for it.
// HR tile edges the prior is compiled for at camera open: the merge's own auto tile size (AutoTileSize)
// for the main 4080 x 3060 mode, 1x full frame and 2x zoom (half-size crop). Other sizes compile on
// their first merge. (Fixed 416 / 640 went stale when the 1x grid was fitted to the frame: 424.)
static std::vector<int> PrewarmTileEdges() {
  return {lkrl::AutoTileSize(4080, 3060, 1, 16, 4), 2 * lkrl::AutoTileSize(2040, 1530, 2, 16, 2)};
}

// LR tile edge the merge picks for a w x h frame at scale s (as prewarm): the LK-R HDR Auto rule
// (LkrHdrDecision) uses one tile's area as the smallest clipped region worth short frames.
extern "C" JNIEXPORT jint JNICALL Java_com_matthew_rawlens_LkrBridge_nativeAutoTileSize(JNIEnv*, jclass, jint w, jint h,
                                                                                       jint s) {
  return lkrl::AutoTileSize(w, h, s, 16, s >= 2 ? 2 : 4);
}

// Learned rejection weights model; null = off.
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetWnet(JNIEnv* env, jclass, jstring path) {
  if (!path) { lkrl::WnetConfigure(nullptr); return; }
  const char* c = env->GetStringUTFChars(path, nullptr);
  lkrl::WnetConfigure(c);
  if (c) env->ReleaseStringUTFChars(path, c);
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetPrior(JNIEnv*, jclass, jboolean enabled) {
  const bool on = enabled == JNI_TRUE;
  const bool was = lkrl::PriorEnabled();
  lkrl::PriorSetEnabled(on);
  if (on && !was && !lkrl::NpuDenoiseEnabled())
    std::thread([] {
      std::string err;
      for (int t : PrewarmTileEdges())
        if (!lkrl::PriorPrewarm(t, t, &err)) { __android_log_print(ANDROID_LOG_WARN, "LkrPrior", "prewarm %d: %s", t, err.c_str()); break; }
    }).detach();
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetNpuDenoise(
    JNIEnv*, jclass, jboolean enabled, jboolean no_prior) {
  g_npu_denoise = enabled == JNI_TRUE;
  g_no_prior = no_prior == JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetDenoiseStrength(JNIEnv*, jclass, jfloat mu) {
  lkrl::SetUnetStrength(float(mu));
}

// Battery saver for the merges of the calling thread (see g_battery_saver).
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetBatterySaver(
    JNIEnv*, jclass, jboolean enabled) {
  g_battery_saver = enabled == JNI_TRUE;
}

// Highlight recovery for the NEXT merge on the calling thread (see g_highlight_rec).
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetHighlightRecovery(
    JNIEnv*, jclass, jboolean enabled) {
  g_highlight_rec = enabled == JNI_TRUE;
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetHighlightLater(
    JNIEnv*, jclass, jboolean later) {
  g_highlight_later = later == JNI_TRUE;
}

// Block-CFA add-on for the next merge on the calling thread: block 2 (Quad) / 4 (4x4) and one direct
// buffer per frame (in merge order) with the sensor's own samples, laid out and packed like the frames
// the merge is given (those are then Bayer views of them). block 1 / null = off. The buffers must stay
// alive until that merge returns.
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetCfaBlock(JNIEnv* env, jclass, jint block,
                                                                                     jobjectArray originals) {
  g_cfa_block = 1;
  g_originals.clear();
  if (block <= 1 || !originals) return;
  for (jsize k = 0, n = env->GetArrayLength(originals); k < n; ++k) {
    jobject b = env->GetObjectArrayElement(originals, k);
    g_originals.emplace_back(b ? static_cast<const uint16_t*>(env->GetDirectBufferAddress(b)) : nullptr,
                             b ? env->GetDirectBufferCapacity(b) : 0);
    if (b) env->DeleteLocalRef(b);
  }
  g_cfa_block = block;
}

// HDR bracket exposures (ExposureTime x ISO, any common unit) for the next merge on the calling thread,
// one per frame in merge order, frame 0 = reference; null = normal merge.
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetExposures(JNIEnv* env, jclass,
                                                                                      jfloatArray ex) {
  g_exposure.clear();
  if (!ex) return;
  g_exposure.resize(size_t(env->GetArrayLength(ex)));
  if (!g_exposure.empty()) env->GetFloatArrayRegion(ex, 0, jsize(g_exposure.size()), g_exposure.data());
}

// Learned noise model for the next merge on the calling thread (path null = none).
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetNoiseModel(JNIEnv* env, jclass,
                                                                                       jstring path, jfloat iso) {
  g_noise_model = {};
  if (!path || !(iso > 0)) return;
  const char* c = env->GetStringUTFChars(path, nullptr);
  if (c) {
    g_noise_model = {std::string(c), float(iso)};
    env->ReleaseStringUTFChars(path, c);
  }
}

// Native defaults of the LK-R Lite v2 Lab table (lkr_tuning.h), shown by the app's sliders.
#ifdef LKRV2_HOOK
namespace lkrv2 { bool Install(const char* model); void Prewarm(lkrl::Gpu* gpu); }
#endif
// LK-R Lite v2 tile solver (tools/merge/lkr-v2, 2026-12-18): replaces Lite's solver, one call per scale (1x, 2x). model = the files' common path (<model>.txt,
// .hgf.bin). Call after nativeSetCacheDir. false = not built in or the model did not load: Lite stays.
extern "C" JNIEXPORT jboolean JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetV2(JNIEnv* env, jclass, jstring model) {
#ifdef LKRV2_HOOK
  auto str = [&](jstring j) { std::string r; if (j) { const char* c = env->GetStringUTFChars(j, nullptr); if (c) { r = c; env->ReleaseStringUTFChars(j, c); } } return r; };
  const std::string m = str(model);
  char off[PROP_VALUE_MAX] = {};   // adb shell setprop debug.lkr.v2 0: Lite's solver (A/B; read once per process)
  if (__system_property_get("debug.lkr.v2", off) > 0 && std::strcmp(off, "0") == 0) {
    LKR_PLATFORM_LOG("LK-R Lite v2 off (debug.lkr.v2=0): Lite solver");
    return JNI_FALSE;
  }
  const bool ok = lkrv2::Install(m.c_str());
  LKR_PLATFORM_LOG(("LK-R Lite v2 tile solver " + std::string(ok ? "installed" : "NOT installed") + ": " + m).c_str());
  return ok ? JNI_TRUE : JNI_FALSE;
#else
  (void)env; (void)model;
  return JNI_FALSE;
#endif
}

extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeSetCacheDir(JNIEnv* env, jclass, jstring dir) {
  if (!dir) return;
  const char* c = env->GetStringUTFChars(dir, nullptr);
  if (c) {
    lkrl::Gpu::SetPipelineCacheFile(std::string(c) + "/lkrl_pipelines.bin");
    lkrl::UnetSetCacheDir(c);
    env->ReleaseStringUTFChars(dir, c);
  }
}

extern "C" JNIEXPORT jfloatArray JNICALL Java_com_matthew_rawlens_LkrBridge_nativeTuningDefaults(JNIEnv* env, jclass) {
  const std::vector<float> v = lkrl::TuningDefaults();
  jfloatArray a = env->NewFloatArray(jsize(v.size()));
  if (a) env->SetFloatArrayRegion(a, 0, jsize(v.size()), v.data());
  return a;
}

// Staged merge: frames come from nativeStage (rows of `w` samples, packed at packed_bits or plain when 0).
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_LkrBridge_nativeMergeStaged(
    JNIEnv* env, jclass, jobjectArray frames, jint w, jint h, jint packed_bits, jintArray cfa, jfloatArray black,
    jfloat white, jfloatArray wb, jint s, jint tile, jint overlap, jintArray crop, jboolean dct,
    jfloatArray stats, jfloatArray tuning,
    jint out_w, jint out_h) {
  return Merge(env, frames, w, h, w, cfa, black, white, wb, s, tile, overlap, crop, dct, stats, tuning, out_w, out_h,
               packed_bits);
}

// Copies one RAW16 frame out of its camera buffer into malloc memory, rows tight (w samples).
// bits 1..15: packed losslessly at that depth (lkr_pack.h); null when a sample needs more bits or
// memory is short. bits >= 16: plain uint16. Freed with free() (SrpBridge.nativeFreeDirect).
extern "C" JNIEXPORT jobject JNICALL Java_com_matthew_rawlens_LkrBridge_nativeStage(
    JNIEnv* env, jclass, jobject src, jint w, jint h, jint row_stride_px, jint bits) {
  const void* p = src ? env->GetDirectBufferAddress(src) : nullptr;
  const jlong cap = src ? env->GetDirectBufferCapacity(src) : 0;
  if (!p || w <= 0 || h <= 0 || row_stride_px < w || bits < 1 ||
      cap < (jlong(row_stride_px) * (h - 1) + w) * 2)
    return nullptr;
  const uint16_t* s16 = static_cast<const uint16_t*>(p);
  if (bits >= 16) {
    const size_t bytes = size_t(w) * h * 2;
    uint16_t* d = static_cast<uint16_t*>(std::malloc(bytes));
    if (!d) return nullptr;
    for (int y = 0; y < h; ++y) std::memcpy(d + size_t(y) * w, s16 + size_t(y) * row_stride_px, size_t(w) * 2);
    return env->NewDirectByteBuffer(d, jlong(bytes));
  }
  const size_t bytes = lkrl::PackedBytes(w, h, bits);
  uint8_t* d = static_cast<uint8_t*>(std::malloc(bytes));
  if (!d) return nullptr;
  if (!lkrl::PackRows(s16, w, h, row_stride_px, bits, d)) {
    std::free(d);
    return nullptr;
  }
  return env->NewDirectByteBuffer(d, jlong(bytes));
}

// Desktop Kotlin CLI (tools/lkr-pipeline, com.rawlens.lkrpipeline.LkrBridge): same entry.
extern "C" JNIEXPORT jobject JNICALL Java_com_rawlens_lkrpipeline_LkrBridge_nativeMerge(
    JNIEnv* env, jclass, jobjectArray frames, jint w, jint h, jint row_stride_px, jintArray cfa, jfloatArray black,
    jfloat white, jfloatArray wb, jint s, jint tile, jint overlap, jintArray crop, jboolean dct,
    jfloatArray stats) {
  return Merge(env, frames, w, h, row_stride_px, cfa, black, white, wb, s, tile, overlap, crop, dct, stats, nullptr, 0, 0);
}


// Camera-open prewarm (2026-11-14): compile every LK-R Lite pipeline into the persistent cache
// (dir/lkrl_pipelines.bin) off the capture path, so the first merge's workers start warm. Returns
// the wall ms, -1 when no Vulkan device. Call from a low-priority background thread.
extern "C" JNIEXPORT jlong JNICALL Java_com_matthew_rawlens_LkrBridge_nativePrewarm(JNIEnv* env, jclass, jstring dir) {
  if (dir) {
    const char* c = env->GetStringUTFChars(dir, nullptr);
    if (c) {
      lkrl::Gpu::SetPipelineCacheFile(std::string(c) + "/lkrl_pipelines.bin");
      // The NPU dispatch-link folder lives here too. Without it the prewarm's NPU compile failed ("no LiteRT dispatch
      // folder") and the cached failure sent every merge of the session to the Vulkan UNet: 1x full 16 fr 16 -> 34 s +
      // (2026-12-08, user's 50 s shot). Set before UnetPrewarm.
      lkrl::UnetSetCacheDir(c);
      env->ReleaseStringUTFChars(dir, c);
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  {
    lkrl::Gpu gpu;   // the destructor writes the pipeline cache blob to the file
    if (!gpu.ok()) return -1;
    lkrl::Solver solver(&gpu);   // creates all pipelines
    if (!solver.ok()) return -1;
#ifdef LKRV2_HOOK
    lkrv2::Prewarm(&gpu);   // v2's pipelines too (when nativeSetV2 installed it)
#endif
  }
  ApplyLkrEnvProps();
  if (lkrl::UnetDefaultOn(2) || lkrl::UnetDefaultOn(1)) lkrl::UnetPrewarm();   // in-loop UNet: LiteRT compile + first run (~1.4 s) now
  {   // learned prior: compile for the NPU now (app tile 512 -> 512 px at 1x, 1024 px at 2x)
    char v[PROP_VALUE_MAX] = {0};
    if (__system_property_get("debug.lkr.network", v) > 0 && v[0]) setenv("LKRL_PRIOR", v, 0);
    const bool denoise = lkrl::NpuDenoiseEnabled();
    if (denoise || lkrl::PriorEnabled()) {
      std::string err;
      for (int t : PrewarmTileEdges())
        if (!lkrl::PriorPrewarm(t, t, &err, denoise)) { __android_log_print(ANDROID_LOG_WARN, "LkrLite", "prior prewarm %d: %s", t, err.c_str()); break; }
    }
  }
  return jlong(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

// Shutter priority: see lkrl_capture_gate.h.
extern "C" JNIEXPORT jlong JNICALL Java_com_matthew_rawlens_LkrBridge_nativeBeginShot(JNIEnv*, jclass) {
  return jlong(lkrl::capture_gate().begin());
}
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeEndShot(JNIEnv*, jclass, jlong token) {
  lkrl::capture_gate().finish(int64_t(token));
}
extern "C" JNIEXPORT void JNICALL Java_com_matthew_rawlens_LkrBridge_nativeStopMerge(JNIEnv*, jclass, jboolean stop) {
  lkrl::merge_stop().store(stop == JNI_TRUE);
}
// Finished tiles of the running merge in percent, -1 when none runs.
extern "C" JNIEXPORT jint JNICALL Java_com_matthew_rawlens_LkrBridge_nativeTilePercent(JNIEnv*, jclass) {
  return jint(lkrl::tile_progress().load(std::memory_order_relaxed));
}
