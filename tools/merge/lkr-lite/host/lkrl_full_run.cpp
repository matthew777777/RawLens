// SPDX-License-Identifier: Apache-2.0
// Desktop full-frame / region run through the same MergeFull path the app uses.
//   lkr_full_run BURST_DIR OUT.dng [--s 1 --tile 0(auto) --overlap 16 --crop W H --frames K]
#include <dirent.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

#include "lkrl_full.h"
#include "lkrl_pack.h"
#include "lkrl_tuning.h"
#ifndef LKRV2_APACHE   // the Apache-only v2 build (tools/merge/lkr-v2 lkrv2_apache) has no Lite UNet / learned rejection
#include "lkrl_unet.h"
#endif
#include "srp_dng.h"

#ifdef LKRL_TORCH_PRIOR
lkrl::PriorFactory LoadTorchPrior(const std::string& checkpoint);
#endif

// ExposureTime (33434, RATIONAL) x ISO (34855, SHORT) from IFD0 of a little-endian DNG; 0 if absent.
static double DngExposure(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return 0.0;
  auto rd = [&](long off, void* d, size_t n) { return std::fseek(f, off, SEEK_SET) == 0 && std::fread(d, 1, n, f) == n; };
  uint8_t h[8];
  double t = 0.0, iso = 0.0;
  if (rd(0, h, 8) && h[0] == 'I' && h[1] == 'I') {
    uint32_t ifd; std::memcpy(&ifd, h + 4, 4);
    uint16_t n = 0;
    if (rd(long(ifd), &n, 2))
      for (int i = 0; i < n; ++i) {
        uint8_t e[12];
        if (!rd(long(ifd) + 2 + 12 * i, e, 12)) break;
        uint16_t tag, type; uint32_t cnt, val;
        std::memcpy(&tag, e, 2); std::memcpy(&type, e + 2, 2); std::memcpy(&cnt, e + 4, 4); std::memcpy(&val, e + 8, 4);
        if (tag == 33434 && type == 5) { uint32_t r[2]; if (rd(long(val), r, 8) && r[1]) t = double(r[0]) / r[1]; }
        if (tag == 34855) iso = type == 3 ? double(val & 0xffff) : double(val);
      }
  }
  std::fclose(f);
  return t > 0 ? t * (iso > 0 ? iso : 1.0) : 0.0;
}

#ifdef LKRL_BLOCK_CFA
void BlockBayerView(uint16_t* px, int w, int h, int block, int order);   // host/block_view.cpp (GPL, rawr)
#endif

#ifdef LKRV2_HOOK
namespace lkrv2 { void InstallFromEnv(); }   // tools/merge/lkr-v2 lkrv2_full_run: LK-R Lite v2 tile solver (LKRV2_MODEL)
#endif

int main(int argc, char** argv) {
#ifdef LKRV2_HOOK
  lkrv2::InstallFromEnv();
#endif
  if (const char* pc = std::getenv("LKRL_PCACHE")) lkrl::Gpu::SetPipelineCacheFile(pc);   // app-like warm pipelines
#ifdef LKRL_APP_MODELS
  // Same networks as the app (2026-12-05): models from app/src/main/assets/models unless LKRL_APP_MODELS=0;
  // the LKRL_UNET*_BIN / LKRL_WNET environment variables still override.
#ifndef LKRV2_APACHE
  if (!(std::getenv("LKRL_APP_MODELS") && std::atoi(std::getenv("LKRL_APP_MODELS")) == 0)) {
    const std::string md = LKRL_APP_MODELS;
    auto has = [](const std::string& f) { FILE* x = std::fopen(f.c_str(), "rb"); if (x) std::fclose(x); return x != nullptr; };
#ifdef __ANDROID__
    // Phone CLI: the NPU models too (as LkrMerge.configureUnet), unless LKRL_CLI_NPU=0.
    const bool npu = !(std::getenv("LKRL_CLI_NPU") && std::getenv("LKRL_CLI_NPU")[0] == '0');
    auto tf = [&](const char* b) { const std::string f = md + "/" + b + ".tflite"; return npu && has(f) ? f : std::string(); };
    const std::string t2 = tf("lkr_unet"), t1 = tf("lkr_unet1");
#else
    const std::string t2, t1;
#endif
    if (has(md + "/lkr_unet.bin")) lkrl::UnetConfigure(2, t2.empty() ? nullptr : t2.c_str(), (md + "/lkr_unet.bin").c_str());
    if (has(md + "/lkr_unet1.bin")) lkrl::UnetConfigure(1, t1.empty() ? nullptr : t1.c_str(), (md + "/lkr_unet1.bin").c_str());
    if (has(md + "/lkr_wnet.bin")) lkrl::WnetConfigure((md + "/lkr_wnet.bin").c_str());
  }
#endif
#endif
  if (argc < 3) {
    std::fprintf(stderr,
#ifdef LKRV2_HOOK
                 "LK-R Lite v2 (the app's merge; LKRV2_MODEL=lite runs the old LK-R Lite solver)\n"
#else
                 "LK-R Lite (reference)\n"
#endif
                 "usage: %s BURST_FOLDER OUT.dng [--s 1|2] [--crop W H] [--at X Y] [--frames N] [--reference N] [--hdr 0|1]\n"
                 "       [--workers N] [--tile N] [--overlap N] [--tune INDEX=VALUE ...]   (Lab table, lkrl_tuning.h)\n", argv[0]);
    return 2;
  }
  std::string in = argv[1], outp = argv[2];
  lkrl::FullParams prm = lkrl::AppDefaults();
  bool dct_prior = false;
  bool repeat_reference = false;
  int frames_max = 0;
  int reference = 0;
  int pack_bits = 0;
  bool profile = false;
  int hdr_mode = 1;
  std::string model_error_path, learned_prior;
  int block_cfa = 0, block_src_w = 0, block_src_h = 0;   // --block-raw10: original block-CFA frames (MIPI RAW10)
  bool bin_quad = false;
  if (const char* v = std::getenv("LKRL_PHASE_SEED")) prm.phase_seed = std::atoi(v) != 0;
  for (int i = 3; i < argc; ++i) {
    std::string k = argv[i];
    auto nx = [&] { return std::atoi(argv[++i]); };
    if (k == "--s") prm.s = nx(); else if (k == "--tile") prm.tile = nx();
    else if (k == "--overlap") prm.overlap = nx();
    else if (k == "--tune") {   // the app's Lab table: INDEX=VALUE (lkrl_tuning.h), repeatable
      int ti = -1; float tv = 0;
      if (i + 1 >= argc || std::sscanf(argv[++i], "%d=%f", &ti, &tv) != 2 || ti < 0 || ti >= lkrl::kTuningCount) {
        std::fprintf(stderr, "--tune needs INDEX=VALUE, index 0..%d (lkrl_tuning.h)\n", int(lkrl::kTuningCount) - 1); return 2;
      }
      std::vector<float> t(lkrl::kTuningCount, NAN); t[size_t(ti)] = tv;
      lkrl::ApplyTuning(t.data(), int(t.size()), &prm);
    }
    else if (k == "--frames") frames_max = nx();
    else if (k == "--out-div") prm.out_div = nx();   // 2: half-size output (200 MP fit -> 50 MP)
    else if (k == "--block-raw10") { block_cfa = nx(); block_src_w = nx(); block_src_h = nx(); }
    else if (k == "--bin-quad") bin_quad = true;   // 4x4 input: 2x2 sums inside each block -> half-size Quad (block 2)
    else if (k == "--crop") { prm.crop_w = nx(); prm.crop_h = nx(); }
    else if (k == "--at") { prm.crop_x = nx(); prm.crop_y = nx(); }
    else if (k == "--pgain") { prm.solve.prior_gain = float(std::atof(argv[++i])); prm.auto_look = false; }
    else if (k == "--grain") { prm.solve.grain = float(std::atof(argv[++i])); prm.auto_look = false; }
    else if (k == "--repeat-reference") repeat_reference = nx() != 0;
    else if (k == "--no-prior") prm.solve.no_prior = true;
    else if (k == "--prior") {
      if (i + 1 >= argc || (std::string(argv[i + 1]) != "0" && std::string(argv[i + 1]) != "1")) {
        std::fprintf(stderr, "--prior requires 0 or 1\n"); return 2;
      }
      dct_prior = std::string(argv[++i]) == "1";
    }
    else if (k == "--learned-prior") {
      if (i + 1 >= argc || argv[i + 1][0] == '-') {
        std::fprintf(stderr, "--learned-prior requires a TorchScript model path\n");
        return 2;
      }
      learned_prior = argv[++i];
    }
    else if (k == "--dluma") prm.solve.dct_luma = float(std::atof(argv[++i]));
    else if (k == "--aperture") prm.solve.dct_aperture = float(std::atof(argv[++i]));
    else if (k == "--model-error") model_error_path = argv[++i];
    else if (k == "--bands") prm.solve.band_rejection = nx() != 0;
    else if (k == "--bk") prm.solve.band_k = float(std::atof(argv[++i]));
    else if (k == "--dchroma") prm.solve.dct_chroma = float(std::atof(argv[++i]));
    else if (k == "--ddark") prm.solve.dct_dark_cap = float(std::atof(argv[++i]));
    else if (k == "--ddl") prm.solve.dct_dark_level = float(std::atof(argv[++i]));
    else if (k == "--ddy") prm.solve.dct_dark_luma = float(std::atof(argv[++i]));
    else if (k == "--iterations") {
      prm.solve.T = nx(); if (prm.solve.T < 2) return 2;
      prm.solve.prior_at.clear();
      for (int t = 1; t < prm.solve.T; t += 2) prm.solve.prior_at.push_back(t);
    }
    else if (k == "--auto-grain") prm.look_day_grain = prm.look_night_grain = float(std::atof(argv[++i]));
    else if (k == "--auto-prior") prm.look_day_prior = prm.look_night_prior = float(std::atof(argv[++i]));
    else if (k == "--refine") prm.solve.refine_motion = nx() != 0;
    else if (k == "--mean") prm.solve.mean_preserve = nx();
    else if (k == "--reference") reference = nx();
    else if (k == "--fixed-reference") prm.sharpest_ref = false;
    else if (k == "--phase-seed") prm.phase_seed = nx() != 0;
    else if (k == "--profile") profile = nx() != 0;
    else if (k == "--hdr") hdr_mode = nx();   // 1 (default): exposure-bracket merge when the DNGs' exposures differ; 0: ignore
    else if (k == "--holdout") prm.holdout = nx();   // frame index (after --reference / --frames) kept out of the merge
    else if (k == "--smax") prm.smax_x = float(std::atof(argv[++i]));
    else if (k == "--notch") prm.solve.notch = nx() != 0;
    else if (k == "--hl-rec") prm.solve.highlight_recovery = nx() != 0;   // 0: neutral highlight rule only
    else if (k == "--workers") prm.workers = nx();
    else if (k == "--robust") prm.solve.robust = nx() != 0;
    else if (k == "--ibp") prm.solve.init_backproject = nx();
    else if (k == "--noise") {   // fixed noise model a, b (normalised units): what the app's learned model supplies on the phone
      const float na = float(std::atof(argv[++i])), nb = float(std::atof(argv[++i]));
      prm.noise_refine = [na, nb](float* pa, float* pb, int) { *pa = na; *pb = nb; return true; };
    }
    else if (k == "--msr") prm.solve.motion_smooth_sr = nx() != 0;
    else if (k == "--msmooth") prm.solve.motion_smooth = float(std::atof(argv[++i]));
    else if (k == "--gres") prm.solve.guide_residual = float(std::atof(argv[++i]));
    else if (k == "--guide") prm.solve.guide_confidence = float(std::atof(argv[++i]));
    else if (k == "--trusted-static") {
      for (float& v : prm.trusted_static) v = float(std::atof(argv[++i]));
    }
    else if (k == "--rk") prm.solve.robust_k = prm.robust_k_day = prm.robust_k_night = float(std::atof(argv[++i]));
    else if (k == "--rpow") prm.solve.robust_pow = prm.robust_pow_day = prm.robust_pow_night = float(std::atof(argv[++i]));
    else if (k == "--rstart") prm.solve.robust_start = nx();
    else if (k == "--tau") prm.solve.robust_tau = float(std::atof(argv[++i]));
    else if (k == "--tk") prm.solve.temporal_k = float(std::atof(argv[++i]));
    else if (k == "--tdet") prm.solve.temporal_detail = float(std::atof(argv[++i]));
    else if (k == "--tdw") prm.solve.temporal_dark_wide = nx() != 0;
    else if (k == "--tdl") prm.solve.temporal_dark_level = float(std::atof(argv[++i]));
    else if (k == "--sb") prm.solve.shadow_boost = float(std::atof(argv[++i]));
    else if (k == "--rgather") prm.solve.robust_gather = std::atoi(argv[++i]) != 0;
    else if (k == "--quad") prm.solve.quad = std::atoi(argv[++i]) != 0;
    else if (k == "--mev") prm.solve.motion_every = std::atoi(argv[++i]);
    else if (k == "--pack") prm.solve.pack_taps = std::atoi(argv[++i]) != 0;
    else if (k == "--half") prm.solve.half_taps = std::atoi(argv[++i]) != 0;
    else if (k == "--eqday") prm.equalize_day = float(std::atof(argv[++i]));
    else if (k == "--sublk") prm.sub_lk = std::atoi(argv[++i]);
    else if (k == "--sc") prm.solve.shadow_chroma = float(std::atof(argv[++i]));
    else if (k == "--ttau") prm.solve.temporal_tau = float(std::atof(argv[++i]));
    else if (k == "--eq") prm.solve.equalize_noise = nx() != 0;
    else if (k == "--local") prm.solve.local_block = nx();
    else if (k == "--bsearch") prm.block_search = nx() != 0;
    else if (k == "--stage-bits") pack_bits = nx();   // stage the frames packed at this many bits (lkr_pack.h), as the app does
    else if (k == "--fbc") prm.solve.fallback_chroma = float(std::atof(argv[++i]));
    else if (k == "--fallback") prm.solve.dct_fallback = nx() != 0;
    else if (k == "--paper") prm.paper_parity = nx() != 0;
    else if (k == "--spread") prm.solve.robust_spread = nx();
    else if (k == "--tilelk") prm.tile_lk = nx() != 0;
    else if (k == "--mhc") prm.solve.mhc_init = nx() != 0;
    else if (k == "--llam") { prm.solve.local_lambda = float(std::atof(argv[++i])); prm.auto_local_lambda = false; }
  }
  lkrl::PriorFactory make;
  if (!prm.solve.no_prior && !learned_prior.empty()) {
#ifdef LKRL_TORCH_PRIOR
    if (dct_prior) {
      std::fprintf(stderr, "--learned-prior requires --prior 0\n");
      return 2;
    }
    try {
      make = LoadTorchPrior(learned_prior);
    } catch (const std::exception& error) {
      std::fprintf(stderr, "cannot load learned prior: %s\n", error.what());
      return 2;
    }
#else
    std::fprintf(stderr, "rebuild with -DLKRL_TORCH_PRIOR=ON to enable --learned-prior\n");
    return 2;
#endif
  }
  std::vector<std::string> paths;
  const std::string ext = block_cfa ? ".raw10" : ".dng";
  if (DIR* d = opendir(in.c_str())) {
    while (dirent* e = readdir(d)) {
      std::string n = e->d_name;
      if (n.size() > ext.size() && n.substr(n.size() - ext.size()) == ext) paths.push_back(in + "/" + n);
    }
    closedir(d);
  }
  std::sort(paths.begin(), paths.end());
  if (reference < 0 || reference >= int(paths.size())) return 2;
  std::rotate(paths.begin(), paths.begin() + reference, paths.begin() + reference + 1);
  if (frames_max > 0 && int(paths.size()) > frames_max) paths.resize(frames_max);
  if (repeat_reference && !paths.empty()) std::fill(paths.begin(), paths.end(), paths.front());
  auto t0 = std::chrono::steady_clock::now();
  srp::SrpDngMeta m;
  std::vector<std::vector<uint16_t>> px, orig;
  std::vector<lkrl::RawFrame> fr, orig_fr;
  if (block_cfa) {
#ifdef LKRL_BLOCK_CFA
    // Lapis 200 MP burst (LapisRootCameraWorker burst200-request, packed to MIPI RAW10): 4x4 GBRG, black 64,
    // white 1023. Load the --crop/--at region (block-period aligned), keep it as the original, view = remosaic.
    if (paths.empty() || prm.crop_w <= 0 || prm.crop_h <= 0 || (block_cfa != 2 && block_cfa != 4)) {
      std::fprintf(stderr, "--block-raw10 needs .raw10 frames, --crop and block 2 or 4\n"); return 2;
    }
    const int P = 2 * block_cfa;
    const int cw = std::min(prm.crop_w, block_src_w) / P * P, ch = std::min(prm.crop_h, block_src_h) / P * P;
    const int cx = (prm.crop_x < 0 ? (block_src_w - cw) / 2 : std::min(prm.crop_x, block_src_w - cw)) / P * P;
    const int cy = (prm.crop_y < 0 ? (block_src_h - ch) / 2 : std::min(prm.crop_y, block_src_h - ch)) / P * P;
    const size_t row_bytes = size_t(block_src_w) / 4 * 5;
    px.assign(paths.size(), std::vector<uint16_t>(size_t(cw) * ch));
    orig.assign(paths.size(), std::vector<uint16_t>(size_t(cw) * ch));
    std::vector<uint8_t> row(size_t(cw) / 4 * 5);
    for (size_t k = 0; k < paths.size(); ++k) {
      FILE* f = std::fopen(paths[k].c_str(), "rb");
      if (!f) return 1;
      for (int y = 0; y < ch; ++y) {
        std::fseek(f, long((size_t(cy) + y) * row_bytes + size_t(cx) / 4 * 5), SEEK_SET);
        if (std::fread(row.data(), 1, row.size(), f) != row.size()) { std::fclose(f); return 1; }
        uint16_t* o = orig[k].data() + size_t(y) * cw;
        for (int x = 0; x < cw; x += 4) {
          const uint8_t* b = row.data() + size_t(x) / 4 * 5;
          for (int i = 0; i < 4; ++i) o[x + i] = uint16_t(b[i] << 2 | ((b[4] >> (2 * i)) & 3));
        }
      }
      std::fclose(f);
      if (bin_quad && block_cfa == 4) {   // same-colour 2x2 sums: a 4x4 block becomes a 2x2 Quad block
        std::vector<uint16_t> q(size_t(cw / 2) * (ch / 2));
        for (int y = 0; y < ch / 2; ++y)
          for (int x = 0; x < cw / 2; ++x) {
            const uint16_t* a = orig[k].data() + size_t(2 * y) * cw + 2 * x;
            q[size_t(y) * (cw / 2) + x] = uint16_t(a[0] + a[1] + a[cw] + a[cw + 1]);
          }
        orig[k].swap(q);
      }
      px[k] = orig[k];
      const int vb = bin_quad ? 2 : block_cfa, vw = bin_quad ? cw / 2 : cw, vh = bin_quad ? ch / 2 : ch;
      BlockBayerView(px[k].data(), vw, vh, vb, 2);   // order 2 = GBRG, output GBRG Bayer
    }
    const int fw = bin_quad ? cw / 2 : cw, fh = bin_quad ? ch / 2 : ch;
    orig_fr.resize(paths.size());
    for (size_t k = 0; k < paths.size(); ++k) orig_fr[k] = {orig[k].data(), fw};
    for (size_t k = 0; k < paths.size(); ++k) fr.push_back({px[k].data(), fw, 0, &orig_fr[k]});
    m.width = uint32_t(fw); m.height = uint32_t(fh);
    const uint8_t gbrg[4] = {1, 2, 0, 1};
    for (int c = 0; c < 4; ++c) { m.cfa[c] = gbrg[c]; m.black_level_precise[c] = bin_quad ? 256.0 : 64.0; }
    m.white_level = bin_quad ? 4092 : 1023;
    prm.cfa_block = bin_quad ? 2 : block_cfa;
    prm.crop_w = prm.crop_h = 0; prm.crop_x = prm.crop_y = -1;
    hdr_mode = 0;
    std::printf("block-CFA %d: %zu frames, crop %dx%d at %d,%d of %dx%d\n", block_cfa, paths.size(), cw, ch, cx, cy,
                block_src_w, block_src_h);
#else
    std::fprintf(stderr, "rebuild the host tools with the block-CFA research view (LKRL_BLOCK_CFA)\n"); return 2;
#endif
  } else {
  if (paths.empty() || srp::SrpReadDngMeta(paths[0].c_str(), &m) != srp::DngReadStatus::kOk) return 1;
  px.assign(paths.size(), std::vector<uint16_t>(size_t(m.width) * m.height));
  for (size_t k = 0; k < paths.size(); ++k) {
    if (srp::SrpReadDngPixels(paths[k].c_str(), px[k].data(), 0, 0, 0, 0) != srp::DngReadStatus::kOk) return 1;
    fr.push_back({px[k].data(), int(m.width)});
  }
  }
  std::vector<std::vector<uint8_t>> packed;
  if (pack_bits > 0 && pack_bits < 16) {
    packed.resize(fr.size());
    for (size_t k = 0; k < fr.size(); ++k) {
      packed[k].resize(lkrl::PackedBytes(int(m.width), int(m.height), pack_bits));
      if (!lkrl::PackRows(px[k].data(), int(m.width), int(m.height), int(m.width), pack_bits, packed[k].data())) {
        std::fprintf(stderr, "frame %zu has samples wider than %d bits\n", k, pack_bits);
        return 1;
      }
      std::vector<uint16_t>().swap(px[k]);
      fr[k] = {reinterpret_cast<const uint16_t*>(packed[k].data()), int(m.width), pack_bits};
    }
    std::printf("staged %zu frames at %d bits: %.1f MB each (16-bit: %.1f MB)\n", fr.size(), pack_bits,
                packed[0].size() / 1048576.0, double(m.width) * m.height * 2 / 1048576.0);
  }
  const double ms_load = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (hdr_mode) {
    std::vector<float> ex;
    for (const auto& pth : paths) ex.push_back(float(DngExposure(pth)));
    const bool all = std::all_of(ex.begin(), ex.end(), [](float v) { return v > 0; });
    // A bracket, as the app's HDR capture, has an exposure step; auto-exposure drift inside a normal burst (2026-12-20,
    // IMG_20260919_184641_979: 1.000 -> 0.967 over 16 frames) is not one. The app merges a normal burst without exposures,
    // so the CLI now does too unless the frames span at least 1/3 EV (it took > 2 % as a bracket: blotches on a moving clipped lamp).
    const auto mm = std::minmax_element(ex.begin(), ex.end());
    const bool mixed = all && *mm.first < *mm.second * 0.79f;
    if (mixed) {
      prm.exposure = ex;
      std::printf("HDR bracket, exposure / reference:");
      for (float v : ex) std::printf(" %.3f", v / ex[0]);
      std::printf("\n");
    }
  }
  const int cfa[4] = {m.cfa[0], m.cfa[1], m.cfa[2], m.cfa[3]};
  // DNG BlackLevel is in CFA cell order, already what MergeFull expects.
  // Averaging or rounding fractional offsets leaves a shadow colour cast.
  float black[4];
  for (int c = 0; c < 4; ++c) black[c] = float(m.black_level_precise[c]);
  std::array<float, 3> wb{1, 1, 1};
  if (m.has_as_shot_neutral) wb = {float(m.as_shot_neutral[1] / m.as_shot_neutral[0]), 1.0f, float(m.as_shot_neutral[1] / m.as_shot_neutral[2])};
  if (const char* pc = std::getenv("LKRL_PCACHE")) lkrl::Gpu::SetPipelineCacheFile(pc);   // benchmark runs: skip pipeline compilation
  lkrl::Gpu gpu;
  if (!gpu.ok()) return 1;
  std::printf("device: %s\n", gpu.info().c_str());
  gpu.profile(profile);
  prm.solve.dct_prior = dct_prior;
  if (!model_error_path.empty()) {
    const size_t rw = prm.crop_w > 0 ? std::min(int(m.width), prm.crop_w) : int(m.width);
    const size_t rh = prm.crop_h > 0 ? std::min(int(m.height), prm.crop_h) : int(m.height);
    FILE* f = std::fopen(model_error_path.c_str(), "rb");
    if (!f || (!(dct_prior && prm.solve.dct_aperture > 0) && !prm.solve.band_rejection)) {
      if (f) std::fclose(f);
      std::fprintf(stderr, "model-error requires a readable map and either aperture prior or --bands 1\n");return 2;
    }
    prm.model_error.resize(rw*rh);
    const size_t got = std::fread(prm.model_error.data(), sizeof(float), rw*rh, f);
    const bool extra = std::fgetc(f) != EOF; std::fclose(f);
    if (got != rw*rh || extra || std::any_of(prm.model_error.begin(), prm.model_error.end(),
        [](float v){return !std::isfinite(v) || v < 0;})) {
      std::fprintf(stderr, "model-error dimensions/values do not match requested reference region\n");return 2;
    }
  }
  std::vector<float> rgb;
  int ow = 0, oh = 0;
  lkrl::FullStats st;
  std::string err;
  if (!lkrl::MergeFull(&gpu, fr, int(m.width), int(m.height), cfa, black, float(m.white_level), wb, prm, make, &rgb,
                      &ow, &oh, &st, &err)) {
    std::fprintf(stderr, "merge failed: %s\n", err.c_str());
    return 1;
  }
  // HDR: scale so the clip level is 1 and tell raw converters to brighten by the same factor.
  const float hw = st.hdr_white;
  // Only the top is clipped (white). Negative shadow values stay below the 4096 DNG pedestal,
  // as on the device path, which passes floats through to LinearRgbDngWriter unclamped.
  for (float& v : rgb) v = std::isfinite(v) ? std::min(v / hw, 1.0f) : 0.0f;
  srp::DngColorMeta color;
  std::memcpy(color.color_matrix1, m.color_matrix1, sizeof(color.color_matrix1));
  color.has_color_matrix1 = m.color_matrix_present;
  std::memcpy(color.as_shot_neutral, m.as_shot_neutral, sizeof(color.as_shot_neutral));
  color.has_as_shot_neutral = m.has_as_shot_neutral;
  // Keep the source's EXIF orientation (tag 274), as sr-pipeline's writer does,
  // plus Make/Model for raw converters.
  int orient = 0;
  if (!block_cfa) srp::SrpReadDngOrientation(paths[0].c_str(), &orient);
  const uint16_t o16 = uint16_t(orient > 0 ? orient : 1);
  std::vector<srp::DngField> fields;
  srp::DngField fo;
  fo.tag = 274; fo.type = 3; fo.count = 1;
  fo.payload = reinterpret_cast<const uint8_t*>(&o16); fo.payload_size = 2;
  fields.push_back(fo);
  std::string mk = m.make, md = m.model;
  if (!mk.empty()) {
    srp::DngField f; f.tag = 271; f.type = 2; f.count = uint32_t(mk.size() + 1);
    f.payload = reinterpret_cast<const uint8_t*>(mk.c_str()); f.payload_size = mk.size() + 1; fields.push_back(f);
  }
  if (!md.empty()) {
    srp::DngField f; f.tag = 272; f.type = 2; f.count = uint32_t(md.size() + 1);
    f.payload = reinterpret_cast<const uint8_t*>(md.c_str()); f.payload_size = md.size() + 1; fields.push_back(f);
  }
  int32_t be[2] = {int32_t(std::lround(std::log2(double(hw)) * 1000.0)), 1000};   // BaselineExposure (SRATIONAL)
  if (hw > 1.0f) {
    srp::DngField f; f.tag = 50730; f.type = 10; f.count = 1;
    f.payload = reinterpret_cast<const uint8_t*>(be); f.payload_size = 8; fields.push_back(f);
    std::printf("HDR white %.3f (BaselineExposure %+.2f EV)\n", hw, std::log2(double(hw)));
  }
  srp::DngWriteLinearRgb16(outp.c_str(), ow, oh, rgb.data(), fields.data(), fields.size(), &color, &err);
  FILE* f = std::fopen((outp + ".f32").c_str(), "wb");
  std::fwrite(rgb.data(), 4, rgb.size(), f);
  std::fclose(f);
  std::printf("snr_median %.1f\n", st.snr_median);
  std::printf("%zu frames %ux%u -> %dx%d s=%d tiles %d  sigma %.5f a %.3g b %.3g  prior %s%s\n", fr.size(), m.width,
              m.height, ow, oh, prm.s, st.tiles, st.sigma, st.a, st.b, prm.solve.no_prior ? "none" : make ? "learned" : dct_prior ? "dct" : "none", "");
  std::printf("reference frame %d (sharpest)\n", st.ref_index);
  std::printf("lfc %.0f ms, mean weight U %.2f V %.2f\n", st.lfc_ms, st.lfc_wu, st.lfc_wv);
  std::printf("DCT luma: %s; lost-frame colour cleanup: %s\n",
              !prm.solve.no_prior && dct_prior ? "on" : "off",
              !prm.solve.no_prior && prm.solve.dct_fallback ? "on" : "off");
  std::printf("look: prior %.2f grain %.2f%s  local lambda %.2f\n", st.prior_gain, st.grain,
              prm.auto_look ? " (auto from noise)" : "", st.local_lambda);
  std::printf("ms: load %.0f noise %.0f coarseLK %.0f tiles %.0f (gpu %.0f prior %.0f, %d calls) TOTAL(merge) %.0f\n",
              ms_load, st.ms_noise, st.ms_coarse, st.ms_tiles, st.ms_gpu, st.ms_prior, st.prior_calls, st.ms_total);
  std::printf("workers %d, tile sums ms: solve %.0f (gpu %.0f prior %.0f init %.0f finish %.0f other %.0f) prep %.0f (load %.0f) blend %.0f | setup %.0f wait %.0f\n",
              st.workers, st.ms_solve, st.ms_gpu, st.ms_prior, st.ms_init, st.ms_finish,
              st.ms_solve - st.ms_gpu - st.ms_prior - st.ms_init - st.ms_finish, st.ms_prep, st.ms_load, st.ms_blend, st.ms_setup, st.ms_wait);
  if (!st.gpu_profile.empty()) std::printf("gpu profile: %s\n", st.gpu_profile.c_str());
  const auto& gs = st.gpu_stats;
  std::printf("GPU host totals: alloc %llu (%.1f MiB cumulative, %.1f MiB summed peaks) %.1f ms; pipelines %llu %.1f ms; sets %llu %.1f ms\n",
      (unsigned long long)gs.allocations, gs.allocated_bytes / 1048576.0, gs.peak_bytes / 1048576.0, gs.alloc_ms,
      (unsigned long long)gs.pipelines, gs.pipeline_ms, (unsigned long long)gs.sets, gs.sets_ms);
  std::printf("GPU work totals: submissions %llu dispatches %llu copies %llu; record %.1f queue %.1f fenceWait %.1f coherency %.1f query %.1f ms\n",
      (unsigned long long)gs.submissions, (unsigned long long)gs.dispatches, (unsigned long long)gs.copies,
      gs.record_ms, gs.queue_ms, gs.wait_ms, gs.coherency_ms, gs.query_ms);

  if (!st.holdout.empty()) {
    // Held-out frame: residual energy against the expected noise, per 16 x 16 block of its samples.
    const int hw = st.holdout_w, hh = st.holdout_h, B = 16;
    const size_t plane = size_t(hw) * hh;
    const float* e = st.holdout.data();
    const float* v = e + plane;
    const float* sg = e + 2 * plane;
    std::vector<float> ratio;
    double all = 0, alln = 0, bias2 = 0;
    for (int by = 0; by + B <= hh; by += B)
      for (int bx = 0; bx + B <= hw; bx += B) {
        double se = 0, sv = 0, ss = 0;
        for (int i = 0; i < B; ++i)
          for (int j = 0; j < B; ++j) {
            const size_t o = size_t(by + i) * hw + bx + j;
            se += double(v[o]) * e[o]; sv += v[o]; ss += double(v[o]) * sg[o];
          }
        all += se; alln += sv;
        if (sv < 0.75 * B * B) continue;   // mostly clipped or outside the image
        ratio.push_back(float(se / sv));
        bias2 += (ss / sv) * (ss / sv);
      }
    FILE* hf = std::fopen((outp + ".holdout.f32").c_str(), "wb");
    if (hf) { std::fwrite(st.holdout.data(), 4, st.holdout.size(), hf); std::fclose(hf); }
    if (ratio.empty() || alln <= 0) {
      std::printf("holdout frame %d: no usable samples\n", prm.holdout);
    } else {
      std::sort(ratio.begin(), ratio.end());
      auto pct = [&](double q) { return ratio[size_t(q * (ratio.size() - 1))]; };
      size_t over15 = 0, over2 = 0;
      for (float r : ratio) { over15 += r > 1.5f; over2 += r > 2.0f; }
      const int merged = int(fr.size()) - 1;
      std::printf("holdout frame %d vs %d merged: residual / noise %.3f (all frames used: 1 .. %.3f)\n", prm.holdout,
                  merged, all / alln, 1.0 + 1.0 / merged);
      std::printf("holdout blocks (%d px, %zu): p10 %.3f p50 %.3f p90 %.3f  >1.5: %.1f%%  >2: %.1f%%  bias rms %.3f (noise alone %.3f)\n",
                  B, ratio.size(), pct(0.10), pct(0.50), pct(0.90), 100.0 * over15 / ratio.size(),
                  100.0 * over2 / ratio.size(), std::sqrt(bias2 / ratio.size()), 1.0 / B);
      std::printf("holdout maps: 3 x %d x %d float32 -> %s.holdout.f32\n", hh, hw, outp.c_str());
    }
  }
  return 0;
}
