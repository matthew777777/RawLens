// SPDX-License-Identifier: Apache-2.0
#include "lkrl_prior.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <android/NeuralNetworks.h>
#include <android/log.h>
#include <sys/system_properties.h>
#include "lkrl_prior_model.h"   // generated: lkrl_prior_model[] = prior_v2.bin
#endif
#ifndef LKRL_PRIOR_DEFAULT_BIN
#define LKRL_PRIOR_DEFAULT_BIN ""
#endif
#ifndef LKRL_PRIOR_FB_DEFAULT_BIN
#define LKRL_PRIOR_FB_DEFAULT_BIN ""
#endif

namespace lkrl {
namespace {

struct Layer { uint32_t cin, cout, k, relu; std::vector<float> w, b; };   // w: OHWI (NNAPI CONV_2D filter)

#ifndef __ANDROID__
std::vector<uint8_t> ReadFile(const char* p) {
  std::vector<uint8_t> raw;
  if (FILE* f = p && *p ? std::fopen(p, "rb") : nullptr) {
    std::fseek(f, 0, SEEK_END); raw.resize(size_t(std::ftell(f))); std::fseek(f, 0, SEEK_SET);
    if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) raw.clear();
    std::fclose(f);
  }
  return raw;
}

#endif

std::vector<Layer> ParseLayers(const std::vector<uint8_t>& raw) {
  std::vector<Layer> out;
  if (raw.size() < 4) return out;
  size_t off = 0;
  auto u32 = [&]() { uint32_t v = 0; if (off + 4 <= raw.size()) std::memcpy(&v, &raw[off], 4); off += 4; return v; };
  out.resize(u32());
  for (auto& l : out) {
    l.cin = u32(); l.cout = u32(); l.k = u32(); l.relu = u32();
    const size_t nw = size_t(l.cout) * l.k * l.k * l.cin;
    if (off + (nw + l.cout) * 4 > raw.size()) return std::vector<Layer>();
    l.w.resize(nw); std::memcpy(l.w.data(), &raw[off], nw * 4); off += nw * 4;
    l.b.resize(l.cout); std::memcpy(l.b.data(), &raw[off], size_t(l.cout) * 4); off += size_t(l.cout) * 4;
  }
  return out;
}

// NPU network (prior_v2.bin).
const std::vector<Layer>& Layers() {
  static const std::vector<Layer> L = [] {
#ifdef __ANDROID__
    return ParseLayers(std::vector<uint8_t>(lkrl_prior_model, lkrl_prior_model + sizeof(lkrl_prior_model)));
#else
    const char* p = std::getenv("LKRL_PRIOR_BIN"); return ParseLayers(ReadFile(p ? p : LKRL_PRIOR_DEFAULT_BIN));
#endif
  }();
  return L;
}

const std::vector<Layer>& DenoiserLayers() {
#ifdef __ANDROID__
  static const auto layers = ParseLayers(std::vector<uint8_t>(
      lkrl_denoiser_model, lkrl_denoiser_model + sizeof(lkrl_denoiser_model)));
#else
  static const auto layers = [] {
    const char* path = std::getenv("LKRL_DENOISER_BIN");
    return ParseLayers(ReadFile(path ? path : LKRL_DENOISER_DEFAULT_BIN));
  }();
#endif
  return layers;
}

// Vulkan-fallback network (prior_fb.bin: slimmer, same recipe; GPUs without an NPU). Missing -> NPU network.
const std::vector<Layer>& FallbackLayers() {
  static const std::vector<Layer> L = [] {
#ifdef __ANDROID__
    std::vector<Layer> l = ParseLayers(std::vector<uint8_t>(lkrl_prior_fb_model, lkrl_prior_fb_model + sizeof(lkrl_prior_fb_model)));
#else
    const char* p = std::getenv("LKRL_PRIOR_FB_BIN"); std::vector<Layer> l = ParseLayers(ReadFile(p ? p : LKRL_PRIOR_FB_DEFAULT_BIN));
#endif
    return l.empty() ? Layers() : l;
  }();
  return L;
}

// Packed (dn2, 2026-12-04): first layer takes 13 channels = 2x2 space-to-depth of the sqrt image
// (channel c * 4 + dy * 2 + dx, PyTorch pixel_unshuffle order) + 100 * sigma; the net runs at H/2 x W/2
// and returns 12 channels (depth-to-space in WriteBack). Plain CONV_2D graph either way.
bool Packed(const std::vector<Layer>& L) { return !L.empty() && L[0].cin == 13 && L.back().cout == 12; }

// NHWC input: sqrt of the image (ch 0-2) + 100 * sigma (ch 3), sigma = sqrt(0.18 a) (training convention).
// Rows split over hardware threads (the conversion was single-threaded: ~20-40 ms per 1024 px tile,
// time each tile also held its NPU turn for).
template <class F> void ParallelRows(int H, int max_threads, F f) {
  const int nt = std::max(1, std::min(int(std::thread::hardware_concurrency()), max_threads));
  std::vector<std::thread> th;
  for (int t = 1; t < nt; ++t) th.emplace_back(f, H * t / nt, H * (t + 1) / nt);
  f(0, H / nt);
  for (auto& x : th) x.join();
}

void MakeInput(const float* z, int H, int W, float noise_a, std::vector<float>* in, bool denoise, bool packed = false) {
  const size_t HW = size_t(H) * W;
  const float s100 = 100.0f * std::sqrt(std::max(noise_a, 1e-6f) * 0.18f);
  if (packed) {
    const int h = H / 2, w = W / 2;
    in->resize(size_t(h) * w * 13);
    float* o = in->data();
    ParallelRows(h, 4, [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y)
        for (int x = 0; x < w; ++x) {
          float* p = o + (size_t(y) * w + x) * 13;
          for (int c = 0; c < 3; ++c)
            for (int dy = 0; dy < 2; ++dy)
              for (int dx = 0; dx < 2; ++dx)
                p[c * 4 + dy * 2 + dx] = std::sqrt(std::max(z[size_t(c) * HW + size_t(2 * y + dy) * W + 2 * x + dx], 0.0f));
          p[12] = s100;
        }
    });
    return;
  }
  in->resize(HW * 4);
  float* o = in->data();
  ParallelRows(H, denoise ? 2 : 8, [&](int y0, int y1) {
    for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
      o[i * 4 + 0] = std::sqrt(std::max(z[i], 0.0f));
      o[i * 4 + 1] = std::sqrt(std::max(z[HW + i], 0.0f));
      o[i * 4 + 2] = std::sqrt(std::max(z[2 * HW + i], 0.0f));
      o[i * 4 + 3] = s100;
    }
  });
}

// Colour only (default, 2026-11-18): the network's change minus its per-pixel mean over R, G, B, so the
// pixel's brightness stays Lite's. v2 also boosts mid-fine luma texture on real bursts (+12 % energy on
// sunlit foliage, phone tile): an oversharpened look. Its gain is colour (Kodak chroma 34.5 -> 38.6 dB
// with or without the luma part; luma +0.8 dB only with it). LKRL_PRIOR_FULL=1 keeps the luma change.
bool FullCorrection() {
  static const bool full = std::getenv("LKRL_PRIOR_FULL") && std::atoi(std::getenv("LKRL_PRIOR_FULL")) != 0;
  return full;
}

void WriteBack(const std::vector<float>& out_in, int H, int W, float* z, float* delta, bool denoise, bool packed = false) {
  const size_t HW = size_t(H) * W;
  std::vector<float> unpacked;
  if (packed) {   // depth-to-space: 12 ch at H/2 x W/2 -> 3 ch at H x W
    unpacked.resize(HW * 3);
    const int w = W / 2;
    for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
        for (int c = 0; c < 3; ++c)
          unpacked[(size_t(y) * W + x) * 3 + c] = out_in[(size_t(y / 2) * w + x / 2) * 12 + c * 4 + (y & 1) * 2 + (x & 1)];
  }
  const std::vector<float>& out = packed ? unpacked : out_in;
  const bool full = denoise || FullCorrection();
  ParallelRows(H, denoise ? 2 : 8, [&](int y0, int y1) {
    for (size_t i = size_t(y0) * W; i < size_t(y1) * W; ++i) {
      float d[3];
      for (int c = 0; c < 3; ++c) { const float o = std::max(out[i * 3 + c], 0.0f); d[c] = o * o - z[size_t(c) * HW + i]; }
      const float m = full ? 0.0f : (d[0] + d[1] + d[2]) * (1.0f / 3.0f);
      for (int c = 0; c < 3; ++c) {
        float& zc = z[size_t(c) * HW + i];
        const float v = std::max(zc + d[c] - m, 0.0f);
        if (delta) delta[size_t(c) * HW + i] = v - zc;
        zc = v;
      }
    }
  });
}

#ifndef __ANDROID__
// Host reference (tests on the Mac): the same graph on the CPU, zero padding, threads over rows.
void RunCpu(const std::vector<Layer>& L, const std::vector<float>& in, int H, int W, std::vector<float>* out) {
  std::vector<float> a = in, b;
  int C = int(L[0].cin);
  for (const Layer& l : L) {
    b.assign(size_t(H) * W * l.cout, 0.0f);
    const int r = int(l.k) / 2;
    auto rows = [&](int y0, int y1) {
      for (int y = y0; y < y1; ++y)
        for (int x = 0; x < W; ++x) {
          float* o = &b[(size_t(y) * W + x) * l.cout];
          for (uint32_t co = 0; co < l.cout; ++co) {
            float acc = l.b[co];
            for (int ky = 0; ky < int(l.k); ++ky) {
              const int yy = y + ky - r; if (yy < 0 || yy >= H) continue;
              for (int kx = 0; kx < int(l.k); ++kx) {
                const int xx = x + kx - r; if (xx < 0 || xx >= W) continue;
                const float* ip = &a[(size_t(yy) * W + xx) * C];
                const float* wp = &l.w[((size_t(co) * l.k + ky) * l.k + kx) * l.cin];
                for (uint32_t ci = 0; ci < l.cin; ++ci) acc += wp[ci] * ip[ci];
              }
            }
            o[co] = l.relu ? std::max(acc, 0.0f) : acc;
          }
        }
    };
    const int nt = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> th;
    for (int t = 0; t < nt; ++t) th.emplace_back(rows, H * t / nt, H * (t + 1) / nt);
    for (auto& t : th) t.join();
    a.swap(b); C = int(l.cout);
  }
  const size_t CO = L.back().cout, CI = L[0].cin;
  out->resize(size_t(H) * W * CO);
  for (size_t i = 0; i < size_t(H) * W; ++i)
    for (size_t c = 0; c < CO; ++c) (*out)[i * CO + c] = a[i * CO + c] + in[i * CI + c];   // identity skip
}
#else
// ---- NNAPI, one accelerator only ----
struct Compiled { ANeuralNetworksModel* model = nullptr; ANeuralNetworksCompilation* comp = nullptr; std::string dev, error; };
std::mutex g_mu;
std::map<std::tuple<int, int, bool>, Compiled> g_cache;
std::vector<std::vector<uint32_t>> g_dims;   // operand dimension storage (kept alive)

// NPU choice through NNAPI only (Android system API: nothing proprietary is bundled; the vendor's own
// driver on the phone runs it). Default order: MediaTek MDLA, then Qualcomm Hexagon (qti-htp / qti-dsp;
// older Snapdragons: qti-hta), then any other dedicated accelerator whose name is not a GPU / CPU.
// LKRL_PRIOR_DEVICE (debug.lkr.priordev) forces a name part ("none" = no NPU: Vulkan fallback).
// Build() still requires every op to be supported on that single device, so nothing splits to GPU / CPU.
const ANeuralNetworksDevice* PickDevice(std::string* name) {
  uint32_t nd = 0; if (ANeuralNetworks_getDeviceCount(&nd) != ANEURALNETWORKS_NO_ERROR) return nullptr;
  std::vector<std::pair<ANeuralNetworksDevice*, std::string>> devs;
  for (uint32_t i = 0; i < nd; ++i) {
    ANeuralNetworksDevice* d = nullptr; if (ANeuralNetworks_getDevice(i, &d) != ANEURALNETWORKS_NO_ERROR) continue;
    const char* n = nullptr; ANeuralNetworksDevice_getName(d, &n);
    if (n) devs.emplace_back(d, n);
  }
  auto find = [&](const char* part) -> const ANeuralNetworksDevice* {
    for (auto& [d, n] : devs) if (std::strstr(n.c_str(), part)) { *name = n; return d; }
    return nullptr;
  };
  if (const char* want = std::getenv("LKRL_PRIOR_DEVICE")) return find(want);
  for (const char* p : {"mdla", "qti-htp", "qti-dsp", "qti-hta"}) if (auto d = find(p)) return d;
  for (auto& [d, n] : devs) {
    int32_t type = 0; ANeuralNetworksDevice_getType(d, &type);
    if (type == ANEURALNETWORKS_DEVICE_ACCELERATOR && !std::strstr(n.c_str(), "gpu") && !std::strstr(n.c_str(), "cpu") &&
        !std::strstr(n.c_str(), "reference")) { *name = n; return d; }
  }
  return nullptr;
}

bool Build(int H, int W, Compiled* out, std::string* err, bool denoise) {
  const auto& L = denoise ? DenoiserLayers() : Layers();
  if (L.empty()) { *err = "prior weights missing"; return false; }
  std::string dname; const ANeuralNetworksDevice* dev = PickDevice(&dname);
  if (!dev) { *err = "no NPU device (MDLA / Hexagon) for the prior"; return false; }
  if (denoise) {
    int32_t type = ANEURALNETWORKS_DEVICE_UNKNOWN;
    if (ANeuralNetworksDevice_getType(dev, &type) != ANEURALNETWORKS_NO_ERROR ||
        type != ANEURALNETWORKS_DEVICE_ACCELERATOR) {
      *err = dname + " is not a dedicated NNAPI accelerator";
      return false;
    }
  }
  ANeuralNetworksModel* m = nullptr;
  if (ANeuralNetworksModel_create(&m) != ANEURALNETWORKS_NO_ERROR) { *err = "model create"; return false; }
  uint32_t nop = 0; bool ok = true; int nOps = 0;
  auto tensor = [&](std::vector<uint32_t> d) {
    g_dims.push_back(std::move(d));
    ANeuralNetworksOperandType t{ANEURALNETWORKS_TENSOR_FLOAT32, uint32_t(g_dims.back().size()), g_dims.back().data(), 0.f, 0};
    ok &= ANeuralNetworksModel_addOperand(m, &t) == ANEURALNETWORKS_NO_ERROR; return nop++;
  };
  auto scalar = [&](int32_t v) {
    ANeuralNetworksOperandType t{ANEURALNETWORKS_INT32, 0, nullptr, 0.f, 0};
    ok &= ANeuralNetworksModel_addOperand(m, &t) == ANEURALNETWORKS_NO_ERROR;
    ok &= ANeuralNetworksModel_setOperandValue(m, nop, &v, 4) == ANEURALNETWORKS_NO_ERROR; return nop++;
  };
  const uint32_t uH = uint32_t(H), uW = uint32_t(W);
  auto conv = [&](uint32_t x, const float* w, const float* b, uint32_t ci, uint32_t co, uint32_t k, bool relu) {
    uint32_t fw = tensor({co, k, k, ci}); ok &= ANeuralNetworksModel_setOperandValue(m, fw, w, size_t(co) * k * k * ci * 4) == 0;
    uint32_t fb = tensor({co}); ok &= ANeuralNetworksModel_setOperandValue(m, fb, b, size_t(co) * 4) == 0;
    uint32_t in[7] = {x, fw, fb, scalar(ANEURALNETWORKS_PADDING_SAME), scalar(1), scalar(1),
                      scalar(relu ? ANEURALNETWORKS_FUSED_RELU : ANEURALNETWORKS_FUSED_NONE)};
    uint32_t y = tensor({1, uH, uW, co});
    ok &= ANeuralNetworksModel_addOperation(m, ANEURALNETWORKS_CONV_2D, 7, in, 1, &y) == 0; ++nOps; return y;
  };
  const uint32_t CIN = L[0].cin, COUT = L.back().cout;
  const uint32_t input = tensor({1, uH, uW, CIN});
  uint32_t h = input;
  for (const Layer& l : L) h = conv(h, l.w.data(), l.b.data(), l.cin, l.cout, l.k, l.relu != 0);
  // identity 1x1 weights per (CIN, COUT): referenced by the model, so they live for the process
  static std::map<std::pair<uint32_t, uint32_t>, std::pair<std::vector<float>, std::vector<float>>> ids;
  auto& id = ids[{CIN, COUT}];
  if (id.first.empty()) {
    id.first.assign(size_t(COUT) * CIN, 0.f); id.second.assign(COUT, 0.f);
    for (uint32_t o = 0; o < COUT; ++o) id.first[size_t(o) * CIN + o] = 1.f;
  }
  uint32_t skip = conv(input, id.first.data(), id.second.data(), CIN, COUT, 1, false);
  uint32_t outp = tensor({1, uH, uW, COUT});
  { uint32_t in[3] = {h, skip, scalar(ANEURALNETWORKS_FUSED_NONE)};
    ok &= ANeuralNetworksModel_addOperation(m, ANEURALNETWORKS_ADD, 3, in, 1, &outp) == 0; ++nOps; }
  ok &= ANeuralNetworksModel_identifyInputsAndOutputs(m, 1, &input, 1, &outp) == 0;
  ok &= ANeuralNetworksModel_relaxComputationFloat32toFloat16(m, true) == 0;   // fp16: lossless here (Kodak)
  ok &= ANeuralNetworksModel_finish(m) == 0;
  if (!ok) { ANeuralNetworksModel_free(m); *err = "model build"; return false; }
  // Every operation must run on the chosen accelerator: no partitioning to GPU / CPU.
  std::unique_ptr<bool[]> sup(new bool[size_t(nOps)]);
  if (ANeuralNetworksModel_getSupportedOperationsForDevices(m, &dev, 1, sup.get()) != 0) { ANeuralNetworksModel_free(m); *err = "support query"; return false; }
  for (int i = 0; i < nOps; ++i)
    if (!sup[i]) { ANeuralNetworksModel_free(m); *err = "op " + std::to_string(i) + " not supported on " + dname; return false; }
  ANeuralNetworksCompilation* c = nullptr;
  if (ANeuralNetworksCompilation_createForDevices(m, &dev, 1, &c) != 0 ||
      ANeuralNetworksCompilation_setPreference(c, ANEURALNETWORKS_PREFER_SUSTAINED_SPEED) != 0 ||
      ANeuralNetworksCompilation_finish(c) != 0) {
    if (c) ANeuralNetworksCompilation_free(c);
    ANeuralNetworksModel_free(m); *err = "compile for " + dname; return false;
  }
  out->model = m; out->comp = c; out->dev = dname;
  return true;
}

const Compiled* Get(int H, int W, std::string* err, bool denoise) {
  std::lock_guard<std::mutex> lk(g_mu);
  const auto key = std::make_tuple(H, W, denoise);
  auto it = g_cache.find(key);
  if (it != g_cache.end()) {
    if (it->second.comp) return &it->second;
    *err = it->second.error;
    return nullptr;
  }
  Compiled c;
  if (!Build(H, W, &c, err, denoise)) {
    if (denoise) {
      c.error = *err;
      g_cache.emplace(key, std::move(c));
    }
    return nullptr;
  }
  return &g_cache.emplace(key, c).first->second;
}
#endif

}  // namespace

namespace { std::atomic<int> g_prior_setting{-1}; }   // -1: not set by the app (use LKRL_PRIOR)

void PriorSetEnabled(bool on) { g_prior_setting.store(on ? 1 : 0); }

bool PriorEnabled() {
  static const char* env = std::getenv("LKRL_PRIOR");
  if (env && *env) return std::atoi(env) != 0;   // tests / debug.lkr.network override the app setting
  return g_prior_setting.load() == 1;
}

bool NpuDenoiseEnabled() {
  const char* setting = std::getenv("LKRL_NPU_DENOISE");
  if (setting) return std::atoi(setting) != 0;
#ifdef __ANDROID__
  static const bool enabled = [] {
    char value[PROP_VALUE_MAX]{};
    return __system_property_get("debug.lkr.npudenoise", value) > 0 && std::atoi(value) != 0;
  }();
  return enabled;
#else
  return false;
#endif
}

bool PriorNpuAvailable(bool denoise) {
#ifdef __ANDROID__
  static const bool device = [] { std::string name; return PickDevice(&name) != nullptr; }();
  return device && !(denoise ? DenoiserLayers() : Layers()).empty();
#else
  static const bool cpu = std::getenv("LKRL_PRIOR_CPU") && std::atoi(std::getenv("LKRL_PRIOR_CPU")) != 0;
  return cpu && !(denoise ? DenoiserLayers() : Layers()).empty();
#endif
}

bool PriorColourOnly() { return !FullCorrection(); }

bool PriorPacked(std::vector<float>* wb, std::vector<PriorLayerInfo>* info) {
  const auto& L = FallbackLayers();
  if (L.empty()) return false;
  wb->clear(); info->clear();
  for (const Layer& l : L) {
    PriorLayerInfo li{int(l.cin), int(l.cout), int(l.k), int(l.relu), int(wb->size()), 0};
    wb->insert(wb->end(), l.w.begin(), l.w.end());
    li.boff = int(wb->size());
    wb->insert(wb->end(), l.b.begin(), l.b.end());
    info->push_back(li);
  }
  return true;
}

bool PriorPrewarm(int H, int W, std::string* err, bool denoise) {
#ifdef __ANDROID__
  if (Packed(denoise ? DenoiserLayers() : Layers())) { H /= 2; W /= 2; }
  return Get(H, W, err, denoise) != nullptr;
#else
  (void)H; (void)W;
  if ((denoise ? DenoiserLayers() : Layers()).empty()) { *err = "prior weights missing"; return false; }
  return true;
#endif
}

bool PriorApply(float* z, int H, int W, float noise_a, float* delta, PriorStats* st, std::string* err, bool denoise) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto& L = denoise ? DenoiserLayers() : Layers();
  if (L.empty()) { *err = "prior weights missing"; return false; }
  const bool packed = Packed(L);
  if (packed && ((H | W) & 1)) { *err = "packed network needs an even tile"; return false; }
  const int NH = packed ? H / 2 : H, NW = packed ? W / 2 : W;
  std::vector<float> in, out(size_t(NH) * NW * (packed ? 12 : 3));
  // Diagnostics: LKRL_PRIOR_DUMP_PREFIX saves the FIRST tile's input / output / meta (NPU vs host check).
  static std::atomic<bool> dumped{false};
  const char* dpre = std::getenv("LKRL_PRIOR_DUMP_PREFIX");
  const bool dump_now = dpre && *dpre && !dumped.exchange(true);
  std::vector<float> z_in;
  if (dump_now) z_in.assign(z, z + size_t(3) * H * W);
  MakeInput(z, H, W, noise_a, &in, denoise, packed);
#ifdef __ANDROID__
  const Compiled* c = Get(NH, NW, err, denoise);
  if (!c) { __android_log_print(ANDROID_LOG_WARN, "LkrPrior", "skipped: %s", err->c_str()); return false; }
  // One execution at a time: the MDLA shim failed concurrent executions on one compilation (2 workers),
  // and the NPU runs one job at a time anyway; the other worker keeps the GPU busy meanwhile.
  static std::mutex exec_mu;
  int rc = 0; const char* step = "create";
  {
    std::lock_guard<std::mutex> lk(exec_mu);
    ANeuralNetworksExecution* ex = nullptr;
    rc = ANeuralNetworksExecution_create(c->comp, &ex);
    if (rc == 0) { step = "setInput"; rc = ANeuralNetworksExecution_setInput(ex, 0, nullptr, in.data(), in.size() * 4); }
    if (rc == 0) { step = "setOutput"; rc = ANeuralNetworksExecution_setOutput(ex, 0, nullptr, out.data(), out.size() * 4); }
    if (rc == 0) { step = "compute"; rc = ANeuralNetworksExecution_compute(ex); }
    if (ex) ANeuralNetworksExecution_free(ex);
  }
  if (rc != 0) {
    *err = std::string("execute on ") + c->dev + ": " + step + " = " + std::to_string(rc);
    __android_log_print(ANDROID_LOG_WARN, "LkrPrior", "%s (tile %dx%d)", err->c_str(), W, H); return false;
  }
  if (st) st->device = c->dev;
  __android_log_print(ANDROID_LOG_INFO, "LkrPrior", "tile %dx%d on %s: %.1f ms (incl. host convert)", W, H, c->dev.c_str(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
#else
  RunCpu(L, in, NH, NW, &out);
  if (st) st->device = "cpu-reference";
#endif
  if (denoise && !std::all_of(out.begin(), out.end(), [](float value) { return std::isfinite(value); })) {
    *err = "nonfinite NPU output";
    return false;
  }
  WriteBack(out, H, W, z, delta, denoise, packed);
  if (dump_now) {
    const std::string pre(dpre);
    if (FILE* f = std::fopen((pre + "-in.f32").c_str(), "wb")) { std::fwrite(z_in.data(), 4, z_in.size(), f); std::fclose(f); }
    if (FILE* f = std::fopen((pre + "-out.f32").c_str(), "wb")) { std::fwrite(z, 4, size_t(3) * H * W, f); std::fclose(f); }
    if (FILE* f = std::fopen((pre + "-meta.txt").c_str(), "w")) { std::fprintf(f, "%d %d %.9g\n", H, W, noise_a); std::fclose(f); }
  }
  if (const char* dp = std::getenv("LKRL_PRIOR_DUMP"))   // tests: corrected planar tile
    if (FILE* f = std::fopen(dp, "wb")) { std::fwrite(z, 4, size_t(3) * H * W, f); std::fclose(f); }
  if (st) { st->ran = true; st->ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }
  return true;
}

}  // namespace lkrl
