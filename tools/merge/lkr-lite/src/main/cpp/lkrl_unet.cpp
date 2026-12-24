// SPDX-License-Identifier: GPL-3.0-or-later
// LK-R Lite learned 2x prior (UNet2x) for the in-loop HQS pull: LiteRT NPU path + portable CPU network.
#include "lkrl_unet.h"
#include "lkrl_api.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __ANDROID__
#include <android/log.h>
#include <android/hardware_buffer.h>
#include <dlfcn.h>
#include <dirent.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <unistd.h>
#endif

namespace lkrl {
namespace {
std::string g_cache_dir;   // UnetSetCacheDir
std::string g_wnet;        // WnetConfigure
std::string g_tflite[2], g_bin[2];   // UnetConfigure, [0] = 1x model, [1] = 2x
inline int Slot(int scale) { return scale == 1 ? 0 : 1; }

template <class F> void Par(int n, F f);
// ---- packing (train_unet2x.UNet2x.forward) ----
// in : 12 ch = 2x2 space-to-depth of (sqrt(z) - 0.5) * 4, channel c * 4 + dy * 2 + dx, + 100 sigma (13th)
//      v2 ('UNT2', bias-free, train_unet_bf.py): sqrt(z) * 4 (no offset), 13th = 100 sigma x the block's mean
//      per-pixel noise scale ns (lost frames). No biases and no offset: x -> a x, sigma -> a sigma gives
//      out -> a out, the same denoising at every brightness / gain.
// out: 12 ch residual r; sqrt(x) = sqrt(z) + 0.1 * depth-to-space(r)
constexpr int kIn = 13, kOut = 12;

// Packed NHWC input of the window [y0, y0 + h) x [x0, x0 + w) of the packed grid (edge-replicated).
struct PackIn { float s100; const float* ns; float off; };   // ns: per HR pixel (H x W) or null; off 0.5 (v1) / 0 (v2)
void Pack(const float* z, int H, int W, const PackIn& pi, int y0, int x0, int h, int w, float* o) {
  const size_t HW = size_t(H) * W;
  const int ph = H / 2, pw = W / 2;
  Par(h, [&](int ya, int yb) {
  for (int y = ya; y < yb; ++y)
    for (int x = 0; x < w; ++x) {
      const int py = std::min(std::max(y0 + y, 0), ph - 1), px = std::min(std::max(x0 + x, 0), pw - 1);
      float* p = o + (size_t(y) * w + x) * kIn;
      for (int c = 0; c < 3; ++c)
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx)
            p[c * 4 + dy * 2 + dx] = (std::sqrt(std::max(z[c * HW + size_t(2 * py + dy) * W + 2 * px + dx], 0.0f)) - pi.off) * 4.0f;
      float g = 1.0f;
      if (pi.ns) {
        const float* q = pi.ns + size_t(2 * py) * W + 2 * px;
        g = 0.25f * (q[0] + q[1] + q[W] + q[W + 1]);
      }
      p[12] = pi.s100 * g;
    }
  });
}

// Writes the residual r (NHWC, window w wide) of packed rows/cols [ky0, ky1) x [kx0, kx1) (window coords) into x.
void Unpack(const float* z, int H, int W, int y0, int x0, int w, const float* r, int ky0, int ky1, int kx0, int kx1, float* xo) {
  const size_t HW = size_t(H) * W;
  Par(std::max(ky1 - ky0, 0), [&](int ya, int yb) {
  for (int y = ky0 + ya; y < ky0 + yb; ++y)
    for (int x = kx0; x < kx1; ++x) {
      const int py = y0 + y, px = x0 + x;
      if (py < 0 || px < 0 || py >= H / 2 || px >= W / 2) continue;
      const float* p = r + (size_t(y) * w + x) * kOut;
      for (int c = 0; c < 3; ++c)
        for (int dy = 0; dy < 2; ++dy)
          for (int dx = 0; dx < 2; ++dx) {
            const size_t i = c * HW + size_t(2 * py + dy) * W + 2 * px + dx;
            const float s = std::sqrt(std::max(z[i], 0.0f)) + 0.1f * p[c * 4 + dy * 2 + dx];
            xo[i] = s > 0.0f ? s * s : 0.0f;
          }
    }
  });
}

// ---- portable CPU network (research/prior/unet_bin.py weights, torch layouts) ----
struct Conv { int ci, co, k, stride; bool tconv, relu; std::vector<float> w, b; };
struct Net { int c0 = 0, c1 = 0, c2 = 0; std::vector<Conv> l; };   // e0 e0 d1 d1 d2 d2 d2 u2 m1 u1 m0 m0

bool LoadNet(const char* path, Net* n, std::string* err) {
  FILE* f = path ? std::fopen(path, "rb") : nullptr;
  if (!f) { *err = std::string("unet weights missing: ") + (path ? path : "(LKRL_UNET_BIN unset)"); return false; }
  char magic[4]; int32_t c[3];
  bool ok = std::fread(magic, 1, 4, f) == 4 && (std::memcmp(magic, "UNT1", 4) == 0 || std::memcmp(magic, "UNT2", 4) == 0) && std::fread(c, 4, 3, f) == 3;
  if (ok) {
    n->c0 = c[0]; n->c1 = c[1]; n->c2 = c[2];
    const int c0 = c[0], c1 = c[1], c2 = c[2];
    //               ci       co  k  stride tconv  relu
    const int spec[12][6] = {{kIn, c0, 3, 1, 0, 1}, {c0, c0, 3, 1, 0, 1}, {c0, c1, 3, 2, 0, 1}, {c1, c1, 3, 1, 0, 1},
                             {c1, c2, 3, 2, 0, 1}, {c2, c2, 3, 1, 0, 1}, {c2, c2, 3, 1, 0, 1}, {c2, c1, 2, 2, 1, 0},
                             {c1, c1, 3, 1, 0, 1}, {c1, c0, 2, 2, 1, 0}, {c0, c0, 3, 1, 0, 1}, {c0, kOut, 3, 1, 0, 0}};
    for (const auto& s : spec) {
      Conv cv{s[0], s[1], s[2], s[3], s[4] != 0, s[5] != 0, {}, {}};
      cv.w.resize(size_t(s[0]) * s[1] * s[2] * s[2]); cv.b.resize(s[1]);
      ok = ok && std::fread(cv.w.data(), 4, cv.w.size(), f) == cv.w.size() && std::fread(cv.b.data(), 4, cv.b.size(), f) == cv.b.size();
      n->l.push_back(std::move(cv));
    }
  }
  std::fclose(f);
  if (!ok) *err = std::string("bad unet weights: ") + path;
  return ok;
}

template <class F> void Par(int n, F f) {
  const int nt = std::max(1, std::min(int(std::thread::hardware_concurrency()), 8));
  std::vector<std::thread> th;
  for (int t = 1; t < nt; ++t) th.emplace_back(f, n * t / nt, n * (t + 1) / nt);
  f(0, n / nt);
  for (auto& x : th) x.join();
}

// Planar CHW tensors. Conv: torch weight O x I x k x k, pad 1 (3x3); tconv: torch I x O x 2 x 2, stride 2.
std::vector<float> Run(const Conv& c, const std::vector<float>& in, int h, int w, int* oh, int* ow) {
  if (c.tconv) {
    *oh = h * 2; *ow = w * 2;
    std::vector<float> o(size_t(c.co) * *oh * *ow);
    Par(c.co, [&](int a, int b) {
      for (int co = a; co < b; ++co) {
        float* op = &o[size_t(co) * *oh * *ow];
        std::fill(op, op + size_t(*oh) * *ow, c.b[co]);
        for (int ci = 0; ci < c.ci; ++ci) {
          const float* ip = &in[size_t(ci) * h * w];
          const float* wk = &c.w[(size_t(ci) * c.co + co) * 4];
          for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
              const float v = ip[size_t(y) * w + x];
              float* q = op + size_t(2 * y) * *ow + 2 * x;
              q[0] += v * wk[0]; q[1] += v * wk[1]; q[*ow] += v * wk[2]; q[*ow + 1] += v * wk[3];
            }
        }
      }
    });
    return o;
  }
  const int s = c.stride;
  *oh = (h + s - 1) / s; *ow = (w + s - 1) / s;
  const int OH = *oh, OW = *ow;
  std::vector<float> o(size_t(c.co) * OH * OW);
  Par(c.co, [&](int a, int b) {
    std::vector<float> acc(size_t(OH) * OW);
    for (int co = a; co < b; ++co) {
      std::fill(acc.begin(), acc.end(), c.b[co]);
      for (int ci = 0; ci < c.ci; ++ci) {
        const float* ip = &in[size_t(ci) * h * w];
        const float* wk = &c.w[(size_t(co) * c.ci + ci) * 9];
        for (int ky = 0; ky < 3; ++ky)
          for (int kx = 0; kx < 3; ++kx) {
            const float wv = wk[ky * 3 + kx];
            for (int y = 0; y < OH; ++y) {
              const int iy = y * s + ky - 1; if (iy < 0 || iy >= h) continue;
              const float* row = ip + size_t(iy) * w;
              float* ar = &acc[size_t(y) * OW];
              const int xlo = kx == 0 ? 1 : 0, xhi = std::min(OW, (w - kx) / s + 1);   // 0 <= x s + kx - 1 < w
              for (int x = xlo; x < xhi; ++x) ar[x] += wv * row[x * s + kx - 1];
            }
          }
      }
      float* op = &o[size_t(co) * OH * OW];
      for (size_t i = 0; i < acc.size(); ++i) op[i] = c.relu ? std::max(acc[i], 0.0f) : acc[i];
    }
  });
  return o;
}

// NHWC packed input (h x w x 13) -> NHWC residual (h x w x 12). h, w multiples of 4.
void RunNet(const Net& n, const std::vector<float>& nhwc, int h, int w, std::vector<float>* res) {
  std::vector<float> x(size_t(kIn) * h * w);
  for (int c = 0; c < kIn; ++c)
    for (size_t i = 0; i < size_t(h) * w; ++i) x[size_t(c) * h * w + i] = nhwc[i * kIn + c];
  int a, b, a1, b1, a2, b2, uh, uw;
  auto t = Run(n.l[0], x, h, w, &a, &b);
  auto f0 = Run(n.l[1], t, a, b, &a, &b);
  t = Run(n.l[2], f0, a, b, &a1, &b1);
  auto f1 = Run(n.l[3], t, a1, b1, &a1, &b1);
  t = Run(n.l[4], f1, a1, b1, &a2, &b2);
  t = Run(n.l[5], t, a2, b2, &a2, &b2);
  auto f2 = Run(n.l[6], t, a2, b2, &a2, &b2);
  auto u2 = Run(n.l[7], f2, a2, b2, &uh, &uw);
  for (size_t i = 0; i < u2.size(); ++i) u2[i] += f1[i];
  auto g1 = Run(n.l[8], u2, uh, uw, &uh, &uw);
  auto u1 = Run(n.l[9], g1, uh, uw, &uh, &uw);
  for (size_t i = 0; i < u1.size(); ++i) u1[i] += f0[i];
  t = Run(n.l[10], u1, uh, uw, &a, &b);
  auto r = Run(n.l[11], t, a, b, &a, &b);
  res->resize(size_t(h) * w * kOut);
  for (int c = 0; c < kOut; ++c)
    for (size_t i = 0; i < size_t(h) * w; ++i) (*res)[i * kOut + c] = r[size_t(c) * h * w + i];
}

const Net* CpuNet(int scale, std::string* err) {
  static std::mutex mu; static Net net[2]; static bool loaded[2] = {}; static std::string lerr[2];
  std::lock_guard<std::mutex> lk(mu);
  const int k = Slot(scale);
  if (!loaded[k] && lerr[k].empty()) {
    const char* path = UnetBinPath(scale);
    if (!path) lerr[k] = "no CPU network for this scale";
    else LoadNet(path, &net[k], &lerr[k]);
  }
  loaded[k] = lerr[k].empty();
  if (!loaded[k]) { *err = lerr[k]; return nullptr; }
  return &net[k];
}

bool CpuApply(int scale, const float* z, int H, int W, const PackIn& s100, float* xo, std::string* err) {
  const Net* np = CpuNet(scale, err);
  if (!np) return false;
  const Net& net = *np;
  // packed grid padded up to a multiple of 4 (two stride-2 levels), edge-replicated
  const int ph = H / 2, pw = W / 2, h = (ph + 3) / 4 * 4, w = (pw + 3) / 4 * 4;
  std::vector<float> in(size_t(h) * w * kIn), r;
  Pack(z, H, W, s100, 0, 0, h, w, in.data());
  RunNet(net, in, h, w, &r);
  Unpack(z, H, W, 0, 0, w, r.data(), 0, ph, 0, pw, xo);
  return true;
}

#ifdef __ANDROID__
// ---- LiteRT CompiledModel (libLiteRt.so 2.4.x C API, dlopen; opaque handles) ----
using Status = int;
typedef void* H_;
struct Any { int type; union { bool b; int64_t i; double r; const char* s; const void* p; }; };
struct EnvOption { int tag; Any value; };
struct alignas(8) Blob { unsigned char b[256]; };   // LiteRtRankedTensorType (dims at byte 8)
struct Api {
  Status (*CreateEnvironment)(int, const EnvOption*, H_*);
  Status (*CreateModelFromFile)(H_, const char*, H_*);
  Status (*CreateOptions)(H_*);
  Status (*SetOptionsHardwareAccelerators)(H_, int);
  Status (*CreateCompiledModel)(H_, H_, H_, H_*);
  Status (*GetModelSignature)(H_, size_t, H_*);
  Status (*GetSignatureInputTensorByIndex)(H_, size_t, H_*);
  Status (*GetSignatureOutputTensorByIndex)(H_, size_t, H_*);
  Status (*GetRankedTensorType)(H_, Blob*);
  Status (*GetCompiledModelInputBufferRequirements)(H_, size_t, size_t, H_*);
  Status (*GetCompiledModelOutputBufferRequirements)(H_, size_t, size_t, H_*);
  Status (*CreateManagedTensorBufferFromRequirements)(H_, const Blob*, H_, H_*);
  Status (*LockTensorBuffer)(H_, void**, int);
  Status (*UnlockTensorBuffer)(H_);
  Status (*RunCompiledModel)(H_, size_t, size_t, H_*, size_t, H_*);
  Status (*GetCompiledModelLastInferenceDuration)(H_, int64_t*);
  void (*DestroyCompiledModel)(H_) = nullptr;   // optional (UnetReleaseOther)
  void (*DestroyModel)(H_) = nullptr;
  void (*DestroyTensorBuffer)(H_) = nullptr;
  void (*DestroyEnvironment)(H_) = nullptr;
  Status (*CreateTensorBufferFromAhwb)(H_, const Blob*, void*, size_t, void*, H_*);
};
struct Npu {
  Api a{}; H_ env = nullptr, cm = nullptr, in = nullptr, out = nullptr, model = nullptr; int h = 0, w = 0; std::string error, acc; Blob ti{}, to{};
  std::vector<std::pair<void*, H_>> wrapped;   // AHWB -> LiteRT tensor buffer (UnetRunAhwb; dropped by UnetFreeAhwb)
};
std::mutex& g_npu_mu = NpuSetupMutex();   // NPU setup, AHWB wrapper caches (shared with LK-R v2, lkrl_api.h)
Npu* g_npu[2] = {};    // GetNpu: [0] 1x, [1] 2x

// The per-vendor LiteRT dispatch folder (links to this SoC vendor's Dispatch/CompilerPlugin pair beside libLiteRt.so, plus
// the downloaded QNN libraries on Qualcomm); shared by the Lite UNet and the v2 prior (UnetDispatchDir).
bool DispatchDirImpl(void* litert_sym, std::string* out, std::string* err, std::string* qnn_out = nullptr) {
  // Dispatch / compiler-plugin libraries (libLiteRtDispatch_<vendor>.so): LKRL_UNET_DISPATCH_DIR, else the directory
  // libLiteRt.so was loaded from (the app's extracted native library dir).
  std::string libdir;
  if (Dl_info di{}; dladdr(litert_sym, &di) && di.dli_fname) {
    libdir = di.dli_fname; libdir.resize(libdir.rfind('/') == std::string::npos ? 0 : libdir.rfind('/'));
    if (libdir.find('!') != std::string::npos) libdir.clear();   // inside the APK: not a directory
  }
  // LiteRT tries every dispatch library in the folder (a Qualcomm one on a MediaTek phone fails the run:
  // "No usable Dispatch runtime"), so the folder holds only this SoC vendor's pair, as links.
  std::string vdir;
  char soc[PROP_VALUE_MAX] = {};
  __system_property_get("ro.soc.manufacturer", soc);
  const std::string sv(soc);
  const char* vendor = sv == "Mediatek" || sv == "MediaTek" ? "MediaTek" : (sv == "QTI" || sv == "Qualcomm") ? "Qualcomm"
                     : sv == "Google" ? "GoogleTensor" : nullptr;
  if (vendor && !libdir.empty() && !g_cache_dir.empty()) {
    vdir = g_cache_dir + "/litert_" + vendor;
    mkdir(vdir.c_str(), 0700);
    for (const char* kind : {"Dispatch", "CompilerPlugin"}) {
      const std::string name = std::string("libLiteRt") + kind + "_" + vendor + ".so", dst = vdir + "/" + name;
      const std::string src = libdir + "/" + name;
      // No library for this SoC in the app (Google Tensor): no NPU. Without this check LiteRT was started anyway and
      // tried its GPU, which refuses these int16 models (Pixel 8 Pro, 2026-12-17: 0.4 s per start, 20 error lines).
      if (std::strcmp(kind, "Dispatch") == 0 && access(src.c_str(), R_OK) != 0) { *err = "no NPU library for SoC '" + sv + "' in the app"; return false; }
      char cur[1024]; const ssize_t cl = readlink(dst.c_str(), cur, sizeof(cur) - 1);
      if (cl > 0 && std::string(cur, size_t(cl)) == src) continue;   // second model: the link is already there
      unlink(dst.c_str());
      if (symlink(src.c_str(), dst.c_str()) != 0) vdir.clear();
    }
  }
  // Qualcomm: LiteRT's dispatch loads libQnn*.so from this folder and points ADSP_LIBRARY_PATH (the Hexagon
  // Skel) at it, so the downloaded QNN files are linked in too. None = no NPU here (Vulkan network).
  std::string qnn;   // the downloaded QNN folder in use (Qualcomm), for the failure marker below
  if (!vdir.empty() && std::string(vendor) == "Qualcomm") {
    const char* qd = std::getenv("LKRL_QNN_DIR");
    qnn = qd ? qd : "";
    int linked = 0;
    // Drop old libQnn* links first: QnnRuntime's version ladder deletes a failed Hexagon generation's files, and a
    // dangling libQnnHtpV<N>Stub.so link would still be found by name.
    if (DIR* d = opendir(vdir.c_str())) {
      std::vector<std::string> old;
      while (dirent* e = readdir(d)) if (std::string(e->d_name).rfind("libQnn", 0) == 0) old.push_back(vdir + "/" + e->d_name);
      closedir(d);
      for (const auto& f : old) unlink(f.c_str());
    }
    if (DIR* d = qnn.empty() ? nullptr : opendir(qnn.c_str())) {
      while (dirent* e = readdir(d)) {
        const std::string nm = e->d_name;
        if (nm.rfind("libQnn", 0) != 0 || nm.size() < 4 || nm.compare(nm.size() - 3, 3, ".so") != 0) continue;
        const std::string src = qnn + "/" + nm, dst = vdir + "/" + nm;
        unlink(dst.c_str());
        linked += symlink(src.c_str(), dst.c_str()) == 0;
      }
      closedir(d);
    }
    if (!linked) { *err = "Hexagon runtime not downloaded"; return false; }
  }
  const char* dir = std::getenv("LKRL_UNET_DISPATCH_DIR");
  if (!dir || !*dir) dir = !vdir.empty() ? vdir.c_str() : nullptr;
  if (!dir) { *err = std::string("no LiteRT dispatch folder for SoC '") + soc + "'"; return false; }
  *out = dir;
  if (qnn_out) *qnn_out = qnn;
  return true;
}

#define LKRL_SYM(n) ok = ok && (*reinterpret_cast<void**>(&A.n) = dlsym(lib, "LiteRt" #n)) != nullptr
Npu* MakeNpu(const char* model) {
  {
    Npu* n = new Npu; Api& A = n->a;
    if (!model || !*model) { n->error = "LKRL_UNET_TFLITE unset"; return n; }
    void* lib = dlopen("libLiteRt.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) { n->error = std::string("no libLiteRt.so: ") + dlerror(); return n; }
    bool ok = true;
    LKRL_SYM(CreateEnvironment); LKRL_SYM(CreateModelFromFile); LKRL_SYM(CreateOptions); LKRL_SYM(SetOptionsHardwareAccelerators);
    LKRL_SYM(CreateCompiledModel); LKRL_SYM(GetModelSignature); LKRL_SYM(GetSignatureInputTensorByIndex);
    LKRL_SYM(GetSignatureOutputTensorByIndex); LKRL_SYM(GetRankedTensorType); LKRL_SYM(GetCompiledModelInputBufferRequirements);
    LKRL_SYM(GetCompiledModelOutputBufferRequirements); LKRL_SYM(CreateManagedTensorBufferFromRequirements);
    LKRL_SYM(LockTensorBuffer); LKRL_SYM(UnlockTensorBuffer); LKRL_SYM(RunCompiledModel); LKRL_SYM(GetCompiledModelLastInferenceDuration);
    *reinterpret_cast<void**>(&A.CreateTensorBufferFromAhwb) = dlsym(lib, "LiteRtCreateTensorBufferFromAhwb");   // optional
    *reinterpret_cast<void**>(&A.DestroyCompiledModel) = dlsym(lib, "LiteRtDestroyCompiledModel");
    *reinterpret_cast<void**>(&A.DestroyModel) = dlsym(lib, "LiteRtDestroyModel");
    *reinterpret_cast<void**>(&A.DestroyTensorBuffer) = dlsym(lib, "LiteRtDestroyTensorBuffer");
    *reinterpret_cast<void**>(&A.DestroyEnvironment) = dlsym(lib, "LiteRtDestroyEnvironment");
    if (!ok) { n->error = "libLiteRt.so: missing symbol"; return n; }
    std::string ddir, qnn;   // qnn: the downloaded QNN folder in use (Qualcomm), for the failure marker below
    if (!DispatchDirImpl(reinterpret_cast<void*>(A.CreateEnvironment), &ddir, &n->error, &qnn)) return n;
    const char* dir = ddir.c_str();
    std::vector<EnvOption> eo;
    if (dir && *dir) {
      EnvOption o{}; o.value.type = 8; o.value.s = dir;   // kLiteRtAnyTypeString
      o.tag = 0; eo.push_back(o);                         // CompilerPluginLibraryDir
      o.tag = 1; eo.push_back(o);                         // DispatchLibraryDir
    }
    H_ m = nullptr, opt = nullptr, sig = nullptr, ti = nullptr, to = nullptr, ri = nullptr, ro = nullptr;
    Blob bi{}, bo{};
    const char* step = "env";
    Status s = A.CreateEnvironment(int(eo.size()), eo.data(), &n->env);
    if (!s) { step = "model"; s = A.CreateModelFromFile(n->env, model, &m); }
    // Accelerators in order (LKRL_UNET_ACC, default "npu,gpu"); each alone, so no silent LiteRT CPU fallback
    // (the portable CPU network is the last resort, in UnetApply).
    if (!s) {
      const char* order = std::getenv("LKRL_UNET_ACC"); std::string ord = order && *order ? order : "npu,gpu", tried;
      s = 1; step = "compile";
      for (size_t p = 0; p < ord.size() && !n->cm;) {
        size_t e = ord.find_first_of(",+", p); if (e == std::string::npos) e = ord.size();
        const std::string a = ord.substr(p, e - p); p = e + 1;
        const int bit = a == "npu" ? 1 << 2 : a == "gpu" ? 1 << 1 : 0;
        if (!bit) continue;
        H_ o = nullptr;
        if (A.CreateOptions(&o) || A.SetOptionsHardwareAccelerators(o, bit)) continue;
        s = A.CreateCompiledModel(n->env, m, o, &n->cm);
        tried += (tried.empty() ? "" : ", ") + a + (s ? " failed" : " ok");
        if (!s) n->acc = a; else n->cm = nullptr;
      }
      // Hexagon compile failed with the downloaded runtime: leave a marker for QnnRuntime, which (after a second
      // app start with the same result) moves to the next Hexagon generation instead of trusting a SoC table.
      if (!qnn.empty() && tried.find("npu failed") != std::string::npos) {
        if (FILE* f = std::fopen((qnn + "/npu_failed").c_str(), "a")) { std::fprintf(f, "%s\n", tried.c_str()); std::fclose(f); }
      }
      if (!n->cm) { n->error = "LiteRT compile: " + tried; return n; }
      (void)opt;
    }
    if (!s) { step = "signature"; s = A.GetModelSignature(m, 0, &sig); }
    if (!s) s = A.GetSignatureInputTensorByIndex(sig, 0, &ti);
    if (!s) s = A.GetSignatureOutputTensorByIndex(sig, 0, &to);
    if (!s) s = A.GetRankedTensorType(ti, &bi);
    if (!s) s = A.GetRankedTensorType(to, &bo);
    if (!s) { step = "buffers"; s = A.GetCompiledModelInputBufferRequirements(n->cm, 0, 0, &ri); }
    if (!s) s = A.GetCompiledModelOutputBufferRequirements(n->cm, 0, 0, &ro);
    if (!s) s = A.CreateManagedTensorBufferFromRequirements(n->env, &bi, ri, &n->in);
    if (!s) s = A.CreateManagedTensorBufferFromRequirements(n->env, &bo, ro, &n->out);
    if (s) { n->error = std::string("LiteRT ") + step + " failed (" + std::to_string(s) + ")"; n->cm = nullptr; return n; }
    n->ti = bi; n->to = bo; n->model = m;
    int32_t d[4]; std::memcpy(d, bi.b + 8, sizeof(d));
    n->h = d[1]; n->w = d[2];
    if (d[3] != kIn || (n->h & 3) || (n->w & 3)) { n->error = "unexpected model input shape"; n->cm = nullptr; }
    __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "LiteRT %s model %s: %dx%d %s", n->acc.c_str(), model, n->w, n->h, n->error.c_str());
    return n;
  }
}

// One compiled model per scale (1x, 2x), made on first use.
std::atomic<int> g_prewarming{0};

// Frees the NPU model of the scale NOT being merged (2026-12-05: with both 1x and 2x models resident the full 2x JPEG
// develop after the merge was OOM-killed on the 8 GB phone). Next merge at that scale compiles it again (~0.3-1 s).
void ReleaseNpuSlot(int k) {
  std::lock_guard<std::mutex> lk(g_npu_mu);
  Npu* n = g_npu[k];
  if (!n || !n->cm || g_prewarming.load()) return;
  Api& A = n->a;
  if (!A.DestroyCompiledModel || !A.DestroyTensorBuffer) return;
  for (auto& wb : n->wrapped) A.DestroyTensorBuffer(wb.second);
  if (n->in) A.DestroyTensorBuffer(n->in);
  if (n->out) A.DestroyTensorBuffer(n->out);
  A.DestroyCompiledModel(n->cm);
  if (n->model && A.DestroyModel) A.DestroyModel(n->model);
  if (n->env && A.DestroyEnvironment) A.DestroyEnvironment(n->env);
  delete n; g_npu[k] = nullptr;
  __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "released NPU model slot %d", k);
}

Npu* GetNpu(int scale) {
  std::lock_guard<std::mutex> lk(g_npu_mu);
  const int k = Slot(scale);
  if (!g_npu[k]) {
    g_npu[k] = MakeNpu(UnetTflitePath(scale));
    if (g_npu[k] && !g_npu[k]->cm)   // a silent fallback cost 2x time on the phone (2026-12-08): say why
      __android_log_print(ANDROID_LOG_WARN, "LkrUnet", "NPU model %dx unavailable (Vulkan network instead): %s", scale, g_npu[k]->error.c_str());
  }
  return g_npu[k];
}
#undef LKRL_SYM

// Model-sized windows over the packed grid; each keeps its centre (margin m) so seams see full context.
bool NpuApply(int scale, const float* z, int H, int W, const PackIn& s100, float* xo, std::string* err) {
  Npu* n = GetNpu(scale);
  if (!n->cm) { *err = n->error; return false; }
  static std::mutex mu;
  std::lock_guard<std::mutex> lk(mu);
  using clk = std::chrono::steady_clock;
  double tp = 0, tr = 0, tu = 0;
  auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
  const int ph = H / 2, pw = W / 2, mh = n->h, mw = n->w;
  const int m = (mh >= ph && mw >= pw) ? 0 : 16;
  const int sy = std::max(1, mh - 2 * m), sx = std::max(1, mw - 2 * m);
  for (int by = -m; by < ph - m; by += sy)
    for (int bx = -m; bx < pw - m; bx += sx) {
      void* p = nullptr;
      auto t = clk::now();
      if (Status ls = n->a.LockTensorBuffer(n->in, &p, 1)) { *err = "LiteRT lock in (" + std::to_string(ls) + ")"; return false; }
      Pack(z, H, W, s100, by, bx, mh, mw, static_cast<float*>(p));
      n->a.UnlockTensorBuffer(n->in);
      tp += ms(t); t = clk::now();
      if (Status rs = n->a.RunCompiledModel(n->cm, 0, 1, &n->in, 1, &n->out)) { *err = "LiteRT run (" + std::to_string(rs) + ")"; return false; }
      tr += ms(t); t = clk::now();
      if (n->a.LockTensorBuffer(n->out, &p, 0)) { *err = "LiteRT lock out"; return false; }
      const int ky0 = by < 0 ? -by : m, kx0 = bx < 0 ? -bx : m;
      Unpack(z, H, W, by, bx, mw, static_cast<const float*>(p), ky0, std::min(mh - m, ph - by), kx0, std::min(mw - m, pw - bx), xo);
      n->a.UnlockTensorBuffer(n->out);
      tu += ms(t);
    }
  int64_t nat = 0; n->a.GetCompiledModelLastInferenceDuration(n->cm, &nat);
  __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "pack %.1f run %.1f (last native %.1f) unpack %.1f ms", tp, tr, nat / 1e6, tu);
  return true;
}
#endif

}  // namespace

void UnetConfigure(int scale, const char* tflite, const char* bin) {
  const int k = Slot(scale);
  g_tflite[k] = tflite ? tflite : ""; g_bin[k] = bin ? bin : "";
}

const char* UnetTflitePath(int scale) {
  const char* e = std::getenv(scale == 1 ? "LKRL_UNET1_TFLITE" : "LKRL_UNET_TFLITE");
  if (e && *e) return e;
  const std::string& g = g_tflite[Slot(scale)];
  return g.empty() ? nullptr : g.c_str();
}

const char* UnetBinPath(int scale) {
  const char* e = std::getenv(scale == 1 ? "LKRL_UNET1_BIN" : "LKRL_UNET_BIN");
  if (e && *e) return e;
  const std::string& g = g_bin[Slot(scale)];
  return g.empty() ? nullptr : g.c_str();
}


namespace { std::mutex g_hang_mu; }
static std::string HangFile() { return g_cache_dir.empty() ? std::string() : g_cache_dir + "/lkr_vknet_hang.txt"; }
bool VulkanNetHangRecorded(unsigned vendor, unsigned driver) {
  std::lock_guard<std::mutex> lk(g_hang_mu);
  const std::string f = HangFile();
  if (f.empty()) return false;
  bool hit = false;
  if (FILE* fp = std::fopen(f.c_str(), "r")) {
    unsigned v = 0, d = 0;
    while (!hit && std::fscanf(fp, "%x %x", &v, &d) == 2) hit = v == vendor && d == driver;
    std::fclose(fp);
  }
  return hit;
}
void RecordVulkanNetHang(unsigned vendor, unsigned driver) {
  if (VulkanNetHangRecorded(vendor, driver)) return;
  std::lock_guard<std::mutex> lk(g_hang_mu);
  const std::string f = HangFile();
  if (f.empty()) return;
  if (FILE* fp = std::fopen(f.c_str(), "a")) { std::fprintf(fp, "%x %x\n", vendor, driver); std::fclose(fp); }
#ifdef __ANDROID__
  __android_log_print(ANDROID_LOG_WARN, "LkrUnet", "GPU hang recorded for vendor %x driver %x: UNet / learned rejection convs use the safe build from now on", vendor, driver);
#endif
}

int UnetModelVersion(int scale) {
  static std::mutex mu; static std::string path[2]; static int ver[2] = {0, 0};
  const char* b = UnetBinPath(scale);
  if (!b) return 1;
  std::lock_guard<std::mutex> lk(mu);
  const int k = Slot(scale);
  if (path[k] != b) {
    path[k] = b; ver[k] = 1;
    if (FILE* f = std::fopen(b, "rb")) {
      char m[4];
      if (std::fread(m, 1, 4, f) == 4 && std::memcmp(m, "UNT2", 4) == 0) ver[k] = 2;
      std::fclose(f);
    }
  }
  return ver[k];
}

bool UnetDefaultOn(int scale) {
  if (scale != 1 && scale != 2) return false;
  if (const char* v = std::getenv("LKRL_UNET")) return std::atoi(v) != 0 && (UnetTflitePath(scale) || UnetBinPath(scale));
  // LiteRT (NPU, else its GPU) with a .tflite; else the .bin network on Vulkan (unet_conv.comp: F-Droid, no NPU)
  return UnetTflitePath(scale) || UnetBinPath(scale);
}

bool UnetGpuWeights(int scale, std::vector<float>* wb, std::vector<UnetGpuLayer>* layers, std::string* err) {
  const Net* n = CpuNet(scale, err);
  if (!n) return false;
  wb->clear(); layers->clear();
  for (const Conv& c : n->l) {
    const int nt = c.tconv ? 4 : 9;
    UnetGpuLayer L{c.ci, c.co, c.tconv ? 0 : c.stride, c.relu ? 1 : 0, int(wb->size()), 0};
    wb->resize(wb->size() + size_t(c.co) * nt * c.ci);
    for (int co = 0; co < c.co; ++co)
      for (int t = 0; t < nt; ++t)
        for (int ci = 0; ci < c.ci; ++ci)   // conv: torch O x I x 3 x 3; tconv: I x O x 2 x 2
          (*wb)[size_t(L.off) + (size_t(co) * nt + t) * c.ci + ci] =
              c.tconv ? c.w[(size_t(ci) * c.co + co) * 4 + t] : c.w[(size_t(co) * c.ci + ci) * 9 + t];
    L.boff = int(wb->size());
    wb->insert(wb->end(), c.b.begin(), c.b.end());
    layers->push_back(L);
  }
  return true;
}

void UnetSetCacheDir(const char* dir) {
  if (!dir) return;
#ifdef __ANDROID__
  std::lock_guard<std::mutex> lk(g_npu_mu);
  g_cache_dir = dir;
  // A model that failed only for want of this folder retries on next use (2026-12-08: the prewarm ran first and
  // the cached failure kept the whole session on the Vulkan UNet).
  for (Npu*& n : g_npu)
    if (n && !n->cm && n->error.rfind("no LiteRT dispatch folder", 0) == 0) { delete n; n = nullptr; }
#else
  g_cache_dir = dir;
#endif
}

std::mutex& UnetNpuMutex() { return NpuSetupMutex(); }

bool UnetDispatchDir(std::string* dir, std::string* err) {
#ifndef __ANDROID__
  (void)dir; *err = "no LiteRT dispatch off Android";
  return false;
#else
  void* lib = dlopen("libLiteRt.so", RTLD_NOW | RTLD_LOCAL);
  if (!lib) { *err = std::string("dlopen libLiteRt.so: ") + dlerror(); return false; }
  void* sym = dlsym(lib, "LiteRtCreateEnvironment");
  std::lock_guard<std::mutex> lk(g_npu_mu);   // the link folder is rebuilt in place
  const bool ok = sym && DispatchDirImpl(sym, dir, err);
  if (!sym) *err = "libLiteRt.so: missing symbol";
  dlclose(lib);   // the caller's own dlopen keeps it loaded
  return ok;
#endif
}
void WnetConfigure(const char* path) { g_wnet = path ? path : ""; }
const char* WnetPath() {
  if (const char* e = std::getenv("LKRL_WNET")) return (*e && std::strcmp(e, "0") != 0) ? e : nullptr;

  return g_wnet.empty() ? nullptr : g_wnet.c_str();
}

bool UnetRunPacked(int scale, const float* in, float* out, int ph, int pw, std::string* device, std::string* err) {
  std::string e;
#ifdef __ANDROID__
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  Npu* n = GetNpu(scale);
  if (n->cm && n->h == ph && n->w == pw) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    const size_t ni = size_t(ph) * pw * kIn, no = size_t(ph) * pw * kOut;
    void* p = nullptr;
    if (!n->a.LockTensorBuffer(n->in, &p, 1)) {
      std::memcpy(p, in, ni * 4); n->a.UnlockTensorBuffer(n->in);
      const double tc = std::chrono::duration<double, std::milli>(clk::now() - t0).count();
      if (!n->a.RunCompiledModel(n->cm, 0, 1, &n->in, 1, &n->out) && !n->a.LockTensorBuffer(n->out, &p, 0)) {
        std::memcpy(out, p, no * 4); n->a.UnlockTensorBuffer(n->out);
        int64_t nat = 0; n->a.GetCompiledModelLastInferenceDuration(n->cm, &nat);
        *device = "litert-" + n->acc;
        __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "packed %dx%d on %s: %.1f ms (copy in %.1f, native %.1f)", pw, ph,
                            device->c_str(), std::chrono::duration<double, std::milli>(clk::now() - t0).count(), tc, nat / 1e6);
        return true;
      }
    }
    e = "LiteRT run failed";
  } else e = n->cm ? "model shape != tile" : n->error;
#endif
  const Net* net = CpuNet(scale, err);
  if (!net || (ph | pw) & 3) { if (net) *err = "tile not a multiple of 8"; if (!e.empty()) *err = e + "; " + *err; return false; }
  std::vector<float> vin(in, in + size_t(ph) * pw * kIn), r;
  RunNet(*net, vin, ph, pw, &r);
  std::memcpy(out, r.data(), r.size() * 4);
  *device = "cpu";
  return true;
}

bool UnetNpuShape(int scale, int* ph, int* pw) {
#ifdef __ANDROID__
  if (!UnetTflitePath(scale)) return false;
  Npu* n = GetNpu(scale);
  if (!n->cm) return false;
  *ph = n->h; *pw = n->w;
  return true;
#else
  (void)scale; (void)ph; (void)pw;
  return false;
#endif
}

void* UnetAllocAhwb(size_t bytes) {
#ifdef __ANDROID__
  AHardwareBuffer_Desc d{};
  d.width = uint32_t(bytes); d.height = 1; d.layers = 1; d.format = AHARDWAREBUFFER_FORMAT_BLOB;
  d.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER | AHARDWAREBUFFER_USAGE_CPU_READ_RARELY | AHARDWAREBUFFER_USAGE_CPU_WRITE_RARELY;
  AHardwareBuffer* hb = nullptr;
  return AHardwareBuffer_allocate(&d, &hb) == 0 ? hb : nullptr;
#else
  (void)bytes;
  return nullptr;
#endif
}

void UnetFreeAhwb(void* hb) {
#ifdef __ANDROID__
  if (!hb) return;
  {   // drop LiteRT wrappers of this AHWB (a later allocation can reuse the address)
    std::lock_guard<std::mutex> lk(g_npu_mu);
    for (Npu* n : g_npu) {
      if (!n) continue;
      for (size_t i = 0; i < n->wrapped.size();)
        if (n->wrapped[i].first == hb) n->wrapped.erase(n->wrapped.begin() + long(i)); else ++i;
    }
  }
  AHardwareBuffer_release(static_cast<AHardwareBuffer*>(hb));
#else
  (void)hb;
#endif
}

bool UnetRunAhwb(int scale, void* in, void* out, std::string* device, std::string* err) {
#ifdef __ANDROID__
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  Npu* n = GetNpu(scale);
  if (!n->cm || !n->a.CreateTensorBufferFromAhwb) { *err = n->cm ? "no LiteRtCreateTensorBufferFromAhwb" : n->error; return false; }
  static std::mutex run_mu;
  std::lock_guard<std::mutex> rk(run_mu);
  auto get = [&](void* hb, const Blob* t) -> H_ {
    std::lock_guard<std::mutex> lk(g_npu_mu);
    for (auto& w : n->wrapped) if (w.first == hb) return w.second;
    H_ b = nullptr;
    if (n->a.CreateTensorBufferFromAhwb(n->env, t, hb, 0, nullptr, &b)) return nullptr;
    n->wrapped.emplace_back(hb, b); return b;
  };
  H_ bi = get(in, &n->ti), bo = get(out, &n->to);
  if (!bi || !bo) { *err = "LiteRT AHWB tensor buffer"; return false; }
  if (Status rs = n->a.RunCompiledModel(n->cm, 0, 1, &bi, 1, &bo)) { *err = "LiteRT AHWB run (" + std::to_string(rs) + ")"; return false; }
  int64_t nat = 0; n->a.GetCompiledModelLastInferenceDuration(n->cm, &nat);
  *device = "litert-" + n->acc + "-ahwb";
  __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "zero-copy on %s: %.1f ms (native %.1f)", device->c_str(),
                      std::chrono::duration<double, std::milli>(clk::now() - t0).count(), nat / 1e6);
  return true;
#else
  (void)scale; (void)in; (void)out; (void)device; *err = "no NPU";
  return false;
#endif
}

void UnetPrewarm() {
#ifdef __ANDROID__
  g_prewarming++;
  std::thread([] {   // compile + first run of each configured model, off the merge's critical path
    struct D { ~D() { g_prewarming--; } } done;
    for (int sc : {2, 1}) {
      if (!UnetTflitePath(sc)) continue;
      Npu* n = GetNpu(sc);
      if (!n->cm) continue;
      std::vector<float> z(size_t(3) * n->h * 2 * n->w * 2, 0.1f); std::string d, e;
      UnetApply(sc, z.data(), n->h * 2, n->w * 2, 1e-4f, 0.5f, &d, &e);
    }
  }).detach();
#endif
}

void UnetReleaseOther(int scale) {
#ifdef __ANDROID__
  ReleaseNpuSlot(Slot(scale == 1 ? 2 : 1));
#else
  (void)scale;
#endif
}

bool UnetApply(int scale, float* z, int H, int W, float noise_a, float sigma_scale, std::string* device, std::string* err,
               const float* ns) {
  if ((H | W) & 1) { *err = "unet needs an even tile"; return false; }
  const auto t0 = std::chrono::steady_clock::now();
  const PackIn s100{100.0f * std::sqrt(std::max(noise_a, 1e-9f) * 0.18f) * sigma_scale, ns,
                    UnetModelVersion(scale) >= 2 ? 0.0f : 0.5f};
  std::vector<float> x(size_t(3) * H * W);
  std::string e;
  bool ok = false;
#ifdef __ANDROID__
  ok = NpuApply(scale, z, H, W, s100, x.data(), &e);
  if (ok) *device = "litert-" + GetNpu(scale)->acc;
#endif
  if (!ok) {
    std::string e2;
    ok = CpuApply(scale, z, H, W, s100, x.data(), &e2);
    if (ok) *device = "cpu";
    else {
      *err = e.empty() ? e2 : e + "; " + e2;
#ifdef __ANDROID__
      __android_log_print(ANDROID_LOG_WARN, "LkrUnet", "tile %dx%d failed: %s", W, H, err->c_str());
#endif
      return false;
    }
  }
  std::memcpy(z, x.data(), x.size() * 4);
#ifdef __ANDROID__
  __android_log_print(ANDROID_LOG_INFO, "LkrUnet", "tile %dx%d on %s: %.1f ms%s%s", W, H, device->c_str(),
                      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                      e.empty() ? "" : " (npu: ", e.empty() ? "" : (e + ")").c_str());
#else
  (void)t0;
#endif
  return true;
}

}  // namespace lkrl
