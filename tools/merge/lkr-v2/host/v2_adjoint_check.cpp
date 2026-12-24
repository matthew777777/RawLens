// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// LK-R Lite v2 step 1: Vulkan operator / adjoint prototype vs the frozen Python oracle fixtures.
//   v2_adjoint_check check DIR            DIR = python/lkr/v2/export_fixtures_bin.py output
//   v2_adjoint_check bench [n] [K] [it]   per-pass GPU timing on an n x n LR tile, K frames, s = 1 and 2
// Uses LK-R Lite's Vulkan host (lkrl::Gpu) as the device layer; all v2 shaders are new.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "lkrl_gpu.h"

namespace {
constexpr int MODE_GIVEN_HOST = 4;
const uint32_t kResid1[] = {
#include "v2_resid_s1.inc"
};
const uint32_t kResid2[] = {
#include "v2_resid_s2.inc"
};
const uint32_t kGather1[] = {
#include "v2_adj_gather_s1.inc"
};
const uint32_t kGather2[] = {
#include "v2_adj_gather_s2.inc"
};
const uint32_t kGather41[] = {
#include "v2_adj_gather4_s1.inc"
};
const uint32_t kGather42[] = {
#include "v2_adj_gather4_s2.inc"
};
const uint32_t kScatter1[] = {
#include "v2_adj_scatter_s1.inc"
};
const uint32_t kScatter2[] = {
#include "v2_adj_scatter_s2.inc"
};
const uint32_t kFix1[] = {
#include "v2_fix2f_s1.inc"
};
const uint32_t kFix2[] = {
#include "v2_fix2f_s2.inc"
};
const uint32_t kJac1[] = {
#include "v2_jac_s1.inc"
};
const uint32_t kJac2[] = {
#include "v2_jac_s2.inc"
};

struct PC {
  int h, w, K, LB;
  int nbx, nby, mode, nwg;
  float fixscale, p0, p1, p2;
};

struct Pipes {
  lkrl::Pipeline resid, gather, gather4, scatter, fix, jac;
  std::map<const void*, std::string> names;
};

Pipes MakePipes(lkrl::Gpu& g, int s) {
  Pipes p;
#define MK(var, a1, a2, nb, name) \
  p.var = s == 1 ? g.pipeline(a1, sizeof(a1), nb, sizeof(PC)) : g.pipeline(a2, sizeof(a2), nb, sizeof(PC)); \
  p.names[&p.var] = name;
  MK(resid, kResid1, kResid2, 9, "v2_resid")
  MK(gather, kGather1, kGather2, 5, "v2_adj_gather")
  MK(gather4, kGather41, kGather42, 5, "v2_adj_gather4")
  MK(scatter, kScatter1, kScatter2, 5, "v2_adj_scatter")
  MK(fix, kFix1, kFix2, 5, "v2_fix2f")
  MK(jac, kJac1, kJac2, 8, "v2_jac")
#undef MK
  return p;
}

struct Fixture {
  int h, w, s, K, block, dx, dy, LB, has_field, nby, nbx;
  std::vector<double> p, field, z, r, fwd, adj, valid, jac, cov;
};

bool LoadFixture(const std::string& base, Fixture& f) {
  std::ifstream m(base + ".meta");
  if (!(m >> f.h >> f.w >> f.s >> f.K >> f.block >> f.dx >> f.dy >> f.LB >> f.has_field >> f.nby >> f.nbx)) return false;
  std::ifstream d(base + ".f64", std::ios::binary);
  const size_t H = size_t(f.s) * f.h, W = size_t(f.s) * f.w, lr = size_t(f.K) * f.h * f.w;
  auto rd = [&](std::vector<double>& v, size_t n) {
    v.resize(n);
    d.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 8));
  };
  rd(f.p, size_t(f.K) * 6);
  rd(f.field, f.has_field ? size_t(f.K) * f.nby * f.nbx * 2 : 0);
  rd(f.z, 3 * H * W); rd(f.r, lr); rd(f.fwd, lr); rd(f.adj, 3 * H * W); rd(f.valid, lr);
  rd(f.jac, lr * 6); rd(f.cov, 3 * H * W);
  return bool(d);
}

lkrl::Buffer Up(lkrl::Gpu& g, const std::vector<float>& v) {
  lkrl::Buffer b = g.alloc(std::max<size_t>(4, v.size() * 4), true);
  if (!v.empty()) std::memcpy(b.map, v.data(), v.size() * 4);
  return b;
}
std::vector<float> F32(const std::vector<double>& v) { return std::vector<float>(v.begin(), v.end()); }

double MaxAbs(const float* a, const std::vector<double>& b) {
  double m = 0;
  for (size_t i = 0; i < b.size(); ++i) m = std::max(m, std::abs(double(a[i]) - b[i]));
  return m;
}
double MaxAbsV(const std::vector<double>& b) {
  double m = 0;
  for (double x : b) m = std::max(m, std::abs(x));
  return m;
}

// One operator instance on the GPU: geometry + work buffers for an n_lr tile.
struct Op {
  lkrl::Gpu& g;
  Pipes& P;
  int h, w, s, K, H, W;
  PC pc{};
  lkrl::Buffer pm, fld, gain, z, y, wsq, R, fwd, res, gout, acc, part, jdbg;
  int nwg = 0;
  Op(lkrl::Gpu& gg, Pipes& pp, int h_, int w_, int s_, int K_, const std::vector<float>& p,
     const std::vector<float>& field, int nby, int nbx, int LB, const std::vector<float>& gains)
      : g(gg), P(pp), h(h_), w(w_), s(s_), K(K_), H(s_ * h_), W(s_ * w_) {
    pm = Up(g, p); fld = Up(g, field); gain = Up(g, gains);
    const size_t lr = size_t(K) * h * w, hr = 3 * size_t(H) * W;
    z = g.alloc(hr * 4, true); y = g.alloc(lr * 4, true); wsq = g.alloc(lr * 4, true);
    R = g.alloc(lr * 4, true); fwd = g.alloc(lr * 4, true); res = g.alloc(lr * 4, true);
    gout = g.alloc(hr * 4, true); acc = g.alloc(hr * 4, true);
    nwg = ((w + 15) / 16) * ((h + 16 * 32 - 1) / (16 * 32));   // v2_jac: JPL = 32 rows per lane
    part = g.alloc(size_t(K) * nwg * 27 * 4, true); jdbg = g.alloc(lr * 6 * 4, true);
    std::memset(acc.map, 0, hr * 4);
    pc = {h, w, K, LB, nbx, nby, (field.empty() ? 0 : 1) | (gains.empty() ? 0 : 2), nwg, 1048576.0f, 0, 0, 0};
  }
  ~Op() { for (auto* b : {&pm, &fld, &gain, &z, &y, &wsq, &R, &fwd, &res, &gout, &acc, &part, &jdbg}) g.free(*b); }
  void resid(int extra) {
    PC q = pc; q.mode |= extra;
    g.dispatch(P.resid, g.set(P.resid, {&pm, &fld, &gain, &z, &y, &wsq, &R, &fwd, &res}), &q, (w + 15) / 16, (h + 15) / 16, K);
  }
  void gather() {
    g.dispatch(P.gather, g.set(P.gather, {&pm, &fld, &gain, &R, &gout}), &pc, (W + 15) / 16, (H + 15) / 16, 1);
  }
  void gather4() {
    g.dispatch(P.gather4, g.set(P.gather4, {&pm, &fld, &gain, &R, &gout}), &pc, (W / 2 + 7) / 8, (H / 2 + 7) / 8, 1);
  }
  void scatter() {
    g.dispatch(P.scatter, g.set(P.scatter, {&pm, &fld, &gain, &R, &acc}), &pc, (w + 15) / 16, (h + 15) / 16, K);
    g.dispatch(P.fix, g.set(P.fix, {&pm, &fld, &gain, &acc, &gout}), &pc, uint32_t((3 * H * W + 255) / 256), 1, 1);
  }
  void jac(int extra) {
    PC q = pc; q.mode |= extra;
    g.dispatch(P.jac, g.set(P.jac, {&pm, &fld, &gain, &z, &res, &wsq, &part, &jdbg}), &q, (w + 15) / 16, (h + 511) / 512, K);
  }
};

int Check(const std::string& dir) {
  const char* names[] = {"ops_s1_b1_affine", "ops_s1_b1_field", "ops_s1_b2_affine", "ops_s1_b2_field",
                         "ops_s1_b4_affine", "ops_s1_b4_field", "ops_s2_b1_affine", "ops_s2_b1_field",
                         "ops_s2_b2_affine", "ops_s2_b2_field", "ops_s2_b4_affine", "ops_s2_b4_field"};
  int fails = 0;
  std::printf("%-18s %9s %9s %9s %9s %9s %9s %9s %9s %9s\n", "fixture", "fwd", "adjG", "adjS", "dotG", "dotS",
              "jac", "JtJ", "Jtr", "cov");
  for (const char* nm : names) {
    Fixture f;
    if (!LoadFixture(dir + "/" + nm, f)) { std::printf("%s: missing\n", nm); ++fails; continue; }
    lkrl::Gpu g;
    if (!g.ok()) { std::printf("no GPU\n"); return 2; }
    const int shift = f.block == 4 ? 2 : (f.block == 2 ? 1 : 0);
    g.setCfaBlock(shift, f.dx, f.dy);
    Pipes P = MakePipes(g, f.s);
    std::vector<float> fld = F32(f.field);
    Op op(g, P, f.h, f.w, f.s, f.K, F32(f.p), fld, f.nby, f.nbx, f.LB, {});
    const size_t lr = size_t(f.K) * f.h * f.w, hr = 3 * size_t(op.H) * op.W;
    std::vector<float> z32 = F32(f.z);
    std::memcpy(op.z.map, z32.data(), hr * 4);
    // 1) forward (y = 0)
    std::memset(op.y.map, 0, lr * 4);
    g.begin(); op.resid(0); if (!g.submit()) { std::printf("submit failed\n"); return 3; }
    std::vector<float> fwd(op.fwd.as<float>(), op.fwd.as<float>() + lr);
    double efwd = MaxAbs(fwd.data(), f.fwd) / MaxAbsV(f.fwd);
    int vbad = 0;
    for (size_t i = 0; i < lr; ++i) vbad += (fwd[i] != 0.0f) != (f.valid[i] > 0.5);
    // 2) adjoint of the fixture residual: gather and scatter
    std::vector<float> r32 = F32(f.r);
    std::memcpy(op.y.map, r32.data(), lr * 4);
    g.begin(); op.resid(MODE_GIVEN_HOST); op.gather(); g.submit();
    std::vector<float> adjG(op.gout.as<float>(), op.gout.as<float>() + hr);
    g.begin(); op.gather4(); g.submit();
    double eG4 = MaxAbs(op.gout.as<float>(), f.adj) / MaxAbsV(f.adj);
    g.begin(); op.scatter(); g.submit();
    std::vector<float> adjS(op.gout.as<float>(), op.gout.as<float>() + hr);
    const double na = MaxAbsV(f.adj);
    double eG = MaxAbs(adjG.data(), f.adj) / na, eS = MaxAbs(adjS.data(), f.adj) / na;
    // dot tests with the GPU's own forward and adjoints: <fwd(z), r> vs <z, adj(r)>
    double lhs = 0, rhsG = 0, rhsS = 0;
    for (size_t i = 0; i < lr; ++i) lhs += double(fwd[i]) * double(r32[i]);
    for (size_t i = 0; i < hr; ++i) { rhsG += double(z32[i]) * adjG[i]; rhsS += double(z32[i]) * adjS[i]; }
    double dG = std::abs(lhs - rhsG) / std::abs(lhs), dS = std::abs(lhs - rhsS) / std::abs(lhs);
    // 3) Jacobian with res = valid * r (fixture residual)
    std::vector<float> res(lr);
    for (size_t i = 0; i < lr; ++i) res[i] = f.valid[i] > 0.5 ? r32[i] : 0.0f;
    std::memcpy(op.res.map, res.data(), lr * 4);
    g.begin(); op.jac(16); g.submit();
    // fp32 vs fp64 cell-edge ties: a tap whose q - 0.5 lies within float rounding of an integer takes the
    // other one-sided slope (value continuous, derivative not). Count those samples; gate the rest.
    const double jmax = MaxAbsV(f.jac);
    double ej = 0;
    int jout = 0;
    for (size_t n = 0; n < lr; ++n) {
      double e = 0;
      for (int m = 0; m < 6; ++m) e = std::max(e, std::abs(double(op.jdbg.as<float>()[n * 6 + m]) - f.jac[n * 6 + m]));
      if (e > 1e-3 * jmax) ++jout; else ej = std::max(ej, e / jmax);
    }
    double eJJ = 0, eJr = 0;
    for (int k = 0; k < f.K; ++k) {
      double ref[27] = {0}, got[27] = {0};
      for (int n = 0; n < f.h * f.w; ++n) {
        const double* J = &f.jac[(size_t(k) * f.h * f.w + n) * 6];
        double rr = res[size_t(k) * f.h * f.w + n];
        int m = 0;
        for (int a = 0; a < 6; ++a) for (int b = a; b < 6; ++b) ref[m++] += J[a] * J[b];
        for (int a = 0; a < 6; ++a) ref[21 + a] += J[a] * rr;
      }
      for (int wgi = 0; wgi < op.nwg; ++wgi)
        for (int m = 0; m < 27; ++m) got[m] += op.part.as<float>()[(size_t(k) * op.nwg + wgi) * 27 + m];
      double sJJ = 0, sJr = 0;
      for (int m = 0; m < 21; ++m) sJJ = std::max(sJJ, std::abs(ref[m]));
      for (int m = 21; m < 27; ++m) sJr = std::max(sJr, std::abs(ref[m]));
      for (int m = 0; m < 21; ++m) eJJ = std::max(eJJ, std::abs(got[m] - ref[m]) / sJJ);
      for (int m = 21; m < 27; ++m) eJr = std::max(eJr, std::abs(got[m] - ref[m]) / std::max(sJr, 1e-30));
    }
    // 4) coverage = U^T 1
    std::vector<float> ones(lr, 1.0f);
    std::memcpy(op.y.map, ones.data(), lr * 4);
    g.begin(); op.resid(MODE_GIVEN_HOST); op.gather(); g.submit();
    double ec = MaxAbs(op.gout.as<float>(), f.cov) / MaxAbsV(f.cov);
    const bool ok = efwd < 1e-5 && eG < 3e-5 && eG4 < 3e-5 && eS < 1e-4 && dG < 1e-5 && ej < 1e-4 && (jout > 0 || (eJJ < 1e-4 && eJr < 1e-4)) &&
                    jout <= 2 && ec < 3e-5 && vbad == 0;
    fails += !ok;
    std::printf("%-18s %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e %9.2e vbad %d jtie %d G4 %.2e %s\n", nm, efwd, eG, eS, dG, dS, ej, eJJ, eJr, ec,
                vbad, jout, eG4, ok ? "PASS" : "FAIL");
  }
  std::printf("%d fixture(s) failed\n", fails);
  return fails ? 1 : 0;
}

int Bench(int n, int K, int iters) {
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> U(-1.f, 1.f);
  for (int s = 1; s <= 2; ++s) {
    lkrl::Gpu g;
    if (!g.ok()) return 2;
    std::printf("%s\n", g.info().c_str());
    Pipes P = MakePipes(g, s);
    const int LB = 16, nbx = (n + LB - 1) / LB, nby = nbx;
    std::vector<float> p(size_t(K) * 6), field(size_t(K) * nby * nbx * 2);
    for (int k = 0; k < K; ++k) {
      float a = k ? 0.004f * U(rng) : 0.f, sc = k ? 1.f + 0.004f * U(rng) : 1.f;
      float* q = &p[size_t(k) * 6];
      q[0] = sc * std::cos(a); q[1] = -sc * std::sin(a); q[2] = k ? 1.5f * U(rng) : 0.f;
      q[3] = sc * std::sin(a); q[4] = sc * std::cos(a); q[5] = k ? 1.5f * U(rng) : 0.f;
    }
    for (size_t i = 0; i < field.size(); ++i) field[i] = i < size_t(nby) * nbx * 2 ? 0.f : 0.4f * U(rng);
    for (int withField = 0; withField <= 1; ++withField) {
      Op op(g, P, n, n, s, K, p, withField ? field : std::vector<float>{}, nby, nbx, LB, {});
      const size_t lr = size_t(K) * n * n, hr = 3 * size_t(op.H) * op.W;
      for (size_t i = 0; i < hr; ++i) op.z.as<float>()[i] = 0.5f + 0.2f * U(rng);
      for (size_t i = 0; i < lr; ++i) op.y.as<float>()[i] = 0.5f + 0.2f * U(rng);
      g.profile(true);
      for (int it = 0; it < iters; ++it) {
        g.begin(); op.resid(0); op.gather(); op.gather4(); op.scatter(); op.jac(0);
        if (!g.submit()) { std::printf("submit failed (%d)\n", g.last_error); return 3; }
        g.resetSets();
      }
      std::string rep = g.profileReport();
      std::printf("s=%d n=%d K=%d field=%d iters=%d:", s, n, K, withField, iters);
      std::istringstream is(rep);
      std::string tok;
      while (is >> tok) {
        void* ptr = nullptr; double ms = 0; int cnt = 0;
        if (std::sscanf(tok.c_str(), "%p:%lf#%d", &ptr, &ms, &cnt) != 3) continue;
        auto it = P.names.find(ptr);
        std::printf("  %s %.3f ms", it == P.names.end() ? "?" : it->second.c_str(), ms / std::max(cnt, 1));
      }
      std::printf("\n");
      g.profile(false);
    }
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc >= 3 && std::string(argv[1]) == "check") return Check(argv[2]);
  if (argc >= 2 && std::string(argv[1]) == "bench")
    return Bench(argc > 2 ? std::atoi(argv[2]) : 320, argc > 3 ? std::atoi(argv[3]) : 8, argc > 4 ? std::atoi(argv[4]) : 20);
  std::fprintf(stderr, "usage: %s check DIR | bench [n] [K] [iters]\n", argv[0]);
  return 2;
}
