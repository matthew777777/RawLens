// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// v2's own tile finishing (2026-12-19, plan C12): until now Lite ran these on v2's tiles (lkrl_adapter.cpp solveBegin / solveEnd,
// lkrl_finish.cpp, LiteSolver::finish + shaders/fin.comp). Copied unchanged so v2 owns them before Lite goes (bit-identical output):
// noise map from v2's weights, few-frame fallback (RefFallback), solve colour check, lost-frame chroma, GPU finish (notch, grain,
// highlight desaturation / recovery; CPU twin FinishLook), de-ringing, HDR de-ringing + glow. Env switches keep Lite's names.
#pragma once
#include <string>
#include <vector>

#include "lkrl_api.h"
#include "lkrl_gpu.h"
#include "lkrl_image.h"
#ifdef __ANDROID__
#include <android/log.h>
#define LKRA_LOG(...) __android_log_print(ANDROID_LOG_INFO, "RawLensLkr", __VA_ARGS__)
#else
#define LKRA_LOG(...) (std::fprintf(stderr, __VA_ARGS__), std::fputc('\n', stderr))
#endif

namespace lkrv2 {
namespace fin {
using namespace lkrl;
struct FinishState {
  const lkrl::TileSolveArgs& a;
  std::vector<float>* z;          // the solve, planar R, G, B; the first steps change it in place
  std::vector<float>* wt;         // kept fraction per frame and sample; cleared when unusable
  std::vector<float>* x;          // the finished tile
  int H, W;                       // output size
  std::vector<float> exposure;    // per frame; empty = unknown
  std::vector<float> noise;       // solve's noise per pixel / the full burst's; empty = unknown
};
// In this order (finish.cpp):
void FewFrames(FinishState& f);      // noise map; where few frames merged, towards a plain demosaic of the reference
void ColourCheck(FinishState& f);    // a channel the GPU solve got wrong is scaled back
void LostChroma(FinishState& f);     // colour blotches where frames were rejected
void Look(FinishState& f);           // Bayer period notch, grain, highlights: v2_fin.comp, else FinishLook
void Dering(FinishState& f);         // ordinary bursts: no ringing of the notch beside very strong edges
void BracketEdges(FinishState& f);   // exposure brackets

// Look's check for the GPU chain (nodes/post_chain): the tile's mean of one colour before and after
bool LookBroke(double before, double after);

void FinishLook(const float* z, float* x, int H, int W, const SolveParams& prm, const float* noise_scale, const float* shadow);   // CPU twin of v2_fin.comp
}  // namespace fin
}  // namespace lkrv2
