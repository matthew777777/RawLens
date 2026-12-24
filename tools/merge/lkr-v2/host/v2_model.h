// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The model files of one output scale: <base>.txt (step schedule, noise settings); <base>.hgf.bin is the learned demosaic (v2_hgf.h).
#pragma once
#include <string>
#include <vector>

namespace lkrv2 {
struct Model {
  int s = 2;                      // output scale
  std::string toks;               // schedule without '|': Z image step, z skipped step, M motion + weights, R weights, P x = z
  std::vector<float> mu, eta;     // per Z step: pull to x, step size
  float robust_k = 2;             // Cauchy k of the per-sample test (brackets)
  bool seed_average = false;      // start from the average of all frames ("seed avg"), else from the reference's demosaic
  bool image_level = false;       // data weights normalised by the image median ("wlevel image"), else by the tile mean
  bool censor = false;            // a clipped sample counts while the image is below the clip
  bool hdr = false;               // brackets are accepted
};
bool LoadModel(const std::string& base, Model& M);
}  // namespace lkrv2
