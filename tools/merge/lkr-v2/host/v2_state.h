// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// What the nodes of the tile solver share: sizes, noise, the frames of one tile and the GPU planes with their names. One TileState lives as
// long as a worker keeps solving tiles of one shape; Pipeline::Setup fills the per-tile part.
//
// Plane layouts (v2q_common.glsl): images are planar R, G, B in quads of 2 x 2 px (one vec4); weight, weight_g2 and weighted_residual are per
// sample in quads too (LrIndex); raw, predicted, residual are planar K x h x w.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <string>
#include <utility>
#include <vector>

#include "lkrl_api.h"
#include "lkrl_gpu.h"
#include "v2_config.h"
#include "v2_model.h"
#include "v2_params.h"

namespace lkrv2 {
// Shader mode bits read by more than one pass
constexpr int kModeGain = 2;           // brackets: per-frame gain
constexpr int kModeCensor = 64;        // a clipped sample counts while the image is below the clip
constexpr int kModeRes = 1024;         // v2q_data: also write the residual
constexpr int kModeNoClip = 4096;      // v2q_data: clipped samples of the reference carry residual 0
constexpr int kModeDilate = 131072;    // v2q_gate: the check read at any place

// A GPU buffer that is freed with its owner.
struct GpuBuffer : lkrl::Buffer {
  GpuBuffer() = default;
  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;
  ~GpuBuffer() { if ((map || img) && gpu_) gpu_->free(*this); }
  // on_host: the CPU reads it (cached memory)
  void Alloc(lkrl::Gpu& g, size_t n, bool on_host = false) { gpu_ = &g; static_cast<lkrl::Buffer&>(*this) = g.alloc(n, on_host); }
  // w x h floats: a texture to read that is also a buffer to write (Gpu::linearTexture)
  bool Texture(lkrl::Gpu& g, int w, int h, size_t* row_pitch) { gpu_ = &g; static_cast<lkrl::Buffer&>(*this) = g.linearTexture(uint32_t(w), uint32_t(h), VK_FORMAT_R32_SFLOAT, row_pitch); return ready(); }
  // An existing plane of half-float vec4 as a texture on its own memory (Gpu::textureOf)
  bool View(lkrl::Gpu& g, const lkrl::Buffer& of, int w, int h) { gpu_ = &g; static_cast<lkrl::Buffer&>(*this) = g.textureOf(of, uint32_t(w), uint32_t(h), VK_FORMAT_R16G16B16A16_SFLOAT, 8); return ready(); }
  bool ready() const { return map != nullptr || img != VK_NULL_HANDLE; }
 private:
  lkrl::Gpu* gpu_ = nullptr;
};

class Pass;

struct TileState {
  TileState(lkrl::Gpu& gpu, const Model& model, int h, int w, int K, int k0, float noise_a, float noise_b, bool half);
  TileState(const TileState&) = delete;

  lkrl::Gpu& gpu;
  const Model& model;
  const Config& cfg;
  const ScaleConfig& opt;      // cfg's part for this scale
  const int h, w, s, K;        // tile in sensor px, scale, frames
  const int H, W;              // tile in output px
  const int k0;                // reference frame
  // raw, weight, weighted_residual, predicted and residual as half floats (Gpu::storage16 and frame consistency weights only; brackets and
  // paper mode keep full floats). Half the memory traffic of the passes that are limited by it.
  const bool half;

  // --- this tile
  float noise_a, noise_b;      // noise variance = noise_a x value + noise_b
  float mean = 1;              // mean of the start image
  float image_level = 0;       // > 0: level of the data weights, one value per image instead of the tile's mean
  bool paper = false;          // paper mode (SolveParams::paper_parity): no robust weights, no censoring, no output passes
  bool hdr = false;            // exposure bracket: gain = exposure / reference exposure (Lecouat 2022 Eq. 4)
  std::vector<float> exposure; // per frame, / the reference's
  bool consistency = false;    // frame consistency weights (FrameCheck); else BracketCheck
  std::vector<float> cons;     // its numbers after the Lab gain
  float mean_limit = 0, pull = 0;
  bool anchor = false;         // reference self-check on
  bool skip_clipped = false;   // brackets: clipped reference samples say nothing about the other frames
  bool spread = false;         // image step spread over the neighbours
  bool keep_image = false;     // copy of the data image for the texture add-back
  int output_passes = 0;
  std::vector<float> start;    // start image, planar, output size: the reference's demosaic
  std::vector<float> demosaic; // the same at raw size (empty: made on the CPU)
  // Lite's tile call; null in v2_tile
  const lkrl::TileSolveArgs* args = nullptr;
  const lkrl::SolveParams* prm = nullptr;
  const float* bayer = nullptr;            // the reference as Bayer mosaic (block CFA: the binned view)
  std::vector<float>* out = nullptr;       // result, planar
  std::vector<float>* weights_out = nullptr;
  std::vector<float> filled, lower;        // brackets: the reference with its clipped samples filled; the scene's lower bound
  std::vector<uint8_t> unfilled;
  float clip_level = 0;                    // ordinary bursts: the clip as the frames see it
  bool any_clip = false;

  // --- GPU planes
  GpuBuffer cells;                         // motion: warp per 8 px cell (MotionField)
  GpuBuffer gain;                          // K
  GpuBuffer raw;                           // the frames
  GpuBuffer image, previous;               // z, the image being solved; x, the last smoothed one (output)
  GpuBuffer coverage;                      // D = U^T g^2 W (SumBytes)
  GpuBuffer weight, weight_g2;             // W; g^2 W (brackets)
  GpuBuffer weighted_residual;             // R = g W (predicted - raw)
  GpuBuffer predicted, residual;           // g U z; predicted - raw
  GpuBuffer image_copy;                    // keep_image
  bool slim = false;                       // the last weights kept no `predicted`: it is raw + residual (FrameCheck)
  bool output_planar = false;              // `previous` is planar after the output passes

  float WeightLevel() const { return noise_a * (image_level > 0 ? image_level : mean) + noise_b; }
  size_t Samples() const { return size_t(K) * h * w; }
  size_t SampleBytes() const { return Samples() * (half ? 2 : 4); }
  size_t ImageBytes() const { return 3 * size_t(H) * W * 4; }
  size_t SumBytes() const { return ImageBytes() / (half ? 2 : 1); }   // coverage and gathered sums (HR4 in v2q_common.glsl)
  size_t LrIndex(int k, int i, int j) const { return ((size_t(k) * (h / 2) + i / 2) * (w / 2) + j / 2) * 4 + (i & 1) * 2 + (j & 1); }
  // Push constants with what every shader reads
  template <class P> P Params() const { P p; p.h = h; p.w = w; p.K = K; p.mode = hdr ? kModeGain : 0; return p; }

  void SetExposure(const float* e);        // nullptr or all 1 = same exposure
  void WriteImage(lkrl::Buffer& b, const float* planar) const;
  void ReadImage(const lkrl::Buffer& b, float* planar) const;
  void ReadCoverage(float* planar) const;
  void FillSamples(lkrl::Buffer& b, float v) const;                                    // v = 0 or 1
  const float* HostSamples(const lkrl::Buffer& b, std::vector<float>* tmp) const;      // weight or predicted on the host

  std::vector<const Pass*> passes;         // for the profile
  std::string Profile() const;             // LKRV2_PROF: "node/pass ms#dispatches ..."
};

// One compute shader: its pipeline and a call that names the buffers (bindings 0, 1, ...), the push constants and the workgroups.
class Pass {
 public:
  // sampled, stored: bit i = binding i is an image (Gpu::linearTexture)
  // half: take the half-float variant when the tile runs on half floats; scale 0 = the tile's
  Pass(TileState& t, const char* node, const char* shader, int bindings, size_t push_bytes = 48, int scale = 0, uint32_t sampled = 0, uint32_t stored = 0);
  ~Pass() { t_.gpu.destroy(pipe_); }
  Pass(const Pass&) = delete;
  template <class P>
  void operator()(std::initializer_list<const lkrl::Buffer*> buffers, const P& params, int gx, int gy = 1, int gz = 1) const {
    t_.gpu.dispatch(pipe_, t_.gpu.set(pipe_, buffers), &params, uint32_t(gx), uint32_t(gy), uint32_t(gz));
  }
  const lkrl::Pipeline* pipeline() const { return &pipe_; }
  const std::string name;                  // node/shader

 private:
  TileState& t_;
  lkrl::Pipeline pipe_;
};
inline int Groups(int size, int group) { return (size + group - 1) / group; }

// A step of the pipeline. Everything a node needs is in the TileState or in the nodes it was built with.
class Node {
 public:
  explicit Node(const char* n) : name(n) {}
  virtual ~Node() = default;
  virtual bool On(const TileState&) const { return true; }
  virtual bool Run(TileState& t) = 0;      // false = device error
  const char* const name;
};
}  // namespace lkrv2
