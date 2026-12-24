// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// The order of the steps for one tile. Setup() takes Lite's tile and decides what runs; Run() does the work:
//
//   start_image    demosaic of the reference
//   fine_pattern   does it show patterns as fine as the raw pixels?
//   fine_align     sub-pixel motion of 8 px blocks
//   seed_average   average of the frames that agree
//   Solve()        the schedule: image_step (Z), motion_step + weights (M), weights (R), previous = image (P)
//                  weights = frame_check on ordinary bursts, bracket_check on exposure brackets and in paper mode
//   output_passes  line and grid filters, last step on the GPU
//   top_cut, shrink, contrast, grain, safety, clip_floor, ring_floor, weights_out   on the host (nodes/image_nodes.h)
//   finish         finish/finish.cpp
#pragma once
#include <string>

#include "nodes/bracket_check.h"
#include "nodes/camera_model.h"
#include "nodes/fine_align.h"
#include "nodes/fine_pattern.h"
#include "nodes/frame_check.h"
#include "nodes/image_nodes.h"
#include "nodes/image_step.h"
#include "nodes/motion_step.h"
#include "nodes/output_passes.h"
#include "nodes/post_chain.h"
#include "nodes/reference_check.h"
#include "nodes/seed_average.h"
#include "nodes/start_image.h"
#include "v2_laps.h"
#include "v2_state.h"

namespace lkrv2 {
class Pipeline {
 public:
  // model_base must outlive the pipeline
  Pipeline(lkrl::Gpu& gpu, const Model& model, const std::string& model_base, int h, int w, int K, int k0, float noise_a, float noise_b, bool half);
  // Half-float sample planes for this tile? Only frame consistency weights have them.
  static bool WantsHalf(const Model& model, const lkrl::TileSolveArgs& a);

  bool Run(const lkrl::TileSolveArgs& a, std::vector<float>* out, std::vector<float>* weights, std::string* err);
  // The solve alone, on a TileState the caller filled (v2_tile): recording open on entry, submitted on return
  bool Solve();

  TileState state;
  MotionField motion;
  CameraModel camera;
  ReferenceCheck reference_check;
  StartImage start_image;
  FinePattern fine_pattern;
  FineAlign fine_align;
  SeedAverage seed_average;
  FrameCheck frame_check;
  BracketCheck bracket_check;
  MotionStep motion_step;
  ImageStep image_step;
  OutputPasses output_passes;
  PostChain post_chain;
  int robust_start = 0;   // TileState's burst: reject from the first weights on (Config::robust_start)

 private:
  void Setup(const lkrl::TileSolveArgs& a, std::vector<float>* out, std::vector<float>* weights);
  bool Weights(bool robust);
  bool Step(Node& n);       // runs it if it is on
  bool posted_ = false;     // this tile's image steps run in post_chain
  SubLaps laps_;
  TopCutNode top_cut_;
  ShrinkNode shrink_;
  ContrastNode contrast_;
  GrainNode grain_;
  SafetyNode safety_;
  ClipFloorNode clip_floor_;
  RingFloorNode ring_floor_;
  WeightsOutNode weights_out_;
};
}  // namespace lkrv2
