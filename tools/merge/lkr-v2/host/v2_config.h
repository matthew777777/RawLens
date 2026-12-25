// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Every LKRV2_* switch, read once per process at the first tile, with its default per output scale. <NAME>_1X overrides <NAME> at 1x where
// marked (1X); the value "off" switches such a part off; LKRV2_LEGACY=1 = all of those off. Per-tile rules (paper mode, brackets) are
// in Pipeline::Setup. Switches of the installer (model, schedule, tile size) are in v2_hook.cpp.
#pragma once
#include <string>
#include <vector>

namespace lkrv2 {
struct ScaleConfig {
  // LKRV2_CONS (1X) "c,boost,last,tau1,tau2,...": frame consistency weights (nodes/frame_check). Needs at least one tau.
  std::vector<float> cons;
  // LKRV2_CONSM (1X) "limit,cr,wide": its window-mean test
  float mean_limit = 0, mean_cr = 0.3f, mean_wide = 1.0f;
  // LKRV2_REFPULL (1X) "strength,frames": pull to the reference's demosaic where frames were rejected, ends at `frames` left (nodes/image_step)
  float pull = 0, pull_frames = 4;
  // LKRV2_FINEPAT (1X) "tolerance,lo,hi": patterns as fine as the raw pixels (nodes/fine_pattern), 0 = off
  float fine_tolerance = 1.5f, fine_lo = 6.0f, fine_hi = 12.0f;
  // LKRV2_ANCHOR (1X) "kg,cg,lo,hi,cr[,boost]": reference self-check (nodes/reference_check); empty = off
  std::vector<float> anchor;
  // LKRV2_FIN (1X): output passes, bits 1 two-pixel grid filter, 2 dashes along edges, 4 near-axis lines, 8 long edges, 16 chroma (nodes/output_passes)
  int output_passes = 0;
  // LKRV2_CD (1X) "2,edge,frames,bits": image step spread over the neighbours (nodes/image_step). bits: 6 + 4096 (R / B follow green) + share / 4 << 13
  bool spread = false;
  float spread_edge = 1.0f, spread_frames = 0.0f;
  int spread_green = 0;   // in quarters
  bool fine_align = false;       // LKRV2_FLK (1X): sub-pixel fit of 8 px blocks (nodes/fine_align)
  std::vector<float> grain;      // LKRV2_GRAIN (1X) "g,filter,wiener,g0,band": texture add-back (nodes/grain); empty = off
  // LKRV2_CR (1X) "g,sigma,s0,q,kn": contrast restore (nodes/contrast)
  float contrast[5] = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
};

struct Config {
  ScaleConfig scale[2];   // 1x, 2x
  // solve
  std::string schedule;          // LKRV2_SCHED: replaces every schedule; empty = own
  bool own_eta = false;          // LKRV2_ETA given: the model's step sizes (already overridden by it) also with frame consistency weights
  bool half = true;              // LKRV2_HF=0: full-float sample planes
  bool textures = true;          // LKRV2_TEX=0: the passes that read the image through the texture unit use plain buffers instead (same values)
  bool plane_textures = true;    // LKRV2_PLANETEX=0: learned demosaic and seed weights (1x) with their old reads
  bool split = true;             // LKRV2_SPLIT=0: one submission per stage instead of one per image step
  bool check_first = true;       // LKRV2_FIRST=0: no test at all in the first round (1x)
  int first_round = 0;           // LKRV2_CONSFROM: first weight round (1 = no round with all frames)
  float restart_limit = 1.0f;    // LKRV2_RESTTH: limits of the last round's check x this
  float unalias_frames = 2;      // LKRV2_UNALIAS "frames,parts" (v2q_unalias.comp), <= 1 = off
  int unalias_parts = 1;
  float weight_level = -1;       // LKRV2_WLEVEL: data-weight level (diagnostic), < 0 = the image's
  // older rejection (nodes/bracket_check): brackets, or LKRV2_CONS=off
  bool box = true;               // LKRV2_RBOX=0: without the local-mean test
  float box_k = 3.0f, box_c = 0.1f;         // LKRV2_RBOX_K, LKRV2_RBOX_C
  float sample_k = 2.0f, sample_c = 0.3f;   // LKRV2_RS_K (0 = the model's robust_k in v2q_data instead), LKRV2_RS_C
  bool robust = true;            // LKRV2_ROBUST=0: the model's robust_k off too (with LKRV2_RBOX=0: no motion rejection at all)
  int robust_start = 2;          // LKRV2_ROB0: reject from the first weights on: 0 no (after the first motion step), 1 on brackets, 2 yes
  int bracket_parts = 31;        // LKRV2_HDRPARTS bits: 1 output passes, 2 spread step, 4 fine alignment, 8 self-check, 16 texture add-back
  bool bracket_fill = true;      // LKRV2_HDRFILL=0: clipped reference samples not filled from the shorter frames
  // front end's motion
  bool use_field = true, use_fine = true;   // LKRV2_FIELD=0, LKRV2_FINE=0
  bool fine_align_set = false;   // LKRV2_FLK / _1X given: also at 1x on ordinary bursts
  // start image
  std::string demosaic;          // LKRV2_HGF: weights file, "off" = without; empty = beside the model
  bool demosaic_gpu = true;      // LKRV2_HGF_GPU=0
  float demosaic_offset = 0;     // LKRV2_HGF_OFF: offset in noise sigmas
  // output
  int grid_order = 0;            // LKRV2_P2N: order of the two-pixel notch (1 = order 8), 0 = by the tile's texture
  bool top_cut = true;           // LKRV2_TOPCUT=0
  float shrink[6] = {1.2f, 1.5f, 2.0f, 0.25f, 3.0f, 0.75f};   // LKRV2_SHRINK (nodes/shrink)
  bool shrink_set = false, contrast_set = false;               // given in the environment
  bool pepper = true;            // LKRV2_PEPPER=0
  bool clip_floor = true;        // LKRV2_CLIPFLOOR=0
  float ring_k = 1.0f, ring_lo = 3.0f, ring_hi = 6.0f;         // LKRV2_RINGFLOOR (0 = off), LKRV2_RINGPEAK "lo,hi"
  int post = 3;                  // LKRV2_POST bits: 1 top cut to texture add-back, 2 floors and finish on the GPU (nodes/post_chain); 0 = all on the host
  bool own_finish = true;        // LKRV2_OWNFIN=0: leave the finish to Lite
  // logs and tests
  bool prof = false;             // LKRV2_PROF: GPU ms per node and pass, printed at exit
  bool fine_log = false, align_log = false, grid_log = false, gate_log = false, residual_log = false, shrink_log = false, contrast_log = false,
       clip_log = false, rejection_log = false;   // LKRV2_FINE_LOG, FLK_LOG, P2N_LOG, GATE_LOG, RES_LOG, SHRINK_LOG, CR_LOG, CLIP_LOG, REJ_LOG
  bool demosaic_check = false;   // LKRV2_HGF_CHECK: GPU against the CPU reference
  bool adjoint_test = false;     // LKRV2_ADJ_TEST
  bool nan_test = false;         // LKRV2_NANTEST
  bool dump_affine = false;      // LKRV2_DUMPP
  std::string dump_field;        // LKRV2_DUMPF
  std::string dump_tile;         // LKRV2_DUMPT "x,y,file"
};
const Config& GetConfig();

// A switch with a default per scale: the environment (<name>_1X first at 1x), else the default; nullptr = off.
const char* Opt(const char* name, int s);
std::vector<float> FloatList(const char* text);
}  // namespace lkrv2
