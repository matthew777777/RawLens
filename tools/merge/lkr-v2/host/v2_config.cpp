// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "v2_config.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "v2_log.h"

namespace lkrv2 {
namespace {
struct Default { const char *name, *x1, *x2; };
const Default kDefaults[] = {
    // Quality parts (2026-12-17, 2x; report lkr-v2-m0-2026-12-17-ghost3.md)
    {"LKRV2_ANCHOR", "2,0.05,0.5,1.5,0.1,3", "2,0.05,0.5,1.5,0.1,3"},
    {"LKRV2_FIN", "31", "31"},
    {"LKRV2_CD", "2,0.15,24,20486", "2,0.15,24,20486"},
    {"LKRV2_FLK", "1", "1"},
    {"LKRV2_GRAIN", "0.2,1", "0.2,1"},
    // Full-size image steps (2026-12-21): s902 truth detail at 0.4-0.55 / 0.55-0.7 / 0.7-0.85 Nyquist 0.62 / 0.30 / 0.11 -> 0.69 / 0.35 / 0.12
    {"LKRV2_ETA", "1", "1"},
    // Contrast restore. Noise-aware since 2026-12-22 (plain 0.5,1 before): s902 false detail 5.1 / 11.6 / 10.8 -> 1.75 / 2.9 / 2.7 (Lite 1.8 / 3.5 /
    // 3.7), kept 0.86 / 0.56 / 0.27 -> 0.66 / 0.40 / 0.18 (Lite 0.62 / 0.26 / 0.10), PSNR 43.4 -> 44.4 dB (44.5); plate characters 0.97 -> 0.96 of
    // Lite. After v2_topcut.h, which already took the noise band out (before: 0.6,1,0,0.6,1). The 2x gain over-sharpens 1x (truth 46.8 dB;
    // 0.3: 48.7, 0.15: 49.1).
    {"LKRV2_CR", "0.2,1,0,0,0.2", "0.9,0.85,0,0,0.2"},
    // 2026-12-22 (audit): frame consistency weights on ordinary bursts (brackets keep the older tests). 11 ghost bursts at 2x, old -> new (Lite):
    // ghosts 0.20 -> 0.03 (1.28) %, worst 0.9 -> 0.1 (4.1), error 1.30 -> 0.25 (2.58) %, detail static 1.006 -> 1.017 (0.939), moving 0.944 -> 0.978
    // (0.902). As many limits as weight rounds in the schedules of v2_pipeline.cpp.
    {"LKRV2_CONS", "0.1,3,1,2", "0.1,3,1,24,8,4,2"},
    {"LKRV2_CONSM", "2.5,0.05,3", "2.5,0.05,3"},
    {"LKRV2_REFPULL", "3,1.5", "3,1.5"},
};

const char* Env(const char* n) { return std::getenv(n); }
bool Is(const char* n, char c) { const char* v = Env(n); return v && v[0] == c; }
bool Set(const char* n) { return Env(n) != nullptr; }
float Num(const char* n, float d) { const char* v = Env(n); return v ? float(std::atof(v)) : d; }
int Int(const char* n, int d) { const char* v = Env(n); return v ? std::atoi(v) : d; }

ScaleConfig ReadScale(int s) {
  ScaleConfig c;
  if (const char* e = Opt("LKRV2_CONS", s)) c.cons = FloatList(e);
  if (const char* e = Opt("LKRV2_CONSM", s)) std::sscanf(e, "%f,%f,%f", &c.mean_limit, &c.mean_cr, &c.mean_wide);
  if (const char* e = Opt("LKRV2_REFPULL", s)) std::sscanf(e, "%f,%f", &c.pull, &c.pull_frames);
  if (const char* e = Opt("LKRV2_FINEPAT", s)) std::sscanf(e, "%f,%f,%f", &c.fine_tolerance, &c.fine_lo, &c.fine_hi);
  if (const char* e = Opt("LKRV2_ANCHOR", s)) {
    float p[6] = {0, 0, 0, 0, 0, 1};
    if (std::sscanf(e, "%f,%f,%f,%f,%f,%f", p, p + 1, p + 2, p + 3, p + 4, p + 5) >= 5) c.anchor.assign(p, p + 6);
  }
  if (const char* e = Opt("LKRV2_FIN", s)) c.output_passes = std::atoi(e) & 31;
  if (const char* e = Opt("LKRV2_CD", s)) {
    int r = 2, bits = 1;
    c.spread = std::sscanf(e, "%d,%f,%f,%d", &r, &c.spread_edge, &c.spread_frames, &bits) >= 1;
    if (c.spread && !(r == 2 && c.spread_edge > 0 && c.spread_frames > 0 && (bits & ~(6 | 4096 | 3 << 13)) == 0 && (bits & 6) == 6)) {
      V2LOG("lkr-v2: LKRV2_CD=%s: this research form was removed 2026-12-23, spread step off\n", e);
      c.spread = false;
    }
    const int q = (bits >> 13) & 3;
    c.spread_green = (bits & 4096) ? (q ? q : 4) : 0;
  }
  if (const char* e = Opt("LKRV2_FLK", s)) c.fine_align = e[0] == '1';
  if (const char* e = Opt("LKRV2_GRAIN", s)) {
    float p[5] = {0.4f, 1, 0, 0, 0};
    if (std::sscanf(e, "%f,%f,%f,%f,%f", p, p + 1, p + 2, p + 3, p + 4) >= 1) c.grain.assign(p, p + 5);
  }
  if (const char* e = Opt("LKRV2_CR", s)) std::sscanf(e, "%f,%f,%f,%f,%f", &c.contrast[0], &c.contrast[1], &c.contrast[2], &c.contrast[3], &c.contrast[4]);
  return c;
}

Config Read() {
  Config c;
  c.scale[0] = ReadScale(1); c.scale[1] = ReadScale(2);
  if (const char* e = Env("LKRV2_SCHED")) c.schedule = e;
  c.own_eta = Set("LKRV2_ETA");
  c.half = !Is("LKRV2_HF", '0');
  c.textures = !Is("LKRV2_TEX", '0');
  c.plane_textures = !Is("LKRV2_PLANETEX", '0');
  c.split = !Is("LKRV2_SPLIT", '0');
  c.check_first = !Is("LKRV2_FIRST", '0');
  c.first_round = Int("LKRV2_CONSFROM", 0);
  c.restart_limit = Num("LKRV2_RESTTH", 1.0f);
  if (const char* e = Env("LKRV2_UNALIAS")) std::sscanf(e, "%f,%d", &c.unalias_frames, &c.unalias_parts);
  c.weight_level = Num("LKRV2_WLEVEL", -1.0f);
  c.box = Int("LKRV2_RBOX", 1) != 0;
  c.box_k = Num("LKRV2_RBOX_K", c.box_k); c.box_c = Num("LKRV2_RBOX_C", c.box_c);
  c.sample_k = Num("LKRV2_RS_K", c.sample_k); c.sample_c = Num("LKRV2_RS_C", c.sample_c);
  c.robust = !Is("LKRV2_ROBUST", '0');
  c.robust_start = Int("LKRV2_ROB0", c.robust_start);
  c.bracket_parts = Int("LKRV2_HDRPARTS", c.bracket_parts);
  c.bracket_fill = !Is("LKRV2_HDRFILL", '0');
  c.use_field = !Is("LKRV2_FIELD", '0'); c.use_fine = !Is("LKRV2_FINE", '0');
  c.fine_align_set = Set("LKRV2_FLK") || Set("LKRV2_FLK_1X");
  if (const char* e = Env("LKRV2_HGF")) c.demosaic = e;
  c.demosaic_gpu = !Is("LKRV2_HGF_GPU", '0');
  c.demosaic_offset = Num("LKRV2_HGF_OFF", 0.0f);
  c.grid_order = Int("LKRV2_P2N", 0);
  c.top_cut = !Is("LKRV2_TOPCUT", '0');
  if (const char* e = Env("LKRV2_POST")) c.post = std::atoi(e);
  c.shrink_set = Set("LKRV2_SHRINK");
  if (const char* e = Env("LKRV2_SHRINK")) { float* v = c.shrink; v[1] = 0; std::sscanf(e, "%f,%f,%f,%f,%f,%f", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5]); }
  c.contrast_set = Set("LKRV2_CR") || Set("LKRV2_CR_1X");
  c.pepper = !Is("LKRV2_PEPPER", '0');
  c.clip_floor = !Is("LKRV2_CLIPFLOOR", '0');
  c.ring_k = Num("LKRV2_RINGFLOOR", c.ring_k);
  if (const char* e = Env("LKRV2_RINGPEAK")) std::sscanf(e, "%f,%f", &c.ring_lo, &c.ring_hi);
  c.own_finish = !Is("LKRV2_OWNFIN", '0');
  c.prof = Set("LKRV2_PROF");
  c.fine_log = Set("LKRV2_FINE_LOG"); c.align_log = Set("LKRV2_FLK_LOG"); c.grid_log = Set("LKRV2_P2N_LOG"); c.gate_log = Set("LKRV2_GATE_LOG");
  c.residual_log = Set("LKRV2_RES_LOG"); c.shrink_log = Set("LKRV2_SHRINK_LOG"); c.contrast_log = Set("LKRV2_CR_LOG"); c.clip_log = Set("LKRV2_CLIP_LOG");
  c.rejection_log = Set("LKRV2_REJ_LOG");
  c.demosaic_check = Set("LKRV2_HGF_CHECK"); c.adjoint_test = Set("LKRV2_ADJ_TEST"); c.nan_test = Set("LKRV2_NANTEST");
  c.dump_affine = Set("LKRV2_DUMPP");
  if (const char* e = Env("LKRV2_DUMPF")) c.dump_field = e;
  if (const char* e = Env("LKRV2_DUMPT")) c.dump_tile = e;
  // Switches of parts removed 2026-12-23: say so instead of ignoring them silently
  for (const char* n : {"LKRV2_WNET", "LKRV2_REJNET", "LKRV2_RESCUE", "LKRV2_NLP", "LKRV2_EDGE", "LKRV2_NSP", "LKRV2_REFFIT", "LKRV2_RANGE", "LKRV2_REFALL",
                        "LKRV2_AGREE", "LKRV2_CANC", "LKRV2_TEMP", "LKRV2_LATCH", "LKRV2_SPREAD", "LKRV2_GAVG", "LKRV2_QUADMIN", "LKRV2_ORACLE_Z",
                        "LKRV2_ORACLE_MOTION", "LKRV2_RTRACE", "LKRV2_REFW", "LKRV2_SEED", "LKRV2_HDRSEED", "LKRV2_CD_FROM", "LKRV2_FCONT", "LKRV2_OWNGRAD",
                        "LKRV2_NPU", "LKRV2_DEBLUR", "LKRV2_SHIFT", "LKRV2_ACOV", "LKRV2_RESTNOW", "LKRV2_VECFAST", "LKRV2_CDFAST", "LKRV2_REJFAST",
                        "LKRV2_FLKFAST", "LKRV2_FLK_ALL", "LKRV2_FLK_NOISE", "LKRV2_GW", "LKRV2_G1", "LKRV2_DATAV", "LKRV2_CONSQ", "LKRV2_HGFQ"})
    if (const char* e = Env(n); e && *e) V2LOG("lkr-v2: %s=%s has no effect any more (removed 2026-12-23)\n", n, e);
  return c;
}
}  // namespace

const char* Opt(const char* name, int s) {
  if (s == 1) {
    const std::string n1 = std::string(name) + "_1X";
    if (const char* e = Env(n1.c_str())) return std::strcmp(e, "off") == 0 ? nullptr : e;
  }
  if (const char* e = Env(name)) return std::strcmp(e, "off") == 0 ? nullptr : e;
  static const bool legacy = Is("LKRV2_LEGACY", '1');
  if (legacy) return nullptr;
  for (const Default& d : kDefaults) if (std::strcmp(d.name, name) == 0) return s == 1 ? d.x1 : d.x2;
  return nullptr;
}

std::vector<float> FloatList(const char* text) {
  std::vector<float> v;
  for (const char* q = text; *q;) { char* n = nullptr; const float f = std::strtof(q, &n); if (n == q) break; v.push_back(f); q = *n == ',' ? n + 1 : n; }
  return v;
}

const Config& GetConfig() { static const Config c = Read(); return c; }
}  // namespace lkrv2
