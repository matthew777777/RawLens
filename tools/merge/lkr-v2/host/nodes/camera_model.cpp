// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
#include "camera_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace lkrv2 {
MotionField::MotionField(TileState& t) : nbx((t.w + 15) / 16), nby((t.h + 15) / 16), t_(t) {
  affine.Alloc(t.gpu, size_t(t.K) * 6 * 4, true);
  field.Alloc(t.gpu, FieldBytes() + 16, true);
  SetField(nullptr);
}

void MotionField::SetField(const float* f) {
  if (f) std::memcpy(field.map, f, FieldBytes()); else std::memset(field.map, 0, FieldBytes());
  has_field = f != nullptr;
}

void MotionField::SetFine(const float* f) {
  if (f) fine.assign(f, f + size_t(t_.K) * ((t_.h + 7) / 8) * ((t_.w + 7) / 8) * 2); else fine.clear();
}

void MotionField::Build() {
  const int w = t_.w, h = t_.h, K = t_.K;
  ++version;
  const int ncx = (w + 7) / 8, ncy = (h + 7) / 8;
  const double B = 16;
  const float* p = affine.as<float>();
  const float* f = field.as<float>();
  const float* e = fine.empty() ? nullptr : fine.data();
  float* o = t_.cells.as<float>();
  for (int k = 0; k < K; ++k, p += 6, f += size_t(nbx) * nby * 2)
    for (int cy = 0; cy < ncy; ++cy)
      for (int cx = 0; cx < ncx; ++cx, o += 8) {
        const double ux = cx * 8 + 4, uy = cy * 8 + 4;
        const bool own = e && e[0] < 1e8f;
        // bilinear patch between block centres that holds this cell, and the cell centre inside it
        const double gx = ux / B - 0.5, gy = uy / B - 0.5;
        const int px = int(std::floor(gx)), py = int(std::floor(gy));
        const double tx = gx - px, ty = gy - py;
        const int x0 = std::clamp(px, 0, nbx - 1), x1 = std::clamp(px + 1, 0, nbx - 1), y0 = std::clamp(py, 0, nby - 1), y1 = std::clamp(py + 1, 0, nby - 1);
        for (int q = 0; q < 2; ++q) {
          const float* a = p + 3 * q;
          double d = 0, dx = 0, dy = 0, dxy = 0;
          if (own) {
            d = e[q];
          } else {
            const double d00 = f[(y0 * nbx + x0) * 2 + q], d01 = f[(y0 * nbx + x1) * 2 + q];
            const double d10 = f[(y1 * nbx + x0) * 2 + q], d11 = f[(y1 * nbx + x1) * 2 + q];
            dxy = d11 - d01 - d10 + d00;
            d = d00 + (d01 - d00) * tx + (d10 - d00) * ty + dxy * tx * ty;
            dx = (d01 - d00 + dxy * ty) / B; dy = (d10 - d00 + dxy * tx) / B; dxy /= B * B;
          }
          o[q] = float(a[0] * ux + a[1] * uy + a[2] + d);
          o[2 + q] = float(a[0] + dx);
          o[4 + q] = float(a[1] + dy);
          o[6 + q] = float(dxy);
        }
        if (e) e += 2;
      }
  if (t_.s == 2) BuildLanding();
}

// Where the field is torn (own-motion cells, steep folds) an inverse warp cannot find every sample that lands on an output block:
// the gather lost up to 12 % of the weight in tiles with many movers (095223, 2026-12-17). landing[] has one word per frame and 8 x 8
// output block: 0 = smooth field, the search is exact; 2 = smooth and nearly a shift; odd = start << 8 | count << 1 | 1, the
// motion cells whose samples reach the block (list after the words). v2q_gatherv.comp.
void MotionField::BuildLanding() {
  const int w = t_.w, h = t_.h, K = t_.K;
  const int nx = (w + 7) / 8, ny = (h + 7) / 8, bx = 2 * nx, by = 2 * ny;
  const size_t nc = size_t(nx) * ny, nb = nc * 4, cap = size_t(K) * nb * 3;
  if (!landing.ready()) landing.Alloc(t_.gpu, (size_t(K) * nb + cap) * 4, true);
  uint32_t *hd = landing.as<uint32_t>(), *ls = hd + size_t(K) * nb;
  torn_.resize(nc); tornd_.resize(nc); shift_.resize(nc); hit_.resize(nb);
  size_t nl = 0;
  torn_blocks = shift_blocks = 0;
  const float* c0 = t_.cells.as<float>();
  for (int k = 0; k < K; ++k, c0 += nc * 8, hd += nb) {
    auto at = [&](int cx, int cy, float vx, float vy, int q) { const float* c = c0 + (size_t(cy) * nx + cx) * 8; return c[q] + c[2 + q] * vx + c[4 + q] * vy + c[6 + q] * vx * vy; };
    std::fill(torn_.begin(), torn_.end(), uint8_t(0));
    bool any = false;
    auto mark = [&](int cx, int cy) { torn_[size_t(cy) * nx + cx] = 1; any = true; };
    for (int cy = 0; cy < ny; ++cy)
      for (int cx = 0; cx < nx; ++cx) {
        const float* c = c0 + (size_t(cy) * nx + cx) * 8;
        const float st = 4 * std::max(std::abs(c[6]), std::abs(c[7])), jd = std::max({std::abs(c[2] - 1), std::abs(c[3]), std::abs(c[4]), std::abs(c[5] - 1)}) + st;
        shift_[size_t(cy) * nx + cx] = jd < 0.03f;
        if (jd > 0.1f) mark(cx, cy);
        for (int d = 0; d < 2; ++d) {   // the shared edge's two ends seen from both sides
          const int ex = cx + (d == 0), ey = cy + (d == 1);
          if (ex >= nx || ey >= ny) continue;
          float m = 0;
          for (int t = -4; t <= 4; t += 8) for (int q = 0; q < 2; ++q)
            m = std::max(m, d == 0 ? std::abs(at(cx, cy, 4, float(t), q) - at(ex, ey, -4, float(t), q)) : std::abs(at(cx, cy, float(t), 4, q) - at(ex, ey, float(t), -4, q)));
          if (m > 0.01f) { mark(cx, cy); mark(ex, ey); }
        }
      }
    for (int cy = 0; cy < ny; ++cy)   // a torn cell can mislead the search of the blocks around it; a shift needs all cells around to be one
      for (int cx = 0; cx < nx; ++cx) {
        uint8_t t = 0, sh = 1;
        for (int y2 = std::max(cy - 1, 0); y2 <= std::min(cy + 1, ny - 1); ++y2) for (int x2 = std::max(cx - 1, 0); x2 <= std::min(cx + 1, nx - 1); ++x2) {
          t |= torn_[size_t(y2) * nx + x2]; sh &= shift_[size_t(y2) * nx + x2];
        }
        tornd_[size_t(cy) * nx + cx] = uint8_t(t | (sh ? 0 : 2));
      }
    for (int y2 = 0; y2 < by; ++y2) for (int x2 = 0; x2 < bx; ++x2) hit_[size_t(y2) * bx + x2] = tornd_[size_t(y2 / 2) * nx + x2 / 2];
    pairs_.clear();
    for (int cy = 0; cy < ny; ++cy)
      for (int cx = 0; cx < nx; ++cx) {   // blocks the cell's tap box touches (a bilinear patch lies in the hull of its corners)
        float lo[2] = {1e9f, 1e9f}, hi[2] = {-1e9f, -1e9f};
        for (int t = 0; t < 4; ++t) for (int q = 0; q < 2; ++q) { const float v = 2 * at(cx, cy, t & 1 ? 3.75f : -3.75f, t & 2 ? 3.75f : -3.75f, q); lo[q] = std::min(lo[q], v); hi[q] = std::max(hi[q], v); }
        const int x0 = std::max(int(std::floor((lo[0] - 1) / 8)), 0), x1 = std::min(int(std::floor((hi[0] + 1) / 8)), bx - 1);
        const int y0 = std::max(int(std::floor((lo[1] - 1) / 8)), 0), y1 = std::min(int(std::floor((hi[1] + 1) / 8)), by - 1);
        const size_t ci = size_t(cy) * nx + cx;
        for (int y2 = y0; y2 <= y1; ++y2) for (int x2 = x0; x2 <= x1; ++x2) {
          const uint32_t b = uint32_t(y2 * bx + x2);
          if (any) pairs_.push_back({b, uint32_t(ci)});
          hit_[b] |= tornd_[ci];
        }
      }
    cnt_.assign(nb, 0);
    for (const auto& q : pairs_) if (hit_[q.first] & 1) ++cnt_[q.first];
    for (size_t b = 0; b < nb; ++b) {
      hd[b] = hit_[b] ? 0u : 2u;
      shift_blocks += !hit_[b];
      if (!(hit_[b] & 1)) continue;
      const uint32_t n = std::min(cnt_[b], 127u);
      if (nl + n > cap) { hit_[b] = 2; continue; }   // full: this block keeps the plain search
      hd[b] = uint32_t(nl) << 8 | n << 1 | 1u; cnt_[b] = uint32_t(nl); nl += n; ++torn_blocks;
    }
    for (const auto& q : pairs_) if (hit_[q.first] & 1) { const uint32_t e = hd[q.first], i = cnt_[q.first]; if (i < (e >> 8) + (e >> 1 & 127u)) { ls[i] = q.second; ++cnt_[q.first]; } }
  }
}

CameraModel::CameraModel(TileState& t, MotionField& motion)
    : t_(t), motion_(motion), data0_(t, "camera", "data0", 6), datav0_(t, "camera", "datav0", 6), gather_(t, "camera", "gather", 4),
      gather2_(t, "camera", "gather2", 6), gatherv_(t, "camera", "gatherv", 8), gatherv2_(t, "camera", "gatherv2", 8),
      gatherw_(t, "camera", "gatherw", 8), gatherw2_(t, "camera", "gatherw2", 8), pos_(t, "camera", "pos", 3), posq_(t, "camera", "posq", 3) {
  if (!Bayer1x()) return;
  gather1_ = std::make_unique<Pass>(t, "camera", "gather1", 4);
  gather1d_ = std::make_unique<Pass>(t, "camera", "gather1d", 6);
}

bool CameraModel::Textured() {
  if (textured_ < 0) {
    textured_ = t_.cfg.textures && (BlockForm() || MeanForm()) && image_tex.Texture(t_.gpu, t_.W, 3 * t_.H, &pitch_) && reference_tex.Texture(t_.gpu, t_.W, 3 * t_.H, &pitch_) && pitch_ % 16 == 0;
    if (textured_) {
      to_image_ = std::make_unique<Pass>(t_, "camera", "toimg", 4, sizeof(ToImageParams));
      datav0t_ = std::make_unique<Pass>(t_, "camera", "datav0t", 6, 48, 0, 1u << 2);
    }
  }
  return textured_ > 0;
}

void CameraModel::ToImage(const lkrl::Buffer& planes, lkrl::Buffer& image) const {
  auto p = t_.Params<ToImageParams>();
  p.pitch = int(pitch_ / 16);
  (*to_image_)({&t_.cells, &t_.gain, &planes, &image}, p, Groups(t_.W / 4, 8), Groups(t_.H / 2, 8));
}

const lkrl::Buffer& CameraModel::ImageTex(const lkrl::Buffer& planes) {
  if (!image_fresh) ToImage(planes, image_tex);
  image_fresh = true;
  return image_tex;
}

const lkrl::Buffer& CameraModel::ReferenceTex(const lkrl::Buffer& planes) {
  if (!reference_fresh) ToImage(planes, reference_tex);
  reference_fresh = true;
  return reference_tex;
}

void CameraModel::Residual(lkrl::Buffer& img, lkrl::Buffer& wt) {
  const auto p = t_.Params<DataParams>();
  if (Textured()) {
    ImageTex(img);
    PerSampleBlock(*datav0t_, {&t_.cells, &t_.gain, &image_tex, &t_.raw, &wt, &t_.weighted_residual}, p);
  } else if (BlockForm()) PerSampleBlock(datav0_, {&t_.cells, &t_.gain, &img, &t_.raw, &wt, &t_.weighted_residual}, p);
  else PerSample(data0_, {&t_.cells, &t_.gain, &img, &t_.raw, &wt, &t_.weighted_residual}, p);
}

// Per-sample positions for v2q_gatherv / v2q_gatherw (v2q_pos.comp), rebuilt after each MotionField::Build(): K x h x w x 16 bytes, or per quad.
lkrl::Buffer& CameraModel::Positions() {
  const bool q = Bayer2x();
  if (!positions_.ready()) positions_.Alloc(t_.gpu, t_.Samples() * (q ? 4 : 16));
  if (positions_version_ != motion_.version) {
    const int gs = q ? 32 : 16;
    (q ? posq_ : pos_)({&t_.cells, &t_.gain, &positions_}, t_.Params<PosParams>(), Groups(t_.w, gs), Groups(t_.h, gs), t_.K);
    positions_version_ = motion_.version;
  }
  return positions_;
}

// 2x with the landing list; 4 x 2 output pixels per thread on plain Bayer, else 2 x 2
void CameraModel::Transpose(lkrl::Buffer& in, lkrl::Buffer& out) {
  const auto p = t_.Params<GatherParams>();
  if (t_.s == 2) {
    const bool q = Bayer2x();
    lkrl::Buffer& at = Positions();
    if (q && t_.H % 4 == 0) {
      if (!gather_tall_) gather_tall_ = std::make_unique<Pass>(t_, "camera", "gatherwt", 8);
      (*gather_tall_)({&t_.cells, &t_.gain, &in, &out, &out, &out, &motion_.landing, &at}, p, Groups(t_.W / 4, 8), Groups(t_.H / 4, 8));
      return;
    }
    (q ? gatherw_ : gatherv_)({&t_.cells, &t_.gain, &in, &out, &out, &out, &motion_.landing, &at}, p, (t_.W / (q ? 4 : 2) + 7) / 8, (t_.H / 2 + 7) / 8);
    return;
  }
  const bool q = Bayer1x();
  (q ? *gather1_ : gather_)({&t_.cells, &t_.gain, &in, &out}, p, (t_.W / (q ? 4 : 2) + 7) / 8, (t_.H / 2 + 7) / 8);
}

void CameraModel::Transpose(lkrl::Buffer& in, lkrl::Buffer& out, lkrl::Buffer& in2, lkrl::Buffer& out2) {
  const auto p = t_.Params<GatherParams>();
  if (t_.s == 2) {
    const bool q = Bayer2x();
    lkrl::Buffer& at = Positions();
    (q ? gatherw2_ : gatherv2_)({&t_.cells, &t_.gain, &in, &out, &in2, &out2, &motion_.landing, &at}, p, (t_.W / (q ? 4 : 2) + 7) / 8, (t_.H / 2 + 7) / 8);
    return;
  }
  const bool q = Bayer1x();
  (q ? *gather1d_ : gather2_)({&t_.cells, &t_.gain, &in, &out, &in2, &out2}, p, (t_.W / (q ? 4 : 2) + 7) / 8, (t_.H / 2 + 7) / 8);
}

GpuBuffer& CameraModel::Gathered() {
  if (!gathered_.ready()) gathered_.Alloc(t_.gpu, t_.SumBytes());
  return gathered_;
}

void CameraModel::Coverage() {
  lkrl::Buffer& w = t_.hdr ? t_.weight_g2 : t_.weight;
  gathered_ready = residual_ready && t_.spread;   // the next image step's residual is ready too: both from one set of weights
  if (gathered_ready) Transpose(w, t_.coverage, t_.weighted_residual, Gathered());
  else Transpose(w, t_.coverage);
}

lkrl::Buffer& CameraModel::FullCoverage() {
  if (!full_coverage_.ready()) {
    full_coverage_.Alloc(t_.gpu, t_.SumBytes());
    ones_.Alloc(t_.gpu, t_.weight.bytes, true);
    t_.FillSamples(ones_, 1.0f);
  }
  if (full_version_ != motion_.version) { Transpose(ones_, full_coverage_); full_version_ = motion_.version; }
  return full_coverage_;
}
}  // namespace lkrv2
