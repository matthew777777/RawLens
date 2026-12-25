// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: Apache-2.0
// Where each frame's piece of a tile is cut out.
//
// Every frame used to be cut at the reference tile's own place. A frame shifted by hand shake then missed a strip
// of the tile as wide as the shift, on every tile (32 px both ways: 15 % of a 416 px tile, 19 % of a 320 px one).
// Here the cut follows the frame by whole colour-filter patterns; the rest of the shift stays in the affine, so
// the solver sees the same motion model. Small shifts keep the old place and give the same result bit for bit.
// Adapted from RawLUX R2.0 lux_window.h (koboltzz, commit e25fe9a, Apache-2.0), modified. Added here: Quad / 4x4 pattern steps, also at the
// image edge.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace lkrl {

struct TileWindow {
  int x = 0, y = 0;                // grid offset of this frame's cut
  std::array<double, 6> affine{};  // frame -> reference, both in pixels of their own cut
};

// `p` maps grid coordinates of the frame to those of the reference; the reference tile is n x n at (gx, gy) in a
// w x h grid. `step` is the size of the colour-filter pattern (2 Bayer, 4 Quad, 8 for 4x4 blocks).
inline TileWindow FollowTile(const std::array<double, 6>& p, int gx, int gy, int n, int w, int h, int overlap,
                             int step, bool follow) {
  TileWindow o;
  o.x = gx; o.y = gy;
  const double det = p[0] * p[4] - p[1] * p[3];
  // Anything that is not close to a pure shift is a failed alignment: leave it to the frame checks as before.
  const bool sane = det > 0.75 && det < 1.33 && std::abs(p[0] - 1) < 0.30 && std::abs(p[4] - 1) < 0.30 &&
                    std::abs(p[1]) < 0.36 && std::abs(p[3]) < 0.36;
  if (follow && sane) {
    const double c = 0.5 * (n - 1), u = gx + c - p[2], v = gy + c - p[5];   // tile centre, seen from the frame
    const double dx = (p[4] * u - p[1] * v) / det - c - gx, dy = (p[0] * v - p[3] * u) / det - c - gy;
    const double margin = std::max(2.0, 0.375 * overlap);   // the overlap hides smaller gaps
    if (std::isfinite(dx) && std::isfinite(dy) && (std::abs(dx) > margin || std::abs(dy) > margin)) {
      auto cut = [step](int at, double shift, int room) {   // whole patterns, inside the image
        const double lo = -double(at / step), hi = double(std::max(0, room - at) / step);
        return at + step * int(std::clamp(std::round(shift / step), lo, hi));
      };
      o.x = cut(gx, dx, w - n);
      o.y = cut(gy, dy, h - n);
    }
  }
  o.affine = {p[0], p[1], p[0] * o.x + p[1] * o.y + p[2] - gx, p[3], p[4], p[3] * o.x + p[4] * o.y + p[5] - gy};
  return o;
}

}  // namespace lkrl
