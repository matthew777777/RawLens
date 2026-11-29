// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace rawlens::halide_probe {

// Use both green sites of an RGGB quad and refine on the Bayer-cell grid.
// Output keeps the merge's reference-to-moving convention in sensor pixels.
class TileRefine {
    int cols_, rows_;
    std::vector<float> ref_;

    std::vector<float> green(const float* raw) const {
        std::vector<float> guide(cols_ * rows_);
        const int stride = cols_ * 2;
        for (int y = 0; y < rows_; ++y) {
            for (int x = 0; x < cols_; ++x) {
                const float* q = raw + 2 * y * stride + 2 * x;
                guide[y * cols_ + x] = std::sqrt(std::max(0.f, .5f * (q[1] + q[stride])) + .006f);
            }
        }
        return guide;
    }

    float sample(const std::vector<float>& image, float x, float y) const {
        x = std::clamp(x, 0.f, float(cols_ - 1));
        y = std::clamp(y, 0.f, float(rows_ - 1));
        int i = x, j = y;
        int k = std::min(i + 1, cols_ - 1), l = std::min(j + 1, rows_ - 1);
        const float a = image[j * cols_ + i], b = image[j * cols_ + k];
        const float c = image[l * cols_ + i], d = image[l * cols_ + k];
        const float top = a + (x - i) * (b - a);
        return top + (y - j) * (c + (x - i) * (d - c) - top);
    }

public:
    TileRefine(const float* raw, int w, int h) : cols_(w / 2), rows_(h / 2), ref_(green(raw)) {}

    void refine(const float* raw, int cols, int rows, int tile, std::vector<float>& flow) const {
        const auto moving = green(raw);
        const auto initial = flow;
        std::array<float, 2> global{};
        std::vector<float> axis;
        axis.reserve(flow.size() / 2);
        for (int c = 0; c < 2; ++c) {
            axis.clear();
            for (size_t i = c; i < initial.size(); i += 2)
                if (std::isfinite(initial[i])) axis.push_back(initial[i] * .5f);
            if (!axis.empty()) {
                auto mid = axis.begin() + axis.size() / 2;
                std::nth_element(axis.begin(), mid, axis.end());
                global[c] = *mid;
            }
        }
        for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
            const int offset = 2 * (y * cols + x);
            float vx = flow[offset] * .5f, vy = flow[offset + 1] * .5f;
            if (!std::isfinite(vx) || !std::isfinite(vy)) continue;
            const float centerX = (x + .5f) * tile * .5f - .5f;
            const float centerY = (y + .5f) * tile * .5f - .5f;
            // Re-score independent inherited motions before local subpixel refinement.
            // Mean-centered patch SSD tolerates small brightness offsets.
            auto score = [&](float dx, float dy) {
                float sum = 0, squared = 0;
                for (int j : {-3,-1,1,3}) for (int i : {-3,-1,1,3}) {
                    float px = centerX + i * tile / 16.f;
                    float py = centerY + j * tile / 16.f;
                    float d = sample(ref_, px, py) - sample(moving, px + dx, py + dy);
                    sum += d;
                    squared += d * d;
                }
                return std::max(0.f, squared - sum * sum / 16);
            };
            float best = score(vx, vy);
            auto choose = [&](float dx, float dy) {
                if (!std::isfinite(dx) || !std::isfinite(dy) ||
                    std::abs(dx-vx) + std::abs(dy-vy) < .35f) return;
                float cost = score(dx, dy);
                if (cost + 1e-7f < best * .85f) { vx = dx; vy = dy; best = cost; }
            };
            choose(global[0], global[1]);
            for (auto [dx, dy] : std::array<std::array<int,2>,4>{{{-2,0},{2,0},{0,-2},{0,2}}}) {
                int xx = std::clamp(x+dx, 0, cols-1), yy = std::clamp(y+dy, 0, rows-1);
                int k = 2 * (yy * cols + xx);
                choose(initial[k] * .5f, initial[k+1] * .5f);
            }
            for (int iteration = 0; iteration < 3; ++iteration) {
                // Fit a local brightness offset to avoid turning exposure error into motion.
                float xx = 0, xy = 0, yy = 0, bx = 0, by = 0, gxSum = 0, gySum = 0;
                float residualSum = 0, mass = 0;
                for (int j : {-3,-1,1,3}) for (int i : {-3,-1,1,3}) {
                    const float px = centerX + i * tile / 16.f;
                    const float py = centerY + j * tile / 16.f;
                    const float mx = px + vx, my = py + vy;
                    const float error = sample(ref_, px, py) - sample(moving, mx, my);
                    const float gx = .5f * (sample(moving, mx + 1, my) - sample(moving, mx - 1, my));
                    const float gy = .5f * (sample(moving, mx, my + 1) - sample(moving, mx, my - 1));
                    const float weight = 1.f / (1.f + 60.f * std::abs(error));
                    xx += weight * gx * gx;
                    xy += weight * gx * gy;
                    yy += weight * gy * gy;
                    bx += weight * gx * error;
                    by += weight * gy * error;
                    gxSum += weight * gx;
                    gySum += weight * gy;
                    residualSum += weight * error;
                    mass += weight;
                }
                xx -= gxSum * gxSum / mass;
                yy -= gySum * gySum / mass;
                xy -= gxSum * gySum / mass;
                bx -= gxSum * residualSum / mass;
                by -= gySum * residualSum / mass;
                const float dataDet = xx * yy - xy * xy;
                if (std::min(xx, yy) < .00005f || dataDet < .05f * xx * yy) break;
                xx += .00035f;
                yy += .00035f;
                const float det = xx * yy - xy * xy;
                const float dx = std::clamp((yy * bx - xy * by) / det, -.5f, .5f);
                const float dy = std::clamp((xx * by - xy * bx) / det, -.5f, .5f);
                vx += dx;
                vy += dy;
                if (dx * dx + dy * dy < .0001f) break;
            }
            flow[offset] = 2 * vx;
            flow[offset + 1] = 2 * vy;
        }
    }
};
}  // namespace rawlens::halide_probe
