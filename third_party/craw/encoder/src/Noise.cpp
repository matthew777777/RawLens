// SPDX-License-Identifier: Apache-2.0
//
// Noise model for codec 6: blind single-frame estimate and the step table.
#include <craw/Encoder.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace craw {

// Variance of diagonal Haar coefficients in 16x16 blocks of each colour plane.
// Texture only ever adds variance, so each brightness bin keeps its 5 % lowest
// blocks and the line is refitted without the bins that sit above it.
bool estimateNoise(const uint16_t* raw, size_t stride, const FrameDesc& d, double black, uint16_t white,
                   NoiseModel& out, const uint32_t* hotPixels, size_t hotCount) {
    constexpr uint32_t B = 16;
    constexpr int kBins = 24, kCoefficients = B * B / 4;
    struct Block { float level, var; };
    struct Point { double x, y; };
    if (!raw || stride < d.width || d.bitDepth < 1 || d.bitDepth > 16) return false;
    if (!white) white = static_cast<uint16_t>((1u << d.bitDepth) - 1);
    std::vector<Block> blocks;
    std::vector<float> vars;
    std::vector<Point> points;
    // Blocks (cell, row, column of 2B x 2B samples) that hold a listed hot
    // pixel (SPEC 2.2): a defect is not noise. An RGB pixel spans cells 0-2.
    const uint64_t blockCols = d.width / (2 * B) + 1;
    std::vector<uint64_t> hot;
    for (size_t i = 0; hotPixels && i < hotCount; ++i) {
        const bool rgb = d.cfa == Cfa::RGB;
        const uint64_t x = uint64_t{hotPixels[2 * i]} << rgb, y = uint64_t{hotPixels[2 * i + 1]} << rgb;
        if (x >= d.width || y >= d.height) continue;
        const uint64_t block = (y / (2 * B) * blockCols + x / (2 * B)) * 4;
        if (rgb) hot.insert(hot.end(), {block, block + 1, block + 2});
        else hot.push_back(block + ((y & 1) << 1 | (x & 1)));
    }
    std::sort(hot.begin(), hot.end());
    for (int cell = 0; cell < (d.cfa == Cfa::RGB ? 3 : 4); ++cell) {
        blocks.clear();
        for (uint32_t by = 0; 2 * (by + B) <= d.height; by += B)
            for (uint32_t bx = 0; 2 * (bx + B) <= d.width; bx += B) {
                int64_t sum = 0, energy = 0;
                uint32_t hi = 0, lo = 65535;
                for (uint32_t y = 0; y < B; y += 2) {
                    const uint16_t* r0 = raw + (2 * size_t{by + y} + (cell >> 1)) * stride + 2 * bx + (cell & 1);
                    const uint16_t* r1 = r0 + 2 * stride;
                    for (uint32_t x = 0; x < 2 * B; x += 4) {
                        const int32_t a = r0[x], b = r0[x + 2], c = r1[x], e = r1[x + 2], h = a - b - c + e;
                        sum += a + b + c + e;
                        energy += int64_t{h} * h;
                        hi = std::max<uint32_t>(hi, std::max({a, b, c, e}));
                        lo = std::min<uint32_t>(lo, std::min({a, b, c, e}));
                    }
                }
                if (hi + 1 >= white || lo == 0) continue;  // clipping hides noise
                if (!hot.empty() && std::binary_search(hot.begin(), hot.end(), (uint64_t{by / B} * blockCols + bx / B) * 4 + cell))
                    continue;
                blocks.push_back({static_cast<float>(sum / double(B * B) - black),
                                  static_cast<float>(energy / (4.0 * kCoefficients))});
            }
        std::sort(blocks.begin(), blocks.end(), [](const Block& a, const Block& b) { return a.level < b.level; });
        for (int i = 0; i < kBins; ++i) {
            const size_t from = blocks.size() * i / kBins, to = blocks.size() * (i + 1) / kBins;
            if (to - from < 60) continue;
            vars.clear();
            double level = 0;
            for (size_t k = from; k < to; ++k) { level += blocks[k].level; vars.push_back(blocks[k].var); }
            const size_t q = vars.size() / 20;
            std::nth_element(vars.begin(), vars.begin() + q, vars.end());
            // Mean of a chi-square estimate whose 5 % quantile was observed.
            const double y = vars[q] / (1 - 1.645 * std::sqrt(2.0 / kCoefficients));
            if (y > 0) points.push_back({std::max(0.0, level / double(to - from)), y});
        }
    }
    constexpr double kAdcVar = 1.0 / 12;
    constexpr size_t kMinPoints = 8;
    std::vector<char> keep(points.size(), 1);
    double g = 0, b = 0;
    size_t used = points.size();
    if (used < kMinPoints) return false;
    for (int round = 0; round < 12; ++round) {
        double sxx = 0, sx = 0, s1 = 0, sxy = 0, sy = 0;
        for (size_t i = 0; i < points.size(); ++i) {
            if (!keep[i]) continue;
            const double x = points[i].x, y = points[i].y, w = 1 / (y * y);
            sxx += w * x * x; sx += w * x; s1 += w; sxy += w * x * y; sy += w * y;
        }
        const double det = sxx * s1 - sx * sx;
        g = det > 1e-9 * sxx * s1 ? (sxy * s1 - sx * sy) / det : 0;
        if (g < 0) g = 0;
        b = (sy - g * sx) / s1;
        if (b < kAdcVar) {
            b = kAdcVar;
            g = sxx > 0 ? std::max(0.0, (sxy - b * sx) / sxx) : 0;
        }
        std::vector<char> next(points.size());
        size_t n = 0;
        for (size_t i = 0; i < points.size(); ++i) n += next[i] = points[i].y < 1.15 * (g * points[i].x + b);
        if (n < kMinPoints) return false;  // all texture: no trustworthy floor
        if (next == keep) break;
        keep = std::move(next);
        used = n;
    }
    out = {g, b};
    return used >= kMinPoints;
}

void setNoiseSteps(FrameDesc& d, const NoiseModel& m, double black, uint16_t white, double quality) {
    d.stepCount = 0;
    d.white = white;
    if (!(quality > 0) || !(m.gain >= 0) || !(m.readVar >= 0) || !std::isfinite(quality * (m.gain + m.readVar))) return;
    uint32_t last = 1;
    for (uint32_t x = 0; x < (1u << d.bitDepth) && d.stepCount < kMaxStepKnots; ++x) {
        const double sigma = std::sqrt(m.readVar + m.gain * std::max(0.0, x - black));
        const uint32_t s = static_cast<uint32_t>(std::clamp(quality * sigma + 0.5, 1.0, 4095.0));
        // Large steps advance by at least 1/16 so that 63 knots cover any range.
        if (s < last + std::max<uint32_t>(1, last / 16)) continue;
        d.steps[d.stepCount++] = {static_cast<uint16_t>(x), static_cast<uint16_t>(s)};
        last = s;
    }
}

std::string noiseModelJson(const NoiseModel& m, double black, const char* source) {
    if (!(std::isfinite(m.readVar) && std::isfinite(m.gain) && std::isfinite(black) && m.readVar >= 0 && m.gain >= 0))
        return {};
    char buf[160];
    std::snprintf(buf, sizeof buf, "{\"read_var\":%.9g,\"gain\":%.9g,\"black\":%.9g,\"source\":\"%s\"}",
                  m.readVar, m.gain, black, source ? source : "platform");
    return buf;
}

namespace {
bool validTable(const IsoNoiseEntry* e, size_t n) {
    if (!e || n == 0) return false;
    for (size_t i = 0; i < n; ++i) {
        const NoiseModel& m = e[i].model;
        if (!(std::isfinite(e[i].iso) && e[i].iso >= 0 && std::isfinite(m.gain) && std::isfinite(m.readVar) &&
              m.gain >= 0 && m.readVar >= 0))
            return false;
        if (i && !(e[i].iso > e[i - 1].iso)) return false;
    }
    return true;
}
}  // namespace

bool noiseAtIso(const IsoNoiseEntry* e, size_t n, double iso, IsoInterpolation how, NoiseModel& out) {
    if (!validTable(e, n) || !std::isfinite(iso)) return false;
    size_t j = 0;
    while (j < n && e[j].iso <= iso) ++j;
    if (j == 0 || j == n) {
        out = e[j ? j - 1 : 0].model;
        return true;
    }
    const IsoNoiseEntry &lo = e[j - 1], &hi = e[j];
    const double t = (iso - lo.iso) / (hi.iso - lo.iso);
    // (iso^2 - lo^2) / (hi^2 - lo^2) without squaring.
    const double u = how == IsoInterpolation::ReadVarIso2 ? t * (iso + lo.iso) / (hi.iso + lo.iso) : t;
    out.gain = lo.model.gain + t * (hi.model.gain - lo.model.gain);
    out.readVar = lo.model.readVar + u * (hi.model.readVar - lo.model.readVar);
    return true;
}

std::string isoTableJson(const IsoNoiseEntry* e, size_t n, double black, const char* source, IsoInterpolation how) {
    if (!validTable(e, n) || !std::isfinite(black)) return {};
    char buf[160];
    std::string s = R"({"type":"iso_table")";
    if (how == IsoInterpolation::ReadVarIso2) s += R"(,"interpolation":"gain_iso_read_iso2")";
    std::snprintf(buf, sizeof buf, R"(,"black":%.9g,"source":"%s","entries":[)", black, source ? source : "platform");
    s += buf;
    for (size_t i = 0; i < n; ++i) {
        std::snprintf(buf, sizeof buf, R"(%s{"iso":%.9g,"read_var":%.9g,"gain":%.9g})", i ? "," : "", e[i].iso,
                      e[i].model.readVar, e[i].model.gain);
        s += buf;
    }
    return s + "]}";
}

}  // namespace craw
