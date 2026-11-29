// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <vector>

namespace rawlens::halide_probe {

class PhaseRecovery {
    using Complex = std::complex<float>;
    static constexpr float pi = 3.14159265358979323846f;
    int width_, height_, step_, cols_, rows_, fftCols_ = 1, fftRows_ = 1;
    std::vector<float> reference_;
    std::vector<Complex> spectrum_;

    static void fft(Complex* row, int n, bool inverse) {
        for (int i = 1, j = 0; i < n; ++i) {
            int bit = n >> 1;
            while (j & bit) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (i < j) std::swap(row[i], row[j]);
        }
        for (int size = 2; size <= n; size *= 2) {
            float angle = (inverse ? 2 : -2) * pi / size;
            auto root = std::polar(1.f, angle);
            for (int start = 0; start < n; start += size) {
                Complex weight = 1;
                for (int j = 0; j < size / 2; ++j) {
                    auto a = row[start + j];
                    auto b = row[start + j + size / 2] * weight;
                    row[start + j] = a + b;
                    row[start + j + size / 2] = a - b;
                    weight *= root;
                }
            }
        }
    }

    void transform(std::vector<Complex>& data, bool inverse) const {
        for (int y = 0; y < fftRows_; ++y) fft(data.data() + y * fftCols_, fftCols_, inverse);
        std::vector<Complex> column(fftRows_);
        for (int x = 0; x < fftCols_; ++x) {
            for (int y = 0; y < fftRows_; ++y) column[y] = data[y * fftCols_ + x];
            fft(column.data(), fftRows_, inverse);
            for (int y = 0; y < fftRows_; ++y) data[y * fftCols_ + x] = column[y];
        }
    }

    std::vector<float> guide(const float* raw) const {
        std::vector<float> result(cols_ * rows_);
        for (int y = 0; y < rows_; ++y) for (int x = 0; x < cols_; ++x) {
            float sum = 0;
            for (int dy = 0; dy < step_; ++dy) for (int dx = 0; dx < step_; ++dx)
                sum += raw[(y * step_ + dy) * width_ + x * step_ + dx];
            result[y * cols_ + x] = sum / (step_ * step_);
        }
        // Three separable box passes approximate the low-frequency Gaussian guide.
        std::vector<float> tmp(result.size());
        for (int pass = 0; pass < 3; ++pass) {
            for (int y = 0; y < rows_; ++y) for (int x = 0; x < cols_; ++x) {
                float sum = 0;
                for (int d = -2; d <= 2; ++d) sum += result[y * cols_ + std::clamp(x + d, 0, cols_ - 1)];
                tmp[y * cols_ + x] = sum * .2f;
            }
            for (int y = 0; y < rows_; ++y) for (int x = 0; x < cols_; ++x) {
                float sum = 0;
                for (int d = -2; d <= 2; ++d) sum += tmp[std::clamp(y + d, 0, rows_ - 1) * cols_ + x];
                result[y * cols_ + x] = sum * .2f;
            }
        }
        return result;
    }

    std::vector<Complex> spectra(const std::vector<float>& guide) const {
        std::vector<Complex> result(fftCols_ * fftRows_);
        float mean = std::accumulate(guide.begin(), guide.end(), 0.f) / guide.size();
        for (int y = 0; y < rows_; ++y) for (int x = 0; x < cols_; ++x) {
            float wx = .5f - .5f * std::cos(2 * pi * x / (cols_ - 1));
            float wy = .5f - .5f * std::cos(2 * pi * y / (rows_ - 1));
            result[y * fftCols_ + x] = (guide[y * cols_ + x] - mean) * wx * wy;
        }
        transform(result, false);
        return result;
    }

    float sample(const std::vector<float>& image, float x, float y) const {
        x = std::clamp(x, 0.f, float(cols_ - 1));
        y = std::clamp(y, 0.f, float(rows_ - 1));
        int i = x, j = y;
        int k = std::min(i + 1, cols_ - 1), l = std::min(j + 1, rows_ - 1);
        float a = image[j * cols_ + i], b = image[j * cols_ + k];
        float c = image[l * cols_ + i], d = image[l * cols_ + k];
        float top = a + (x - i) * (b - a);
        float bottom = c + (x - i) * (d - c);
        return top + (y - j) * (bottom - top);
    }

public:
    PhaseRecovery(const float* ref, int w, int h)
        : width_(w), height_(h), step_(2 * std::max(1, (std::max(w, h) + 767) / 768)),
          cols_(w / step_), rows_(h / step_) {
        while (fftCols_ < cols_) fftCols_ *= 2;
        while (fftRows_ < rows_) fftRows_ *= 2;
        if (cols_ < 2 || rows_ < 2) return;
        reference_ = guide(ref);
        spectrum_ = spectra(reference_);
    }

    struct Result {
        int recovered = 0;
        int propagated = 0;
        int unresolved = 0;
        bool fallback = false;
    };

    Result recover(const float* raw, int cols, int rows, int tile, std::vector<float>& flow) const {
        if (spectrum_.empty()) return {0, 0, cols * rows, true};
        auto current = guide(raw);
        auto cross = spectra(current);
        for (size_t i = 0; i < cross.size(); ++i) {
            auto v = std::conj(spectrum_[i]) * cross[i];
            cross[i] = v / (std::abs(v) + .0001f);
        }
        transform(cross, true);
        auto peak = std::max_element(cross.begin(), cross.end(),
                                     [](auto a, auto b) { return a.real() < b.real(); });
        int index = peak - cross.begin(), sx = index % fftCols_, sy = index / fftCols_;
        if (sx >= fftCols_ / 2) sx -= fftCols_;
        if (sy >= fftRows_ / 2) sy -= fftRows_;
        float refMean = std::accumulate(reference_.begin(), reference_.end(), 0.f);
        float movMean = std::accumulate(current.begin(), current.end(), 0.f);
        float gain = std::clamp(refMean / std::max(movMean, .001f), .0625f, 16.f);
        auto alternative = flow;
        int recovered = 0;
        for (int y = 0; y < rows; ++y) for (int x = 0; x < cols; ++x) {
            int i = 2 * (y * cols + x);
            float dx = flow[i] / step_, dy = flow[i + 1] / step_;
            const float disagreement = 6.f / step_;
            if (std::hypot(dx - sx, dy - sy) <= disagreement) continue;
            auto cost = [&](float vx, float vy) {
                float sum = 0;
                for (int by = -2; by <= 2; ++by) for (int bx = -2; bx <= 2; ++bx) {
                    float px = (x + .5f + bx * .6f) * tile / step_ - .5f;
                    float py = (y + .5f + by * .6f) * tile / step_ - .5f;
                    float difference = sample(reference_, px, py) - gain * sample(current, px + vx, py + vy);
                    sum += difference * difference;
                }
                return sum;
            };
            int bx = sx, by = sy;
            float best = cost(sx, sy);
            for (int oy = -2; oy <= 2; ++oy) for (int ox = -2; ox <= 2; ++ox) {
                float candidate = cost(sx + ox, sy + oy);
                if (candidate < best) { bx = sx + ox; by = sy + oy; best = candidate; }
            }
            if (best >= .65f * cost(dx, dy)) continue;
            auto subpixel = [best](float left, float right) {
                return std::clamp(.5f * (left - right) / std::max(left + right - 2 * best, 1e-10f), -.5f, .5f);
            };
            alternative[i] = step_ * (bx + subpixel(cost(bx - 1, by), cost(bx + 1, by)));
            alternative[i + 1] = step_ * (by + subpixel(cost(bx, by - 1), cost(bx, by + 1)));
            ++recovered;
        }
        if (recovered * 100 >= 15 * cols * rows) flow.swap(alternative);
        else recovered = 0;

        const int count = cols * rows;
        std::vector<float> confidence(count);
        auto error = [&](int index, float dx, float dy, float* texture = nullptr) {
            const float x = (index % cols + .5f) * tile / step_ - .5f;
            const float y = (index / cols + .5f) * tile / step_ - .5f;
            const float spacing = std::max(1.f, float(tile) / step_);
            float cost = 0, lo = 1, hi = 0;
            for (int j = -1; j <= 1; ++j) for (int i = -1; i <= 1; ++i) {
                float px = x + i * spacing, py = y + j * spacing;
                float value = sample(reference_, px, py);
                lo = std::min(lo, value);
                hi = std::max(hi, value);
                const float residual = value - gain * sample(current, px + dx / step_, py + dy / step_);
                cost += residual * residual;
            }
            if (texture) *texture = (hi - lo) / std::max(.02f, hi + lo);
            return cost;
        };
        const float probe = std::max(2.f, step_ * .5f);
        for (int i = 0; i < count; ++i) {
            const float dx = flow[2*i], dy = flow[2*i+1];
            float texture;
            float best = error(i, dx, dy, &texture);
            if (texture < .015f) continue;
            float next = std::min({error(i, dx + probe, dy), error(i, dx - probe, dy),
                                   error(i, dx, dy + probe), error(i, dx, dy - probe)});
            if (next > best * 1.08f + 1e-8f) confidence[i] = next - best;
        }
        auto filled = flow;
        Result result{recovered};
        for (int i = 0; i < count; ++i) {
            if (confidence[i] > 0) continue;
            int x = i % cols, y = i / cols;
            float dx = 0, dy = 0, total = 0;
            int votes = 0;
            for (int yy = std::max(0,y-2); yy <= std::min(rows-1,y+2); ++yy)
                for (int xx = std::max(0,x-2); xx <= std::min(cols-1,x+2); ++xx) {
                    const int j = yy * cols + xx;
                    if (confidence[j] == 0) continue;
                    float weight = 1.f / (1 + std::abs(xx-x) + std::abs(yy-y));
                    dx += weight * flow[2*j];
                    dy += weight * flow[2*j+1];
                    total += weight;
                    ++votes;
                }
            if (votes < 3) { ++result.unresolved; continue; }
            dx /= total;
            dy /= total;
            if (error(i, dx, dy) <= error(i, flow[2*i], flow[2*i+1]) * 1.02f + 1e-8f) {
                filled[2*i] = dx;
                filled[2*i+1] = dy;
                ++result.propagated;
            } else {
                ++result.unresolved;
            }
        }
        // Phase recovery has an independent photometric gate. Avoid discarding an accepted
        // recovery merely because repetitive texture has a small local cost margin.
        result.fallback = result.recovered == 0 && result.unresolved * 100 >= 85 * count;
        if (!result.fallback) flow.swap(filled);
        return result;
    }
};
} // namespace rawlens::halide_probe
