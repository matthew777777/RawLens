// SPDX-License-Identifier: Apache-2.0
// N6 pure mode (IPOL Alg.3): ideal low-pass by FFT. Any image size: radix-2 for powers of two, Bluestein otherwise. Double
// precision on the CPU (paper mode is the reference mode; the GPU path uses the FIR grey, D27).
#pragma once
#include "nodes.hpp"

#include <complex>

namespace mfsrv2::cpu {

using cd = std::complex<double>;

inline void fft2pow(std::vector<cd>& a, bool inv) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t b = n >> 1;
        for (; j & b; b >>= 1) j ^= b;
        j ^= b;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double t = (inv ? 2 : -2) * M_PI / (double)len;
        for (size_t i = 0; i < n; i += len)
            for (size_t k = 0; k < len / 2; ++k) {
                cd w = std::polar(1.0, t * (double)k), u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v, a[i + k + len / 2] = u - v;
            }
    }
}

class Dft {  // one length, forward or inverse (inverse not scaled)
public:
    Dft(size_t n, bool inv) : n_(n), inv_(inv) {
        if (!(n & (n - 1))) return;
        m_ = 1;
        while (m_ < 2 * n - 1) m_ <<= 1;
        chirp_.resize(n);
        for (size_t k = 0; k < n; ++k) chirp_[k] = std::polar(1.0, (inv ? 1 : -1) * M_PI * (double)((k * k) % (2 * n)) / (double)n);
        b_.assign(m_, 0);
        for (size_t k = 0; k < n; ++k) b_[k] = std::conj(chirp_[k]), b_[k ? m_ - k : 0] = std::conj(chirp_[k]);
        fft2pow(b_, false);
    }
    void operator()(std::vector<cd>& x) const {
        if (!m_) return fft2pow(x, inv_);
        std::vector<cd> a(m_, 0);
        for (size_t k = 0; k < n_; ++k) a[k] = x[k] * chirp_[k];
        fft2pow(a, false);
        for (size_t k = 0; k < m_; ++k) a[k] *= b_[k];
        fft2pow(a, true);
        for (size_t k = 0; k < n_; ++k) x[k] = a[k] * chirp_[k] / (double)m_;
    }

private:
    size_t n_, m_ = 0;
    bool inv_;
    std::vector<cd> chirp_, b_;
};

// Keeps frequencies f with -1/4 <= f < 1/4 cycles/pixel on both axes, as grey.fft_lowpass (fftshift index ranges)
template <class R>
Img<R> fftLowpass(const Img<R>& J) {
    const int H = J.h, W = J.w;
    auto keep = [](int k, int n) {           // fftshift moves unshifted index k to (k + n/2) mod n; numpy zeroes [:n//4] and [3n//4:]
        int s = (k + n / 2) % n;
        return s >= n / 4 && s < 3 * n / 4;
    };
    std::vector<cd> F((size_t)H * W);
    for (size_t i = 0; i < F.size(); ++i) F[i] = (double)J.v[i];
    auto axis = [&](int n, int count, size_t stride, size_t step, bool inv) {
        Dft d((size_t)n, inv);
        rows(count, [&](int r) {
            std::vector<cd> x((size_t)n);
            for (int k = 0; k < n; ++k) x[(size_t)k] = F[(size_t)r * step + (size_t)k * stride];
            d(x);
            for (int k = 0; k < n; ++k) F[(size_t)r * step + (size_t)k * stride] = inv ? x[(size_t)k] : (keep(k, n) ? x[(size_t)k] : cd(0));
        });
    };
    axis(W, H, 1, (size_t)W, false), axis(H, W, (size_t)W, 1, false);
    axis(W, H, 1, (size_t)W, true), axis(H, W, (size_t)W, 1, true);
    Img<R> o(H, W);
    for (size_t i = 0; i < F.size(); ++i) o.v[i] = (R)(F[i].real() / ((double)H * W));
    return o;
}

}  // namespace mfsrv2::cpu
