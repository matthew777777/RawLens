// SPDX-License-Identifier: Apache-2.0
// A finished image between the stages, kept as half floats: at 2x a 12.5 MP burst gives 600 MB as FP32 and half of it here. Relative step 2^-11,
// far below the noise. The stages read and write strips of it straight from / to their FP32 GPU buffers.
#pragma once
#include "../framework/compute.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace mfsrv2 {

inline void toHalf(uint16_t* d, const float* s, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4) vst1_u16(d + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(s + i))));
#endif
    for (; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, s + i, 4);
        const uint32_t sign = (u >> 16) & 0x8000u;
        const float a = std::fabs(s[i]);
        if (!(a < 65520.0f)) { d[i] = (uint16_t)(sign | (std::isnan(s[i]) ? 0x7e00u : 0x7c00u)); continue; }
        int e = 0;
        const float m = std::frexp(a, &e);                        // a = m 2^e, m in [.5, 1)
        if (e < -13) { d[i] = (uint16_t)(sign | (uint32_t)std::nearbyint(std::ldexp(a, 24))); continue; }
        d[i] = (uint16_t)(sign | (((uint32_t)(e + 14) << 10) + ((uint32_t)std::nearbyint(std::ldexp(m, 11)) - 1024u)));
    }
}
inline void toFloat(float* d, const uint16_t* s, size_t n) {
    size_t i = 0;
#if defined(__ARM_NEON)
    for (; i + 4 <= n; i += 4) vst1q_f32(d + i, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(s + i))));
#endif
    for (; i < n; ++i) {
        const int e = (s[i] >> 10) & 31, m = s[i] & 1023;
        const float a = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp(1.0f + (float)m / 1024.0f, e - 15) : std::ldexp((float)m, -24);
        d[i] = s[i] >> 15 ? -a : a;
    }
}

struct Pixels {
    std::vector<uint16_t> v;
    size_t size() const { return v.size(); }
    void set(size_t at, const float* p, size_t n) { toHalf(&v[at], p, n); }
    std::vector<float> floats() const { std::vector<float> f(v.size()); toFloat(f.data(), v.data(), f.size()); return f; }
    void assign(const std::vector<float>& f) { v.resize(f.size()), toHalf(v.data(), f.data(), f.size()); }
    // n values from `at` to float number `to` of a GPU buffer, and back
    void put(Buffer& b, size_t at, size_t n, size_t to = 0) const { put(b, &v[at], n, to); }
    static void put(Buffer& b, const uint16_t* s, size_t n, size_t to) {
        if (float* m = static_cast<float*>(b.mapped())) { toFloat(m + to, s, n), b.wrote(to * 4, n * 4); return; }
        std::vector<float> t(n);
        toFloat(t.data(), s, n), b.upload(t.data(), n * 4, to * 4);
    }
    void get(Buffer& b, size_t at, size_t n, size_t from = 0) {
        if (const float* m = static_cast<const float*>(b.mapped())) { b.willRead(from * 4, n * 4), toHalf(&v[at], m + from, n); return; }
        std::vector<float> t(n);
        b.download(t.data(), n * 4, from * 4), toHalf(&v[at], t.data(), n);
    }
};

}  // namespace mfsrv2
