// SPDX-License-Identifier: Apache-2.0
//
// CRAW Dense (codec 5, SPEC 3.10): per-tile least-squares prediction across the
// colour planes, Rice codes whose parameter follows the neighbouring residuals,
// four interleaved bit streams. Every step except the weight solve works on
// whole rows, and nothing depends on the bits already written.
#include "Dense.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define CRAW_DENSE_NEON 1
#endif

namespace craw::detail {
namespace {

constexpr int kStreams = 4;
constexpr uint32_t kBlock = 16;
constexpr int kLimit = 24;         // unary prefix that announces an escape
constexpr int kEscape = 16;        // raw bits after it
constexpr int kMagnitudeCap = 2047;
constexpr uint32_t kFitStep = 16;  // one row in 16 feeds the weight solve
constexpr int kMaxTaps = 9;
constexpr uint32_t kPrefetchRows = 8;

// Cell position (py * 2 + px) of the planes G1, G2, R, B; RGB cells carry
// G, unused, R, B.
constexpr int kLayout[5][4] = {{1, 2, 0, 3}, {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 2, 3, 0}, {1, 3, 0, 2}};

constexpr int tapCount(int plane) { return plane == 0 ? 5 : plane == 1 ? 9 : 7; }

// u16 tile plane with a replicated border of one sample.
struct Plane {
    std::vector<uint16_t> data;
    ptrdiff_t stride = 0;
    void resize(uint32_t w, uint32_t h) {
        stride = ptrdiff_t(w + 2 + 8 + 7) & ~ptrdiff_t{7};
        const size_t need = size_t(stride) * (h + 2) + 16;
        if (data.size() < need) data.resize(need);
    }
    uint16_t* row(ptrdiff_t y) { return data.data() + (y + 1) * stride + 1; }
    const uint16_t* row(ptrdiff_t y) const { return data.data() + (y + 1) * stride + 1; }
};

struct Workspace {
    Plane p[4], g, c[4];
    std::vector<uint16_t> u, magnitude, zero;
    std::vector<uint8_t> streams;
};

// The taps of one plane: value = p[x] - q[x], q being another tap source.
// Rows are fixed per (plane, y); every tap is a plain unaligned load pair.
struct Taps {
    const uint16_t* a[kMaxTaps];
    const uint16_t* b[kMaxTaps];
    int n;
};

Taps tapsFor(const Workspace& ws, int plane, int cfa, uint32_t y) {
    const Plane& p = ws.p[plane];
    const uint16_t *cur = p.row(y), *up = p.row(ptrdiff_t(y) - 1), *up2 = p.row(ptrdiff_t(y) - 2 < 0 ? 0 : ptrdiff_t(y) - 2);
    Taps t{};
    auto add = [&](const uint16_t* a, const uint16_t* b) { t.a[t.n] = a; t.b[t.n++] = b; };
    add(cur - 1, up);
    add(up - 1, up);
    add(up + 1, up);
    add(up2, up);
    add(cur - 2, up);
    if (plane == 1) {  // the four G1 samples diagonal to this G2
        const ptrdiff_t dx = (kLayout[cfa][0] & 1) ? -1 : 0;
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) add(ws.p[0].row(ptrdiff_t(y) + j) + dx + i, up);
    } else if (plane >= 2) {  // change of the surrounding green from above and from the left
        const uint16_t* g = ws.g.row(y);
        add(g, ws.g.row(ptrdiff_t(y) - 1));
        add(g, g - 1);
    }
    return t;
}

void padPlane(Plane& p, uint32_t w, uint32_t h) {
    for (uint32_t y = 0; y < h; ++y) {
        uint16_t* r = p.row(y);
        r[-1] = r[0];
        r[w] = r[w - 1];
    }
    std::memcpy(p.row(-1) - 1, p.row(0) - 1, (w + 2) * 2);
    std::memcpy(p.row(h) - 1, p.row(ptrdiff_t(h) - 1) - 1, (w + 2) * 2);
}

void extract(const DenseTile& t, Workspace& ws, uint16_t& maxSample) {
    uint16_t mx = maxSample;
    uint16_t* dst[4];  // by cell position
    for (uint32_t y = 0; y < t.th; ++y) {
        for (int i = 0; i < 4; ++i) dst[kLayout[t.cfa][i]] = ws.p[i].row(y);
        for (int py = 0; py < 2; ++py) {
            const uint16_t* src = t.raw + (2 * size_t(t.ty + y) + py) * t.stride + 2 * size_t{t.tx};
            uint16_t *d0 = dst[2 * py], *d1 = dst[2 * py + 1];
            uint32_t x = 0;
#if defined(__GNUC__) || defined(__clang__)
            // A tile row is a short run followed by a jump of a whole frame row,
            // which hardware prefetchers miss: fetch a few rows ahead.
            if (2 * (t.th - y) > kPrefetchRows + 2)
                for (uint32_t i = 0; i < 2 * t.tw; i += 32) __builtin_prefetch(src + kPrefetchRows * t.stride + i);
#endif
#ifdef CRAW_DENSE_NEON
            uint16x8_t vmx = vdupq_n_u16(mx);
            for (; x + 8 <= t.tw; x += 8) {
                const uint16x8x2_t v = vld2q_u16(src + 2 * x);
                vmx = vmaxq_u16(vmx, vmaxq_u16(v.val[0], v.val[1]));
                vst1q_u16(d0 + x, v.val[0]);
                vst1q_u16(d1 + x, v.val[1]);
            }
            mx = vmaxvq_u16(vmx);
#endif
            for (; x < t.tw; ++x) {
                d0[x] = src[2 * x];
                d1[x] = src[2 * x + 1];
                mx = std::max({mx, d0[x], d1[x]});
            }
        }
    }
    maxSample = mx;
    for (int i = 0; i < 4; ++i) padPlane(ws.p[i], t.tw, t.th);
}

// Half the sum of the four greens around each sample of `plane` (RGB: 2 G).
void surroundGreen(const DenseTile& t, Workspace& ws, int plane) {
    const int pos = kLayout[t.cfa][plane], row = pos >> 1, col = pos & 1;
    for (uint32_t y = 0; y < t.th; ++y) {
        const uint16_t* s[4];
        if (t.cfa == 4) {
            s[0] = s[1] = s[2] = s[3] = ws.p[0].row(y);
        } else {
            for (int g = 0, n = 0; g < 2; ++g) {
                const int gp = kLayout[t.cfa][g], gr = gp >> 1, gc = gp & 1;
                s[n++] = ws.p[g].row(y);
                s[n++] = gr == row ? ws.p[g].row(y) + (gc > col ? -1 : 1) : ws.p[g].row(ptrdiff_t(y) + (gr < row ? 1 : -1));
            }
        }
        uint16_t* d = ws.g.row(y);
        uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
        if (t.bitDepth <= 14)
            for (; x < t.tw; x += 8)  // rows have slack for the last store
                vst1q_u16(d + x, vrshrq_n_u16(vaddq_u16(vaddq_u16(vld1q_u16(s[0] + x), vld1q_u16(s[1] + x)),
                                                        vaddq_u16(vld1q_u16(s[2] + x), vld1q_u16(s[3] + x))), 1));
#endif
        // 16-bit samples keep the low 16 bits; differences are taken modulo 2^16.
        for (; x < t.tw; ++x) d[x] = uint16_t((uint32_t{s[0][x]} + s[1][x] + s[2][x] + s[3][x] + 1) >> 1);
    }
}

// A tap difference. Sums of greens at 15/16 bits exceed u16, so the format
// defines every difference modulo 2^16 as a signed 16-bit value.
inline int32_t diff(uint16_t a, uint16_t b) { return int16_t(uint16_t(a - b)); }

// Normal equations over one row in kFitStep, solved in plain IEEE double
// arithmetic: the reference encoder reproduces the same weights.
void fitWeights(const DenseTile& t, const Workspace& ws, int plane, int8_t* w) {
    const int n = tapCount(plane);
    std::fill(w, w + n, int8_t{0});
    w[0] = w[1] = w[2] = 16;  // average of left, up, up-left, up-right
    const uint32_t width = (t.tw - 1) & ~7u;
    if (!width || t.th < 2) return;
    int64_t m[kMaxTaps + 1][kMaxTaps + 1] = {};
    for (uint32_t y = std::min(kFitStep / 2, t.th - 1); y < t.th; y += kFitStep) {
        const Taps tp = tapsFor(ws, plane, t.cfa, y);
        const uint16_t *cur = ws.p[plane].row(y), *up = ws.p[plane].row(ptrdiff_t(y) - 1);
#ifdef CRAW_DENSE_NEON
        // At 10 bits a row of products fits 32-bit lanes (2^11 * 2^11 * 2 * width / 8).
        if (t.bitDepth <= 10 && width <= 512) {
            int32x4_t acc[(kMaxTaps + 1) * (kMaxTaps + 2) / 2];
            for (auto& a : acc) a = vdupq_n_s32(0);
            for (uint32_t x = 1; x <= width; x += 8) {
                int16x8_t f[kMaxTaps + 1];
                for (int i = 0; i < n; ++i) f[i] = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(tp.a[i] + x), vld1q_u16(tp.b[i] + x)));
                f[n] = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(cur + x), vld1q_u16(up + x)));
                int32x4_t* a = acc;
                for (int i = 0; i <= n; ++i)
                    for (int j = 0; j <= i; ++j, ++a)
                        *a = vmlal_high_s16(vmlal_s16(*a, vget_low_s16(f[i]), vget_low_s16(f[j])), f[i], f[j]);
            }
            const int32x4_t* a = acc;
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= i; ++j) m[i][j] += vaddlvq_s32(*a++);
            continue;
        }
        for (uint32_t x = 1; x <= width; x += 8) {
            int16x8_t f[kMaxTaps + 1];
            for (int i = 0; i < n; ++i) f[i] = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(tp.a[i] + x), vld1q_u16(tp.b[i] + x)));
            f[n] = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(cur + x), vld1q_u16(up + x)));
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= i; ++j)
                    m[i][j] += vaddvq_s64(vpadalq_s32(vpaddlq_s32(vmull_s16(vget_low_s16(f[i]), vget_low_s16(f[j]))), vmull_high_s16(f[i], f[j])));
        }
        continue;
#endif
        for (uint32_t x = 1; x <= width; ++x) {
            int32_t f[kMaxTaps + 1];
            for (int i = 0; i < n; ++i) f[i] = diff(tp.a[i][x], tp.b[i][x]);
            f[n] = diff(cur[x], up[x]);
            for (int i = 0; i <= n; ++i)
                for (int j = 0; j <= i; ++j) m[i][j] += int64_t{f[i]} * f[j];
        }
    }
    double a[kMaxTaps][kMaxTaps], b[kMaxTaps], s[kMaxTaps];
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) a[i][j] = a[j][i] = double(m[i][j]);
        a[i][i] += 16.0;
        b[i] = double(m[n][i]);
    }
    for (int i = 0; i < n; ++i) {
        if (!(a[i][i] >= 1.0)) return;
        for (int j = i + 1; j < n; ++j) {
            const double f = a[j][i] / a[i][i];
            for (int k = i; k < n; ++k) { const double d = f * a[i][k]; a[j][k] -= d; }
            const double d = f * b[i];
            b[j] -= d;
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double v = b[i];
        for (int k = i + 1; k < n; ++k) { const double d = a[i][k] * s[k]; v -= d; }
        s[i] = v / a[i][i];
    }
    for (int i = 0; i < n; ++i) w[i] = int8_t(std::clamp(std::floor(s[i] * 64.0 + 0.5), -128.0, 127.0));
}

inline uint16_t zigzagMod(uint16_t value, uint16_t pred, int shift) {
    const int32_t e = int16_t(uint16_t(uint16_t(value - pred) << shift)) >> shift;
    return uint16_t((e << 1) ^ (e >> 31));
}

inline uint16_t magnitude(uint16_t u) { return uint16_t(std::min((u + 1) >> 1, kMagnitudeCap)); }

// Zigzag residuals u of one plane row, modulo 2^bitDepth, and their magnitudes
// m = min((u + 1) >> 1, cap).
void residualRow(const DenseTile& t, const Workspace& ws, int plane, uint32_t y, const int8_t* w, uint16_t* u, uint16_t* m) {
    const int shift = 16 - t.bitDepth;
    const uint16_t *cur = ws.p[plane].row(y), *up = ws.p[plane].row(ptrdiff_t(y) - 1);
    if (y == 0) {
        u[0] = zigzagMod(cur[0], uint16_t(1u << (t.bitDepth - 1)), shift);
        for (uint32_t x = 1; x < t.tw; ++x) u[x] = zigzagMod(cur[x], cur[x - 1], shift);
        for (uint32_t x = 0; x < t.tw; ++x) m[x] = magnitude(u[x]);
        return;
    }
    u[0] = zigzagMod(cur[0], up[0], shift);
    m[0] = magnitude(u[0]);
    const Taps tp = tapsFor(ws, plane, t.cfa, y);
    uint32_t x = 1;
#ifdef CRAW_DENSE_NEON
    int16_t w16[16] = {};
    for (int i = 0; i < tp.n; ++i) w16[i] = w[i];
    const int16x8_t wv = vld1q_s16(w16);
    const int16x4_t w8 = vdup_n_s16(w16[8]);
    const int16x8_t left = vdupq_n_s16(int16_t(shift)), right = vdupq_n_s16(int16_t(-shift));
    for (; x < t.tw; x += 8) {  // u, planes and taps have slack past the row
        const uint16x8_t U = vld1q_u16(up + x);
        auto d = [&](int i) { return vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(tp.a[i] + x), U)); };  // all but green gradients
        auto grad = [&](int i) { return vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(tp.a[i] + x), vld1q_u16(tp.b[i] + x))); };
        int16x8_t f = d(0);
        int32x4_t lo = vmull_laneq_s16(vget_low_s16(f), wv, 0), hi = vmull_high_laneq_s16(f, wv, 0);
#define CRAW_TAP(i, d) f = d(i); lo = vmlal_laneq_s16(lo, vget_low_s16(f), wv, i); hi = vmlal_high_laneq_s16(hi, f, wv, i);
        CRAW_TAP(1, d) CRAW_TAP(2, d) CRAW_TAP(3, d) CRAW_TAP(4, d)
        if (plane >= 2) { CRAW_TAP(5, grad) CRAW_TAP(6, grad) }
        if (plane == 1) {
            CRAW_TAP(5, d) CRAW_TAP(6, d) CRAW_TAP(7, d)
            f = d(8);
            lo = vmlal_s16(lo, vget_low_s16(f), w8);
            hi = vmlal_high_s16(hi, f, vcombine_s16(w8, w8));
        }
#undef CRAW_TAP
        const int16x8_t step = vrshrn_high_n_s32(vrshrn_n_s32(lo, 6), hi, 6);
        const uint16x8_t pred = vaddq_u16(U, vreinterpretq_u16_s16(step));
        const int16x8_t e = vshlq_s16(vshlq_s16(vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(cur + x), pred)), left), right);
        vst1q_u16(u + x, vreinterpretq_u16_s16(veorq_s16(vshlq_n_s16(e, 1), vshrq_n_s16(e, 15))));
        vst1q_u16(m + x, vminq_u16(vreinterpretq_u16_s16(vabsq_s16(e)), vdupq_n_u16(kMagnitudeCap)));
    }
#else
    for (; x < t.tw; ++x) {
        int32_t s = 32;
        for (int i = 0; i < tp.n; ++i) s += w[i] * diff(tp.a[i][x], tp.b[i][x]);
        u[x] = zigzagMod(cur[x], uint16_t(up[x] + (s >> 6)), shift);
        m[x] = magnitude(u[x]);
    }
#endif
}

// Activity: 1-2-1 sum of the residual magnitudes of a row.
void activityRow(uint16_t* m, uint32_t tw, uint16_t* c) {
    m[-1] = m[0];
    m[tw] = m[tw - 1];
    uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
    for (; x < tw; x += 8)
        vst1q_u16(c + x, vaddq_u16(vshlq_n_u16(vld1q_u16(m + x), 1), vaddq_u16(vld1q_u16(m + x - 1), vld1q_u16(m + x + 1))));
#else
    for (; x < tw; ++x) c[x] = uint16_t(2 * m[x] + m[static_cast<ptrdiff_t>(x) - 1] + m[x + 1]);
#endif
}

// The three activity rows whose blend 2*a + b + c gives twice the context sum.
struct Context { const uint16_t *a, *b, *c; };

Context contextFor(const Workspace& ws, int plane, int cfa, uint32_t y, uint32_t th) {
    const uint16_t* own = y ? ws.c[plane].row(ptrdiff_t(y) - 1) : nullptr;
    if (plane == 0) {
        if (!y) return {nullptr, nullptr, nullptr};
        const uint16_t* o = y > 1 ? ws.c[0].row(ptrdiff_t(y) - 2) : own;
        return {own, o, o};
    }
    const uint16_t *b, *c;
    if (plane == 1) {
        b = ws.c[0].row(y);
        c = y + 1 < th ? ws.c[0].row(ptrdiff_t(y) + 1) : b;
    } else {
        c = ws.c[cfa == 4 ? 0 : 1].row(y);
        b = plane == 3 ? ws.c[2].row(y) : c;
    }
    if (own) return {own, b, c};
    return {nullptr, b, c};
}

// LSB-first writer; `acc` keeps fewer than 8 pending bits between calls.
struct Writer {
    uint8_t* p;
    uint64_t acc = 0;
    uint32_t n = 0;
    inline void put(uint64_t v, uint32_t len) {  // len <= 56
        acc |= v << n;
        if constexpr (std::endian::native == std::endian::little) std::memcpy(p, &acc, 8);
        else for (int i = 0; i < 8; ++i) p[i] = uint8_t(acc >> (8 * i));
        n += len;
        p += n >> 3;
        acc >>= n & ~7u;
        n &= 7;
    }
    uint8_t* finish() {
        if (n) *p++ = uint8_t(acc);
        return p;
    }
};

inline void putOne(Writer& w, uint32_t u, int k) {
    const uint32_t q = u >> k;
    if (q < uint32_t{kLimit}) w.put(((uint64_t{u & ((1u << k) - 1)} << 1) | 1) << q, q + 1 + k);
    else w.put(((uint64_t{u} << 1) | 1) << kLimit, kLimit + 1 + kEscape);
}

inline int riceK(uint32_t s) { return std::min(int(std::bit_width(((3 * s + 12) >> 4) | 1)) - 1, 11); }

void codeRow(Writer* w, const uint16_t* u, uint32_t tw, const Context& cx, uint32_t init) {
    for (uint32_t x0 = 0; x0 < tw; x0 += kBlock) {
        Writer& out = w[(x0 / kBlock) % kStreams];
        const uint32_t n = std::min(kBlock, tw - x0);
        uint32_t i = 0;
#ifdef CRAW_DENSE_NEON
        if (n == kBlock && cx.b) {
            uint16x8_t code[2], len[2];
            const uint16x8_t one = vdupq_n_u16(1), fifteen = vdupq_n_u16(15), twelve = vdupq_n_u16(12);
            for (int h = 0; h < 2; ++h) {
                const uint32_t x = x0 + 8 * h;
                // rhadd(b, c) = (b + c + 1) >> 1 without overflow
                const uint16x8_t o = vrhaddq_u16(vld1q_u16(cx.b + x), vld1q_u16(cx.c + x));
                const uint16x8_t s = vaddq_u16(cx.a ? vld1q_u16(cx.a + x) : o, o);
                const uint16x8_t v = vshrq_n_u16(vmlaq_n_u16(twelve, s, 3), 4);
                const int16x8_t k = vreinterpretq_s16_u16(vsubq_u16(fifteen, vclzq_u16(vorrq_u16(v, one))));
                const uint16x8_t r = vld1q_u16(u + x);
                const uint16x8_t q = vshlq_u16(r, vnegq_s16(k));
                const uint16x8_t low = vsubq_u16(r, vshlq_u16(q, k));
                len[h] = vaddq_u16(vaddq_u16(q, one), vreinterpretq_u16_s16(k));
                code[h] = vshlq_u16(vorrq_u16(vshlq_n_u16(low, 1), one), vreinterpretq_s16_u16(q));
            }
            if (vmaxvq_u16(vmaxq_u16(len[0], len[1])) <= 16) [[likely]] {  // codes fit their lanes
                for (int h = 0; h < 2; ++h) {
                    const uint32x4_t c = vreinterpretq_u32_u16(code[h]), l = vreinterpretq_u32_u16(len[h]);
                    // Register shifts read the low byte of a lane only: no need to mask the lengths.
                    const uint32x4_t low16 = vdupq_n_u32(0xFFFF);
                    const uint32x4_t c2 = vorrq_u32(vandq_u32(c, low16), vshlq_u32(vshrq_n_u32(c, 16), vreinterpretq_s32_u32(l)));
                    const uint32x4_t l2 = vpaddlq_u16(len[h]);
                    const uint64x2_t c2q = vreinterpretq_u64_u32(c2), low32 = vdupq_n_u64(0xFFFFFFFF);
                    const uint64x2_t c4 = vorrq_u64(vandq_u64(c2q, low32), vshlq_u64(vshrq_n_u64(c2q, 32), vreinterpretq_s64_u32(l2)));
                    const uint64x2_t l4 = vpaddlq_u32(l2);
                    const uint32_t n0 = uint32_t(vgetq_lane_u64(l4, 0)), n1 = uint32_t(vgetq_lane_u64(l4, 1));
                    if (n0 + n1 <= 56) [[likely]] {  // typical: eight codes in one put
                        out.put(vgetq_lane_u64(c4, 0) | vgetq_lane_u64(c4, 1) << n0, n0 + n1);
                    } else if (std::max(n0, n1) <= 56) {
                        out.put(vgetq_lane_u64(c4, 0), n0);
                        out.put(vgetq_lane_u64(c4, 1), n1);
                    } else {
                        out.put(vgetq_lane_u32(c2, 0), vgetq_lane_u32(l2, 0));
                        out.put(vgetq_lane_u32(c2, 1), vgetq_lane_u32(l2, 1));
                        out.put(vgetq_lane_u32(c2, 2), vgetq_lane_u32(l2, 2));
                        out.put(vgetq_lane_u32(c2, 3), vgetq_lane_u32(l2, 3));
                    }
                }
                continue;
            }
        }
#endif
        for (; i < n; ++i) {
            const uint32_t x = x0 + i;
            uint32_t s = init;
            if (cx.b) {
                const uint32_t o = (uint32_t{cx.b[x]} + cx.c[x] + 1) >> 1;
                s = o + (cx.a ? cx.a[x] : o);
            }
            putOne(out, u[x], riceK(s));
        }
    }
}

}  // namespace

size_t denseBound(uint32_t tw, uint32_t th) {
    const size_t samples = size_t{4} * tw * th;
    return 64 + samples * (kLimit + 1 + kEscape) / 8 + kStreams * 16;
}

size_t denseEncodeTile(const DenseTile& t, uint8_t* out, uint16_t& maxSample) {
    thread_local Workspace ws;
    for (auto& p : ws.p) p.resize(t.tw, t.th);
    for (auto& c : ws.c) c.resize(t.tw, t.th);
    ws.g.resize(t.tw, t.th);
    if (ws.u.size() < t.tw + 32) ws.u.resize(t.tw + 32);
    if (ws.magnitude.size() < t.tw + 32) ws.magnitude.resize(t.tw + 32);

    extract(t, ws, maxSample);
    if (maxSample >> t.bitDepth) return 0;  // the caller rejects the frame
    const bool rgb = t.cfa == 4;
    if (rgb)  // an unused cell that is not zero has no coded form
        for (uint32_t y = 0; y < t.th; ++y)
            for (uint32_t x = 0; x < t.tw; ++x)
                if (ws.p[1].row(y)[x]) return 0;

    // Stream s holds the blocks whose index within the row is s (mod 4).
    size_t cap[kStreams] = {};
    for (uint32_t x = 0, b = 0; x < t.tw; x += kBlock, ++b) cap[b % kStreams] += std::min(kBlock, t.tw - x);
    size_t total = 0;
    for (size_t& c : cap) { c = (c * 4 * t.th * (kLimit + 1 + kEscape) + 7) / 8 + 16; total += c; }
    if (ws.streams.size() < total) ws.streams.resize(total);
    Writer w[kStreams] = {{ws.streams.data()}, {ws.streams.data() + cap[0]},
                          {ws.streams.data() + cap[0] + cap[1]}, {ws.streams.data() + cap[0] + cap[1] + cap[2]}};
    const uint8_t* begin[kStreams];
    for (int s = 0; s < kStreams; ++s) begin[s] = w[s].p;

    uint8_t* o = out;
    *o++ = 0;
    for (int i = 0; i < 4; ++i) {
        if (rgb && i == 1) continue;
        if (i >= 2) surroundGreen(t, ws, i);
        int8_t weights[kMaxTaps];
        fitWeights(t, ws, i, weights);
        std::memcpy(o, weights, tapCount(i));
        o += tapCount(i);
        for (uint32_t y = 0; y < t.th; ++y) {
            uint16_t* u = ws.u.data();
            uint16_t* m = ws.magnitude.data() + 8;
            residualRow(t, ws, i, y, weights, u, m);
            activityRow(m, t.tw, ws.c[i].row(y));
            // Contexts never look at the row being coded, only at finished rows.
            codeRow(w, u, t.tw, contextFor(ws, i, t.cfa, y, t.th), t.riceInit);
        }
    }
    size_t len[kStreams];
    for (int s = 0; s < kStreams; ++s) len[s] = size_t(w[s].finish() - begin[s]);
    for (int s = 0; s + 1 < kStreams; ++s)
        for (int b = 0; b < 4; ++b) *o++ = uint8_t(len[s] >> (8 * b));
    for (int s = 0; s < kStreams; ++s) {
        std::memcpy(o, begin[s], len[s]);
        o += len[s];
    }
    return size_t(o - out);
}

}  // namespace craw::detail
