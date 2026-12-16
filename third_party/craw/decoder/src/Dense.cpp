// SPDX-License-Identifier: Apache-2.0
//
// CRAW Dense (codec 5, SPEC 3.10) tile decoder. Two passes per colour plane:
// the residuals first (the Rice parameters of a row depend only on residuals
// already decoded, and the four bit streams run side by side), then prediction
// (all taps except the two left neighbours are summed a row at a time).
#include "Dense.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <vector>

#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#define CRAW_DENSE_NEON 1
#endif

#if defined(_MSC_VER)
#define CRAW_ALWAYS_INLINE __forceinline
#define CRAW_NOINLINE __declspec(noinline)
#else
#define CRAW_ALWAYS_INLINE inline __attribute__((always_inline))
#define CRAW_NOINLINE __attribute__((noinline))
#endif

namespace craw::detail {
namespace {

constexpr uint32_t kBlock = 16;
constexpr int kStreams = 4;
constexpr int kLimit = 24;  // zeros announcing a 16-bit escape
constexpr int kCell[5][4] = {{1, 2, 0, 3}, {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 2, 3, 0}, {1, 3, 0, 2}};
constexpr int kTaps[4] = {5, 9, 7, 7};

// Sample grid with one replicated sample around it and slack for vector ops.
struct Grid {
    std::vector<uint16_t> v;
    size_t pitch = 0;
    void shape(uint32_t w, uint32_t h) {
        pitch = (size_t{w} + 24) & ~size_t{7};
        const size_t need = pitch * (size_t{h} + 2) + 24;
        if (v.size() < need) v.resize(need);
    }
    uint16_t* at(ptrdiff_t y) { return v.data() + ptrdiff_t(pitch) * (y + 1) + 1; }
};

struct Scratch {
    Grid sample[4], green[2], activity[4];
    std::vector<uint16_t> residual[4], magnitude, idle;
    std::vector<int32_t> base[4];
    std::vector<uint8_t> k;
};

// The four LSB-first streams of a tile are bit positions in one buffer, so the
// hot loop carries few registers. Looking past a stream's end is harmless (the
// buffer end is checked here); the final positions are verified once per tile.
struct Bits {
    const uint8_t* base;
    size_t bytes;

    CRAW_ALWAYS_INLINE uint64_t window(uint64_t pos) const {  // at least 57 valid bits
        const size_t at = size_t(pos >> 3);
        uint64_t w;
        if (std::endian::native == std::endian::little && at + 8 <= bytes) [[likely]] std::memcpy(&w, base + at, 8);
        else w = tail(at);
        return w >> (pos & 7);
    }
    CRAW_NOINLINE uint64_t tail(size_t at) const {  // the last bytes, or a big-endian host
        uint64_t w = 0;
        for (size_t i = at; i < bytes && i < at + 8; ++i) w |= uint64_t{base[i]} << (8 * (i - at));
        return w;
    }
};

inline uint32_t next(const Bits& b, uint64_t& pos, int k) {
    const uint64_t w = b.window(pos);
    const int q = std::countr_zero(w | (uint64_t{1} << kLimit));
    if (q < kLimit) [[likely]] {
        pos += uint32_t(q + 1 + k);
        return uint32_t(q) << k | (uint32_t(w >> (q + 1)) & ((1u << k) - 1));
    }
    pos += kLimit + 1 + 16;
    return uint32_t(w >> (kLimit + 1)) & 0xFFFF;
}

// Takes and returns the position by value, so that the caller's stays in a register.
CRAW_NOINLINE uint64_t next4Slow(const Bits& b, uint64_t pos, const uint8_t* k, uint16_t* u) {
    for (int i = 0; i < 4; ++i) u[i] = uint16_t(next(b, pos, k[i]));
    return pos;
}

// Four codes from one window; codes that do not fit are read one by one.
// Inlined: readRow keeps the four stream positions in registers.
CRAW_ALWAYS_INLINE void next4(const Bits& b, uint64_t& pos, const uint8_t* k, uint16_t* u) {
    uint64_t w = b.window(pos);
    uint32_t used = 0;
    for (int i = 0; i < 4; ++i) {
        // An exhausted window scans as 64 zeros, which `used` gives away.
        const uint32_t q = uint32_t(std::countr_zero(w)), n = uint32_t{k[i]} + 1;
        w >>= q & 63;
        u[i] = uint16_t(((uint64_t{q} << n) | (w & ~(~uint64_t{0} << n))) >> 1);
        w >>= n;
        used += q + n;
    }
    // An escape takes 24 + 1 bits, the three other codes at least one each.
    // k <= 11, so a prefix of 24 still shows in u >> k.
    if (used < 28 || (used <= 57 && !((u[0] >> k[0] >= kLimit) | (u[1] >> k[1] >= kLimit) |
                                      (u[2] >> k[2] >= kLimit) | (u[3] >> k[3] >= kLimit)))) [[likely]] {
        pos += used;
        return;
    }
    pos = next4Slow(b, pos, k, u);
}

inline int riceK(uint32_t s) { return std::min(int(std::bit_width(((3 * s + 12) >> 4) | 1)) - 1, 11); }

// Rice parameters of a row: s = a + avg(b, c); a absent on the first row.
void parameters(const uint16_t* a, const uint16_t* b, const uint16_t* c, uint32_t init, uint32_t w, uint8_t* k) {
    if (!b) {
        std::memset(k, riceK(init), w);
        return;
    }
    uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
    const uint16x8_t one = vdupq_n_u16(1), twelve = vdupq_n_u16(12), fifteen = vdupq_n_u16(15);
    for (; x < w; x += 8) {  // rows and k have slack
        const uint16x8_t o = vrhaddq_u16(vld1q_u16(b + x), vld1q_u16(c + x));
        const uint16x8_t s = vaddq_u16(a ? vld1q_u16(a + x) : o, o);
        const uint16x8_t v = vorrq_u16(vshrq_n_u16(vmlaq_n_u16(twelve, s, 3), 4), one);
        vst1_u8(k + x, vmovn_u16(vsubq_u16(fifteen, vclzq_u16(v))));
    }
#endif
    for (; x < w; ++x) {
        const uint32_t o = (uint32_t{b[x]} + c[x] + 1) >> 1;
        k[x] = uint8_t(riceK(o + (a ? a[x] : o)));
    }
}

void activity(const uint16_t* u, uint32_t w, uint16_t* m, uint16_t* out) {
    uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
    for (; x < w; x += 8) vst1q_u16(m + x, vminq_u16(vrshrq_n_u16(vld1q_u16(u + x), 1), vdupq_n_u16(2047)));
#endif
    for (; x < w; ++x) m[x] = uint16_t(std::min((uint32_t{u[x]} + 1) >> 1, 2047u));
    m[-1] = m[0];
    m[w] = m[w - 1];
    x = 0;
#ifdef CRAW_DENSE_NEON
    for (; x < w; x += 8)
        vst1q_u16(out + x, vaddq_u16(vshlq_n_u16(vld1q_u16(m + x), 1), vaddq_u16(vld1q_u16(m + x - 1), vld1q_u16(m + x + 1))));
#endif
    for (; x < w; ++x) out[x] = uint16_t(2 * m[x] + m[static_cast<ptrdiff_t>(x) - 1] + m[x + 1]);
}

void readRow(const Bits& b, uint64_t* pos, const uint8_t* k, uint32_t w, uint16_t* u) {
    uint32_t x = 0;
    uint64_t p0 = pos[0], p1 = pos[1], p2 = pos[2], p3 = pos[3];
    for (; x + kStreams * kBlock <= w; x += kStreams * kBlock)
        for (uint32_t i = x; i < x + kBlock; i += 4) {
            next4(b, p0, k + i, u + i);
            next4(b, p1, k + i + 16, u + i + 16);
            next4(b, p2, k + i + 32, u + i + 32);
            next4(b, p3, k + i + 48, u + i + 48);
        }
    pos[0] = p0; pos[1] = p1; pos[2] = p2; pos[3] = p3;
    for (; x < w; ++x) u[x] = uint16_t(next(b, pos[(x / kBlock) % kStreams], k[x]));
}

inline int32_t wrap(uint16_t a, uint16_t b) { return int16_t(uint16_t(a - b)); }
inline int32_t unzig(uint32_t u) { return int32_t(u >> 1) ^ -int32_t(u & 1); }

// One plane row ready for its left-to-right pass:
//   v = ((base[x] + w0 * v[x-1] + w1 * v[x-2]) >> 6) & mask
struct Chain {
    uint16_t* out;
    const int32_t* base;
    const uint16_t* up;
    int32_t w0, w1;
};

// Everything in a row that does not depend on the row itself: the other taps,
// the sample above and the residual, the latter two scaled by 64. At up to 14
// bits no difference can wrap, so the left taps' share of `up` is folded in too.
void prepare(const uint16_t* const* p, const uint16_t* const* q, const int32_t* w, int n, const uint16_t* up,
             int32_t upWeight, const uint16_t* u, uint32_t tw, int32_t* base) {
    uint32_t x = 1;
#ifdef CRAW_DENSE_NEON
    int16_t weights[8] = {};
    for (int i = 0; i < n; ++i) weights[i] = int16_t(w[i]);
    const int16x8_t wv = vld1q_s16(weights);
    const int32x4_t wu = vdupq_n_s32(upWeight);
    for (; x < tw; x += 8) {
        const uint16x8_t U = vld1q_u16(up + x), z = vld1q_u16(u + x);
        const int16x8_t e = vreinterpretq_s16_u16(veorq_u16(vshrq_n_u16(z, 1), vreinterpretq_u16_s16(vnegq_s16(vreinterpretq_s16_u16(vandq_u16(z, vdupq_n_u16(1)))))));
        int32x4_t lo = vaddq_s32(vmulq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(U))), wu), vshll_n_s16(vget_low_s16(e), 6));
        int32x4_t hi = vaddq_s32(vmulq_s32(vreinterpretq_s32_u32(vmovl_high_u16(U)), wu), vshll_high_n_s16(e, 6));
#define CRAW_TAP(i) if (i < n) { \
            const int16x8_t f = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(p[i] + x), vld1q_u16(q[i] + x))); \
            lo = vmlal_laneq_s16(lo, vget_low_s16(f), wv, i); hi = vmlal_high_laneq_s16(hi, f, wv, i); }
        CRAW_TAP(0) CRAW_TAP(1) CRAW_TAP(2) CRAW_TAP(3) CRAW_TAP(4) CRAW_TAP(5) CRAW_TAP(6)
#undef CRAW_TAP
        vst1q_s32(base + x, vaddq_s32(lo, vdupq_n_s32(32)));
        vst1q_s32(base + x + 4, vaddq_s32(hi, vdupq_n_s32(32)));
    }
#endif
    for (; x < tw; ++x) {
        int32_t s = 32 + upWeight * up[x] + unzig(u[x]) * 64;
        for (int i = 0; i < n; ++i) s += w[i] * wrap(p[i][x], q[i][x]);
        base[x] = s;
    }
}

Chain planeRow(Scratch& sc, int plane, int cfa, int bitDepth, uint32_t y, uint32_t tw, const int8_t* w, const uint16_t* u) {
    Grid& g = sc.sample[plane];
    const uint32_t mask = (1u << bitDepth) - 1;
    uint16_t* cur = g.at(y);
    int32_t* base = sc.base[plane].data();
    if (y == 0) {
        cur[0] = uint16_t(((1u << (bitDepth - 1)) + uint32_t(unzig(u[0]))) & mask);
        for (uint32_t x = 1; x < tw; ++x) base[x] = unzig(u[x]) * 64;
        return {cur, base, nullptr, 64, 0};
    }
    const uint16_t *up = g.at(ptrdiff_t(y) - 1), *up2 = g.at(y >= 2 ? ptrdiff_t(y) - 2 : 0);
    const uint16_t *p[7] = {up - 1, up + 1, up2}, *q[7] = {up, up, up};
    int32_t ws[7] = {w[1], w[2], w[3]};
    int n = 3;
    if (plane == 1) {
        const ptrdiff_t dx = (kCell[cfa][0] & 1) ? -1 : 0;
        for (int i = 0; i < 4; ++i, ++n) {
            p[n] = sc.sample[0].at(ptrdiff_t(y) + (i >> 1)) + dx + (i & 1);
            q[n] = up;
            ws[n] = w[5 + i];
        }
    } else if (plane >= 2) {
        const uint16_t* gr = sc.green[plane - 2].at(y);
        p[3] = p[4] = gr;
        q[3] = sc.green[plane - 2].at(ptrdiff_t(y) - 1);
        q[4] = gr - 1;
        ws[3] = w[5];
        ws[4] = w[6];
        n = 5;
    }
    prepare(p, q, ws, n, up, bitDepth <= 14 ? 64 - w[0] - w[4] : 64, u, tw, base);
    cur[0] = uint16_t((up[0] + uint32_t(unzig(u[0]))) & mask);
    return {cur, base, up, w[0], w[4]};
}

// Left-to-right pass of four rows at up to 14 bits. The tap on v[x-2] and the
// row's own base are summed a step early, so only one multiply-add and the
// shift/mask sit on each chain's loop-carried path. BD > 0 makes the mask a
// constant (one bit-field extract); BD = 0 takes it at run time.
template <int BD>
void runChains14(const Chain (&c)[4], uint32_t mask, uint32_t tw) {
    if constexpr (BD > 0) mask = (1u << BD) - 1;
    uint16_t *o0 = c[0].out, *o1 = c[1].out, *o2 = c[2].out, *o3 = c[3].out;
    const int32_t *b0 = c[0].base, *b1 = c[1].base, *b2 = c[2].base, *b3 = c[3].base;
    const int32_t a0 = c[0].w0, a1 = c[1].w0, a2 = c[2].w0, a3 = c[3].w0;
    const int32_t z0 = c[0].w1, z1 = c[1].w1, z2 = c[2].w1, z3 = c[3].w1;
    int32_t l0 = o0[0], l1 = o1[0], l2 = o2[0], l3 = o3[0];
    // base has slack: reading base[tw] at the last step is harmless.
    int32_t p0 = b0[1] + z0 * l0, p1 = b1[1] + z1 * l1, p2 = b2[1] + z2 * l2, p3 = b3[1] + z3 * l3;
    for (uint32_t x = 1; x < tw; ++x) {
        const int32_t v0 = int32_t(uint32_t((p0 + a0 * l0) >> 6) & mask);
        const int32_t v1 = int32_t(uint32_t((p1 + a1 * l1) >> 6) & mask);
        const int32_t v2 = int32_t(uint32_t((p2 + a2 * l2) >> 6) & mask);
        const int32_t v3 = int32_t(uint32_t((p3 + a3 * l3) >> 6) & mask);
        p0 = b0[x + 1] + z0 * l0;
        p1 = b1[x + 1] + z1 * l1;
        p2 = b2[x + 1] + z2 * l2;
        p3 = b3[x + 1] + z3 * l3;
        o0[x] = uint16_t(l0 = v0);
        o1[x] = uint16_t(l1 = v1);
        o2[x] = uint16_t(l2 = v2);
        o3[x] = uint16_t(l3 = v3);
    }
}

// Runs the left-to-right pass of up to four rows of different planes at once:
// each is a serial dependency chain, so they overlap in the pipeline.
void runChains(const Chain (&c)[4], int bitDepth, uint32_t tw) {
    const uint32_t mask = (1u << bitDepth) - 1;
    switch (bitDepth) {
        case 10: return runChains14<10>(c, mask, tw);
        case 12: return runChains14<12>(c, mask, tw);
        case 14: return runChains14<14>(c, mask, tw);
        default:
            if (bitDepth <= 14) return runChains14<0>(c, mask, tw);
    }
    uint32_t l[4], m[4];
    for (int i = 0; i < 4; ++i) l[i] = m[i] = c[i].out[0];
    // 15/16 bits: differences are taken modulo 2^16. The four chains are
    // independent: step them together so their latencies overlap.
    auto run = [mask](const Chain& k, uint32_t x, uint32_t& left, uint32_t& left2) {
        const int32_t s = k.up ? k.w0 * wrap(uint16_t(left), k.up[x]) + k.w1 * wrap(uint16_t(left2), k.up[x])
                               : k.w0 * int32_t(left);
        left2 = left;
        k.out[x] = uint16_t(left = uint32_t((k.base[x] + s) >> 6) & mask);
    };
    for (uint32_t x = 1; x < tw; ++x) {
        run(c[0], x, l[0], m[0]);
        run(c[1], x, l[1], m[1]);
        run(c[2], x, l[2], m[2]);
        run(c[3], x, l[3], m[3]);
    }
}

void padRow(Grid& g, uint32_t y, uint32_t tw, uint32_t th) {
    uint16_t* r = g.at(y);
    r[-1] = r[0];
    r[tw] = r[tw - 1];
    if (y == 0) std::memcpy(g.at(-1) - 1, r - 1, (size_t{tw} + 2) * 2);
    if (y + 1 == th) std::memcpy(g.at(th) - 1, r - 1, (size_t{tw} + 2) * 2);
}

// Half the sum of the greens touching each R or B sample of a row, modulo 2^16.
void surroundGreen(Scratch& sc, int plane, int cfa, uint32_t y, uint32_t tw) {
    const int cell = kCell[cfa][plane];
    {
        const uint16_t* n[4];
        for (int i = 0; i < 2; ++i) {
            const uint16_t* same = sc.sample[cfa == 4 ? 0 : i].at(y);
            const int at = kCell[cfa][i];
            n[2 * i] = same;
            if (cfa == 4) n[2 * i + 1] = same;
            else if ((at >> 1) == (cell >> 1)) n[2 * i + 1] = same + ((at & 1) ? -1 : 1);
            else n[2 * i + 1] = sc.sample[i].at(ptrdiff_t(y) + ((at >> 1) ? -1 : 1));
        }
        uint16_t* out = sc.green[plane - 2].at(y);
        uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
        for (; x < tw; x += 8) {  // rows have slack
            const uint16x8_t a = vld1q_u16(n[0] + x), b = vld1q_u16(n[1] + x);
            const uint16x8_t c = vld1q_u16(n[2] + x), d = vld1q_u16(n[3] + x);
            const uint32x4_t lo = vaddq_u32(vaddl_u16(vget_low_u16(a), vget_low_u16(b)), vaddl_u16(vget_low_u16(c), vget_low_u16(d)));
            const uint32x4_t hi = vaddq_u32(vaddl_high_u16(a, b), vaddl_high_u16(c, d));
            vst1q_u16(out + x, vcombine_u16(vrshrn_n_u32(lo, 1), vrshrn_n_u32(hi, 1)));
        }
#endif
        for (; x < tw; ++x)
            out[x] = uint16_t((uint32_t{n[0][x]} + n[1][x] + n[2][x] + n[3][x] + 1) >> 1);
    }
}

}  // namespace

const char* denseDecodeTile(const uint8_t* d, size_t len, int bitDepth, int cfa, uint32_t riceInit,
                            uint32_t tw, uint32_t th, uint16_t* out, size_t stride) {
    const bool rgb = cfa == 4;
    const size_t weightBytes = rgb ? 19 : 28, header = 1 + weightBytes + 4 * (kStreams - 1);
    if (len < header) return "craw: truncated dense tile";
    const int8_t* weights = reinterpret_cast<const int8_t*>(d + 1);
    const Bits bits{d, len};
    uint64_t pos[kStreams], end[kStreams];
    size_t at = header;
    for (int i = 0; i < kStreams; ++i) {
        const uint8_t* l = d + 1 + weightBytes + 4 * i;
        const size_t n = i + 1 < kStreams ? size_t(l[0]) | size_t(l[1]) << 8 | size_t(l[2]) << 16 | size_t(l[3]) << 24 : len - at;
        if (n > len - at) return "craw: bad dense stream length";
        pos[i] = uint64_t{at} * 8;
        at += n;
        end[i] = uint64_t{at} * 8;
    }

    thread_local Scratch sc;
    for (int i = 0; i < 4; ++i) {
        sc.sample[i].shape(tw, th);
        sc.activity[i].shape(tw, th);
    }
    for (auto& g : sc.green) g.shape(tw, th);
    const size_t pitch = (size_t{tw} + 15) & ~size_t{7};
    for (auto& u : sc.residual) if (u.size() < pitch * th) u.resize(pitch * th);
    if (sc.magnitude.size() < pitch + 16) sc.magnitude.resize(pitch + 16);
    for (auto& b : sc.base) if (b.size() < pitch + 8) b.resize(pitch + 8);
    if (sc.idle.size() < pitch) sc.idle.resize(pitch);
    if (sc.k.size() < pitch) sc.k.resize(pitch);

    for (int plane = 0; plane < 4; ++plane) {
        if (rgb && plane == 1) continue;
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* own = y ? sc.activity[plane].at(ptrdiff_t(y) - 1) : nullptr;
            const uint16_t *b, *c;
            if (plane == 0) {
                b = c = y > 1 ? sc.activity[0].at(ptrdiff_t(y) - 2) : own;
            } else if (plane == 1) {
                b = sc.activity[0].at(y);
                c = y + 1 < th ? sc.activity[0].at(ptrdiff_t(y) + 1) : b;
            } else {
                c = sc.activity[rgb ? 0 : 1].at(y);
                b = plane == 3 ? sc.activity[2].at(y) : c;
            }
            parameters(own, b, c, riceInit, tw, sc.k.data());
            uint16_t* u = sc.residual[plane].data() + y * pitch;
            readRow(bits, pos, sc.k.data(), tw, u);
            activity(u, tw, sc.magnitude.data() + 8, sc.activity[plane].at(y));
        }
    }
    for (int i = 0; i < kStreams; ++i)
        if (pos[i] > end[i] || end[i] - pos[i] > 7) return "craw: bad dense bit stream";

    // G2 needs the G1 row below it, R and B the G2 row below them: run the
    // planes two rows apart so that one pass advances all four.
    constexpr uint32_t kLag[4] = {0, 2, 4, 4};
    const int8_t* w[4] = {weights, weights + kTaps[0], weights + (rgb ? kTaps[0] : kTaps[0] + kTaps[1]), nullptr};
    w[3] = w[2] + kTaps[2];
    for (uint32_t step = 0; step < th + kLag[3]; ++step) {
        Chain chain[4];
        bool live[4];
        for (int i = 0; i < 4; ++i) {
            live[i] = step >= kLag[i] && step - kLag[i] < th && !(rgb && i == 1);
            if (!live[i]) {
                chain[i] = {sc.idle.data(), sc.base[i].data(), sc.idle.data(), 0, 0};
                continue;
            }
            const uint32_t y = step - kLag[i];
            if (i >= 2) surroundGreen(sc, i, cfa, y, tw);
            chain[i] = planeRow(sc, i, cfa, bitDepth, y, tw, w[i], sc.residual[i].data() + y * pitch);
        }
        runChains(chain, bitDepth, tw);
        for (int i = 0; i < 4; ++i)
            if (live[i]) padRow(sc.sample[i], step - kLag[i], tw, th);
    }

    if (rgb)
        for (uint32_t y = 0; y < th; ++y) std::memset(sc.sample[1].at(y), 0, size_t{tw} * 2);
    const uint16_t* cell[4];
    for (uint32_t y = 0; y < th; ++y) {
        for (int i = 0; i < 4; ++i) cell[kCell[cfa][i]] = sc.sample[i].at(y);
        for (int py = 0; py < 2; ++py) {
            uint16_t* dst = out + (2 * size_t{y} + py) * stride;
            const uint16_t *a = cell[2 * py], *b = cell[2 * py + 1];
            uint32_t x = 0;
#ifdef CRAW_DENSE_NEON
            for (; x + 8 <= tw; x += 8) vst2q_u16(dst + 2 * x, (uint16x8x2_t{{vld1q_u16(a + x), vld1q_u16(b + x)}}));
#endif
            for (; x < tw; ++x) {
                dst[2 * x] = a[x];
                dst[2 * x + 1] = b[x];
            }
        }
    }
    return nullptr;
}

}  // namespace craw::detail
