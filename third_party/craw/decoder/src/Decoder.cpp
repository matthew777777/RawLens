// SPDX-License-Identifier: Apache-2.0
#include <craw/Decoder.h>

#include "Crc32c.h"
#include "Dense.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>
#include <utility>

#if defined(_MSC_VER)
#include <stdlib.h>  // _byteswap_uint64(), used by byteswap64() below
#endif
#if defined(__ARM_NEON) && defined(__aarch64__) && defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#include <arm_neon.h>
#define CRAW_LIVE_NEON 1
#endif

namespace craw {
namespace {

constexpr int kRiceLimit = 24;
constexpr int kEscapeBits = 24;
constexpr int kBlock = 16;
constexpr int kMaxBlockK = 16;
constexpr size_t kHeaderSize = 24;

// Coded plane order G1, G2, R, B -> position in the 2x2 cell (py * 2 + px).
constexpr int kLayout[4][4] = {{1, 2, 0, 3}, {0, 3, 1, 2}, {0, 3, 2, 1}, {1, 2, 3, 0}};
// Plane index at each cell position: identity for Live codecs (cell order),
// the inverse of kLayout (plane -> position) for codec 1.
constexpr int kIdentity[4] = {0, 1, 2, 3};
constexpr auto kInverse = [] {
    std::array<std::array<int, 4>, 4> inv{};
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 4; ++i) inv[c][kLayout[c][i]] = i;
    return inv;
}();

uint16_t rd16(const uint8_t* p) { return uint16_t(p[0] | p[1] << 8); }
uint32_t rd32(const uint8_t* p) { return uint32_t(p[0]) | p[1] << 8 | p[2] << 16 | uint32_t(p[3]) << 24; }

// Byte-swap `v`. __builtin_bswap64() is a GCC/Clang intrinsic that MSVC does
// not have, and MSVC still name-checks it inside a discarded `if constexpr`
// branch, so call sites go through here instead (error C3861 on Windows).
inline uint64_t byteswap64(uint64_t v) {
#if defined(_MSC_VER)
    return _byteswap_uint64(v);
#elif defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap64(v);
#else
    return (v >> 56) | ((v >> 40) & 0xFF00ull) | ((v >> 24) & 0xFF0000ull) | ((v >> 8) & 0xFF000000ull) |
           ((v << 8) & 0xFF00000000ull) | ((v << 24) & 0xFF0000000000ull) | ((v << 40) & 0xFF000000000000ull) |
           (v << 56);
#endif
}

// MSB-first reader. Reading past the end yields zero bits and sets `overrun`,
// which the caller turns into a DecodeError.
class BitReader {
public:
    BitReader(const uint8_t* p, size_t n) : p_(p), end_(p + n), limit_(uint64_t{n} * 8) { refill(); }

    uint32_t get(int bits) {
        if (bits == 0) return 0;
        if (n_ < bits) refill();
        const uint32_t v = static_cast<uint32_t>(acc_ >> (64 - bits));
        consume(bits);
        return v;
    }

    // Counts zero bits before the next 1 bit, consuming both; at most `limit` zeros.
    int zeros(int limit) {
        if (n_ < limit + 1) refill();
        const int z = acc_ ? std::countl_zero(acc_) : 64;
        if (z >= limit) {
            consume(limit);
            if (get(1) != 1) overrun = true;
            return limit;
        }
        consume(z + 1);
        return z;
    }

    bool overrun = false;

private:
    void consume(int bits) {
        acc_ <<= bits;
        n_ -= bits;
        used_ += bits;
        if (used_ > limit_) overrun = true;
    }

    void refill() {
        for (; n_ <= 56; n_ += 8) acc_ |= uint64_t{p_ < end_ ? *p_++ : uint8_t{0}} << (56 - n_);
    }

    const uint8_t* p_;
    const uint8_t* end_;
    uint64_t limit_, used_ = 0, acc_ = 0;
    int n_ = 0;
};

inline int32_t med(int32_t a, int32_t b, int32_t c) {
    const int32_t mx = std::max(a, b), mn = std::min(a, b);
    return c >= mx ? mn : c <= mn ? mx : a + b - c;
}

// SPEC 3.4: Rice parameter from causal block sums (`up` / `left` < 0 = absent).
inline int blockK(int64_t up, int64_t left, uint32_t riceInit) {
    int64_t s;
    if (up >= 0 && left >= 0) s = up + left;
    else if (up >= 0) s = 2 * up;
    else if (left >= 0) s = 2 * left;
    else s = int64_t{riceInit} * 2 * kBlock;
    const uint64_t v = (static_cast<uint64_t>(s) * 11) >> 4;
    return std::min(static_cast<int>(std::bit_width((v >> 5) + 1)) - 1, kMaxBlockK);
}

void decodePlane(BitReader& br, int32_t* p, int w, int h, int32_t firstPred, uint32_t riceInit,
                 std::vector<int64_t>& sums) {
    const int blocks = (w + kBlock - 1) / kBlock;
    sums.assign(2 * blocks, -1);
    int64_t* prevSums = sums.data();
    int64_t* curSums = sums.data() + blocks;
    for (int y = 0; y < h; ++y) {
        int32_t* row = p + y * w;
        const int32_t* up = row - w;
        for (int bx = 0; bx < blocks; ++bx) {
            const int x0 = bx * kBlock, n = std::min(kBlock, w - x0);
            const int k = blockK(y > 0 ? prevSums[bx] * kBlock / n : -1, bx > 0 ? curSums[bx - 1] : -1,
                                 riceInit);
            int64_t s = 0;
            for (int x = x0; x < x0 + n; ++x) {
                const int q = br.zeros(kRiceLimit);
                const uint32_t u = q < kRiceLimit ? (uint32_t(q) << k) | br.get(k) : br.get(kEscapeBits);
                s += u;
                const int32_t e = (u & 1) ? -static_cast<int32_t>((u + 1) >> 1) : static_cast<int32_t>(u >> 1);
                int32_t pred;
                if (y == 0) pred = x == 0 ? firstPred : row[x - 1];
                else if (x == 0) pred = up[0];
                else pred = med(row[x - 1], up[x], up[x - 1]);
                row[x] = pred + e;
            }
            curSums[bx] = s;
        }
        std::swap(prevSums, curSums);
    }
}

// Unpacks `cnt` fixed-width (w <= 18) little-endian bit fields from `data`.
// With 8 readable bytes past the block, each field is one unaligned 64-bit
// load at its own bit offset: fields are independent, so the loop pipelines
// instead of refilling a bit buffer byte by byte.
inline void unpackFields(const uint8_t* data, const uint8_t* end, uint32_t* dst, uint32_t cnt, int w) {
    if (w == 0) {
        std::fill(dst, dst + cnt, 0u);
        return;
    }
    const uint32_t mask = (1u << w) - 1;
    const size_t bytes = (size_t{cnt} * w + 7) / 8;
    if (static_cast<size_t>(end - data) >= bytes + 8) {
        for (uint32_t i = 0; i < cnt; ++i) {
            const size_t bp = size_t{i} * w;
            uint64_t v;
            std::memcpy(&v, data + (bp >> 3), 8);
            if constexpr (std::endian::native == std::endian::big) v = byteswap64(v);
            dst[i] = static_cast<uint32_t>(v >> (bp & 7)) & mask;
        }
        return;
    }
    uint64_t acc = 0;
    int bits = 0;
    for (uint32_t i = 0; i < cnt; ++i) {
        while (bits < w) { acc |= uint64_t{*data++} << bits; bits += 8; }
        dst[i] = static_cast<uint32_t>(acc) & mask;
        acc >>= w;
        bits -= w;
    }
}

// Zig-zag residual: 0, -1, 1, -2, 2, ...
inline int32_t unzig(uint32_t u) { return static_cast<int32_t>(u >> 1) ^ -static_cast<int32_t>(u & 1); }


// SPEC 3.9, Desktop Compact. Planes are cell ordered.
void decodeCompact(const uint8_t* d,size_t len,uint32_t w,uint32_t h,int32_t first,int32_t* p) {
    const size_t blocks=4*size_t(h)*((w+15)/16), nibBytes=(blocks+1)/2,n=size_t(w)*h;
    if(len<2+nibBytes || d[1]>3) throw DecodeError("craw: bad compact header");
    BitReader br(d+2+nibBytes,len-2-nibBytes);size_t b=0;
    for(int c=0;c<4;++c) for(uint32_t y=0;y<h;++y) for(uint32_t x0=0;x0<w;x0+=16) {
        const int k=(d[2+b/2]>>(4*(b&1)))&15;++b;
        for(uint32_t x=x0;x<std::min(x0+16,w);++x) {
            const int q=br.zeros(24);const uint32_t u=q==24 ? br.get(24) : (uint32_t(q)<<k)|br.get(k);
            int32_t* a=p+c*n;int32_t pred=first;
            if(!y) {if(x)pred=a[y*w+x-1];}
            else if(!x) pred=a[(y-1)*w];
            else {
                const int32_t L=a[y*w+x-1],U=a[(y-1)*w+x],UL=a[(y-1)*w+x-1],UR=a[(y-1)*w+std::min(x+1,w-1)];
                pred=d[1]==1 ? med(L,U,UL) : d[1]==2 ? (L+U+1)>>1 : d[1]==3 ? (2*L+U+UR+2)>>2 : (L+U+UL+UR+2)>>2;
            }
            // Bound before reconstruction, including malformed escape values.
            const int64_t v=int64_t(pred)+unzig(u);
            if(v<0 || v>65535) throw DecodeError("craw: compact sample out of range");
            a[y*w+x]=int32_t(v);
        }
    }
    if(br.overrun) throw DecodeError("craw: truncated compact data");
}

// Readable bytes a full block of 16 fields needs past its own end.
#ifdef CRAW_LIVE_NEON
constexpr size_t kUnpackSlack = 16;

// Sixteen fields of width w <= 18, zig-zag decoded, four per vector: one table
// lookup gathers the 4 bytes holding each field into its lane, a per-lane
// shift and a mask isolate it. Field i of a group starts kBase bytes in.
struct UnpackLut {
    uint8_t base[4];
    uint8_t idx[4][16];
    int32_t shift[4][4];
};
constexpr auto kUnpackLut = [] {
    std::array<UnpackLut, 19> t{};
    for (int w = 0; w <= 18; ++w)
        for (int g = 0; g < 4; ++g) {
            const int base = (4 * g * w) >> 3;
            t[w].base[g] = static_cast<uint8_t>(base);
            for (int j = 0; j < 4; ++j) {
                const int bp = (4 * g + j) * w;
                for (int b = 0; b < 4; ++b) t[w].idx[g][4 * j + b] = static_cast<uint8_t>((bp >> 3) - base + b);
                t[w].shift[g][j] = -(bp & 7);
            }
        }
    return t;
}();

inline void unpack16(const uint8_t* data, int32_t* r, int w) {
    const UnpackLut& L = kUnpackLut[w];
    const uint32_t m = (1u << w) - 1;
    const uint32x4_t mask = vdupq_n_u32(m), one = vdupq_n_u32(1);
    for (int g = 0; g < 4; ++g) {
        const uint8x16_t bytes = vqtbl1q_u8(vld1q_u8(data + L.base[g]), vld1q_u8(L.idx[g]));
        const uint32x4_t v = vandq_u32(vshlq_u32(vreinterpretq_u32_u8(bytes), vld1q_s32(L.shift[g])), mask);
        const int32x4_t z = veorq_s32(vreinterpretq_s32_u32(vshrq_n_u32(v, 1)),
                                      vnegq_s32(vreinterpretq_s32_u32(vandq_u32(v, one))));
        vst1q_s32(r + 4 * g, z);
    }
}
#else
constexpr size_t kUnpackSlack = 8;

// Sixteen fields of compile-time width W, zig-zag decoded. Needs 8 readable
// bytes past the block: every field is one unaligned load at a constant offset.
template <int W, int... I>
inline void unpack16(const uint8_t* data, int32_t* r, std::integer_sequence<int, I...>) {
    if constexpr (W == 0) {
        ((r[I] = 0), ...);
    } else {
        constexpr uint32_t mask = (1u << W) - 1;
        auto field = [data](int bp) {
            uint64_t v;
            std::memcpy(&v, data + (bp >> 3), 8);
            if constexpr (std::endian::native == std::endian::big) v = byteswap64(v);
            return unzig(static_cast<uint32_t>(v >> (bp & 7)) & mask);
        };
        ((r[I] = field(I * W)), ...);
    }
}
template <int W>
void unpack16(const uint8_t* data, int32_t* r) { unpack16<W>(data, r, std::make_integer_sequence<int, 16>{}); }
using Unpack16 = void (*)(const uint8_t*, int32_t*);
constexpr Unpack16 kUnpack16[19] = {unpack16<0>,  unpack16<1>,  unpack16<2>,  unpack16<3>,  unpack16<4>,
                                    unpack16<5>,  unpack16<6>,  unpack16<7>,  unpack16<8>,  unpack16<9>,
                                    unpack16<10>, unpack16<11>, unpack16<12>, unpack16<13>, unpack16<14>,
                                    unpack16<15>, unpack16<16>, unpack16<17>, unpack16<18>};
inline void unpack16(const uint8_t* data, int32_t* r, int w) { kUnpack16[w](data, r); }
#endif

// Two cell-plane rows into one sensor row (a at even, b at odd columns).
// Returns the OR of all values: any bit above maxv marks one out of range
// (negative values wrap to all high bits).
inline uint32_t interleaveRow(const int32_t* a, const int32_t* b, uint32_t n, uint16_t* dst) {
    uint32_t x = 0, any = 0;
#ifdef CRAW_LIVE_NEON
    uint32x4_t acc = vdupq_n_u32(0);
    for (; x + 8 <= n; x += 8) {
        const int32x4_t a0 = vld1q_s32(a + x), a1 = vld1q_s32(a + x + 4);
        const int32x4_t b0 = vld1q_s32(b + x), b1 = vld1q_s32(b + x + 4);
        acc = vorrq_u32(acc, vreinterpretq_u32_s32(vorrq_s32(vorrq_s32(a0, a1), vorrq_s32(b0, b1))));
        uint16x8x2_t v;
        v.val[0] = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(a0)), vmovn_u32(vreinterpretq_u32_s32(a1)));
        v.val[1] = vcombine_u16(vmovn_u32(vreinterpretq_u32_s32(b0)), vmovn_u32(vreinterpretq_u32_s32(b1)));
        vst2q_u16(dst + 2 * x, v);
    }
    any = vgetq_lane_u32(acc, 0) | vgetq_lane_u32(acc, 1) | vgetq_lane_u32(acc, 2) | vgetq_lane_u32(acc, 3);
#endif
    for (; x < n; ++x) {
        const uint32_t va = static_cast<uint32_t>(a[x]), vb = static_cast<uint32_t>(b[x]);
        any |= va | vb;
        dst[2 * x] = static_cast<uint16_t>(va);
        dst[2 * x + 1] = static_cast<uint16_t>(vb);
    }
    return any;
}

// CRAW-Live v2 tile (SPEC 3.7): 4-neighbour prediction, plain or PFOR blocks.
// Decodes a row of all four cell planes at a time straight into the frame
// (`out` is the tile's top-left sample, `stride` in samples): only the row
// above stays live, so the working set fits in L1 however large the tile.
void decodeTileLive2(const uint8_t* d, size_t len, uint32_t tw, uint32_t th, int32_t first, uint32_t maxv,
                     uint16_t* out, size_t stride) {
    if (len < 5) throw DecodeError("craw: truncated live2 tile");
    const uint32_t nibBytes = rd32(d + 1);
    if (nibBytes > len - 5) throw DecodeError("craw: bad live2 nibble length");
    const uint8_t* nib = d + 5;
    const uint8_t* data = nib + nibBytes;
    const uint8_t* end = d + len;
    size_t ni = 0;
    auto nextNibble = [&]() -> int {
        if (ni >= size_t{nibBytes} * 2) throw DecodeError("craw: live2 nibbles overrun");
        const int v = (nib[ni >> 1] >> (4 * (ni & 1))) & 15;
        ++ni;
        return v;
    };
    auto width = [&]() { const int v = nextNibble(); return v < 15 ? v : 15 + nextNibble(); };
    auto unpack = [&](uint32_t* dst, uint32_t cnt, int w) {
        if (w > 18) throw DecodeError("craw: bad live2 width");
        const size_t bytes = (size_t{cnt} * w + 7) / 8;
        if (bytes > static_cast<size_t>(end - data)) throw DecodeError("craw: live2 data overrun");
        unpackFields(data, end, dst, cnt, w);
        data += bytes;
    };
    uint32_t u[kBlock];
    // Residuals of one row for all four cell planes, parsed first (the bit
    // stream is cell-major); the four planes' left-neighbour chains are then
    // independent and run interleaved.
    thread_local std::vector<int32_t> rbuf, sbuf, rowbuf;
    const size_t pitch = (size_t{tw} + 7) & ~size_t{7};
    rbuf.resize(4 * pitch);
    sbuf.resize(4 * pitch);
    rowbuf.resize(8 * pitch);
    int32_t* rows[4];
    int32_t* ups[4];
    for (int cell = 0; cell < 4; ++cell) {
        rows[cell] = rowbuf.data() + cell * pitch;
        ups[cell] = rowbuf.data() + (4 + cell) * pitch;
    }
    for (uint32_t y = 0; y < th; ++y) {
        for (int cell = 0; cell < 4; ++cell) {
            int32_t* r = rbuf.data() + cell * pitch;
            for (uint32_t x0 = 0; x0 < tw; x0 += kBlock) {
                const uint32_t cnt = std::min<uint32_t>(kBlock, tw - x0);
                const int t = nextNibble();
                if (t != 14) {
                    const int w = t < 15 ? t : 14 + nextNibble();
                    if (w > 18) throw DecodeError("craw: bad live2 width");
                    const size_t bytes = (size_t{cnt} * w + 7) / 8;
                    if (cnt == kBlock && static_cast<size_t>(end - data) >= bytes + kUnpackSlack) [[likely]] {
                        unpack16(data, r + x0, w);
                        data += bytes;
                        continue;
                    }
                    unpack(u, cnt, w);
                } else {
                    const int k = width();
                    const int ne = nextNibble();
                    const int hb = width();
                    int idx[16];
                    for (int e = 0; e < ne; ++e) idx[e] = nextNibble();
                    unpack(u, cnt, k);
                    uint32_t high[16];
                    unpack(high, static_cast<uint32_t>(ne), hb);
                    for (int e = 0; e < ne; ++e) {
                        if (idx[e] >= static_cast<int>(cnt)) throw DecodeError("craw: bad live2 exception index");
                        u[idx[e]] |= high[e] << k;
                    }
                }
                for (uint32_t i = 0; i < cnt; ++i) r[x0 + i] = unzig(u[i]);
            }
        }
        std::swap(rows, ups);
        if (y == 0) {
            for (int cell = 0; cell < 4; ++cell) {
                const int32_t* r = rbuf.data() + cell * pitch;
                int32_t prev = first;
                for (uint32_t x = 0; x < tw; ++x) rows[cell][x] = prev = prev + r[x];
            }
        } else {
            // U + UL + UR + 2 per sample (UR clamps to U at the tile's right edge).
            for (int cell = 0; cell < 4; ++cell) {
                const int32_t* up = ups[cell];
                int32_t* sv = sbuf.data() + cell * pitch;
                for (uint32_t x = 1; x + 1 < tw; ++x) sv[x] = up[x] + up[x - 1] + up[x + 1] + 2;
                if (tw > 1) sv[tw - 1] = 2 * up[tw - 1] + up[tw - 2] + 2;
                rows[cell][0] = up[0] + rbuf[cell * pitch];
            }
            const int32_t *r0 = rbuf.data(), *r1 = r0 + pitch, *r2 = r1 + pitch, *r3 = r2 + pitch;
            const int32_t *s0 = sbuf.data(), *s1 = s0 + pitch, *s2 = s1 + pitch, *s3 = s2 + pitch;
            int32_t *o0 = rows[0], *o1 = rows[1], *o2 = rows[2], *o3 = rows[3];
            int32_t l0 = o0[0], l1 = o1[0], l2 = o2[0], l3 = o3[0];
            for (uint32_t x = 1; x < tw; ++x) {
                o0[x] = l0 = ((l0 + s0[x]) >> 2) + r0[x];
                o1[x] = l1 = ((l1 + s1[x]) >> 2) + r1[x];
                o2[x] = l2 = ((l2 + s2[x]) >> 2) + r2[x];
                o3[x] = l3 = ((l3 + s3[x]) >> 2) + r3[x];
            }
        }
        // Cell positions 0,1 form the even sensor row, 2,3 the odd one.
        const uint32_t any = interleaveRow(rows[0], rows[1], tw, out + 2 * size_t{y} * stride) |
                             interleaveRow(rows[2], rows[3], tw, out + (2 * size_t{y} + 1) * stride);
        if (any & ~maxv) throw DecodeError("craw: sample out of range");
    }
}

void decodeTileLive(const uint8_t* d, size_t len, uint32_t tw, uint32_t th, int32_t first, int32_t* planes) {
    if (len < 5) throw DecodeError("craw: truncated live tile");
    const uint32_t nibBytes = rd32(d + 1);
    if (nibBytes > len - 5) throw DecodeError("craw: bad live nibble length");
    const uint8_t* nib = d + 5;
    const uint8_t* data = nib + nibBytes;
    const uint8_t* end = d + len;
    size_t ni = 0;
    auto nextNibble = [&]() -> int {
        if (ni >= size_t{nibBytes} * 2) throw DecodeError("craw: live nibbles overrun");
        const int v = (nib[ni >> 1] >> (4 * (ni & 1))) & 15;
        ++ni;
        return v;
    };
    const size_t n = size_t{tw} * th;
    for (uint32_t y = 0; y < th; ++y)
        for (int cell = 0; cell < 4; ++cell) {
            int32_t* row = planes + cell * n + size_t{y} * tw;
            int32_t prev = y == 0 ? first : row[-static_cast<ptrdiff_t>(tw)];
            for (uint32_t x0 = 0; x0 < tw; x0 += kBlock) {
                const uint32_t cnt = std::min<uint32_t>(kBlock, tw - x0);
                int w = nextNibble();
                if (w == 15) w += nextNibble();
                if (w > 17) throw DecodeError("craw: bad live width");
                const size_t bytes = (size_t{cnt} * w + 7) / 8;
                if (bytes > static_cast<size_t>(end - data)) throw DecodeError("craw: live data overrun");
                uint32_t u[kBlock];
                unpackFields(data, end, u, cnt, w);
                for (uint32_t i = 0; i < cnt; ++i) row[x0 + i] = prev = prev + unzig(u[i]);
                data += bytes;
            }
        }
}

#include "NoiseLive.h"

// Workers kept between frames. Starting and joining threads costs about half a
// millisecond per thread on phones, a tenth of a 4-thread frame, and a new
// thread starts out on a slow core. One frame uses the pool at a time; a frame
// that finds it busy (another decoding thread, or a nested call) starts its
// own threads as before. Never destroyed: workers sleep until the process ends.
class Pool {
public:
    static constexpr unsigned kMax = 16;

    static Pool& get() {
        static Pool* pool = new Pool;
        return *pool;
    }

    // Runs task(ctx, id) for id = 0..n-1 at once, id 0 on the calling thread.
    // Returns false, running nothing, when the pool is busy or n is too large.
    bool run(unsigned n, void (*task)(void*, unsigned), void* ctx) {
        if (n < 2 || n > kMax) return false;
        std::unique_lock job(job_, std::try_to_lock);
        if (!job) return false;
        {
            std::lock_guard lock(m_);
            // Exactly n run or none: the caller's workers meet at a barrier.
            try {
                for (; started_ < n - 1; ++started_) std::thread([this, id = started_ + 1] { loop(id); }).detach();
            } catch (...) {
                return false;
            }
            task_ = task;
            ctx_ = ctx;
            active_ = n;
            pending_ = n - 1;
            ++generation_;
        }
        wake_.notify_all();
        task(ctx, 0);
        std::unique_lock lock(m_);
        done_.wait(lock, [this] { return pending_ == 0; });
        return true;
    }

private:
    void loop(unsigned id) {
        uint64_t seen = 0;
        std::unique_lock lock(m_);
        for (;;) {
            wake_.wait(lock, [&] { return generation_ != seen; });
            seen = generation_;
            if (id >= active_) continue;
            lock.unlock();
            task_(ctx_, id);
            lock.lock();
            if (--pending_ == 0) done_.notify_one();
        }
    }

    std::mutex job_, m_;
    std::condition_variable wake_, done_;
    void (*task_)(void*, unsigned) = nullptr;
    void* ctx_ = nullptr;
    unsigned started_ = 0, active_ = 0, pending_ = 0;
    uint64_t generation_ = 0;
};

}  // namespace

FrameInfo probeFrame(const uint8_t* p, size_t size) {
    if (!p || size < kHeaderSize) throw DecodeError("craw: payload too small");
    if (p[0] < 1 || p[0] > 6) throw DecodeError("craw: unknown codec id");
    FrameInfo f;
    f.bitDepth = p[1];
    if (p[2] > 4 || (p[2] == 4 && p[0] == 1)) throw DecodeError("craw: bad CFA");
    f.cfa = static_cast<Cfa>(p[2]);
    f.width = rd32(p + 4);
    f.height = rd32(p + 8);
    f.tile = rd16(p + 12);
    f.riceInit = rd16(p + 14);
    f.crc = rd32(p + 16);
    f.codec = p[0];
    f.hasCrc = (p[3] & 1) == 0;
    if (f.bitDepth < 1 || f.bitDepth > 16 || f.width == 0 || f.height == 0 || f.width % 2 ||
        f.height % 2 || f.tile == 0 || f.width > 65536 || f.height > 65536)
        throw DecodeError("craw: bad frame header");
    return f;
}

FrameInfo decodeFrame(const uint8_t* p, size_t size, std::vector<uint16_t>& out, unsigned threads) {
    const FrameInfo f = probeFrame(p, size);
    const uint32_t pw = f.width / 2, ph = f.height / 2;
    const uint32_t tilesX = (pw + f.tile - 1) / f.tile, tilesY = (ph + f.tile - 1) / f.tile;
    const uint32_t count = rd32(p + 20);
    if (count != tilesX * tilesY) throw DecodeError("craw: tile count mismatch");
    StepTable steps;
    const size_t tableStart = kHeaderSize + (f.codec == 6 ? steps.parse(p + kHeaderSize, size - kHeaderSize, f.bitDepth) : 0);
    const size_t tableEnd = tableStart + 4 * (size_t{count} + 1);
    if (tableEnd > size) throw DecodeError("craw: truncated tile table");
    const uint8_t* table = p + tableStart;
    const uint8_t* base = p + tableEnd;
    const size_t dataSize = size - tableEnd;
    for (uint32_t t = 0; t < count; ++t)
        if (rd32(table + 4 * t) > rd32(table + 4 * (t + 1)) || rd32(table + 4 * (t + 1)) > dataSize)
            throw DecodeError("craw: bad tile offsets");

    out.resize(size_t{f.width} * f.height);
    std::atomic<uint32_t> next{0};
    std::exception_ptr error;
    std::mutex errorMutex;

    threads = std::clamp(threads, 1u, count);
    // Little-endian hosts checksum the frame in one band per worker, combined
    // below: a single CRC pass would run serially after the parallel decode.
    const bool bandCrc = f.hasCrc && std::endian::native == std::endian::little && threads > 1;
    std::vector<uint32_t> bandCrcs(threads);
    std::atomic<unsigned> finished{0};
    std::atomic<bool> failed{false};
    const size_t frameBytes = out.size() * 2;
    auto bandStart = [&](unsigned b) { return frameBytes / threads * b & ~size_t{63}; };

    auto worker = [&](unsigned id) {
        std::vector<int32_t> planes;
        std::vector<int64_t> sums;
        for (uint32_t t; (t = next.fetch_add(1)) < count;) {
            try {
                const uint32_t tx = (t % tilesX) * f.tile, ty = (t / tilesX) * f.tile;
                const uint32_t tw = std::min<uint32_t>(f.tile, pw - tx), th = std::min<uint32_t>(f.tile, ph - ty);
                const size_t n = size_t{tw} * th;
                const uint8_t* d = base + rd32(table + 4 * t);
                const size_t len = rd32(table + 4 * (t + 1)) - rd32(table + 4 * t);
                if (len < 1) throw DecodeError("craw: empty tile");
                planes.resize(4 * n);
                const bool live = f.codec >= 2;
                if (d[0] == 1) {
                    if (len != 1 + 8 * n) throw DecodeError("craw: bad stored tile size");
                    for (size_t i = 0; i < 4 * n; ++i) planes[i] = rd16(d + 1 + 2 * i);
                } else if (d[0] == 0 && f.codec == 6) {
                    decodeNoiseLive(d, len, tw, th, f, steps, planes.data());
                } else if (d[0] == 0 && f.codec == 5) {
                    uint16_t* dst = out.data() + size_t{2} * ty * f.width + 2 * tx;
                    if (const char* problem = detail::denseDecodeTile(d, len, f.bitDepth, static_cast<int>(f.cfa),
                                                                      f.riceInit, tw, th, dst, f.width))
                        throw DecodeError(problem);
                    continue;
                } else if (d[0] == 0 && f.codec == 4) {
                    decodeCompact(d,len,tw,th,1 << (f.bitDepth-1),planes.data());
                } else if (d[0] == 0 && f.codec == 3) {
                    decodeTileLive2(d, len, tw, th, 1 << (f.bitDepth - 1), (1u << f.bitDepth) - 1,
                                    out.data() + size_t{2} * ty * f.width + 2 * tx, f.width);
                    continue;
                } else if (d[0] == 0 && live) {
                    decodeTileLive(d, len, tw, th, 1 << (f.bitDepth - 1), planes.data());
                } else if (d[0] == 0) {
                    BitReader br(d + 1, len - 1);
                    for (int i = 0; i < 4; ++i)
                        decodePlane(br, planes.data() + i * n, tw, th, i == 0 ? (1 << (f.bitDepth - 1)) : 0,
                                    f.riceInit, sums);
                    if (br.overrun) throw DecodeError("craw: tile bit stream overrun");
                    for (int i = 1; i < 4; ++i)
                        for (size_t s = 0; s < n; ++s) planes[i * n + s] += planes[s];
                } else {
                    throw DecodeError("craw: unknown tile mode");
                }
                const uint32_t maxv = (1u << f.bitDepth) - 1;
                const int* planeAt = live ? kIdentity : kInverse[static_cast<int>(f.cfa) & 3].data();  // plane of each cell position
                uint32_t bad = 0;
                for (int py = 0; py < 2; ++py) {
                    const int32_t* a = planes.data() + planeAt[py * 2] * n;
                    const int32_t* b = planes.data() + planeAt[py * 2 + 1] * n;
                    for (uint32_t y = 0; y < th; ++y) {
                        uint16_t* dst = out.data() + size_t(2 * (ty + y) + py) * f.width + 2 * tx;
                        const int32_t *ra = a + size_t{y} * tw, *rb = b + size_t{y} * tw;
                        for (uint32_t x = 0; x < tw; ++x) {
                            const uint32_t va = static_cast<uint32_t>(ra[x]), vb = static_cast<uint32_t>(rb[x]);
                            bad |= (va > maxv) | (vb > maxv);  // negative wraps above maxv
                            dst[2 * x] = static_cast<uint16_t>(va);
                            dst[2 * x + 1] = static_cast<uint16_t>(vb);
                        }
                    }
                }
                if (bad) throw DecodeError("craw: sample out of range");
            } catch (...) {
                std::lock_guard lock(errorMutex);
                if (!error) error = std::current_exception();
                failed = true;
                next = count;
            }
        }
        if (!bandCrc) return;
        // Every tile is written once all workers got here (the atomic orders the stores).
        finished.fetch_add(1);
        while (finished.load() < threads) std::this_thread::yield();
        if (failed) return;
        const size_t begin = bandStart(id), end = id + 1 < threads ? bandStart(id + 1) : frameBytes;
        bandCrcs[id] = detail::crc32c(reinterpret_cast<const uint8_t*>(out.data()) + begin, end - begin);
    };
    if (threads == 1) {
        worker(0);
    } else if (!Pool::get().run(threads, [](void* w, unsigned id) { (*static_cast<decltype(worker)*>(w))(id); }, &worker)) {
        std::vector<std::thread> pool;
        for (unsigned i = 1; i < threads; ++i) pool.emplace_back(worker, i);
        worker(0);
        for (auto& t : pool) t.join();
    }
    if (error) std::rethrow_exception(error);

    if (!f.hasCrc) return f;
    uint32_t crc = 0;
    if (bandCrc) {
        crc = bandCrcs[0];
        for (unsigned b = 1; b < threads; ++b)
            crc = detail::crc32cCombine(crc, bandCrcs[b], (b + 1 < threads ? bandStart(b + 1) : frameBytes) - bandStart(b));
    } else if constexpr (std::endian::native == std::endian::little) {
        crc = detail::crc32c(out.data(), out.size() * 2);
    } else {
        for (uint16_t v : out) {
            const uint8_t le[2] = {uint8_t(v), uint8_t(v >> 8)};
            crc = detail::crc32c(le, 2, crc);
        }
    }
    if (crc != f.crc) throw DecodeError("craw: frame CRC mismatch");
    return f;
}

}  // namespace craw
