// SPDX-License-Identifier: GPL-3.0-or-later
// Writer bridge: RAW16 plane -> Cinematic RAW Studio (.CRAW) encoder
// (Apache-2.0, third_party/craw/encoder) -> craw::Writer.
//
// Two frame paths match the recorder's N encode workers + one in-order
// committer:
// - containerEncodeFrame: encode only, straight into a caller pooled buffer.
//   Worker threads; each call is single-threaded (frame-level parallelism).
// - containerWriteFrame: commit an encoded payload. Committer thread only;
//   the writer rejects timestamp regressions.
// Audio (PCM16 or float32) and motion entry points are committer-thread-only like writes.
#include <jni.h>

#include <craw/AutoCodec.h>
#include <craw/Writer.h>

#include <sched.h>
#include <unistd.h>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

std::string jstr(JNIEnv* env, jstring s) {
    if (!s) return {};
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out = c ? c : "";
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}

craw::Writer* writerFrom(jlong h) { return reinterpret_cast<craw::Writer*>(h); }

// 2x RGB binning (SPEC 3.8): the full-res mosaic is demosaiced once, here,
// into a half-resolution RGB image whose pixels stand for the centres of the
// 2x2 source blocks. A binned *mosaic* would be demosaiced a second time by
// the reader and fringe magenta/green at every fine edge; RGB avoids that.
// Green: the 2 in-block greens at weight 6 plus the symmetric ring of 4
// nearest outer greens at weight 1 (sum 16). R/B: green + colour difference,
// where the difference at each R/B site uses an edge-weighted green: the
// horizontal and vertical estimates blended with weights 1/(gradient + 4)^2
// (VNG/PPG style; a hard choice between them misfires on small bright
// points and leaves magenta/green specks), interpolated bilinearly
// (9,3,3,1) to the block centre. Measured vs full-res AHD downscaled 2x:
// edge chroma error -7..-14 %, chroma speckle -11..-12 % against the hard
// choice. The blend is integer only (see weightedGreen8), so NEON, scalar and
// the Kotlin test reference agree bit for bit. Blocks holding a clipped sample use plain same-colour interpolation,
// so blown highlights stay neutral. Measured on three real takes vs full-res AHD
// downscaled 2x: edge chroma error -15..-65 %, luma error about half and
// ~90 % detail, compared with the centre-aligned Bayer bin.
// Output is the cell frame: (row 0, col 0) R, (0,1) G, (1,0) B, (1,1) zero.
// round(8g) for the edge-weighted green at an R/B site: h2 = left + right,
// v2 = up + down, dh/dv the gradient measures; weights 1/(d + 4)^2, i.e.
// 8g = 4 * (v2 + (h2 - v2) * t), t = (dv+4)^2 / ((dh+4)^2 + (dv+4)^2).
// Integer only, no divide (the float divide was a third of the bin's
// cycles on Cortex-A78): t comes from the architected URECPE reciprocal
// estimate (9 bits) of the normalised denominator, in Q15. A Newton step
// on top changed nothing measurable (RMSE vs AMaZE identical to 0.01 DN on
// two daylight frames), so it is left out. NEON, scalar and the Kotlin
// test reference agree bit for bit.
// Versus the former float32 formula 0.37 % of output samples move by 1 DN
// (RMSE 0.06 DN).
inline uint32_t urecpe(uint32_t x) {  // Arm UnsignedRecipEstimate
    if (!(x >> 31)) return 0xFFFFFFFFu;
    const uint32_t a = ((x >> 23) & 0x1FFu) * 2 + 1;
    return (((1u << 19) / a + 1) / 2) << 23;
}
inline int32_t qdmulh32(int32_t a, int32_t b) {  // vqdmulhq_s32 (inputs never both INT32_MIN)
    return static_cast<int32_t>((int64_t{a} * b * 2) >> 32);
}
inline int32_t weightedGreen8(int32_t h2, int32_t v2, int32_t dh, int32_t dv) {
    const uint32_t a = static_cast<uint32_t>(dv + 4), b = static_cast<uint32_t>(dh + 4);
    const uint32_t A = a * a, S = A + b * b;
    const int n = __builtin_clz(S);
    const uint32_t Sn = S << n;
    const int32_t r = static_cast<int32_t>(urecpe(Sn) >> 1);                 // ~1/X, Q30
    const int32_t t32 = qdmulh32(static_cast<int32_t>((A << n) >> 1), r);   // t, Q30
    const int32_t tq = std::min(t32 >> 15, 32767);                           // t, Q15
    const int32_t d = 4 * (h2 - v2);
    const int32_t m = static_cast<int32_t>((int64_t{d} * tq * 2 + (1 << 15)) >> 16);  // vqrdmulh
    return 4 * v2 + m;
}
#if defined(__aarch64__)
// Eight lanes in int16: h2, v2 <= 2 * 4095, dh, dv <= 16380.
inline int16x8_t weightedGreen8(int16x8_t h2, int16x8_t v2, int16x8_t dh, int16x8_t dv) {
    const int16x8_t four = vdupq_n_s16(4);
    const int16x8_t a = vaddq_s16(dv, four), b = vaddq_s16(dh, four);
    auto half = [](int32x4_t A, int32x4_t B) {
        const uint32x4_t S = vreinterpretq_u32_s32(vaddq_s32(A, B));
        const int32x4_t n = vreinterpretq_s32_u32(vclzq_u32(S));
        const uint32x4_t Sn = vshlq_u32(S, n);
        const int32x4_t r = vreinterpretq_s32_u32(vshrq_n_u32(vrecpeq_u32(Sn), 1));
        const int32x4_t An = vreinterpretq_s32_u32(vshrq_n_u32(vshlq_u32(vreinterpretq_u32_s32(A), n), 1));
        return vqshrn_n_s32(vqdmulhq_s32(An, r), 15);
    };
    const int16x8_t tq = vcombine_s16(
        half(vmull_s16(vget_low_s16(a), vget_low_s16(a)), vmull_s16(vget_low_s16(b), vget_low_s16(b))),
        half(vmull_high_s16(a, a), vmull_high_s16(b, b)));
    const int16x8_t d = vshlq_n_s16(vsubq_s16(h2, v2), 2);
    return vaddq_s16(vshlq_n_s16(v2, 2), vqrdmulhq_s16(d, tq));
}
#endif

// One output block row: source rows, diff rows and levels for the row kernels.
struct BinRowArgs {
    const uint16_t *qu, *q0, *q1, *q2;           // rows 2j - 1 .. 2j + 2
    const int16_t *R0, *R1, *B0, *B1;            // diff rows: own, toward the block centre
    int rStep, bStep;
    int white, shift;
};

#if defined(__aarch64__)
// Final-pass row kernels: free functions so the pointers stay in registers
// (as lambdas they spilled and reloaded every iteration). Each also writes
// the block's clip flag (2x2 max >= clip) and reports whether any is set;
// the caller then redoes flagged blocks on the scalar plain path.
// (8 g16 + 9 a + 3 (b + c) + e + 64) >> 7 in 32 bits, clamped to 0..white;
// g8lo/hi = 8 g16 widened. D8 reaches 8 * white: never add terms in 16 bits.
inline uint16x8_t binColour(int32x4_t lo, int32x4_t hi, int16x8_t a, int16x8_t b, int16x8_t c, int16x8_t e,
                            int16x8_t vWhite) {
    lo = vmlal_n_s16(lo, vget_low_s16(a), 9);
    hi = vmlal_high_n_s16(hi, a, 9);
    lo = vmlal_n_s16(vmlal_n_s16(lo, vget_low_s16(b), 3), vget_low_s16(c), 3);
    hi = vmlal_high_n_s16(vmlal_high_n_s16(hi, b, 3), c, 3);
    lo = vaddw_s16(lo, vget_low_s16(e));
    hi = vaddw_high_s16(hi, e);
    const int16x8_t v = vcombine_s16(vqrshrn_n_s32(lo, 7), vqrshrn_n_s32(hi, 7));
    return vreinterpretq_u16_s16(vminq_s16(vmaxq_s16(v, vdupq_n_s16(0)), vWhite));
}
inline int32x4_t binWide8Lo(uint16x8_t g16) { return vreinterpretq_s32_u32(vshll_n_u16(vget_low_u16(g16), 3)); }
inline int32x4_t binWide8Hi(uint16x8_t g16) { return vreinterpretq_s32_u32(vshll_high_n_u16(g16, 3)); }

// RGB cell frame row pair, blocks [i, iEnd) in steps of 8 (iEnd - i % 8 == 0).
template <bool kGreenEven, bool kShift>
bool binRgbRowNeon(const BinRowArgs& g, uint16_t* o0, uint16_t* o1, uint8_t* hot, int i, int iEnd) {
    const uint16_t *qu = g.qu, *q0 = g.q0, *q1 = g.q1, *q2 = g.q2;
    const int16_t *R0 = g.R0, *R0s = g.R0 + g.rStep, *R1 = g.R1, *R1s = g.R1 + g.rStep;
    const int16_t *B0 = g.B0, *B0s = g.B0 + g.bStep, *B1 = g.B1, *B1s = g.B1 + g.bStep;
    const int16x8_t vWhite = vdupq_n_s16(static_cast<int16_t>(g.white));
    const uint16x8_t vClip = vdupq_n_u16(static_cast<uint16_t>(g.white));
    const int16x8_t vShift = vdupq_n_s16(static_cast<int16_t>(g.shift));
    uint16x8_t anyHot = vdupq_n_u16(0);
    for (; i < iEnd; i += 8) {
        const int x = 2 * i;
        const uint16x8x2_t Q0 = vld2q_u16(q0 + x), Q1 = vld2q_u16(q1 + x);
        uint16x8_t gin, ring;
        if constexpr (kGreenEven) {
            // ring: qu[x+1] + q1[x-1] + q0[x+2] + q2[x]
            const uint16x8_t l1 = vextq_u16(vld1q_dup_u16(q1 + x - 1), Q1.val[1], 7);
            const uint16x8_t r0 = vextq_u16(Q0.val[0], vld1q_dup_u16(q0 + x + 16), 1);
            gin = vaddq_u16(Q0.val[0], Q1.val[1]);
            ring = vaddq_u16(vaddq_u16(vld2q_u16(qu + x).val[1], l1), vaddq_u16(r0, vld2q_u16(q2 + x).val[0]));
        } else {
            // ring: q0[x-1] + qu[x] + q1[x+2] + q2[x+1]
            const uint16x8_t l0 = vextq_u16(vld1q_dup_u16(q0 + x - 1), Q0.val[1], 7);
            const uint16x8_t r1 = vextq_u16(Q1.val[0], vld1q_dup_u16(q1 + x + 16), 1);
            gin = vaddq_u16(Q0.val[1], Q1.val[0]);
            ring = vaddq_u16(vaddq_u16(l0, vld2q_u16(qu + x).val[0]), vaddq_u16(r1, vld2q_u16(q2 + x).val[1]));
        }
        const uint16x8_t g16 = vmlaq_n_u16(ring, gin, 6);
        const int32x4_t lo = binWide8Lo(g16), hi = binWide8Hi(g16);
        uint16x8x2_t top, bottom;
        top.val[0] = binColour(lo, hi, vld1q_s16(R0 + i), vld1q_s16(R0s + i), vld1q_s16(R1 + i), vld1q_s16(R1s + i), vWhite);
        top.val[1] = vrshrq_n_u16(g16, 4);
        bottom.val[0] = binColour(lo, hi, vld1q_s16(B0 + i), vld1q_s16(B0s + i), vld1q_s16(B1 + i), vld1q_s16(B1s + i), vWhite);
        bottom.val[1] = vdupq_n_u16(0);
        if constexpr (kShift) {
            top.val[0] = vshlq_u16(top.val[0], vShift);
            top.val[1] = vshlq_u16(top.val[1], vShift);
            bottom.val[0] = vshlq_u16(bottom.val[0], vShift);
        }
        vst2q_u16(o0 + x, top);
        vst2q_u16(o1 + x, bottom);
        const uint16x8_t m = vcgeq_u16(vmaxq_u16(vmaxq_u16(Q0.val[0], Q0.val[1]), vmaxq_u16(Q1.val[0], Q1.val[1])), vClip);
        vst1_u8(hot + i, vmovn_u16(m));
        anyHot = vorrq_u16(anyHot, m);
    }
    return vmaxvq_u16(anyHot) != 0;
}

// Half-resolution Bayer row j, blocks [i, iEnd) in steps of 16: green on one
// block parity, R or B (diff rows D0/D1, step s) on the other. Columns
// x .. x + 31 come from one 4-way deinterleaving load per row: phases p0, p1
// belong to the even-lane blocks i + 2k, p2, p3 to the odd-lane ones.
template <bool kGreenEven, bool kShift>
bool binCfaRowNeon(const BinRowArgs& g, bool red, int colPar, uint16_t* o, uint8_t* hot, int i, int iEnd) {
    const uint16_t *qu = g.qu, *q0 = g.q0, *q1 = g.q1, *q2 = g.q2;
    const int16_t* D0 = red ? g.R0 : g.B0;
    const int16_t* D1 = red ? g.R1 : g.B1;
    const int step = red ? g.rStep : g.bStep;
    const int16x8_t vWhite = vdupq_n_s16(static_cast<int16_t>(g.white));
    const uint16x8_t vClip = vdupq_n_u16(static_cast<uint16_t>(g.white));
    const int16x8_t vShift = vdupq_n_s16(static_cast<int16_t>(g.shift));
    // R/B on the odd lanes when (colPar - i) is odd; constant as i steps by 16.
    const bool colourOdd = ((colPar - i) & 1) != 0;
    // Pairs (self, neighbour) of the R/B blocks in both diff rows.
    const int base = (colourOdd ? 1 : 0) + (step < 0 ? -1 : 0);
    const int self = step < 0 ? 1 : 0;
    uint16x8_t anyHot = vdupq_n_u16(0);
    for (; i < iEnd; i += 16) {
        const int x = 2 * i;
        const uint16x8x4_t Q0 = vld4q_u16(q0 + x), Q1 = vld4q_u16(q1 + x);
        const uint16x8x4_t QU = vld4q_u16(qu + x), Q2 = vld4q_u16(q2 + x);
        uint16x8_t gE, gO;
        if constexpr (kGreenEven) {
            const uint16x8_t l1 = vextq_u16(vld1q_dup_u16(q1 + x - 1), Q1.val[3], 7);
            const uint16x8_t r0 = vextq_u16(Q0.val[0], vld1q_dup_u16(q0 + x + 32), 1);
            gE = vmlaq_n_u16(vaddq_u16(vaddq_u16(QU.val[1], l1), vaddq_u16(Q0.val[2], Q2.val[0])),
                             vaddq_u16(Q0.val[0], Q1.val[1]), 6);
            gO = vmlaq_n_u16(vaddq_u16(vaddq_u16(QU.val[3], Q1.val[1]), vaddq_u16(r0, Q2.val[2])),
                             vaddq_u16(Q0.val[2], Q1.val[3]), 6);
        } else {
            const uint16x8_t l0 = vextq_u16(vld1q_dup_u16(q0 + x - 1), Q0.val[3], 7);
            const uint16x8_t r1 = vextq_u16(Q1.val[0], vld1q_dup_u16(q1 + x + 32), 1);
            gE = vmlaq_n_u16(vaddq_u16(vaddq_u16(l0, QU.val[0]), vaddq_u16(Q1.val[2], Q2.val[1])),
                             vaddq_u16(Q0.val[1], Q1.val[0]), 6);
            gO = vmlaq_n_u16(vaddq_u16(vaddq_u16(Q0.val[1], QU.val[2]), vaddq_u16(r1, Q2.val[3])),
                             vaddq_u16(Q0.val[3], Q1.val[2]), 6);
        }
        const uint16x8_t gc = colourOdd ? gO : gE, gg = colourOdd ? gE : gO;
        const int16x8x2_t p0 = vld2q_s16(D0 + i + base), p1 = vld2q_s16(D1 + i + base);
        uint16x8_t c = binColour(binWide8Lo(gc), binWide8Hi(gc), p0.val[self], p0.val[1 - self],
                                 p1.val[self], p1.val[1 - self], vWhite);
        uint16x8_t gv = vrshrq_n_u16(gg, 4);
        if constexpr (kShift) {
            c = vshlq_u16(c, vShift);
            gv = vshlq_u16(gv, vShift);
        }
        uint16x8x2_t st;
        st.val[0] = colourOdd ? gv : c;
        st.val[1] = colourOdd ? c : gv;
        vst2q_u16(o + i, st);
        const uint16x8_t mE = vcgeq_u16(vmaxq_u16(vmaxq_u16(Q0.val[0], Q0.val[1]), vmaxq_u16(Q1.val[0], Q1.val[1])), vClip);
        const uint16x8_t mO = vcgeq_u16(vmaxq_u16(vmaxq_u16(Q0.val[2], Q0.val[3]), vmaxq_u16(Q1.val[2], Q1.val[3])), vClip);
        uint8x8x2_t f;
        f.val[0] = vmovn_u16(mE);
        f.val[1] = vmovn_u16(mO);
        vst2_u8(hot + i, f);
        anyHot = vorrq_u16(anyHot, vorrq_u16(mE, mO));
    }
    return vmaxvq_u16(anyHot) != 0;
}
#endif

// Shared row-streaming core of both binning modes (2026-12-05 rewrite for
// 30 fps on phone CPUs; llvm-mca RGB bin per frame vs the previous version:
// Cortex-A78 -56 %, A55 -34 %). PhotonCamera's vulkan-branch RGB bin (plain
// superpixel) was checked as a cheaper alternative: 2-3x our colour error
// at edges against AMaZE downscaled 2x, so the colour-difference path stays.
// - R and B colour differences of a block row in one fused pass.
// - Colour-difference rows live in a 4-row ring and the clip flags in one
//   row, so the working set stays in cache (was 15 MB of full-frame planes
//   per encode worker).
// - Samples deeper than 12 bits are pre-scaled row by row into a small ring
//   (was a full-frame copy).
// - kCfa writes the half-resolution Bayer directly and computes only the
//   one colour each site keeps (was the full RGB cell frame, then a
//   remosaic pass that kept a third of it).
// Output: RGB = cell frame, width x rows ((0,0) R, (1,0) G, (0,1) B, (1,1) 0);
// kCfa = (width / 2) x (rows / 2) Bayer with the input's CFA phase.
template <bool kCfa>
void binCore(const uint8_t* src, int stride, int width, int rows, int cfa, int bitDepth, uint16_t* out) {
    const int shift = bitDepth > 12 ? bitDepth - 12 : 0;
    if (shift) bitDepth = 12;
    const int ow = width / 2, oh = rows / 2;
    auto mirror = [](int i, int n) { return i < 0 ? -i : i >= n ? 2 * (n - 1) - i : i; };
    // Rows mirror by pointer; columns mirror only on the scalar edge paths, so
    // the vector loops read the camera buffer directly (no padded copy).
    constexpr int kRing = 16;  // > the 8-row window one output row touches
    thread_local std::vector<uint16_t> scaled;
    int scaledTag[kRing];
    if (shift) {
        scaled.resize(static_cast<size_t>(kRing) * width);
        std::fill(scaledTag, scaledTag + kRing, -1);
    }
    auto row = [&](int y) -> const uint16_t* {
        y = mirror(y, rows);
        const auto* s = reinterpret_cast<const uint16_t*>(src + static_cast<size_t>(y) * stride);
        if (!shift) return s;
        uint16_t* d = scaled.data() + static_cast<size_t>(y % kRing) * width;
        if (scaledTag[y % kRing] != y) {
            scaledTag[y % kRing] = y;
            int x = 0;
#if defined(__aarch64__)
            const int16x8_t sh = vdupq_n_s16(static_cast<int16_t>(-shift));
            for (; x + 8 <= width; x += 8) vst1q_u16(d + x, vshlq_u16(vld1q_u16(s + x), sh));
#endif
            for (; x < width; ++x) d[x] = static_cast<uint16_t>(s[x] >> shift);
        }
        return d;
    };
    auto px = [&](const uint16_t* r, int x) -> int32_t { return r[mirror(x, width)]; };
    // In-block (x, y) of R and B for RGGB, GRBG, GBRG, BGGR.
    static constexpr int kR[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    static constexpr int kB[4][2] = {{1, 1}, {0, 1}, {1, 0}, {0, 0}};
    const int* cR = kR[cfa];
    const int* cB = kB[cfa];
    const bool greenEven = cfa == 1 || cfa == 2;
    // Blocks holding a clipped sample: the channels clip at different levels,
    // so colour differences there are meaningless (plain interpolation keeps
    // blown highlights neutral). Only the block itself: a wider margin
    // measurably softened detail beside highlights.
    const int white = (1 << bitDepth) - 1, clip = white;
    // Vector loops cover site columns [1, vEnd): every read of x - 2 .. x + 17 stays in the row.
    [[maybe_unused]] const int vEnd = std::max(1, ow - 9);
    // Diff rows, int16 D8 = 8C - round(8g) (|D8| <= 8 * white, so <= 12-bit
    // samples), one mirrored column each side, in a 4-row ring (row r at
    // slot r & 3): output row j reads rows j and j +- 1, filled up to j + 1.
    const int ps = ow + 2;
    thread_local std::vector<int16_t> dR, dB;
    thread_local std::vector<uint8_t> hot;
    dR.resize(static_cast<size_t>(ps) * 4);
    dB.resize(static_cast<size_t>(ps) * 4);
    hot.resize(static_cast<size_t>(ow) + 8);
    auto ringRow = [&](std::vector<int16_t>& d, int r) { return d.data() + static_cast<size_t>(r & 3) * ps + 1; };
    // 8 x (C - edge-weighted green) at site i of one colour in block row j.
    auto diffScalar = [&](const int* c, int j, int16_t* o, int i) {
        const int y = 2 * j + c[1];
        const uint16_t *r0 = row(y), *ru = row(y - 1), *rd = row(y + 1), *ruu = row(y - 2), *rdd = row(y + 2);
        const int x = 2 * i + c[0];
        const int32_t C = r0[x], l = px(r0, x - 1), r = px(r0, x + 1), u = ru[x], dn = rd[x];
        const int32_t dh = 2 * std::abs(l - r) + std::abs(2 * C - px(r0, x - 2) - px(r0, x + 2));
        const int32_t dv = 2 * std::abs(u - dn) + std::abs(2 * C - ruu[x] - rdd[x]);
        o[i] = static_cast<int16_t>(8 * C - weightedGreen8(l + r, u + dn, dh, dv));
    };
    int ready = 0;  // diff rows [0, ready) are filled
    // Both colours of block row j in one pass: R and B sit on adjacent rows
    // and opposite column parities, so 6 deinterleaving row loads serve 8
    // sites of each (was 14) and the x +- 1 / 2 neighbours come from
    // register shifts of the centre rows.
    const bool rEven = cR[0] == 0;  // R on even columns, B on odd (or reverse)
    auto diffRows = [&](int j, int16_t* oR, int16_t* oB) {
        int16_t* oE = rEven ? oR : oB;
        int16_t* oO = rEven ? oB : oR;
        const int yE = 2 * j + (rEven ? cR : cB)[1], yO = 2 * j + (rEven ? cB : cR)[1];
        const int top = std::min(yE, yO);
        const uint16_t* rr[6];
        for (int k = 0; k < 6; ++k) rr[k] = row(top - 2 + k);
        // Rows of E/O relative to top - 2: centre, +-1, +-2.
        diffScalar(rEven ? cR : cB, j, oE, 0);
        diffScalar(rEven ? cB : cR, j, oO, 0);
        int i = 1;
#if defined(__aarch64__)
        // E row above O (e = 2, o = 3) or below (e = 3, o = 2): fixed per CFA,
        // a compile-time choice so the loop carries no branches.
        auto vecLoop = [&](auto eTop) {
            constexpr int e = decltype(eTop)::value ? 2 : 3, o = 5 - e;
            auto s16 = [](uint16x8_t v) { return vreinterpretq_s16_u16(v); };
            // Centre rows: current block of columns 2i .. 2i + 15, lane 7 of the
            // previous one and lane 0 of the next.
            uint16x8x2_t cE = vld2q_u16(rr[e] + 2 * i), cO = vld2q_u16(rr[o] + 2 * i);
            uint16x8x2_t pE = vld2q_u16(rr[e] + 2 * i - 2), pO = vld2q_u16(rr[o] + 2 * i - 2);
            pE.val[0] = vdupq_laneq_u16(pE.val[0], 0); pE.val[1] = vdupq_laneq_u16(pE.val[1], 0);
            pO.val[0] = vdupq_laneq_u16(pO.val[0], 0); pO.val[1] = vdupq_laneq_u16(pO.val[1], 0);
            for (; i + 8 <= vEnd; i += 8) {
                const int x = 2 * i;
                const uint16x8x2_t nE = vld2q_u16(rr[e] + x + 16), nO = vld2q_u16(rr[o] + x + 16);
                // E sites (even columns): l, r odd; a, b two columns out.
                {
                    const int16x8_t C = s16(cE.val[0]), r = s16(cE.val[1]);
                    const int16x8_t l = s16(vextq_u16(pE.val[1], cE.val[1], 7));
                    const int16x8_t a = s16(vextq_u16(pE.val[0], cE.val[0], 7));
                    const int16x8_t b = s16(vextq_u16(cE.val[0], nE.val[0], 1));
                    const int16x8_t u = s16(e - 1 == o ? cO.val[0] : vld2q_u16(rr[e - 1] + x).val[0]);
                    const int16x8_t d = s16(e + 1 == o ? cO.val[0] : vld2q_u16(rr[e + 1] + x).val[0]);
                    const int16x8_t uu = s16(vld2q_u16(rr[e - 2] + x).val[0]);
                    const int16x8_t dd = s16(vld2q_u16(rr[e + 2] + x).val[0]);
                    // 2 |l - r| + |2C - a - b| as absolute-difference accumulates.
                    const int16x8_t C2 = vshlq_n_s16(C, 1);
                    const int16x8_t dh = vabaq_s16(vabaq_s16(vabdq_s16(C2, vaddq_s16(a, b)), l, r), l, r);
                    const int16x8_t dv = vabaq_s16(vabaq_s16(vabdq_s16(C2, vaddq_s16(uu, dd)), u, d), u, d);
                    vst1q_s16(oE + i, vsubq_s16(vshlq_n_s16(C, 3), weightedGreen8(vaddq_s16(l, r), vaddq_s16(u, d), dh, dv)));
                }
                // O sites (odd columns): l, r even.
                {
                    const int16x8_t C = s16(cO.val[1]), l = s16(cO.val[0]);
                    const int16x8_t r = s16(vextq_u16(cO.val[0], nO.val[0], 1));
                    const int16x8_t a = s16(vextq_u16(pO.val[1], cO.val[1], 7));
                    const int16x8_t b = s16(vextq_u16(cO.val[1], nO.val[1], 1));
                    const int16x8_t u = s16(o - 1 == e ? cE.val[1] : vld2q_u16(rr[o - 1] + x).val[1]);
                    const int16x8_t d = s16(o + 1 == e ? cE.val[1] : vld2q_u16(rr[o + 1] + x).val[1]);
                    const int16x8_t uu = s16(vld2q_u16(rr[o - 2] + x).val[1]);
                    const int16x8_t dd = s16(vld2q_u16(rr[o + 2] + x).val[1]);
                    // 2 |l - r| + |2C - a - b| as absolute-difference accumulates.
                    const int16x8_t C2 = vshlq_n_s16(C, 1);
                    const int16x8_t dh = vabaq_s16(vabaq_s16(vabdq_s16(C2, vaddq_s16(a, b)), l, r), l, r);
                    const int16x8_t dv = vabaq_s16(vabaq_s16(vabdq_s16(C2, vaddq_s16(uu, dd)), u, d), u, d);
                    vst1q_s16(oO + i, vsubq_s16(vshlq_n_s16(C, 3), weightedGreen8(vaddq_s16(l, r), vaddq_s16(u, d), dh, dv)));
                }
                pE = cE; pO = cO; cE = nE; cO = nO;
            }
        };
        if (i + 8 <= vEnd) {
            if (yE < yO) vecLoop(std::true_type{});
            else vecLoop(std::false_type{});
        }
#endif
        for (; i < ow; ++i) {
            diffScalar(rEven ? cR : cB, j, oE, i);
            diffScalar(rEven ? cB : cR, j, oO, i);
        }
        const int m0 = mirror(-1, ow), m1 = mirror(ow, ow);
        oR[-1] = oR[m0]; oR[ow] = oR[m1];
        oB[-1] = oB[m0]; oB[ow] = oB[m1];
    };
    auto fillTo = [&](int n) {
        for (; ready < std::min(n, oh); ++ready) diffRows(ready, ringRow(dR, ready), ringRow(dB, ready));
    };
    const int rStep = cR[0] == 0 ? 1 : -1, bStep = cB[0] == 0 ? 1 : -1;
    // Colour of each output Bayer parity (y * 2 + x): 0 R, 1 G, 2 B.
    static constexpr int kColour[4][4] = {{0, 1, 1, 2}, {1, 0, 2, 1}, {1, 2, 0, 1}, {2, 1, 1, 0}};
    for (int j = 0; j < oh; ++j) {
        fillTo(j + 2);
        BinRowArgs g;
        g.q0 = row(2 * j); g.qu = row(2 * j - 1); g.q1 = row(2 * j + 1); g.q2 = row(2 * j + 2);
        // Diff rows: own and the row toward the block centre (mirrored on the site grid).
        g.R0 = ringRow(dR, j);
        g.R1 = ringRow(dR, mirror(j + (cR[1] == 0 ? 1 : -1), oh));
        g.B0 = ringRow(dB, j);
        g.B1 = ringRow(dB, mirror(j + (cB[1] == 0 ? 1 : -1), oh));
        g.rStep = rStep; g.bStep = bStep; g.white = white; g.shift = shift;
        const uint16_t *q0 = g.q0, *qu = g.qu, *q1 = g.q1, *q2 = g.q2;
        const int16_t *R0 = g.R0, *R1 = g.R1, *B0 = g.B0, *B1 = g.B1;
        auto green16 = [&](int i) -> int32_t {
            const int x = 2 * i;
            const int32_t gin = greenEven ? q0[x] + q1[x + 1] : q0[x + 1] + q1[x];
            const int32_t ring = greenEven ? px(qu, x + 1) + px(q1, x - 1) + px(q0, x + 2) + q2[x]
                                           : px(q0, x - 1) + qu[x] + px(q1, x + 2) + q2[x + 1];
            return 6 * gin + ring;
        };
        // R (red) or B of block i, given its 16 x green.
        auto colourAt = [&](bool red, int i, int32_t g16) -> int32_t {
            const int* c = red ? cR : cB;
            const int step = red ? rStep : bStep;
            const int x = 2 * i;
            int32_t v;
            if (std::max(std::max(q0[x], q0[x + 1]), std::max(q1[x], q1[x + 1])) >= clip) {
                // Plain same-colour bilinear near clipping (keeps highlights neutral);
                // neighbours mirror on the same-colour site grid, like the diff rows.
                const int ti = mirror(i + step, ow);
                const int tj = mirror(j + (c[1] == 0 ? 1 : -1), oh);
                const uint16_t *own = row(2 * j + c[1]), *tow = row(2 * tj + c[1]);
                const int sx = x + c[0], tx = 2 * ti + c[0];
                v = (9 * own[sx] + 3 * own[tx] + 3 * tow[sx] + tow[tx] + 8) >> 4;
            } else {
                const int16_t* d0 = red ? R0 : B0;
                const int16_t* d1 = red ? R1 : B1;
                v = (8 * g16 + 9 * d0[i] + 3 * d0[i + step] + 3 * d1[i] + d1[i + step] + 64) >> 7;
            }
            return std::clamp(v, 0, white) << shift;
        };
        [[maybe_unused]] uint8_t* nr = hot.data();
        if constexpr (!kCfa) {
            uint16_t* o0 = out + static_cast<size_t>(2 * j) * width;
            uint16_t* o1 = o0 + width;
            auto scalar = [&](int i) {
                const int32_t g16 = green16(i);
                o0[2 * i] = static_cast<uint16_t>(colourAt(true, i, g16));
                o0[2 * i + 1] = static_cast<uint16_t>(((g16 + 8) >> 4) << shift);
                o1[2 * i] = static_cast<uint16_t>(colourAt(false, i, g16));
                o1[2 * i + 1] = 0;
            };
            scalar(0);
            int i = 1;
#if defined(__aarch64__)
            const int iEnd = 1 + std::max(0, vEnd - 1) / 8 * 8;
            if (iEnd > i) {
                const bool any = greenEven ? (shift ? binRgbRowNeon<true, true>(g, o0, o1, nr, i, iEnd)
                                                    : binRgbRowNeon<true, false>(g, o0, o1, nr, i, iEnd))
                                           : (shift ? binRgbRowNeon<false, true>(g, o0, o1, nr, i, iEnd)
                                                    : binRgbRowNeon<false, false>(g, o0, o1, nr, i, iEnd));
                // Rare: blocks holding a clipped sample redo the plain path.
                if (any)
                    for (int k = i; k < iEnd; ++k)
                        if (nr[k]) scalar(k);
                i = iEnd;
            }
#endif
            for (; i < ow; ++i) scalar(i);
        } else {
            // Output row j keeps green on one block parity and R or B on the other.
            uint16_t* o = out + static_cast<size_t>(j) * ow;
            const int* parity = kColour[cfa] + (j & 1) * 2;
            const int colPar = parity[0] == 1 ? 1 : 0;   // block parity holding R/B
            const bool red = parity[colPar] == 0;
            auto scalar = [&](int i) {
                const int32_t g16 = green16(i);
                o[i] = static_cast<uint16_t>((i & 1) == colPar ? colourAt(red, i, g16)
                                                                : ((g16 + 8) >> 4) << shift);
            };
            scalar(0);
            int i = 1;
#if defined(__aarch64__)
            const int iEnd = 1 + std::max(0, vEnd - 1) / 16 * 16;
            if (iEnd > i) {
                const bool any = greenEven ? (shift ? binCfaRowNeon<true, true>(g, red, colPar, o, nr, i, iEnd)
                                                    : binCfaRowNeon<true, false>(g, red, colPar, o, nr, i, iEnd))
                                           : (shift ? binCfaRowNeon<false, true>(g, red, colPar, o, nr, i, iEnd)
                                                    : binCfaRowNeon<false, false>(g, red, colPar, o, nr, i, iEnd));
                if (any)
                    for (int k = i; k < iEnd; ++k)
                        if (nr[k] && (k & 1) == colPar) scalar(k);
                i = iEnd;
            }
#endif
            for (; i < ow; ++i) scalar(i);
        }
    }
}

void binRgb(const uint8_t* src, int stride, int width, int rows, int cfa, int bitDepth,
            std::vector<uint16_t>& out) {
    out.resize(static_cast<size_t>(width & ~1) * (rows & ~1));
    binCore<false>(src, stride, width & ~1, rows & ~1, cfa, bitDepth, out.data());
}

// Cheap mode: half-resolution Bayer remosaiced from the RGB bin (demosaic,
// downscale, remosaic, as ISP Bayer rescalers do): each output site keeps
// its colour of the RGB pixel at that site. Sharper and lower luma error
// than plain same-colour binning (detail 0.75-0.92 vs 0.54-0.79 of the
// full-res reference on three real takes); a quarter of the samples of RGB.
// Any half-res mosaic still fringes somewhat once re-demosaiced.
// Writes (width / 2) x (rows / 2) samples to out.
void binRemosaic(const uint8_t* src, int stride, int width, int rows, int cfa, int bitDepth, uint16_t* out) {
    binCore<true>(src, stride, width & ~1, rows & ~1, cfa, bitDepth, out);
}
void binRemosaic(const uint8_t* src, int stride, int width, int rows, int cfa, int bitDepth,
                 std::vector<uint16_t>& out) {
    out.resize(static_cast<size_t>(width / 2) * (rows / 2));
    binRemosaic(src, stride, width, rows, cfa, bitDepth, out.data());
}

// Off by default: in a live take the fast cores also run the viewfinder and
// camera service, and leaving the efficiency cores available measured faster.
bool pinWorkers = false;
// CRAW Dense always pins: one frame on an efficiency core takes about 300 ms
// instead of 50 and stalls the in-order committer.
constexpr jint kDenseCodec = 5;

// Pins the calling encode worker to the fastest CPU cluster (highest
// cpuinfo_max_freq) once per thread: little cores would hold the in-order
// committer back. Best effort; failures leave the scheduler in charge.
void pinToFastCores() {
    thread_local bool done = false;
    if (done) return;
    done = true;
    const long n = sysconf(_SC_NPROCESSORS_CONF);
    std::vector<long> freq(n > 0 ? n : 0, 0);
    long best = 0;
    for (long c = 0; c < n; ++c) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpufreq/cpuinfo_max_freq");
        if (f >> freq[c]) best = std::max(best, freq[c]);
    }
    if (best == 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    int count = 0;
    for (long c = 0; c < n; ++c)
        if (freq[c] >= best * 9 / 10) { CPU_SET(c, &set); ++count; }
    if (count > 0 && count < n) sched_setaffinity(0, sizeof set, &set);
}

// Codec 6 rounding for this frame. noise is CrawNoiseTracker.Frame.native:
// black, white, gain, readVar, capGain, capReadVar, measure; out: ok, gain, readVar;
// then (13 entries) out: applied, gain, readVar of the step table's model (SPEC 2.1).
// Negative = unknown; without a model the frame stays lossless.
void applyNoise(JNIEnv* env, jdoubleArray noise, const uint16_t* raw, size_t stride, craw::FrameDesc& desc) {
    const jsize n = noise ? env->GetArrayLength(noise) : 0;
    if (n < 10) return;
    double v[13] = {};
    env->GetDoubleArrayRegion(noise, 0, std::min<jsize>(n, 13), v);
    const double black = v[0];
    const auto white = static_cast<uint16_t>(std::clamp(v[1], 1.0, double((1u << desc.bitDepth) - 1)));
    craw::NoiseModel model{v[2], v[3]};
    if (v[6] > 0) {
        craw::NoiseModel seen;
        if (craw::estimateNoise(raw, stride, desc, black, white, seen)) {
            v[7] = 1;
            v[8] = seen.gain;
            v[9] = seen.readVar;
            env->SetDoubleArrayRegion(noise, 7, 3, v + 7);
            // Rises are smoothed by the tracker; a first or lower one applies now.
            model = model.gain < 0 ? seen
                                   : craw::NoiseModel{std::min(model.gain, seen.gain), std::min(model.readVar, seen.readVar)};
        }
    }
    if (model.gain < 0 || model.readVar < 0) return;
    if (v[4] >= 0) model.gain = std::min(model.gain, v[4]);
    if (v[5] >= 0) model.readVar = std::min(model.readVar, v[5]);
    craw::setNoiseSteps(desc, model, black, white);
    if (n >= 13 && desc.stepCount > 0) {
        v[10] = 1;
        v[11] = model.gain;
        v[12] = model.readVar;
        env->SetDoubleArrayRegion(noise, 10, 3, v + 10);
    }
}

bool listedCodec(jint id) {
    for (const craw::CodecInfo& c : craw::kCodecs)
        if (c.id == id) return true;
    for (const craw::CodecInfo& c : craw::kDeprecatedCodecs)
        if (c.id == id) return true;
    return false;
}

}  // namespace

extern "C" {

// Codecs to offer for recording, fastest first (craw::kCodecs).
JNIEXPORT jintArray JNICALL
Java_com_matthew_rawlens_CrawWriter_codecIds(JNIEnv* env, jobject) {
    std::vector<jint> ids;
    for (const craw::CodecInfo& c : craw::kCodecs) ids.push_back(c.id);
    const auto n = static_cast<jsize>(ids.size());
    jintArray out = env->NewIntArray(n);
    if (out) env->SetIntArrayRegion(out, 0, n, ids.data());
    return out;
}

JNIEXPORT jstring JNICALL
Java_com_matthew_rawlens_CrawWriter_codecLabel(JNIEnv* env, jobject, jint codec) {
    if (codec == craw::kAutoCodec.id) return env->NewStringUTF(craw::kAutoCodec.name);
    return env->NewStringUTF(craw::codecDisplayName(static_cast<uint8_t>(codec)));
}

// CRAW Auto: {id, MP/s, id, MP/s, ...} measured on `workers` threads that inherit
// this thread's priority and the encode workers' CPU set. Blocks for about 0.75 s.
JNIEXPORT jdoubleArray JNICALL
Java_com_matthew_rawlens_CrawWriter_measureSpeeds(JNIEnv* env, jobject, jint workers) {
    std::vector<jdouble> flat;
    try {
        if (pinWorkers) pinToFastCores();
        for (const craw::CodecSpeed& s : craw::measureCodecSpeeds(static_cast<unsigned>(std::max<jint>(workers, 1)))) {
            flat.push_back(s.id);
            flat.push_back(s.mpPerSecond);
        }
    } catch (...) {
        flat.clear();
    }
    const auto n = static_cast<jsize>(flat.size());
    jdoubleArray out = env->NewDoubleArray(n);
    if (out) env->SetDoubleArrayRegion(out, 0, n, flat.data());
    return out;
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_chooseCodec(JNIEnv* env, jobject, jdoubleArray flat, jint w, jint h, jdouble fps) {
    std::vector<jdouble> v(static_cast<size_t>(env->GetArrayLength(flat)));
    env->GetDoubleArrayRegion(flat, 0, static_cast<jsize>(v.size()), v.data());
    std::vector<craw::CodecSpeed> speeds;
    for (size_t i = 0; i + 1 < v.size(); i += 2) speeds.push_back({static_cast<uint8_t>(v[i]), v[i + 1]});
    return craw::chooseCodec(speeds, static_cast<uint32_t>(w), static_cast<uint32_t>(h), fps);
}

JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_CrawWriter_containerOpen(JNIEnv* env, jobject, jstring path, jstring metadata) {
    try {
        return reinterpret_cast<jlong>(new craw::Writer(jstr(env, path), jstr(env, metadata)));
    } catch (...) {
        return 0;
    }
}

JNIEXPORT jlong JNICALL
Java_com_matthew_rawlens_CrawWriter_containerOpenFd(JNIEnv* env, jobject, jint fd, jstring metadata) {
    const int owned = dup(fd);
    if (owned < 0) return 0;
    std::FILE* stream = fdopen(owned, "wb");
    if (!stream) { close(owned); return 0; }
    try {
        return reinterpret_cast<jlong>(new craw::Writer(stream, jstr(env, metadata)));
    } catch (...) { return 0; } // Writer owns/closed stream even if initialization fails.
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerEncodeFrame(
    JNIEnv* env, jobject, jobject src, jint srcOffset, jint size, jint w, jint h, jint stride,
    jint cropTop, jint cropHeight, jboolean bin, jboolean binRgbMode, jint cfa, jint bitDepth, jint codec, jobject dst,
    jint dstOffset, jint dstCapacity, jdoubleArray noise) {
    const auto* s = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    auto* d = static_cast<uint8_t*>(env->GetDirectBufferAddress(dst));
    if (!s || !d || size < 0 || stride % 2 || stride < w * 2) return -2;
    if (static_cast<int64_t>(cropTop + cropHeight - 1) * stride + int64_t{w} * 2 > size) return -4;
    (void)h;
    if (pinWorkers || codec == kDenseCodec) pinToFastCores();
    try {
        thread_local std::vector<uint16_t> binned;
        const uint8_t* base = s + srcOffset + static_cast<size_t>(cropTop) * stride;
        craw::FrameDesc desc;
        const bool rgb = bin && binRgbMode;
        desc.cfa = rgb ? craw::Cfa::RGB : static_cast<craw::Cfa>(cfa & 3);
        desc.bitDepth = static_cast<uint8_t>(std::clamp<jint>(bitDepth, 1, 16));
        if (!listedCodec(codec)) return -4;
        desc.codec = static_cast<uint8_t>(codec);
        // The container chunk CRC protects the payload; skip the extra
        // full-frame checksum pass.
        desc.frameCrc = false;
        const uint16_t* raw;
        size_t rawStride;
        if (bin && !rgb) {
            // Cheap mode: half-resolution Bayer remosaic (quarter of the samples).
            binRemosaic(base, stride, w & ~1, cropHeight & ~1, cfa & 3, desc.bitDepth, binned);
            desc.width = static_cast<uint32_t>(w / 2);
            desc.height = static_cast<uint32_t>((cropHeight & ~1) / 2);
            raw = binned.data();
            rawStride = desc.width;
        } else if (rgb) {
            // RGB frames cannot use codec 1; the cell frame is w x cropHeight.
            if (desc.codec == 1) desc.codec = 3;
            binRgb(base, stride, w & ~1, cropHeight & ~1, cfa & 3, desc.bitDepth, binned);
            desc.width = static_cast<uint32_t>(w & ~1);
            desc.height = static_cast<uint32_t>(cropHeight & ~1);
            raw = binned.data();
            rawStride = desc.width;
        } else {
            desc.width = static_cast<uint32_t>(w);
            desc.height = static_cast<uint32_t>(cropHeight);
            raw = reinterpret_cast<const uint16_t*>(base);
            rawStride = static_cast<size_t>(stride / 2);
        }
        if (desc.codec == 6) applyNoise(env, noise, raw, rawStride, desc);
        uint8_t* out = d + dstOffset;
        const auto capacity = static_cast<size_t>(std::max<jint>(dstCapacity, 0));
        size_t bytes;
        try {
            bytes = craw::encodeFrame(raw, rawStride, desc, out, capacity);
        } catch (const std::invalid_argument&) {
            // A sample above the declared white level (e.g. hot pixel): stay lossless.
            if (desc.bitDepth == 16) throw;
            desc.bitDepth = 16;
            bytes = craw::encodeFrame(raw, rawStride, desc, out, capacity);
        }
        return static_cast<jint>(bytes);
    } catch (const std::length_error&) {
        return -3;
    } catch (const std::invalid_argument&) {
        return -4;
    } catch (...) {
        return -5;
    }
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteFrame(
    JNIEnv* env, jobject, jlong handle, jobject payload, jint payloadOffset, jint payloadBytes,
    jlong timestampNs, jstring frameJson) {
    auto* writer = writerFrom(handle);
    const auto* p = static_cast<const uint8_t*>(env->GetDirectBufferAddress(payload));
    if (!writer || !p || payloadBytes <= 0) return -2;
    try {
        writer->addEncodedFrame(p + payloadOffset, static_cast<size_t>(payloadBytes), timestampNs,
                                jstr(env, frameJson));
        return payloadBytes;
    } catch (const std::invalid_argument&) {
        return -4;
    } catch (const std::logic_error&) {
        return -6;  // timestamp regression
    } catch (...) {
        return -5;
    }
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteAudio(
    JNIEnv* env, jobject, jlong handle, jobject buf, jint offset, jint frames, jint channels,
    jint sampleRate, jboolean isFloat, jlong timestampNs) {
    auto* writer = writerFrom(handle);
    const auto* b = static_cast<const uint8_t*>(env->GetDirectBufferAddress(buf));
    if (!writer || !b || frames <= 0 || channels <= 0 || channels > 255 || sampleRate <= 0) return -2;
    try {
        const bool f32 = isFloat != JNI_FALSE;
        writer->addAudio(timestampNs, f32 ? craw::AudioFormat::F32 : craw::AudioFormat::S16,
                         static_cast<uint8_t>(channels), static_cast<uint32_t>(sampleRate), b + offset,
                         static_cast<uint32_t>(frames));
        return frames * channels * (f32 ? 4 : 2);
    } catch (...) {
        return -5;
    }
}

namespace {

jint writeMotion(JNIEnv* env, jlong handle, jlongArray tsArr, jfloatArray xyzArr, jint n,
                 craw::ImuSensor sensor) {
    auto* writer = writerFrom(handle);
    if (!writer || !tsArr || !xyzArr || n <= 0) return -2;
    if (env->GetArrayLength(tsArr) < n || env->GetArrayLength(xyzArr) < n * 3) return -4;
    std::vector<jlong> ts(n);
    std::vector<jfloat> xyz(static_cast<size_t>(n) * 3);
    env->GetLongArrayRegion(tsArr, 0, n, ts.data());
    env->GetFloatArrayRegion(xyzArr, 0, n * 3, xyz.data());
    std::vector<craw::ImuSample> samples(n);
    for (jint i = 0; i < n; ++i)
        samples[i] = {ts[i], xyz[3 * i], xyz[3 * i + 1], xyz[3 * i + 2]};
    try {
        writer->addImu(sensor, samples.data(), static_cast<uint32_t>(n));
        return n;
    } catch (...) {
        return -5;
    }
}

}  // namespace

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteGyro(JNIEnv* env, jobject, jlong handle,
                                                       jlongArray ts, jfloatArray xyz, jint n) {
    return writeMotion(env, handle, ts, xyz, n, craw::ImuSensor::Gyroscope);
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteAccel(JNIEnv* env, jobject, jlong handle,
                                                        jlongArray ts, jfloatArray xyz, jint n) {
    return writeMotion(env, handle, ts, xyz, n, craw::ImuSensor::Accelerometer);
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerWriteShading(JNIEnv* env, jobject, jlong handle, jlong ts,
                                                          jint id, jint columns, jint rows,
                                                          jfloatArray gains) {
    auto* writer = writerFrom(handle);
    if (!writer || !gains || columns <= 0 || rows <= 0 || columns > 65535 || rows > 65535) return -2;
    const jsize n = static_cast<jsize>(columns) * rows * 4;
    if (env->GetArrayLength(gains) < n) return -4;
    std::vector<float> g(n);
    env->GetFloatArrayRegion(gains, 0, n, g.data());
    try {
        writer->addShading(ts, static_cast<uint32_t>(id), static_cast<uint16_t>(columns),
                           static_cast<uint16_t>(rows), g.data());
        return 0;
    } catch (...) {
        return -5;
    }
}

JNIEXPORT jint JNICALL
Java_com_matthew_rawlens_CrawWriter_containerClose(JNIEnv*, jobject, jlong handle) {
    auto* writer = writerFrom(handle);
    if (!writer) return -2;
    int code = 0;
    try {
        writer->close();
    } catch (...) {
        code = -5;
    }
    delete writer;
    return code;
}

// Photo binning: 2x edge-aware bin of a tight-or-strided RAW16 Bayer frame
// into a malloc'd half-resolution Bayer frame (same CFA phase), freed with
// std::free (FullSizeRaw.free / PhotoBinning.free). Same kernel as RAW
// video's cheap mode (binRemosaic).
JNIEXPORT jobject JNICALL
Java_com_matthew_rawlens_PhotoBinning_nativeBinBayer(
    JNIEnv* env, jclass, jobject src, jint w, jint h, jint stride, jint cfa, jint bitDepth) {
    const auto* s = static_cast<const uint8_t*>(env->GetDirectBufferAddress(src));
    const jlong cap = env->GetDirectBufferCapacity(src);
    if (!s || w < 8 || h < 8 || cfa < 0 || cfa > 3 || stride < w * 2 || stride % 2) return nullptr;
    if (static_cast<int64_t>(h - 1) * stride + int64_t{w} * 2 > cap) return nullptr;
    try {
        // Straight into the returned buffer: no full-size intermediate (a 200 MP
        // frame used to stage 400 MB of RGB cells plus a 100 MB copy).
        const size_t bytes = static_cast<size_t>((w & ~3) / 2) * ((h & ~3) / 2) * sizeof(uint16_t);
        void* mem = std::malloc(bytes);
        if (!mem) return nullptr;
        binRemosaic(s, stride, w & ~3, h & ~3, cfa, std::clamp<jint>(bitDepth, 8, 16), static_cast<uint16_t*>(mem));
        jobject buf = env->NewDirectByteBuffer(mem, static_cast<jlong>(bytes));
        if (!buf) std::free(mem);
        return buf;
    } catch (...) {
        return nullptr;
    }
}

JNIEXPORT void JNICALL
Java_com_matthew_rawlens_PhotoBinning_nativeFree(JNIEnv* env, jclass, jobject buffer) {
    if (buffer) std::free(env->GetDirectBufferAddress(buffer));
}

}  // extern "C"
