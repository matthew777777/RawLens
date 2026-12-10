// SPDX-License-Identifier: Apache-2.0
//
// Codec 6, CRAW Live VL (SPEC 3.11): visually lossless live recording.
// Included by Encoder.cpp inside namespace craw::{anonymous}.
//
// Samples are rounded to a uniform step chosen per 16-sample block from the
// reconstructed row above, so the step follows the sensor noise and costs no
// bits. Rounding does not depend on the prediction, which keeps the left
// neighbour available up front and lets prediction vectorise as in codec 3.

constexpr int kMaxStep = 4095;
constexpr uint32_t kPrefetchRows = 8;

// level -> knot index (0 = step 1, i = steps[i - 1]).
struct StepTable {
    std::vector<uint8_t> index;
    uint32_t steps[kMaxStepKnots + 1] = {1};
    // One vector register per knot. If `exact`, floor(a / S) is
    // (2 * a * recip >> 16) >> -shift for a <= 2^bitDepth + S / 2.
    struct alignas(16) Vec { uint16_t half, even, step, recip, shift, unused[3]; };
    Vec vec[kMaxStepKnots + 1] = {};
    bool exact = true;
    uint64_t wide[kMaxStepKnots + 1] = {uint64_t{1} << 40};  // floor(s / S) = s * wide >> 40 for s < 2^23
    uint32_t white = 0;

    void build(const FrameDesc& d) {
        exact = true;
        const uint32_t count = 1u << d.bitDepth;
        index.resize(count);
        uint32_t level = 0;
        for (uint32_t i = 0; i <= d.stepCount; ++i) {
            const uint32_t end = i < d.stepCount ? d.steps[i].level : count;
            std::fill(index.begin() + level, index.begin() + end, static_cast<uint8_t>(i));
            level = end;
            steps[i] = i ? d.steps[i - 1].step : 1;
            const uint32_t S = steps[i];
            vec[i] = {static_cast<uint16_t>(S / 2), static_cast<uint16_t>(S % 2 ? 0 : 1), static_cast<uint16_t>(S), 0, 0, {}};
            if (S > 1) {
                const int log = std::bit_width(S - 1);
                const uint32_t one = 1u << (14 + log), m = (one + S - 1) / S;  // 2^14 .. 2^15
                vec[i].recip = static_cast<uint16_t>(std::min(m, 32767u));
                vec[i].shift = static_cast<uint16_t>(1 - log);
                exact = exact && m <= 32767 && uint64_t{m * S - one} * (count + S / 2) < one;
            }
            wide[i] = ((uint64_t{1} << 40) + steps[i] - 1) / steps[i];
        }
        white = d.white ? d.white : count - 1;
    }
};

void checkSteps(const FrameDesc& d) {
    bool ok = d.stepCount <= kMaxStepKnots && d.white < (1u << d.bitDepth);
    for (int i = 0; ok && i < d.stepCount; ++i)
        ok = d.steps[i].step >= 1 && d.steps[i].step <= kMaxStep && d.steps[i].level < (1u << d.bitDepth) &&
             (i == 0 || d.steps[i].level > d.steps[i - 1].level);
    if (!ok) throw std::invalid_argument("craw::encodeFrame: invalid noise steps");
}

// Knot index of a block: the causal one unless the block is darker than the
// row above suggests, or touches clipping (then the block is coded exactly).
inline int blockStep(const StepTable& t, int causal, uint32_t lo, uint32_t hi) {
    const uint32_t S = t.steps[causal];
    if (S == 1) return causal;
    if (hi + S / 2 >= t.white) return 0;
    const int own = t.index[lo];
    return 2 * S > 3 * t.steps[own] + 1 ? own : causal;
}

// Rice parameter: §3.4 rule, on block sums kept in sample units (sum * step).
inline int blockK6(int64_t up, int64_t left, uint32_t riceInit, uint32_t S) {
    int64_t s;
    if (up >= 0 && left >= 0) s = up + left;
    else if (up >= 0) s = 2 * up;
    else if (left >= 0) s = 2 * left;
    else s = int64_t{riceInit} * 2 * kBlock;
    if (S > 1) s /= S;
    const uint64_t v = (static_cast<uint64_t>(s) * 11) >> 4;
    return std::min(static_cast<int>(std::bit_width((v >> 5) + 1)) - 1, kMaxBlockK);
}

inline void putStep(BitWriter& bw, int causal, int used, const StepTable& t) {
    if (t.steps[causal] == 1) return;
    if (used == causal) bw.put(0, 1);
    else bw.put(64u | static_cast<uint32_t>(used), 7);
}

// Reference-equivalent scalar path; any bit depth.
void encodePlane6(BitWriter& bw, const uint16_t* p, uint32_t w, uint32_t h, int32_t first, uint32_t riceInit,
                  const StepTable& t, uint16_t* recon) {
    const uint32_t blocks = (w + kBlock - 1) / kBlock;
    std::vector<int64_t> prev(blocks, -1), cur(blocks, -1);
    uint32_t u[kBlock];
    for (uint32_t y = 0; y < h; ++y) {
        const uint16_t* v = p + size_t{y} * w;
        const uint16_t* vu = y ? v - w : v;
        uint16_t* r = recon + size_t{y} * w;
        const uint16_t* ru = y ? r - w : r;
        for (uint32_t bx = 0; bx < blocks; ++bx) {
            const uint32_t x0 = bx * kBlock, n = std::min<uint32_t>(kBlock, w - x0);
            int causal = 0, used = 0;
            if (y) {
                uint32_t sum = 0, lo = 65535, hi = 0;
                for (uint32_t x = x0; x < x0 + n; ++x) {
                    sum += ru[x];
                    lo = std::min<uint32_t>(lo, v[x]);
                    hi = std::max<uint32_t>(hi, v[x]);
                }
                causal = t.index[sum / n];
                used = blockStep(t, causal, lo, hi);
            }
            const int32_t S = static_cast<int32_t>(t.steps[used]);
            int64_t s = 0;
            for (uint32_t x = x0; x < x0 + n; ++x) {
                // Ties at even steps go up or down by the parity of neighbouring
                // source samples: their low bits are noise, so the mean stays put.
                int32_t half = S / 2;
                if (S % 2 == 0 && (((x ? v[x - 1] : 0) ^ vu[x]) & 1)) --half;
                const int32_t q = (v[x] + half) / S;
                r[x] = static_cast<uint16_t>(q * S);
                int32_t pred;
                if (y == 0) pred = x ? r[x - 1] : first;
                else if (x == 0) pred = ru[0];
                else pred = (r[x - 1] + ru[x] + ru[x - 1] + (x + 1 < w ? ru[x + 1] : ru[x]) + 2) >> 2;
                s += u[x - x0] = zigzag(q - (pred + S / 2) / S);
            }
            const int k = blockK6(y ? prev[bx] : -1, bx ? cur[bx - 1] : -1, riceInit, S);
            if (y) putStep(bw, causal, used, t);
            putBlock(bw, u, static_cast<int>(n), k);
            cur[bx] = s * S * kBlock / n;
        }
        std::swap(prev, cur);
    }
}

#if defined(__ARM_NEON) && defined(__aarch64__)
// MSB-first writer for up to 56 bits at once. The pending bits (fewer than 8)
// sit at the top of `acc`.
class WideBitWriter {
public:
    explicit WideBitWriter(uint8_t* out) : p_(out), begin_(out) {}
    inline void put(uint64_t value, uint32_t bits) {  // 1..56, value < 2^bits
        acc_ |= value << (64 - n_ - bits);
        const uint64_t be = std::endian::native == std::endian::little ? __builtin_bswap64(acc_) : acc_;
        std::memcpy(p_, &be, 8);
        n_ += bits;
        p_ += n_ >> 3;
        acc_ <<= n_ & ~7u;
        n_ &= 7;
    }
    size_t finish() {
        if (n_) *p_++ = static_cast<uint8_t>(acc_ >> 56);
        return static_cast<size_t>(p_ - begin_);
    }

private:
    uint8_t *p_, *begin_;
    uint64_t acc_ = 0;
    uint32_t n_ = 0;
};

// One sample at a time: escapes, long prefixes and short blocks. Takes and
// returns the writer by value: an address taken here would force the callers'
// copy out of registers.
[[gnu::noinline]] WideBitWriter putBlockSlow(WideBitWriter bw, const uint16_t* u, uint32_t n, int k) {
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t q = uint32_t{u[i]} >> k;
        if (q < kRiceLimit) bw.put((1u << k) | (u[i] & ((1u << k) - 1)), q + 1 + static_cast<uint32_t>(k));
        else {
            bw.put(1, kRiceLimit + 1);
            bw.put(u[i], 24);
        }
    }
    return bw;
}

// n = 8 or 16 Rice codes. `lead` zero bits (the "causal step" flag) go in front: a code
// starts with zeros anyway, so they only lengthen the first one.
inline void putBlockWide(WideBitWriter& bw, const uint16_t* u, uint32_t n, int k, uint32_t lead) {
    const uint16x8_t a = vld1q_u16(u), b = n == 16 ? vld1q_u16(u + 8) : a;
    const uint32_t top = vmaxvq_u16(vmaxq_u16(a, b));
    if (n == 16 && static_cast<int>(top >> k) <= 7 - k) [[likely]] {  // typical: every code fits a byte
        const uint8x16_t z = vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
        const uint8x16_t c = vorrq_u8(vandq_u8(z, vdupq_n_u8(static_cast<uint8_t>((1u << k) - 1))), vdupq_n_u8(static_cast<uint8_t>(1u << k)));
        const uint8x16_t len = vaddq_u8(vshlq_u8(z, vdupq_n_s8(static_cast<int8_t>(-k))), vdupq_n_u8(static_cast<uint8_t>(k + 1)));
        // Join neighbours three times; the earlier code sits in the lower half of a lane and moves up.
        const uint16x8_t cb = vreinterpretq_u16_u8(c), lb = vreinterpretq_u16_u8(len);
        const uint16x8_t c2 = vsraq_n_u16(vshlq_u16(vandq_u16(cb, vdupq_n_u16(0xFF)), vreinterpretq_s16_u16(vshrq_n_u16(lb, 8))), cb, 8);
        const uint32x4_t cw = vreinterpretq_u32_u16(c2), lw = vreinterpretq_u32_u16(vpaddlq_u8(len));
        const uint32x4_t c4 = vsraq_n_u32(vshlq_u32(vandq_u32(cw, vdupq_n_u32(0xFFFF)), vreinterpretq_s32_u32(vshrq_n_u32(lw, 16))), cw, 16);
        const uint64x2_t cd = vreinterpretq_u64_u32(c4), ld = vreinterpretq_u64_u32(vpaddlq_u16(vreinterpretq_u16_u32(lw)));
        const uint64x2_t c8 = vsraq_n_u64(vshlq_u64(vandq_u64(cd, vdupq_n_u64(0xFFFFFFFF)), vreinterpretq_s64_u64(vshrq_n_u64(ld, 32))), cd, 32);
        const uint64x2_t l8 = vpaddlq_u32(vreinterpretq_u32_u64(ld));
        const uint32_t n0 = static_cast<uint32_t>(vgetq_lane_u64(l8, 0)) + lead, n1 = static_cast<uint32_t>(vgetq_lane_u64(l8, 1));
        const uint64_t v0 = vgetq_lane_u64(c8, 0), v1 = vgetq_lane_u64(c8, 1);
        if (std::max(n0, n1) <= 56) [[likely]] {
            bw.put(v0, n0);
            bw.put(v1, n1);
            return;
        }
        const uint32_t h0 = vgetq_lane_u32(vreinterpretq_u32_u64(ld), 1), h1 = vgetq_lane_u32(vreinterpretq_u32_u64(ld), 3);
        bw.put(v0 >> h0, n0 - h0);
        bw.put(v0 & ((uint64_t{1} << h0) - 1), h0);
        bw.put(v1 >> h1, n1 - h1);
        bw.put(v1 & ((uint64_t{1} << h1) - 1), h1);
        return;
    }
    if (static_cast<int>(top >> k) > 15 - k) [[unlikely]] {  // some code is longer than 16 bits
        if (lead) bw.put(0, lead);
        if (top >> k >= kRiceLimit || static_cast<int>(top >> k) > 27 - k) {  // an escape, or two codes may pass 56 bits
            bw = putBlockSlow(bw, u, n, k);
            return;
        }
        const int32x4_t down = vdupq_n_s32(-k);
        const uint32x4_t mark = vdupq_n_u32(1u << k), mask = vdupq_n_u32((1u << k) - 1), fixed = vdupq_n_u32(static_cast<uint32_t>(k + 1));
        for (uint32_t i = 0; i < n; i += 4) {
            const uint32x4_t z = vmovl_u16(vld1_u16(u + i));
            const uint64x2_t c = vreinterpretq_u64_u32(vorrq_u32(vandq_u32(z, mask), mark));
            const uint32x4_t len = vaddq_u32(vshlq_u32(z, down), fixed);
            const uint64x2_t c2 = vsraq_n_u64(vshlq_u64(vandq_u64(c, vdupq_n_u64(0xFFFFFFFF)),
                                                        vreinterpretq_s64_u64(vshrq_n_u64(vreinterpretq_u64_u32(len), 32))), c, 32);
            const uint64x2_t l2 = vpaddlq_u32(len);
            bw.put(vgetq_lane_u64(c2, 0), static_cast<uint32_t>(vgetq_lane_u64(l2, 0)));
            bw.put(vgetq_lane_u64(c2, 1), static_cast<uint32_t>(vgetq_lane_u64(l2, 1)));
        }
        return;
    }
    const int16x8_t down = vdupq_n_s16(static_cast<int16_t>(-k));
    const uint16x8_t mark = vdupq_n_u16(static_cast<uint16_t>(1u << k)), mask = vdupq_n_u16(static_cast<uint16_t>((1u << k) - 1)),
                     fixed = vdupq_n_u16(static_cast<uint16_t>(k + 1));
    for (uint32_t h = 0; h < n / 8; ++h) {
        const uint16x8_t z = h ? b : a;
        const uint32x4_t c = vreinterpretq_u32_u16(vorrq_u16(vandq_u16(z, mask), mark));
        const uint16x8_t len = vaddq_u16(vshlq_u16(z, down), fixed);
        // Join neighbours: the earlier code sits in the lower half of a lane and moves up.
        const uint32x4_t l = vreinterpretq_u32_u16(len), l2 = vpaddlq_u16(len);
        const uint32x4_t c2 = vorrq_u32(vshlq_u32(vandq_u32(c, vdupq_n_u32(0xFFFF)), vreinterpretq_s32_u32(vshrq_n_u32(l, 16))),
                                        vshrq_n_u32(c, 16));
        const uint64x2_t c2q = vreinterpretq_u64_u32(c2), l2q = vreinterpretq_u64_u32(l2), l4 = vpaddlq_u32(l2);
        const uint64x2_t c4 = vorrq_u64(vshlq_u64(vandq_u64(c2q, vdupq_n_u64(0xFFFFFFFF)), vreinterpretq_s64_u64(vshrq_n_u64(l2q, 32))),
                                        vshrq_n_u64(c2q, 32));
        const uint32_t n0 = static_cast<uint32_t>(vgetq_lane_u64(l4, 0)) + lead, n1 = static_cast<uint32_t>(vgetq_lane_u64(l4, 1));
        if (n0 + n1 <= 56) [[likely]] {
            bw.put(vgetq_lane_u64(c4, 0) << n1 | vgetq_lane_u64(c4, 1), n0 + n1);
        } else if (std::max(n0, n1) <= 56) {
            bw.put(vgetq_lane_u64(c4, 0), n0);
            bw.put(vgetq_lane_u64(c4, 1), n1);
        } else {
            bw.put(vgetq_lane_u32(c2, 0), vgetq_lane_u32(l2, 0) + lead);
            bw.put(vgetq_lane_u32(c2, 1), vgetq_lane_u32(l2, 1));
            bw.put(vgetq_lane_u32(c2, 2), vgetq_lane_u32(l2, 2));
            bw.put(vgetq_lane_u32(c2, 3), vgetq_lane_u32(l2, 3));
        }
        lead = 0;
    }
}

// One plane of a tile, coded row by row. Samples below 2^14. Rows are padded so
// that every block is a full vector block; only the first n results of the last
// one are emitted.
struct Plane6 {
    static constexpr size_t kMargin = 16;
    WideBitWriter bw;
    uint16_t *v, *vu, *r, *ru;   // source and reconstructed rows: current, above
    uint32_t *cur, *prev;        // sum(u) * S * 16 / n per block
};

// floor(a / S) for a < 2^15, `k` being the knot's StepTable::Vec.
inline uint16x8_t divide6(uint16x8_t a, int16x8_t k, int16x8_t shift) {
    return vshlq_u16(vreinterpretq_u16_s16(vqdmulhq_laneq_s16(vreinterpretq_s16_u16(a), k, 3)), shift);
}

// Codes p.v as row y. `q`, `z`: row scratch; `causal`, `idx`: one byte per block.
template <bool kTop>
inline void encodeRow6(Plane6& p, uint32_t w, uint32_t blocks, int32_t first, uint32_t riceInit,
                       const StepTable& t, uint16_t* __restrict q, uint16_t* __restrict z, uint8_t* __restrict causal, uint8_t* __restrict idx) {
    const uint32_t pad = blocks * kBlock, tail = w % kBlock;  // a short last block has `tail` samples
    uint16_t *const __restrict v = p.v, *const __restrict r = p.r, *const __restrict ru = p.ru;
    const uint16_t* const __restrict vu = p.vu;
    uint32_t *const __restrict cur = p.cur, *const __restrict prev = p.prev;
    const uint8_t* const index = t.index.data();
    const uint32_t white = t.white;
    for (uint32_t x = w; x < pad; ++x) v[x] = v[w - 1];
    v[-1] = 0;  // tie parity of column 0 uses the sample above only
    if constexpr (!kTop) {
        for (uint32_t x = w; x <= pad; ++x) ru[x] = ru[w - 1];
        for (uint32_t bx = 0; bx < blocks; ++bx) {
            const uint32_t x0 = bx * kBlock;
            const uint16x8_t a = vld1q_u16(v + x0), b = vld1q_u16(v + x0 + 8);
            uint32_t sum = vaddvq_u32(vpadalq_u16(vpaddlq_u16(vld1q_u16(ru + x0)), vld1q_u16(ru + x0 + 8))) / kBlock;
            if (x0 + kBlock > w) [[unlikely]] {
                sum = 0;
                for (uint32_t x = x0; x < w; ++x) sum += ru[x];
                sum /= tail;
            }
            const uint32_t c = index[sum], C = t.steps[c];
            uint32_t s = c;
            if (C != 1) {  // as blockStep()
                const uint32_t own = index[vminvq_u16(vminq_u16(a, b))];
                if (2 * C > 3 * t.steps[own] + 1) s = own;
                if (vmaxvq_u16(vmaxq_u16(a, b)) + C / 2 >= white) s = 0;
            }
            causal[bx] = static_cast<uint8_t>(c);
            idx[bx] = static_cast<uint8_t>(s);
            if (t.steps[s] == 1) {
                vst1q_u16(r + x0, a);
                vst1q_u16(r + x0 + 8, b);
                vst1q_u16(q + x0, a);
                vst1q_u16(q + x0 + 8, b);
                continue;
            }
            const uint16x8_t kv = vld1q_u16(&t.vec[s].half), half = vdupq_laneq_u16(kv, 0), even = vdupq_laneq_u16(kv, 1);
            const int16x8_t ks = vreinterpretq_s16_u16(kv), shift = vdupq_laneq_s16(ks, 4);
            const uint16x8_t ta = vandq_u16(veorq_u16(vld1q_u16(v + x0 - 1), vld1q_u16(vu + x0)), even);
            const uint16x8_t tb = vandq_u16(veorq_u16(vld1q_u16(v + x0 + 7), vld1q_u16(vu + x0 + 8)), even);
            const uint16x8_t da = divide6(vsubq_u16(vaddq_u16(a, half), ta), ks, shift);
            const uint16x8_t db = divide6(vsubq_u16(vaddq_u16(b, half), tb), ks, shift);
            vst1q_u16(q + x0, da);
            vst1q_u16(q + x0 + 8, db);
            vst1q_u16(r + x0, vmulq_laneq_u16(da, kv, 2));
            vst1q_u16(r + x0 + 8, vmulq_laneq_u16(db, kv, 2));
        }
    } else {
        std::memcpy(r, v, 2 * size_t{pad});
        std::memcpy(q, v, 2 * size_t{pad});
        std::memset(causal, 0, blocks);
        std::memset(idx, 0, blocks);
    }

    // Column 0 is predicted from the sample above (row 0: from `first`). These
    // two border values make the four-neighbour average come out as just that.
    ru[-1] = 0;
    r[-1] = static_cast<uint16_t>(kTop ? first : 3 * ru[0] - ru[1]);
    for (uint32_t bx = 0; bx < blocks; ++bx) {
        const uint16_t *rr = r + bx * kBlock, *uu = ru + bx * kBlock, *qq = q + bx * kBlock;
        uint16x8_t pa = vld1q_u16(rr - 1), pb = vld1q_u16(rr + 7);
        if constexpr (!kTop) {
            pa = vrshrq_n_u16(vaddq_u16(vaddq_u16(pa, vld1q_u16(uu)), vaddq_u16(vld1q_u16(uu - 1), vld1q_u16(uu + 1))), 2);
            pb = vrshrq_n_u16(vaddq_u16(vaddq_u16(pb, vld1q_u16(uu + 8)), vaddq_u16(vld1q_u16(uu + 7), vld1q_u16(uu + 9))), 2);
        }
        const uint32_t s = idx[bx], S = t.steps[s];
        if (S != 1) {
            const int16x8_t ks = vreinterpretq_s16_u16(vld1q_u16(&t.vec[s].half)), shift = vdupq_laneq_s16(ks, 4);
            const uint16x8_t half = vreinterpretq_u16_s16(vdupq_laneq_s16(ks, 0));
            pa = divide6(vaddq_u16(pa, half), ks, shift);
            pb = divide6(vaddq_u16(pb, half), ks, shift);
        }
        const int16x8_t ea = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(qq), pa)), eb = vreinterpretq_s16_u16(vsubq_u16(vld1q_u16(qq + 8), pb));
        const uint16x8_t za = vreinterpretq_u16_s16(veorq_s16(vaddq_s16(ea, ea), vshrq_n_s16(ea, 15)));
        const uint16x8_t zb = vreinterpretq_u16_s16(veorq_s16(vaddq_s16(eb, eb), vshrq_n_s16(eb, 15)));
        vst1q_u16(z + bx * kBlock, za);
        vst1q_u16(z + bx * kBlock + 8, zb);
        cur[bx] = vaddvq_u32(vpadalq_u16(vpaddlq_u16(za), zb)) * S;
    }
    if (tail) {
        uint32_t sum = 0;
        for (uint32_t x = w - tail; x < w; ++x) sum += z[x];
        cur[blocks - 1] = static_cast<uint32_t>(uint64_t{sum} * t.steps[idx[blocks - 1]] * kBlock / tail);
    }

    WideBitWriter bw = p.bw;  // a local copy stays in registers
    uint64_t beside = kTop ? riceInit * kBlock : prev[0];
    for (uint32_t bx = 0; bx < blocks; ++bx) {
        const uint64_t above = kTop ? beside : prev[bx];
        const uint64_t s = (above + beside) * t.wide[idx[bx]] >> 40;  // sum / S
        beside = cur[bx];
        const int k = std::min(static_cast<int>(std::bit_width(((s * 11) >> 9) + 1)) - 1, kMaxBlockK);
        uint32_t lead = 0;
        if (t.steps[causal[bx]] != 1) {
            if (idx[bx] == causal[bx]) lead = 1;
            else bw.put(64u | idx[bx], 7);
        }
        const uint32_t n = bx + 1 == blocks && tail ? tail : kBlock;
        if (n % 8 == 0) [[likely]] putBlockWide(bw, z + bx * kBlock, n, k, lead);
        else {
            if (lead) bw.put(0, lead);
            bw = putBlockSlow(bw, z + bx * kBlock, n, k);
        }
    }
    p.bw = bw;
    std::swap(p.prev, p.cur);
    std::swap(p.v, p.vu);
    std::swap(p.r, p.ru);
}

struct Work6 {
    std::vector<uint16_t> rows;
    std::vector<uint32_t> sums;
    std::vector<uint8_t> index;
};

// Codes one tile into four streams of `room` bytes each, working straight from
// the frame two rows at a time so that everything stays in the first-level cache.
// Returns false when a sample exceeds the bit depth.
[[maybe_unused]] bool encodeTile6Neon(const TileJob& j, const StepTable& t, uint32_t tx, uint32_t ty, uint32_t tw, uint32_t th,
                                      uint8_t* out, size_t room, size_t (&bytes)[4], uint16_t& maxSample, uint16_t* recon) {
    thread_local Work6 ws;
    const uint32_t blocks = (tw + kBlock - 1) / kBlock;
    const size_t stride = size_t{blocks} * kBlock + 2 * Plane6::kMargin;
    if (ws.rows.size() < 18 * stride) ws.rows.resize(18 * stride);
    if (ws.sums.size() < 8 * size_t{blocks}) ws.sums.resize(8 * size_t{blocks});
    if (ws.index.size() < 2 * size_t{blocks}) ws.index.resize(2 * size_t{blocks});
    auto line = [&](size_t i) { return ws.rows.data() + i * stride + Plane6::kMargin; };
    Plane6 p[4] = {{WideBitWriter(out), line(0), line(1), line(2), line(3), &ws.sums[0], &ws.sums[blocks]},
                   {WideBitWriter(out + room), line(4), line(5), line(6), line(7), &ws.sums[2 * blocks], &ws.sums[3 * blocks]},
                   {WideBitWriter(out + 2 * room), line(8), line(9), line(10), line(11), &ws.sums[4 * blocks], &ws.sums[5 * blocks]},
                   {WideBitWriter(out + 3 * room), line(12), line(13), line(14), line(15), &ws.sums[6 * blocks], &ws.sums[7 * blocks]}};
    const int32_t first = 1 << (j.d->bitDepth - 1);
    uint16x8_t vmx = vdupq_n_u16(maxSample);
    for (uint32_t y = 0; y < th; ++y)
        for (int py = 0; py < 2; ++py) {
            const uint16_t* src = j.raw + (2 * size_t{ty + y} + py) * j.stride + 2 * tx;
            // The next rows lie a whole frame row apart, which hardware
            // prefetchers miss.
            if (2 * (th - y) > kPrefetchRows + 2)
                for (uint32_t i = 0; i < 2 * tw; i += 32) __builtin_prefetch(src + kPrefetchRows * j.stride + i);
            uint16_t *a = p[2 * py].v, *b = p[2 * py + 1].v;
            uint32_t x = 0;
            for (; x + 8 <= tw; x += 8) {
                const uint16x8x2_t c = vld2q_u16(src + 2 * x);
                vmx = vmaxq_u16(vmx, vmaxq_u16(c.val[0], c.val[1]));
                vst1q_u16(a + x, c.val[0]);
                vst1q_u16(b + x, c.val[1]);
            }
            uint16_t mx = vmaxvq_u16(vmx);
            for (; x < tw; ++x) {
                a[x] = src[2 * x];
                b[x] = src[2 * x + 1];
                mx = std::max({mx, a[x], b[x]});
            }
            vmx = vdupq_n_u16(maxSample = mx);
            if (mx >> j.d->bitDepth) return false;
            for (int px = 0; px < 2; ++px) {
                Plane6& c = p[2 * py + px];
                if (y) encodeRow6<false>(c, tw, blocks, first, j.riceInit, t, line(16), line(17), &ws.index[0], &ws.index[blocks]);
                else encodeRow6<true>(c, tw, blocks, first, j.riceInit, t, line(16), line(17), &ws.index[0], &ws.index[blocks]);
                if (recon) {  // the row just coded has become the one above
                    uint16_t* dst = recon + (2 * size_t{ty + y} + py) * j.d->width + 2 * tx + px;
                    for (uint32_t i = 0; i < tw; ++i) dst[2 * i] = c.ru[i];
                }
            }
        }
    for (int c = 0; c < 4; ++c) bytes[c] = p[c].bw.finish();
    return true;
}
#endif

// Worst case per tile: 49 bits per sample, 7 step bits per block, 4 stream ends.
inline size_t noiseLiveBound(uint32_t tw, uint32_t th) {
    const size_t blocks = size_t{4} * th * ((tw + kBlock - 1) / kBlock);
    return 13 + (size_t{4} * tw * th * 49 + 7 * blocks) / 8 + 4 * 16;
}

// `recon` (optional): whole-frame buffer, d->width samples per row, that
// receives what the decoder will produce.
void encodeNoiseLive(const TileJob& j, const StepTable& t, uint32_t tx, uint32_t ty, uint32_t tw, uint32_t th,
                     uint8_t* scratch, TileBuf& out, uint16_t& maxSample, uint16_t* recon) {
    const size_t n = size_t{tw} * th;
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(CRAW_SCALAR_CODEC6)
    if (j.d->bitDepth <= 14 && t.exact) {
        const size_t room = noiseLiveBound(tw, th) / 4;
        size_t bytes[4];
        if (!encodeTile6Neon(j, t, tx, ty, tw, th, scratch, room, bytes, maxSample, recon)) { out.size = 0; return; }
        const size_t coded = 13 + bytes[0] + bytes[1] + bytes[2] + bytes[3];
        if (coded < 1 + 8 * n) {
            uint8_t* o = out.reserve(coded);
            out.size = coded;
            *o++ = 0;
            for (int c = 0; c < 3; ++c)
                for (int b = 0; b < 4; ++b) *o++ = static_cast<uint8_t>(bytes[c] >> (8 * b));
            for (int c = 0; c < 4; ++c) {
                std::memcpy(o, scratch + c * room, bytes[c]);
                o += bytes[c];
            }
            return;
        }
        // Incompressible (rare): the general path below stores the samples.
    }
#endif
    thread_local std::vector<uint16_t> planes, rec;
    planes.resize(4 * n);
    uint16_t mx = maxSample;
    for (uint32_t y = 0; y < th; ++y)
        for (int py = 0; py < 2; ++py) {
            const uint16_t* src = j.raw + (2 * size_t{ty + y} + py) * j.stride + 2 * tx;
            uint16_t* a = planes.data() + 2 * py * n + size_t{y} * tw;
            uint16_t* b = a + n;
            uint32_t x = 0;
#if defined(__GNUC__) || defined(__clang__)
            // Consecutive tile rows lie a whole frame row apart, which hardware
            // prefetchers miss: fetch a few rows ahead.
            if (2 * (th - y) > kPrefetchRows + 2)
                for (uint32_t i = 0; i < 2 * tw; i += 32) __builtin_prefetch(src + kPrefetchRows * j.stride + i);
#endif
#if defined(__ARM_NEON) && defined(__aarch64__)
            uint16x8_t vmx = vdupq_n_u16(mx);
            for (; x + 8 <= tw; x += 8) {
                const uint16x8x2_t c = vld2q_u16(src + 2 * x);
                vmx = vmaxq_u16(vmx, vmaxq_u16(c.val[0], c.val[1]));
                vst1q_u16(a + x, c.val[0]);
                vst1q_u16(b + x, c.val[1]);
            }
            mx = vmaxvq_u16(vmx);
#endif
            for (; x < tw; ++x) {
                a[x] = src[2 * x];
                b[x] = src[2 * x + 1];
                mx = std::max({mx, a[x], b[x]});
            }
        }
    maxSample = mx;
    if (mx >= (1u << j.d->bitDepth)) { out.size = 0; return; }  // rejected by the caller

    const int32_t first = 1 << (j.d->bitDepth - 1);
    uint8_t* o = scratch + 13;
    scratch[0] = 0;
    rec.resize(4 * n);
    for (int c = 0; c < 4; ++c) {
        BitWriter bw(o);
        encodePlane6(bw, planes.data() + c * n, tw, th, first, j.riceInit, t, rec.data() + c * n);
        const size_t bytes = bw.finish();
        if (c < 3)
            for (int b = 0; b < 4; ++b) scratch[1 + 4 * c + b] = static_cast<uint8_t>(bytes >> (8 * b));
        o += bytes;
    }
    const size_t coded = static_cast<size_t>(o - scratch), stored = 1 + 8 * n;
    const uint16_t* result = rec.data();
    if (coded < stored) {
        out.assign(scratch, coded);
    } else {
        uint8_t* dst = out.reserve(stored);
        out.size = stored;
        dst[0] = 1;
        for (size_t i = 0; i < 4 * n; ++i) {
            dst[1 + 2 * i] = static_cast<uint8_t>(planes[i]);
            dst[2 + 2 * i] = static_cast<uint8_t>(planes[i] >> 8);
        }
        result = planes.data();
    }
    if (recon)
        for (int c = 0; c < 4; ++c)
            for (uint32_t y = 0; y < th; ++y) {
                uint16_t* dst = recon + (2 * size_t{ty + y} + (c >> 1)) * j.d->width + 2 * tx + (c & 1);
                const uint16_t* s = result + c * n + size_t{y} * tw;
                for (uint32_t x = 0; x < tw; ++x) dst[2 * x] = s[x];
            }
}
