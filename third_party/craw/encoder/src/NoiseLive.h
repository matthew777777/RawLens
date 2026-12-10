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

// level -> knot index (0 = step 1, i = steps[i - 1]).
struct StepTable {
    std::vector<uint8_t> index;
    uint32_t steps[kMaxStepKnots + 1] = {1};
    uint32_t recip[kMaxStepKnots + 1] = {0};  // floor(a / S) = a * recip >> (15 + log) for a < 2^15
    int log[kMaxStepKnots + 1] = {0};
    uint32_t white = 0;

    void build(const FrameDesc& d) {
        const uint32_t count = 1u << d.bitDepth;
        index.resize(count);
        uint32_t level = 0;
        for (uint32_t i = 0; i <= d.stepCount; ++i) {
            const uint32_t end = i < d.stepCount ? d.steps[i].level : count;
            std::fill(index.begin() + level, index.begin() + end, static_cast<uint8_t>(i));
            level = end;
            steps[i] = i ? d.steps[i - 1].step : 1;
            log[i] = std::bit_width(steps[i] - 1);
            recip[i] = (1u << (15 + log[i])) / steps[i] + 1;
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
// Samples below 2^14. Rows live in padded buffers so that every block is a
// full vector block; only the first n results of the last one are emitted.
[[maybe_unused]] void encodePlane6Neon(BitWriter& bw, const uint16_t* p, uint32_t w, uint32_t h, int32_t first, uint32_t riceInit,
                      const StepTable& t, uint16_t* recon) {
    const uint32_t blocks = (w + kBlock - 1) / kBlock, pad = blocks * kBlock;
    thread_local std::vector<uint16_t> rows;
    thread_local std::vector<int64_t> sums;
    thread_local std::vector<uint8_t> used;
    const size_t stride = pad + 32;
    rows.assign(4 * stride, 0);
    sums.assign(2 * size_t{blocks}, -1);
    used.resize(2 * size_t{blocks});
    uint16_t *v = rows.data() + 16, *vu = v + stride, *r = vu + stride, *ru = r + stride;
    int64_t *cur = sums.data(), *prev = cur + blocks;
    uint8_t *causal = used.data(), *idx = causal + blocks;
    uint32_t u[kBlock];
    auto divide = [](uint16x8_t a, uint16x4_t m, int16x8_t shift) {
        const uint32x4_t l = vmull_u16(vget_low_u16(a), m), hh = vmull_lane_u16(vget_high_u16(a), m, 0);
        return vshlq_u16(vuzp2q_u16(vreinterpretq_u16_u32(l), vreinterpretq_u16_u32(hh)), shift);
    };
    for (uint32_t y = 0; y < h; ++y) {
        std::memcpy(v, p + size_t{y} * w, 2 * size_t{w});
        for (uint32_t x = w; x < pad; ++x) v[x] = v[w - 1];
        v[-1] = 0;  // tie parity of column 0 uses the sample above only
        if (y) {
            for (uint32_t x = w; x <= pad; ++x) ru[x] = ru[w - 1];
            for (uint32_t bx = 0; bx < blocks; ++bx) {
                const uint32_t x0 = bx * kBlock, n = std::min<uint32_t>(kBlock, w - x0);
                const uint16x8_t a = vld1q_u16(v + x0), b = vld1q_u16(v + x0 + 8);
                uint32_t sum;
                if (n == kBlock) sum = (vaddlvq_u16(vld1q_u16(ru + x0)) + vaddlvq_u16(vld1q_u16(ru + x0 + 8))) >> 4;
                else {
                    sum = 0;
                    for (uint32_t x = x0; x < x0 + n; ++x) sum += ru[x];
                    sum /= n;
                }
                const int c = t.index[sum];
                int s = c;
                if (t.steps[c] != 1) s = blockStep(t, c, vminvq_u16(vminq_u16(a, b)), vmaxvq_u16(vmaxq_u16(a, b)));
                causal[bx] = static_cast<uint8_t>(c);
                idx[bx] = static_cast<uint8_t>(s);
                const uint32_t S = t.steps[s];
                if (S == 1) {
                    vst1q_u16(r + x0, a);
                    vst1q_u16(r + x0 + 8, b);
                    continue;
                }
                const uint16x8_t half = vdupq_n_u16(static_cast<uint16_t>(S / 2));
                const uint16x8_t even = vdupq_n_u16(S % 2 ? 0 : 1);
                const uint16x4_t m = vdup_n_u16(static_cast<uint16_t>(t.recip[s]));
                const int16x8_t sh = vdupq_n_s16(static_cast<int16_t>(1 - t.log[s]));
                for (int i = 0; i < 16; i += 8) {
                    const uint16x8_t tie = vandq_u16(veorq_u16(vld1q_u16(v + x0 + i - 1), vld1q_u16(vu + x0 + i)), even);
                    const uint16x8_t q = divide(vsubq_u16(vaddq_u16(i ? b : a, half), tie), m, sh);
                    vst1q_u16(r + x0 + i, vmulq_n_u16(q, static_cast<uint16_t>(S)));
                }
            }
        } else {
            std::memcpy(r, v, 2 * size_t{pad});
            std::fill(causal, causal + 2 * blocks, uint8_t{0});
        }
        for (uint32_t bx = 0; bx < blocks; ++bx) {
            const uint32_t x0 = bx * kBlock, n = std::min<uint32_t>(kBlock, w - x0);
            const int s = idx[bx];
            const uint32_t S = t.steps[s];
            uint32x4_t total = vdupq_n_u32(0);
            for (int i = 0; i < 16; i += 8) {
                const uint16_t *rr = r + x0 + i, *uu = ru + x0 + i;
                uint16x8_t pred = y ? vrshrq_n_u16(vaddq_u16(vaddq_u16(vld1q_u16(rr - 1), vld1q_u16(uu)),
                                                             vaddq_u16(vld1q_u16(uu - 1), vld1q_u16(uu + 1))), 2)
                                    : vld1q_u16(rr - 1);
                if (x0 + i == 0) pred = vsetq_lane_u16(static_cast<uint16_t>(y ? ru[0] : first), pred, 0);
                uint16x8_t val = vld1q_u16(rr);
                if (S != 1) {
                    const uint16x4_t m = vdup_n_u16(static_cast<uint16_t>(t.recip[s]));
                    const int16x8_t sh = vdupq_n_s16(static_cast<int16_t>(1 - t.log[s]));
                    pred = divide(vaddq_u16(pred, vdupq_n_u16(static_cast<uint16_t>(S / 2))), m, sh);
                    val = divide(val, m, sh);  // exact multiple of S
                }
                const int16x8_t e = vreinterpretq_s16_u16(vsubq_u16(val, pred));
                const uint16x8_t z = vreinterpretq_u16_s16(veorq_s16(vshlq_n_s16(e, 1), vshrq_n_s16(e, 15)));
                total = vpadalq_u16(total, z);
                vst1q_u32(u + i, vmovl_u16(vget_low_u16(z)));
                vst1q_u32(u + i + 4, vmovl_high_u16(z));
            }
            int64_t sum = vaddvq_u32(total);
            if (n != kBlock) {
                sum = 0;
                for (uint32_t i = 0; i < n; ++i) sum += u[i];
            }
            const int k = blockK6(y ? prev[bx] : -1, bx ? cur[bx - 1] : -1, riceInit, S);
            if (y) putStep(bw, causal[bx], s, t);
            putBlock(bw, u, static_cast<int>(n), k);
            cur[bx] = n == kBlock ? sum * S : sum * S * kBlock / n;
        }
        if (recon) std::memcpy(recon + size_t{y} * w, r, 2 * size_t{w});
        std::swap(prev, cur);
        std::swap(v, vu);
        std::swap(r, ru);
    }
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
    thread_local std::vector<uint16_t> planes, rec;
    planes.resize(4 * n);
    uint16_t mx = maxSample;
    for (uint32_t y = 0; y < th; ++y)
        for (int py = 0; py < 2; ++py) {
            const uint16_t* src = j.raw + (2 * size_t{ty + y} + py) * j.stride + 2 * tx;
            uint16_t* a = planes.data() + 2 * py * n + size_t{y} * tw;
            uint16_t* b = a + n;
            uint32_t x = 0;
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
#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(CRAW_SCALAR_CODEC6)
        if (j.d->bitDepth <= 14)
            encodePlane6Neon(bw, planes.data() + c * n, tw, th, first, j.riceInit, t, recon ? rec.data() + c * n : nullptr);
        else
#endif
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
