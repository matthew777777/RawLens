// SPDX-License-Identifier: Apache-2.0
//
// Codec 6, CRAW Live VL (SPEC 3.11). Included by Decoder.cpp inside
// namespace craw::{anonymous}.

constexpr uint32_t kMaxKnots = 63, kMaxStep = 4095;

struct StepTable {
    std::vector<uint8_t> index;        // level -> 0 (step 1) or knot number 1..count
    uint32_t steps[kMaxKnots + 1] = {1};
    uint64_t recip[kMaxKnots + 1] = {0};  // floor(a / S) = a * recip >> 40 for a < 2^20
    uint32_t count = 0;

    // `p` points at the knot table; returns its size in bytes.
    size_t parse(const uint8_t* p, size_t size, int bitDepth) {
        if (size < 4) throw DecodeError("craw: truncated step table");
        count = rd16(p);
        if (count > kMaxKnots || size - 4 < 4 * size_t{count}) throw DecodeError("craw: bad step table");
        const uint32_t levels = 1u << bitDepth;
        if (rd16(p + 2) >= levels) throw DecodeError("craw: bad white level");
        index.resize(levels);
        uint32_t from = 0;
        recip[0] = uint64_t{1} << 40;
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t level = rd16(p + 4 + 4 * i), step = rd16(p + 6 + 4 * i);
            if (level >= levels || (i && level <= from) || step < 1 || step > kMaxStep)
                throw DecodeError("craw: bad step table");
            std::fill(index.begin() + from, index.begin() + level, static_cast<uint8_t>(i));
            from = level;
            steps[i + 1] = step;
            recip[i + 1] = (uint64_t{1} << 40) / step + 1;
        }
        std::fill(index.begin() + from, index.end(), static_cast<uint8_t>(count));
        return 4 + 4 * size_t{count};
    }
};

// MSB-first reader that refills 8 bytes at a time away from the end.
class FastBits {
public:
    FastBits(const uint8_t* p, size_t n) : p_(p), end_(p + n), left_(static_cast<int64_t>(n) * 8) {}

    void refill() {  // at least 56 valid bits afterwards (zeros past the end)
        if (end_ - p_ >= 8) {
            uint64_t v;
            std::memcpy(&v, p_, 8);
            if constexpr (std::endian::native == std::endian::little) v = __builtin_bswap64(v);
            acc_ |= v >> n_;
            const int bytes = (63 - n_) >> 3;
            p_ += bytes;
            n_ += 8 * bytes;
        } else {
            for (; n_ <= 56; n_ += 8) acc_ |= uint64_t{p_ < end_ ? *p_++ : uint8_t{0}} << (56 - n_);
        }
    }
    // Needs up to 49 bits: call refill() first.
    uint32_t rice(int k) {
        const int z = acc_ ? std::countl_zero(acc_) : 64;
        if (z < kRiceLimit) [[likely]] {
            acc_ <<= z + 1;
            const uint32_t low = k ? static_cast<uint32_t>(acc_ >> (64 - k)) : 0;
            acc_ <<= k;
            take(z + 1 + k);
            return static_cast<uint32_t>(z) << k | low;
        }
        if (z != kRiceLimit) overrun_ = true;
        const uint32_t u = static_cast<uint32_t>(acc_ << (kRiceLimit + 1) >> (64 - kEscapeBits));
        acc_ <<= kRiceLimit + 1 + kEscapeBits;
        take(kRiceLimit + 1 + kEscapeBits);
        return u;
    }
    uint32_t bits(int c) {  // 1..32, after refill()
        const uint32_t v = static_cast<uint32_t>(acc_ >> (64 - c));
        acc_ <<= c;
        take(c);
        return v;
    }
    bool bad() const { return overrun_ || left_ < 0; }

private:
    void take(int c) { n_ -= c; left_ -= c; }
    const uint8_t* p_;
    const uint8_t* end_;
    int64_t left_;
    uint64_t acc_ = 0;
    int n_ = 0;
    bool overrun_ = false;
};

// One cell plane. Samples are range-checked per block before they are used
// as a table index or a predictor.
void decodePlane6(const uint8_t* d, size_t len, uint32_t w, uint32_t h, int bitDepth, uint32_t riceInit,
                  const StepTable& t, int32_t* out) {
    FastBits br(d, len);
    const uint32_t blocks = (w + kBlock - 1) / kBlock;
    const uint32_t maxv = (1u << bitDepth) - 1;
    thread_local std::vector<int64_t> sums;
    sums.assign(2 * size_t{blocks}, -1);
    int64_t *prev = sums.data(), *cur = prev + blocks;
    for (uint32_t y = 0; y < h; ++y) {
        int32_t* r = out + size_t{y} * w;
        const int32_t* up = y ? r - w : r;
        int32_t L = 0;
        for (uint32_t bx = 0; bx < blocks; ++bx) {
            const uint32_t x0 = bx * kBlock, n = std::min<uint32_t>(kBlock, w - x0);
            uint32_t s = 0;
            br.refill();
            if (y) {
                uint32_t sum = 0;
                for (uint32_t x = x0; x < x0 + n; ++x) sum += static_cast<uint32_t>(up[x]);
                s = t.index[n == kBlock ? sum >> 4 : sum / n];
                if (t.steps[s] != 1 && br.bits(1)) {
                    s = br.bits(6);
                    if (s > t.count) throw DecodeError("craw: bad block step");
                }
            }
            const int32_t S = static_cast<int32_t>(t.steps[s]), half = S / 2;
            const uint64_t m = t.recip[s];
            int64_t a = y ? prev[bx] : -1, b = bx ? cur[bx - 1] : -1;
            a = a >= 0 && b >= 0 ? a + b : a >= 0 ? 2 * a : b >= 0 ? 2 * b : int64_t{riceInit} * 2 * kBlock;
            const uint64_t v = (static_cast<uint64_t>(S == 1 ? a : a / S) * 11) >> 4;
            const int k = std::min(static_cast<int>(std::bit_width((v >> 5) + 1)) - 1, kMaxBlockK);
            int64_t total = 0;
            uint32_t bad = 0;
            for (uint32_t x = x0; x < x0 + n; ++x) {
                int32_t pred;
                if (y == 0) pred = x ? L : 1 << (bitDepth - 1);
                else if (x == 0) pred = up[0];
                else pred = (L + up[x] + up[x - 1] + up[x + 1 < w ? x + 1 : x] + 2) >> 2;
                br.refill();
                const uint32_t u = br.rice(k);
                total += u;
                const int32_t q = S == 1 ? pred : static_cast<int32_t>((static_cast<uint64_t>(pred + half) * m) >> 40);
                const int64_t val = (int64_t{q} + unzig(u)) * S;
                bad |= val < 0 || val > maxv;
                r[x] = L = static_cast<int32_t>(val) & 0xFFFF;  // keeps a bad block in range until the check
            }
            if (bad || br.bad()) throw DecodeError("craw: corrupt live VL data");
            cur[bx] = total * S * kBlock / n;
        }
        std::swap(prev, cur);
    }
}

void decodeNoiseLive(const uint8_t* d, size_t len, uint32_t w, uint32_t h, const FrameInfo& f, const StepTable& t,
                     int32_t* planes) {
    if (len < 13) throw DecodeError("craw: truncated live VL tile");
    size_t pos = 13;
    for (int c = 0; c < 4; ++c) {
        const size_t size = c < 3 ? rd32(d + 1 + 4 * c) : len - pos;
        if (size > len - pos) throw DecodeError("craw: bad live VL stream length");
        decodePlane6(d + pos, size, w, h, f.bitDepth, f.riceInit, t, planes + c * size_t{w} * h);
        pos += size;
    }
}
