// SPDX-License-Identifier: Apache-2.0
// APV (RFC 9924) 422-10 intra encoder, CPU reference.
// Written from the RFC text; no FFmpeg/OpenAPV code. Forward transform and
// quantiser are encoder choices (HEVC-style integer DCT + dead-zone quant);
// the reconstruction mirrors RFC 9924 sec 6.3 bit-exactly.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>
#include <algorithm>

namespace apv {

static const int kScan[64] = {
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63};

static const int kT[8][8] = {  // kT[k][n]: basis k at sample n
    {64, 64, 64, 64, 64, 64, 64, 64},
    {89, 75, 50, 18, -18, -50, -75, -89},
    {84, 35, -35, -84, -84, -35, 35, 84},
    {75, -18, -89, -50, 50, 89, 18, -75},
    {64, -64, -64, 64, 64, -64, -64, 64},
    {50, -89, 18, 75, -75, -18, 89, -50},
    {35, -84, 84, -35, -35, 84, -84, 35},
    {18, -50, 75, -89, 89, -75, 50, -18}};

static const int kLevelScale[6] = {40, 45, 51, 57, 64, 71};
// 2^19 / (16 * kLevelScale) to 10 bits (within 0.08 %): |c| <= 2^14, so
// |c| * scale + offset stays below 2^24 and the GPU can use exact float maths.
static const int kQuantScale[6] = {819, 728, 643, 575, 512, 455};
static constexpr int kQuantShift = 11;  // + qp / 6

constexpr int kBitDepth = 10;

struct Bits {
    std::vector<uint8_t> buf;
    uint64_t acc = 0;
    int n = 0;
    void put(uint32_t v, int bits) {
        for (int i = bits - 1; i >= 0; --i) {
            acc = (acc << 1) | ((v >> i) & 1);
            if (++n == 8) { buf.push_back((uint8_t)acc); acc = 0; n = 0; }
        }
    }
    void align() { if (n) put(0, 8 - n); }
};

// RFC 9924 sec 7.2.4 (informative encoder for h(v)).
inline void putVlc(Bits& b, int s, int k) {
    static const int pre[3][2] = {{1, 0}, {0, 0}, {0, 1}};
    int v = std::min(2, std::max(0, s >> k));
    int cnt = 0, kk = k, r = s;
    while (r >= (1 << kk)) {
        r -= 1 << kk;
        b.put(cnt < 2 ? pre[v][cnt] : 0, 1);
        if (cnt >= 2) kk++;
        cnt++;
    }
    b.put(cnt < 2 ? pre[v][cnt] : 1, 1);
    if (kk > 0) b.put((uint32_t)r, kk);
}

// Forward: residual block (sample - 512) -> quantised levels (raster y*8+x).
inline void fwdQuant(const int res[64], int qp, int lvl[64]) {
    int tmp[64];
    // horizontal: shift1 = log2(8) + bitDepth - 9 = 4
    for (int y = 0; y < 8; ++y)
        for (int k = 0; k < 8; ++k) {
            int s = 0;
            for (int n = 0; n < 8; ++n) s += kT[k][n] * res[y * 8 + n];
            tmp[y * 8 + k] = (s + 8) >> 4;
        }
    const int qbits = kQuantShift + qp / 6;
    const int64_t off = (int64_t)171 << (qbits - 9);  // intra dead zone
    const int qs = kQuantScale[qp % 6];
    for (int x = 0; x < 8; ++x)
        for (int k = 0; k < 8; ++k) {
            int s = 0;
            for (int n = 0; n < 8; ++n) s += kT[k][n] * tmp[n * 8 + x];
            int c = (s + 256) >> 9;  // shift2 = log2(8) + 6
            int a = c < 0 ? -c : c;
            int l = (int)(((int64_t)a * qs + off) >> qbits);
            l = std::min(l, 32767);
            lvl[k * 8 + x] = c < 0 ? -l : l;
        }
}

// RFC 9924 sec 6.3: levels -> reconstructed residual + 512, clipped.
inline void dequantInv(const int lvl[64], int qp, int out[64]) {
    int d[64], g[64];
    const int bd1 = 8;
    for (int i = 0; i < 64; ++i) {
        int64_t v = (((int64_t)lvl[i] * 16 * kLevelScale[qp % 6]) << (qp / 6)) + (1 << (bd1 - 1));
        v >>= bd1;
        d[i] = (int)std::min<int64_t>(32767, std::max<int64_t>(-32768, v));
    }
    for (int x = 0; x < 8; ++x)
        for (int y = 0; y < 8; ++y) {
            int s = 0;
            for (int k = 0; k < 8; ++k) s += kT[k][y] * d[k * 8 + x];
            g[y * 8 + x] = (s + 64) >> 7;
        }
    const int bd2 = 20 - kBitDepth;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) {
            int s = 0;
            for (int k = 0; k < 8; ++k) s += kT[k][x] * g[y * 8 + k];
            int r = ((s + (1 << (bd2 - 1))) >> bd2) + (1 << (kBitDepth - 1));
            out[y * 8 + x] = std::min(1023, std::max(0, r));
        }
}

struct EntropyState { int prevDC = 0, prevDcDiff = 20, prev1stAc = 0; };

inline void codeBlock(Bits& b, EntropyState& st, const int lvl[64]) {
    int dc = lvl[0];
    int diff = dc - st.prevDC;
    int ad = diff < 0 ? -diff : diff;
    putVlc(b, ad, std::min(5, std::max(0, st.prevDcDiff >> 1)));
    if (ad) b.put(diff < 0 ? 1 : 0, 1);
    st.prevDC = dc;
    st.prevDcDiff = ad;
    int pos = 1, prevRun = 0, prevLevel = st.prev1stAc;
    bool first = true;
    while (pos < 64) {
        int run = 0;
        while (pos + run < 64 && lvl[kScan[pos + run]] == 0) run++;
        putVlc(b, run, std::min(2, std::max(0, prevRun >> 2)));
        prevRun = run;
        pos += run;
        if (pos < 64) {
            int l = lvl[kScan[pos]];
            int a = l < 0 ? -l : l;
            putVlc(b, a - 1, std::min(4, std::max(0, prevLevel >> 2)));
            b.put(l < 0 ? 1 : 0, 1);
            prevLevel = a;
            if (first) { first = false; st.prev1stAc = a; }
            pos++;
        }
    }
}

struct Frame422 {  // MB-padded planes, 10-bit samples
    int w, h, pw, ph;  // pw/ph padded luma size (multiple of 16)
    std::vector<uint16_t> y, cb, cr;  // y: pw*ph, cb/cr: (pw/2)*ph
};

struct TileGrid {
    int wMbs, hMbs, tw, th, cols, rows;
};

inline TileGrid makeGrid(int w, int h, int tw = 0, int th = 0) {
    TileGrid g;
    g.wMbs = (w + 15) / 16;
    g.hMbs = (h + 15) / 16;
    g.tw = tw ? tw : std::max(16, (g.wMbs + 19) / 20);
    g.th = th ? th : std::max(8, (g.hMbs + 19) / 20);
    g.cols = (g.wMbs + g.tw - 1) / g.tw;
    g.rows = (g.hMbs + g.th - 1) / g.th;
    return g;
}

// Encodes one frame. recon (optional) receives the RFC reconstruction.
std::vector<uint8_t> encodeFrame(const Frame422& f, const TileGrid& g, const int qp[3],
                                 Frame422* recon);
std::vector<uint8_t> assembleFrame(const Frame422& f, const TileGrid& g, const int qp[3],
                                   const std::vector<std::vector<uint8_t>>& comps);
std::vector<uint8_t> wrapAu(const std::vector<uint8_t>& frame);
Frame422 loadPadded(const uint16_t* yuv, int w, int h);
void storeCropped(const Frame422& f, std::vector<uint16_t>& out);

}  // namespace apv
