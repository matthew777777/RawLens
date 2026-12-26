// CPU reference CFHD encoder. See cfhd_ref.h.
#include "cfhd_ref.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>

#include "cfhd_tables.h"

namespace cfhd {
namespace {

// Tag numbers (SDK codec.h CODEC_TAG_*). Optional tags are written negated.
enum : int {
    T_SAMPLE = 1, T_INDEX = 2, T_MARKER = 4, T_TRANSFORM_TYPE = 10, T_NUM_FRAMES = 11,
    T_NUM_CHANNELS = 12, T_NUM_WAVELETS = 13, T_NUM_SUBBANDS = 14, T_NUM_SPATIAL = 15,
    T_FIRST_WAVELET = 16, T_FRAME_WIDTH = 20, T_FRAME_HEIGHT = 21, T_FRAME_TRAILER = 24,
    T_LOWPASS_SUBBAND = 25, T_NUM_LEVELS = 26, T_LOWPASS_WIDTH = 27, T_LOWPASS_HEIGHT = 28,
    T_MARGIN_TOP = 29, T_MARGIN_BOTTOM = 30, T_MARGIN_LEFT = 31, T_MARGIN_RIGHT = 32,
    T_PIXEL_OFFSET = 33, T_QUANTIZATION = 34, T_PIXEL_DEPTH = 35, T_WAVELET_TYPE = 37,
    T_WAVELET_NUMBER = 38, T_WAVELET_LEVEL = 39, T_NUM_BANDS = 40, T_HIGHPASS_WIDTH = 41,
    T_HIGHPASS_HEIGHT = 42, T_LOWPASS_BORDER = 43, T_HIGHPASS_BORDER = 44, T_LOWPASS_SCALE = 45,
    T_LOWPASS_DIVISOR = 46, T_BAND_NUMBER = 48, T_BAND_WIDTH = 49, T_BAND_HEIGHT = 50,
    T_BAND_SUBBAND = 51, T_BAND_ENCODING = 52, T_BAND_QUANTIZATION = 53, T_BAND_SCALE = 54,
    T_BAND_HEADER = 55, T_BAND_TRAILER = 56, T_CHANNEL = 62, T_INTERLACED_FLAGS = 63,
    T_PROTECTION_FLAGS = 64, T_PICTURE_ASPECT_X = 65, T_PICTURE_ASPECT_Y = 66,
    T_SAMPLE_FLAGS = 68, T_FRAME_NUMBER = 69, T_PRECISION = 70, T_INPUT_FORMAT = 71,
    T_BAND_CODING_FLAGS = 72, T_VERSION = 79, T_QUALITY_L = 80, T_QUALITY_H = 81,
    T_PRESCALE_TABLE = 83, T_ENCODED_FORMAT = 84, T_FRAME_DISPLAY_HEIGHT = 85,
    T_ENCODED_COLORSPACE = 91,
    T_SUBBAND_SIZE = 0x2000, T_LEVEL_SIZE = 0x2100, T_SAMPLE_SIZE = 0x2200,
};
// Section markers the SDK writes (values of T_MARKER).
constexpr int kMarkChannel = 0x1A4A, kMarkLowpassStart = 0x0F0F, kMarkLowpassEnd = 0x1B4B,
              kMarkWavelet = 0x0D0D, kMarkBand = 0x0E0E, kMarkLevelEnd = 0x0C0C;

// Quant tables read from SDK streams (sdk_tool + parse.py), subbands 1..9.
const int kQuantY[7][9] = {
    {}, {64, 64, 48, 16, 16, 12, 128, 128, 192}, {48, 48, 32, 12, 12, 8, 64, 64, 96},
    {32, 32, 24, 8, 8, 6, 32, 32, 48}, {24, 24, 12, 6, 6, 3, 24, 24, 36},
    {16, 16, 8, 4, 4, 2, 8, 8, 12}, {16, 16, 8, 4, 4, 2, 6, 6, 9}};
const int kQuantC[7][9] = {
    {}, {64, 64, 48, 16, 16, 12, 128, 128, 192}, {48, 48, 32, 12, 12, 8, 64, 64, 128},
    {48, 48, 32, 12, 12, 8, 32, 32, 64}, {24, 24, 12, 6, 6, 3, 24, 24, 48},
    {16, 16, 8, 4, 4, 2, 8, 8, 16}, {16, 16, 8, 4, 4, 2, 6, 6, 12}};
// BAND_SCALE per subband and LOWPASS_SCALE per wavelet level, as the SDK writes them.
const int kBandScale[10] = {0, 32, 32, 16, 8, 8, 4, 2, 2, 1};
const int kLowpassScale[4] = {0, 4, 16, 64};

// 2/6 analysis of n samples (n even, >= 6) at stride xs. pre = 10-bit prescale
// (level 2): low = (a + b + 3) >> 2, highs from (x + 3) >> 2.
void filt26(const int32_t* x, ptrdiff_t xs, int n, bool pre,
            int32_t* low, ptrdiff_t ls, int32_t* high, ptrdiff_t hs, std::vector<int32_t>& tmp) {
    tmp.resize(n);
    int32_t* p = tmp.data();
    for (int i = 0; i < n; i++) p[i] = pre ? (x[i * xs] + 3) >> 2 : x[i * xs];
    const int h = n / 2;
    for (int i = 0; i < h; i++)
        low[i * ls] = pre ? (x[2 * i * xs] + x[(2 * i + 1) * xs] + 3) >> 2 : p[2 * i] + p[2 * i + 1];
    high[0] = (5 * p[0] - 11 * p[1] + 4 * p[2] + 4 * p[3] - p[4] - p[5] + 4) >> 3;
    for (int i = 1; i < h - 1; i++) {
        const int32_t lm = p[2 * i - 2] + p[2 * i - 1], lp = p[2 * i + 2] + p[2 * i + 3];
        high[i * hs] = ((lp - lm + 4) >> 3) + p[2 * i] - p[2 * i + 1];
    }
    const int m = n - 2;
    high[(h - 1) * hs] = (11 * p[m] - 5 * p[m + 1] - 4 * p[m - 1] - 4 * p[m - 2] + p[m - 3] + p[m - 4] + 4) >> 3;
}

int16_t quantize(int32_t v, int q) {
    if (q <= 1) return (int16_t)v;
    const int32_t mult = 65536 / q, mid = q / 2 - 1;
    const int32_t a = ((std::abs(v) + mid) * mult) >> 16;
    return (int16_t)(v < 0 ? -a : a);
}

// One spatial level: in (w x h) -> ll (w/2 x h/2) + bands 1..3 quantized.
void spatialLevel(const std::vector<int32_t>& in, int w, int h, bool pre, const int q[3],
                  std::vector<int32_t>& ll, std::vector<int16_t>* bands) {
    const int w2 = w / 2, h2 = h / 2;
    std::vector<int32_t> lo((size_t)w2 * h), hi((size_t)w2 * h), tmp;
    for (int y = 0; y < h; y++)
        filt26(&in[(size_t)y * w], 1, w, pre, &lo[(size_t)y * w2], 1, &hi[(size_t)y * w2], 1, tmp);
    ll.assign((size_t)w2 * h2, 0);
    std::vector<int32_t> b1((size_t)w2 * h2), b2((size_t)w2 * h2), b3((size_t)w2 * h2);
    for (int x = 0; x < w2; x++) {
        filt26(&lo[x], w2, h, false, &ll[x], w2, &b2[x], w2, tmp);   // vertical high of low = band 2
        filt26(&hi[x], w2, h, false, &b1[x], w2, &b3[x], w2, tmp);   // vertical low of high = band 1
    }
    const std::vector<int32_t>* src[3] = {&b1, &b2, &b3};
    for (int b = 0; b < 3; b++) {
        bands[b].resize((size_t)w2 * h2);
        for (size_t i = 0; i < bands[b].size(); i++) bands[b][i] = quantize((*src[b])[i], q[b]);
    }
}

struct BitWriter {
    std::vector<uint8_t>& out;
    uint64_t acc = 0;
    int n = 0;
    explicit BitWriter(std::vector<uint8_t>& o) : out(o) {}
    void put(uint32_t code, int size) {
        acc = (acc << size) | code;
        n += size;
        while (n >= 8) { out.push_back((uint8_t)(acc >> (n - 8))); n -= 8; }
        acc &= (1ull << n) - 1;
    }
    void flushWord() {  // zero pad to a 32-bit boundary (relative to the start of out)
        if (n) { out.push_back((uint8_t)(acc << (8 - n))); n = 0; acc = 0; }
        while (out.size() % 4) out.push_back(0);
    }
};

void putRun(BitWriter& bw, int count) {
    while (count > 0) {
        const int i = std::min(count, CFHD_RUN_LEN - 1);
        bw.put(kCfhdRun[i].bits, kCfhdRun[i].size);
        count -= kCfhdRun[i].count;
    }
}

// Tag writer. dst == nullptr only measures; otherwise every tag byte is written
// at its position and the regions skipped with skip() are left untouched.
struct Stream {
    uint8_t* d = nullptr;
    size_t pos = 0;
    void put4(size_t at, uint16_t t, uint16_t v) {
        if (!d) return;
        d[at] = t >> 8; d[at + 1] = t & 0xff; d[at + 2] = v >> 8; d[at + 3] = v & 0xff;
    }
    void tag(int t, int v) { put4(pos, (uint16_t)t, (uint16_t)v); pos += 4; }
    void opt(int t, int v) { tag(-t, v); }
    void skip(size_t n) { pos += n; }
    // Size chunk: returns the offset of its tag; patch with endChunk.
    size_t beginChunk() { size_t at = pos; tag(0, 0); return at; }
    void endChunk(size_t at, int kind, bool optional = true) {
        const size_t words = (pos - at - 4) / 4;
        const int t = kind | (int)((words >> 16) & 0xff);
        put4(at, (uint16_t)(optional ? -t : t), (uint16_t)(words & 0xffff));
    }
    void u32(uint32_t v) { put4(pos, (uint16_t)(v >> 16), (uint16_t)v); pos += 4; }
};

}  // namespace

int quantFor(int quality, int channel, int subband) {
    quality = std::clamp(quality, 1, 6);
    return (channel == 0 ? kQuantY : kQuantC)[quality][subband - 1];
}

void transformPlane(const uint16_t* src, int width, int height, size_t stride,
                    const int quant[10], PlaneBands& out) {
    std::vector<int32_t> cur((size_t)width * height), next;
    for (int y = 0; y < height; y++)
        for (int x = 0; x < width; x++) cur[(size_t)y * width + x] = src[y * stride + x];
    int w = width, h = height;
    // level 1 -> subbands 7..9, level 2 (prescaled) -> 4..6, level 3 -> 1..3
    for (int level = 1; level <= 3; level++) {
        const int first = 10 - 3 * level;
        const int q[3] = {quant[first], quant[first + 1], quant[first + 2]};
        spatialLevel(cur, w, h, level == 2, q, next, &out.band[first]);
        w /= 2; h /= 2;
        for (int b = 0; b < 3; b++) { out.w[first + b] = w; out.h[first + b] = h; }
        cur.swap(next);
    }
    out.w[0] = w; out.h[0] = h;
    out.band[0].resize(cur.size());
    for (size_t i = 0; i < cur.size(); i++) out.band[0][i] = (int16_t)cur[i];
}

void codeBand(const int16_t* c, int w, int h, int chunk, std::vector<uint8_t>& out) {
    const size_t base = out.size();
    BitWriter bw(out);
    int zeros = 0;
    const int row = codedRow(w), count = row * h;
    for (int i = 0; i < count; i++) {
        if (chunk > 0 && i % chunk == 0 && zeros) { putRun(bw, zeros); zeros = 0; }
        const int x = i % row, v = x < w ? c[i / row * w + x] : 0;
        if (v == 0) { zeros++; continue; }
        if (zeros) { putRun(bw, zeros); zeros = 0; }
        const uint32_t e = kCfhdValue[std::clamp(v, -1023, 1023) & 2047];
        bw.put(e & 0x7FFFFFF, (int)(e >> 27));
    }
    if (zeros) putRun(bw, zeros);
    bw.put(CFHD_BAND_END_CODE, CFHD_BAND_END_SIZE);
    // Pad relative to the band start (the band header before it is 4-byte aligned).
    if (bw.n) { out.push_back((uint8_t)(bw.acc << (8 - bw.n))); bw.n = 0; }
    while ((out.size() - base) % 4) out.push_back(0);
}

void bandDims(const Params& p, int channel, int dims[10][2]) {
    int w = channel ? p.width / 2 : p.width, h = p.height;
    for (int level = 1; level <= 3; level++) {
        w /= 2; h /= 2;
        for (int b = 0; b < 3; b++) { dims[10 - 3 * level + b][0] = w; dims[10 - 3 * level + b][1] = h; }
    }
    dims[0][0] = w; dims[0][1] = h;
}

Layout writeHeaders(const Params& p, const uint32_t bodyBytes[27], uint8_t* dst) {
    Layout L{};
    Stream s;
    s.d = dst;
    s.tag(T_SAMPLE, 9);
    s.tag(T_INDEX, 3);
    const size_t indexAt = s.pos;
    for (int c = 0; c < 3; c++) s.u32(0);
    s.tag(T_TRANSFORM_TYPE, 0);
    s.tag(T_NUM_FRAMES, 1);
    s.tag(T_NUM_CHANNELS, 3);
    s.opt(T_INPUT_FORMAT, 12);
    s.tag(T_ENCODED_FORMAT, 1);
    s.opt(T_ENCODED_COLORSPACE, 2);
    s.tag(T_NUM_WAVELETS, 3);
    s.tag(T_NUM_SUBBANDS, 10);
    s.tag(T_NUM_SPATIAL, 2);
    s.tag(T_FIRST_WAVELET, 3);
    s.tag(T_FRAME_WIDTH, p.width);
    s.tag(T_FRAME_HEIGHT, p.height);
    s.opt(T_FRAME_NUMBER, 1);
    s.tag(T_PRECISION, 10);
    s.opt(T_FRAME_DISPLAY_HEIGHT, p.height);
    s.opt(T_VERSION, 0xA100);
    s.opt(T_QUALITY_L, p.quality);
    s.opt(T_QUALITY_H, 0);
    s.opt(T_PRESCALE_TABLE, 0x2000);
    const size_t sampleChunk = s.beginChunk();
    s.opt(T_INTERLACED_FLAGS, 0);
    s.opt(T_PROTECTION_FLAGS, 0);
    int ax = p.width, ay = p.height;  // square pixels: picture aspect = reduced w:h
    for (int a = ax, b = ay; b;) { const int t = a % b; a = b; b = t; if (!b) { ax /= a; ay /= a; } }
    s.opt(T_PICTURE_ASPECT_X, ax);
    s.opt(T_PICTURE_ASPECT_Y, ay);
    s.tag(T_SAMPLE_FLAGS, 1);

    for (int c = 0; c < 3; c++) {
        if (c > 0) { s.tag(T_SAMPLE, 3); s.tag(T_CHANNEL, c); }
        const size_t chStart = s.pos;
        int dims[10][2];
        bandDims(p, c, dims);
        s.tag(T_MARKER, kMarkChannel);
        s.tag(T_LOWPASS_SUBBAND, 0);
        s.tag(T_NUM_LEVELS, 3);
        s.tag(T_LOWPASS_WIDTH, dims[0][0]);
        s.tag(T_LOWPASS_HEIGHT, dims[0][1]);
        s.tag(T_MARGIN_LEFT, 0);
        s.tag(T_MARGIN_TOP, 0);
        s.tag(T_MARGIN_RIGHT, 0);
        s.tag(T_MARGIN_BOTTOM, 0);
        s.tag(T_PIXEL_OFFSET, 0);
        s.tag(T_QUANTIZATION, 1);
        s.tag(T_PIXEL_DEPTH, 16);
        size_t ck = s.beginChunk();
        s.tag(T_MARKER, kMarkLowpassStart);
        L.lowpassOff[c] = s.pos;
        L.lowpassBytes[c] = ((size_t)dims[0][0] * dims[0][1] * 2 + 3) & ~(size_t)3;
        s.skip(L.lowpassBytes[c]);
        s.tag(T_MARKER, kMarkLowpassEnd);
        s.endChunk(ck, T_SUBBAND_SIZE);

        for (int level = 3; level >= 1; level--) {
            const int first = 10 - 3 * level;
            s.tag(T_MARKER, kMarkWavelet);
            s.tag(T_WAVELET_TYPE, level == 1 ? 5 : 3);
            s.tag(T_WAVELET_NUMBER, level);
            s.tag(T_WAVELET_LEVEL, level);
            s.tag(T_NUM_BANDS, 4);
            s.tag(T_HIGHPASS_WIDTH, dims[first][0]);
            s.tag(T_HIGHPASS_HEIGHT, dims[first][1]);
            s.tag(T_LOWPASS_BORDER, 0);
            s.tag(T_HIGHPASS_BORDER, 0);
            s.tag(T_LOWPASS_SCALE, kLowpassScale[level]);
            s.tag(T_LOWPASS_DIVISOR, 0);
            const size_t lv = s.beginChunk();
            for (int b = 0; b < 3; b++) {
                const int sb = first + b;
                s.tag(T_MARKER, kMarkBand);
                s.tag(T_BAND_NUMBER, b + 1);
                s.tag(T_BAND_CODING_FLAGS, 1);
                s.tag(T_BAND_WIDTH, dims[sb][0]);
                s.tag(T_BAND_HEIGHT, dims[sb][1]);
                s.tag(T_BAND_SUBBAND, sb);
                s.tag(T_BAND_ENCODING, 3);
                s.tag(T_BAND_QUANTIZATION, quantFor(p.quality, c, sb));
                s.tag(T_BAND_SCALE, kBandScale[sb]);
                ck = s.beginChunk();
                s.tag(T_BAND_HEADER, 0);
                L.bodyOff[c * 9 + sb - 1] = s.pos;
                s.skip(bodyBytes[c * 9 + sb - 1]);
                s.tag(T_BAND_TRAILER, 0);
                s.endChunk(ck, T_SUBBAND_SIZE);
            }
            s.tag(T_MARKER, kMarkLevelEnd);
            s.endChunk(lv, T_LEVEL_SIZE);
        }
        const uint32_t size = (uint32_t)(s.pos - chStart);
        s.put4(indexAt + 4 * c, (uint16_t)(size >> 16), (uint16_t)size);
    }
    s.tag(T_FRAME_TRAILER, 0);
    s.endChunk(sampleChunk, T_SAMPLE_SIZE);
    L.total = s.pos;
    return L;
}

std::vector<uint8_t> encodeSample(const Params& p, const uint16_t* y, size_t yStride,
                                  const uint16_t* cb, const uint16_t* cr, size_t cStride) {
    PlaneBands pb[3];
    std::vector<uint8_t> body[27];
    uint32_t bodyBytes[27];
    for (int c = 0; c < 3; c++) {
        // Channel order is Y, Cr, Cb (what ffmpeg's cfhd encoder writes and its
        // decoder reads; the SDK's YU64 input carries Cr in the first chroma slot).
        int quant[10] = {1};
        for (int sb = 1; sb <= 9; sb++) quant[sb] = quantFor(p.quality, c, sb);
        transformPlane(c == 0 ? y : (c == 1 ? cr : cb), c ? p.width / 2 : p.width, p.height,
                       c ? cStride : yStride, quant, pb[c]);
        for (int sb = 1; sb <= 9; sb++) {
            std::vector<uint8_t>& o = body[c * 9 + sb - 1];
            codeBand(pb[c].band[sb].data(), pb[c].w[sb], pb[c].h[sb], p.chunk, o);
            bodyBytes[c * 9 + sb - 1] = (uint32_t)o.size();
        }
    }
    const Layout L = writeHeaders(p, bodyBytes, nullptr);
    std::vector<uint8_t> out(L.total, 0);
    writeHeaders(p, bodyBytes, out.data());
    for (int c = 0; c < 3; c++) {
        uint8_t* d = out.data() + L.lowpassOff[c];
        for (int16_t v : pb[c].band[0]) { *d++ = (uint16_t)v >> 8; *d++ = (uint16_t)v & 0xff; }
    }
    for (int b = 0; b < 27; b++)
        if (bodyBytes[b]) memcpy(out.data() + L.bodyOff[b], body[b].data(), bodyBytes[b]);
    return out;
}

}  // namespace cfhd
