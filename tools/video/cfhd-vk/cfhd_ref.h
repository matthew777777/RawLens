// CPU reference encoder for CineForm (CFHD) intra, YUV 4:2:2 10-bit,
// progressive. Bitstream layout, transform maths, quant tables and code tables
// follow the GoPro CineForm SDK (Apache-2.0 OR MIT); the coefficient output is
// checked against SDK streams (cfhd_model.py / cfhd_parse.py, 0 mismatches).
// The Vulkan encoder must produce byte-identical samples.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace cfhd {

// SDK quality levels: 1 LOW, 2 MEDIUM, 3 HIGH, 4 FILMSCAN1, 5 FILMSCAN2, 6 FILMSCAN3.
constexpr int kQualityDefault = 4;

struct Params {
    int width = 0;          // multiple of 16 (chroma width must split into 3 levels)
    int height = 0;         // multiple of 8
    int quality = kQualityDefault;
    // Coefficients per entropy chunk. 0 = one run over the whole band (SDK
    // behaviour). >0: zero runs are closed at every chunk boundary so chunks
    // can be coded independently on the GPU (decoders only see run codes).
    int chunk = 0;
};

// Quantizer of subband 1..9 (index 0 unused) for channel 0 (Y) or 1/2 (Cb/Cr).
int quantFor(int quality, int channel, int subband);

// One plane's wavelet bands: [0] = lowpass (level 3), [1..9] = quantized highpass.
struct PlaneBands {
    int w[10], h[10];
    std::vector<int16_t> band[10];
};

// Forward transform + quantization of one 10-bit plane (stride in samples).
void transformPlane(const uint16_t* src, int width, int height, size_t stride,
                    const int quant[10], PlaneBands& out);

// Coefficients per coded band row: the SDK keeps rows at a 16-byte pitch and
// codes the gap after the last column as zeros. Decoders (SDK, ffmpeg) count on
// it; it is only there when the frame width is not a multiple of 64.
inline int codedRow(int w) { return (w + 7) & ~7; }

// Entropy coded band body (between BAND_HEADER and BAND_TRAILER, padded to 32
// bits) of w x h coefficients. Chunks count coded (padded) coefficients.
void codeBand(const int16_t* coeffs, int w, int h, int chunk, std::vector<uint8_t>& out);

// Band sizes of one channel (0 = Y, 1/2 = chroma): dims[sb] = {w, h}, sb 0 = lowpass.
void bandDims(const Params& p, int channel, int dims[10][2]);

// Byte offsets inside a sample. Bands are in stream order: channel c (0 Y, 1 Cr,
// 2 Cb) subband sb (1..9) is index c * 9 + sb - 1.
struct Layout {
    size_t lowpassOff[3], lowpassBytes[3];  // big-endian int16 lowpass, zero padded to 4 bytes
    size_t bodyOff[27];                     // entropy coded band bodies
    size_t total;
};

// Writes every tag, index and size word of a sample into dst (dst == nullptr:
// layout only) for the given band body sizes in bytes (multiples of 4). The
// lowpass data and the band bodies are left untouched: the GPU writes those.
Layout writeHeaders(const Params& p, const uint32_t bodyBytes[27], uint8_t* dst);

// Whole sample. Planes are planar 10-bit (values 0..1023) in uint16.
// chromaStride is in samples; chroma planes are width/2 x height.
std::vector<uint8_t> encodeSample(const Params& p,
                                  const uint16_t* y, size_t yStride,
                                  const uint16_t* cb, const uint16_t* cr, size_t cStride);

}  // namespace cfhd
