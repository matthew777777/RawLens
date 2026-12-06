// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan compute encoder library (Mac/MoltenVK, Android).
// Shared by the CLI host (apv_vk.cpp) and the app (cpp/apv/apv_jni.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace apv {

enum ApvShader { kDct = 0, kCount, kLayout, kWrite, kZero, kShaderCount };

struct EncoderConfig {
    int width = 0, height = 0;
    bool p010 = false;  // input: camera P010 (else planar 16-bit 4:2:2, MB-padded)
    // With p010: the UV plane has one interleaved row per luma row (true
    // 4:2:2, "P210"); spv[kDct] must then be the -DINPUT_P210 build.
    bool chroma422 = false;
    const uint32_t* spv[kShaderCount] = {};
    size_t spvBytes[kShaderCount] = {};
};

struct EncodeTimes { double gpuMs = 0, wallMs = 0; };

class Encoder {
public:
    static Encoder* create(const EncoderConfig& cfg, std::string* err);
    virtual ~Encoder() = default;
    // Planar 16-bit input (CLI): padded Y, Cb, Cr planes, tight, pw x ph.
    virtual void uploadPlanar(const uint16_t* y, const uint16_t* cb, const uint16_t* cr) = 0;
    // Camera P010 input: Y rows then interleaved UV rows (h/2), byte strides.
    virtual void uploadP010(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride) = 0;
    // Encodes the uploaded frame; appends one raw-bitstream unit
    // (au_size + access unit) to `out`. Returns false with err on failure.
    virtual bool encode(int qp, std::vector<uint8_t>& out, EncodeTimes* t, std::string* err) = 0;
    virtual const char* deviceName() const = 0;
};

// MP4 'apvC' payload after the FullBox header (Media3 adds version/flags):
// configurationVersion 1, one entry for the primary frame and its frame_info.
std::vector<uint8_t> apvDecoderConfig(int width, int height);

// On-device correctness check: CPU-reference encode of the same tight P010
// frame (w*h Y + w*h/2 UV, uint16) vs the GPU access unit. Returns one log
// line: MATCH, or MISMATCH with first differing byte (+ tile), plus input and
// output statistics (sample means, zero-byte share) to spot blank/grey output.
std::string selfCheckP010(const uint16_t* p010, int w, int h, int qp, const std::vector<uint8_t>& gpuAu, bool chroma422,
                          bool* match);

}  // namespace apv
