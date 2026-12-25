// SPDX-License-Identifier: Apache-2.0
// CineForm (CFHD) intra YUV 4:2:2 10-bit Vulkan compute encoder (MoltenVK on
// the Mac; Android in the app via app/src/main/cpp/cfhd). Output samples are byte-identical to cfhd_ref
// encodeSample with Params::chunk = kChunk.
#pragma once
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

// Not forward-declared: VkPipelineCache is a pointer on 64-bit but a uint64_t on 32-bit.
#include <vulkan/vulkan_core.h>

struct AHardwareBuffer;

namespace cfhd {

constexpr int kChunk = 4096;  // coefficients per entropy chunk (entropy.comp CHUNK)

// kWavelet: wavelet.comp, or its -DINPUT_P210 build when EncoderConfig::p210.
enum CfhdShader { kWavelet = 0, kCount, kScan, kZero, kLowpass, kWrite, kShaderCount };

struct EncoderConfig {
    int width = 0, height = 0;  // width % 16 == 0, height % 8 == 0
    bool p210 = false;          // input = the app's P210 staging frame (uploadP210)
    bool chroma420 = false;     // with p210: P010 staging (one U,V row per two luma rows, repeated)
    bool passTimes = false;     // GPU timestamp after every stage (EncodeTimes::passMs)
    // Output buffer size to start with; 0 = 3 bytes/pixel + headers (above any
    // measured sample). A larger sample grows it to the hard bound and the
    // frame is encoded again.
    size_t initialCapBytes = 0;
    const uint32_t* spv[kShaderCount] = {};
    size_t spvBytes[kShaderCount] = {};
    // Optional pipeline cache, used only inside create(): load may return null; save runs after the compile.
    std::function<VkPipelineCache(VkPhysicalDevice, VkDevice)> loadCache;
    std::function<void(VkDevice, VkPipelineCache)> saveCache;
};

struct EncodeTimes {
    double gpuMs = 0, wallMs = 0;
    double passMs[7] = {};  // with passTimes: wavelet L1, L2, L3, count, scan, zero+lowpass, write
    int passes = 0;
};

class Encoder {
public:
    static Encoder* create(const EncoderConfig& cfg, std::string* err);
    virtual ~Encoder() = default;
    // Planar 10-bit input in uint16: Y (w x h), Cb and Cr (w/2 x h), tight.
    virtual void uploadPlanar(const uint16_t* y, const uint16_t* cb, const uint16_t* cr) = 0;
    // P210 (p210 config): Y rows, then one interleaved U,V row per luma row,
    // 10 bits in the high bits of each uint16; byte strides.
    // With chroma420 the UV plane has height / 2 rows (P010).
    virtual void uploadP210(const uint8_t* y, size_t yStride, const uint8_t* uv, size_t uvStride) = 0;
    // Android zero-copy input: the next encode reads this tight P210 / P010
    // BLOB AHardwareBuffer (imported once per buffer, cached). False = not
    // available; the caller uploads instead.
    virtual bool useInputAhb(AHardwareBuffer*, std::string*) { return false; }
    // Encodes the uploaded frame at SDK quality 1..6; appends one sample.
    virtual bool encode(int quality, std::vector<uint8_t>& out, EncodeTimes* t, std::string* err) = 0;
    // Same into dst (one copy). cap >= maxSampleBytes().
    virtual bool encodeInto(int quality, uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t,
                            std::string* err) = 0;
    virtual size_t maxSampleBytes() const = 0;  // current capacity (grows on overflow)
    virtual int grows() const = 0;              // times the output buffer grew
    virtual double pipelineMs() const = 0;      // time create() spent compiling
    virtual const char* deviceName() const = 0;
    // Called inside encode / encodeInto once the GPU has read the input (wavelet
    // level 1 done): from then on the caller may reuse the input buffer.
    std::function<void()> onInputConsumed;
};

}  // namespace cfhd
