// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan compute encoder library (Mac/MoltenVK, Android).
// Shared by the CLI host (apv_vk.cpp) and the app (cpp/apv/apv_jni.cpp).
#pragma once
#include <vulkan/vulkan_core.h>
#include <functional>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

struct AHardwareBuffer;

namespace apv {

struct EncoderConfig {
    int width = 0, height = 0;
    bool p010 = false;  // input: camera P010 (else planar 16-bit 4:2:2, MB-padded)
    // With p010: the UV plane has one interleaved row per luma row (true
    // 4:2:2, "P210"); spv must then be the -DINPUT_P210 build.
    bool chroma422 = false;
    int slotWords = 16;     // output words reserved per 8x8 block; grows on overflow
    const uint32_t* spv = nullptr;  // encode.comp build matching the input format
    size_t spvBytes = 0;
    // The two-pass shape: dct_quant.comp writes the levels, the -DLEVELS_IN
    // build of encode.comp codes them. Same bytes out. Cheaper beside other
    // GPU work on Mali; slower on Adreno (more memory traffic), and the Adreno
    // 830 driver gets it wrong. Auto = two passes on Mali when both are given.
    const uint32_t* dctSpv = nullptr;
    size_t dctSpvBytes = 0;
    const uint32_t* codeSpv = nullptr;
    size_t codeSpvBytes = 0;
    enum class Passes { Auto, One, Two } passes = Passes::Auto;
    // Global priority of the encoder's queue (Android; the default when the
    // driver refuses it).
    enum class Priority { Default, High } priority = Priority::Default;
    // Pipeline cache owned by the caller's storage: load returns a cache for
    // this device (null = none), save is called once the pipelines exist. The
    // encoder destroys the cache object.
    std::function<VkPipelineCache(VkPhysicalDevice, VkDevice)> loadCache;
    std::function<void(VkDevice, VkPipelineCache)> saveCache;
};

struct EncodeTimes {
    double gpuMs = 0, wallMs = 0;
    int grows = 0;  // slot growths (extra encodes) this frame needed
};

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
    // Same, written straight into dst (one copy, no vectors). Fails with
    // "output buffer too small" when the sample does not fit cap.
    virtual bool encodeInto(int qp, uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t, std::string* err) = 0;
    // Android: encode the next frame straight from this tight P010/P210 BLOB
    // (imported once, cached) instead of uploadP010. False = not importable,
    // upload instead. Default: never.
    virtual bool useInputAhb(AHardwareBuffer*, std::string*) { return false; }
    // encodeInto in two halves, so the caller can do other work in between.
    // waitFd >= 0: a sync fence the GPU work writing the input signals; the
    // GPU waits for it, not the caller (the fd stays the caller's). Only with
    // useInputAhb input and canWaitFd(). Every successful submit needs a finish.
    virtual bool canWaitFd() const { return false; }
    virtual bool submit(int qp, int waitFd, std::string* err) = 0;
    // dst null: only wait until the GPU no longer uses the input.
    virtual bool finish(uint8_t* dst, size_t cap, size_t* written, EncodeTimes* t, std::string* err) = 0;
    virtual bool highPriority() const { return false; }
    virtual double pipelineMs() const { return 0; }  // time create() spent compiling
    // GPU memory this encoder holds (without imported input buffers).
    virtual size_t gpuBytes() const = 0;
    virtual const char* deviceName() const = 0;
    virtual int passes() const = 0;  // 1 or 2, see EncoderConfig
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
