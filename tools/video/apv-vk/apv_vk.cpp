// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan encoder CLI (Mac/MoltenVK and Android, headless).
// usage: apv_vk in.yuv W H FRAMES QP out.apv [shaderDir] [repeats] [p010]
// input: yuv422p10le, or p010le with "p010" (the app's camera format), p210le with "p210".
// APV_AHB=1 (Android, p010/p210): read the frame from an AHardwareBuffer, as the recorder does.
// APV_SLOT_WORDS = starting output words per block (tests the growth path).
#define APV_NO_MAIN
#include "apv_encoder.h"
#include "apv_ref.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#ifdef __ANDROID__
#include <android/hardware_buffer.h>
#endif

namespace apv { Frame422 loadPadded(const uint16_t* yuv, int w, int h); }

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s in.yuv W H FRAMES QP out.apv [shaderDir] [repeats] [p010]\n", argv[0]); return 2; }
    int w = atoi(argv[2]), h = atoi(argv[3]), nFrames = atoi(argv[4]), q = atoi(argv[5]);
    std::string sdir = argc > 7 ? argv[7] : ".";
    int repeats = argc > 8 ? atoi(argv[8]) : 1;
    bool p210 = argc > 9 && std::string(argv[9]) == "p210";
    bool p010 = p210 || (argc > 9 && std::string(argv[9]) == "p010");
    const std::string fmt = p210 ? "_p210.spv" : p010 ? "_p010.spv" : ".spv";
    const std::string name = sdir + "/encode" + fmt;
    apv::EncoderConfig cfg;
    cfg.width = w; cfg.height = h; cfg.p010 = p010; cfg.chroma422 = p210;
    if (const char* sw = getenv("APV_SLOT_WORDS")) cfg.slotWords = atoi(sw);
    std::ifstream f(name, std::ios::binary);
    if (!f) { fprintf(stderr, "missing %s\n", name.c_str()); return 1; }
    std::vector<char> code(std::istreambuf_iterator<char>(f), {});
    cfg.spv = reinterpret_cast<const uint32_t*>(code.data());
    cfg.spvBytes = code.size();
    // APV_PASSES=1 / 2 forces the shape; default: chosen by GPU, as in the app.
    std::ifstream fd(sdir + "/dct" + fmt, std::ios::binary), fc(sdir + "/code" + fmt, std::ios::binary);
    std::vector<char> dct(std::istreambuf_iterator<char>(fd), {}), coder(std::istreambuf_iterator<char>(fc), {});
    if (!dct.empty() && !coder.empty()) {
        cfg.dctSpv = reinterpret_cast<const uint32_t*>(dct.data());
        cfg.dctSpvBytes = dct.size();
        cfg.codeSpv = reinterpret_cast<const uint32_t*>(coder.data());
        cfg.codeSpvBytes = coder.size();
    }
    if (const char* n = getenv("APV_PASSES"))
        cfg.passes = atoi(n) == 2 ? apv::EncoderConfig::Passes::Two : apv::EncoderConfig::Passes::One;
    std::string err;
    apv::Encoder* enc = apv::Encoder::create(cfg, &err);
    if (!enc) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "GPU: %s, %d pass(es)\n", enc->deviceName(), enc->passes());
    FILE* fi = fopen(argv[1], "rb");
    FILE* fo = fopen(argv[6], "wb");
    if (!fi || !fo) { perror("open"); return 1; }
    std::vector<uint16_t> in(p010 && !p210 ? (size_t)w * h * 3 / 2 : (size_t)w * h * 2);
    double gpu = 0, wall = 0, gpuMax = 0;
    int grows = 0;
    int runs = 0, done = 0;
    size_t total = 0;
    for (; done < nFrames && fread(in.data(), 2, in.size(), fi) == in.size(); ++done) {
        if (p010) {
            const uint8_t* y = reinterpret_cast<const uint8_t*>(in.data());
            enc->uploadP010(y, size_t(w) * 2, y + size_t(w) * 2 * h, size_t(w) * 2);
        } else {
            apv::Frame422 f = apv::loadPadded(in.data(), w, h);
            enc->uploadPlanar(f.y.data(), f.cb.data(), f.cr.data());
        }
#ifdef __ANDROID__
        AHardwareBuffer* ahb = nullptr;
        if (p010 && getenv("APV_AHB")) {
            AHardwareBuffer_Desc d{};
            d.width = uint32_t(in.size() * 2); d.height = d.layers = 1;
            d.format = AHARDWAREBUFFER_FORMAT_BLOB;
            d.usage = AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER | AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN;
            void* m = nullptr;
            if (AHardwareBuffer_allocate(&d, &ahb) || AHardwareBuffer_lock(ahb, AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN, -1, nullptr, &m)) {
                fprintf(stderr, "AHB alloc failed\n"); return 1;
            }
            memcpy(m, in.data(), in.size() * 2);
            AHardwareBuffer_unlock(ahb, nullptr);
        }
#endif
        std::vector<uint8_t> au;
        for (int rep = 0; rep < repeats; ++rep) {
            au.clear();
            apv::EncodeTimes t;
#ifdef __ANDROID__
            if (ahb && !enc->useInputAhb(ahb, &err)) { fprintf(stderr, "AHB import: %s\n", err.c_str()); return 1; }
#endif
            if (!enc->encode(q, au, &t, &err)) { fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
            grows += t.grows;
            if (rep > 0 || repeats == 1) { gpu += t.gpuMs; wall += t.wallMs; gpuMax = std::max(gpuMax, t.gpuMs); runs++; }
        }
        fwrite(au.data(), 1, au.size(), fo);
        total += au.size();
    }
    fprintf(stderr, "%d frames, %zu bytes | GPU %.2f ms/frame (max %.2f), wall %.2f | grows %d, GPU memory %.1f MB\n", done, total,
            runs ? gpu / runs : 0.0, gpuMax, runs ? wall / runs : 0.0, grows, enc->gpuBytes() / 1e6);
    fclose(fi); fclose(fo);
    delete enc;
    return 0;
}
