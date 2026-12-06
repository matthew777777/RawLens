// SPDX-License-Identifier: Apache-2.0
// APV 422-10 Vulkan encoder CLI (Mac/MoltenVK and Android, headless).
// usage: apv_vk in.yuv W H FRAMES QP out.apv [shaderDir] [repeats] [p010]
// input: yuv422p10le, or p010le with "p010" (the app's camera format), p210le with "p210".
#define APV_NO_MAIN
#include "apv_encoder.h"
#include "apv_ref.h"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

namespace apv { Frame422 loadPadded(const uint16_t* yuv, int w, int h); }

int main(int argc, char** argv) {
    if (argc < 7) { fprintf(stderr, "usage: %s in.yuv W H FRAMES QP out.apv [shaderDir] [repeats] [p010]\n", argv[0]); return 2; }
    int w = atoi(argv[2]), h = atoi(argv[3]), nFrames = atoi(argv[4]), q = atoi(argv[5]);
    std::string sdir = argc > 7 ? argv[7] : ".";
    int repeats = argc > 8 ? atoi(argv[8]) : 1;
    bool p210 = argc > 9 && std::string(argv[9]) == "p210";
    bool p010 = p210 || (argc > 9 && std::string(argv[9]) == "p010");
    const char* names[apv::kShaderCount] = {p210 ? "dct_quant_p210.spv" : p010 ? "dct_quant_p010.spv" : "dct_quant.spv", "entropy_count.spv",
                                            "layout.spv", "entropy_write.spv", "entropy_zero.spv"};
    std::vector<std::vector<char>> code(apv::kShaderCount);
    apv::EncoderConfig cfg;
    cfg.width = w; cfg.height = h; cfg.p010 = p010; cfg.chroma422 = p210;
    for (int i = 0; i < apv::kShaderCount; ++i) {
        std::ifstream f(sdir + "/" + names[i], std::ios::binary);
        if (!f) { fprintf(stderr, "missing %s\n", names[i]); return 1; }
        code[i].assign(std::istreambuf_iterator<char>(f), {});
        cfg.spv[i] = reinterpret_cast<const uint32_t*>(code[i].data());
        cfg.spvBytes[i] = code[i].size();
    }
    std::string err;
    apv::Encoder* enc = apv::Encoder::create(cfg, &err);
    if (!enc) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "GPU: %s\n", enc->deviceName());
    FILE* fi = fopen(argv[1], "rb");
    FILE* fo = fopen(argv[6], "wb");
    if (!fi || !fo) { perror("open"); return 1; }
    std::vector<uint16_t> in(p010 && !p210 ? (size_t)w * h * 3 / 2 : (size_t)w * h * 2);
    double gpu = 0, wall = 0;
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
        std::vector<uint8_t> au;
        for (int rep = 0; rep < repeats; ++rep) {
            au.clear();
            apv::EncodeTimes t;
            if (!enc->encode(q, au, &t, &err)) { fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
            if (rep > 0 || repeats == 1) { gpu += t.gpuMs; wall += t.wallMs; runs++; }
        }
        fwrite(au.data(), 1, au.size(), fo);
        total += au.size();
    }
    fprintf(stderr, "%d frames, %zu bytes | GPU %.2f ms/frame, wall %.2f\n", done, total,
            runs ? gpu / runs : 0.0, runs ? wall / runs : 0.0);
    fclose(fi); fclose(fo);
    delete enc;
    return 0;
}
