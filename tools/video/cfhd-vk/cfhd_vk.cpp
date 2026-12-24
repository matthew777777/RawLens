// SPDX-License-Identifier: Apache-2.0
// CFHD Vulkan encoder CLI (Mac/MoltenVK; Android later).
// usage: cfhd_vk in.yuv W H QUALITY out.cfhd [shaderDir] [repeats] [frames] [p210|p010]
// input: yuv422p10le, or p210le / p010le with "p210" / "p010" (the app's staging formats).
// CFHD_CAP=<bytes> sets the starting output capacity (tests the grow path). frames == 1 (default): out = one raw sample (compare with
// `cfhd_cli enc ... 4096`); frames > 1: out = QuickTime .mov. Prints GPU ms per stage.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "cfhd_encoder.h"
#include "mov_writer.h"

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: %s in.yuv W H QUALITY out [shaderDir] [repeats] [frames]\n", argv[0]); return 2; }
    const int w = atoi(argv[2]), h = atoi(argv[3]), q = atoi(argv[4]);
    const std::string sdir = argc > 6 ? argv[6] : ".";
    const int repeats = argc > 7 ? atoi(argv[7]) : 1;
    const int frames = argc > 8 ? atoi(argv[8]) : 1;
    const bool p010 = argc > 9 && std::string(argv[9]) == "p010";
    const bool p210 = p010 || (argc > 9 && std::string(argv[9]) == "p210");
    const char* names[cfhd::kShaderCount] = {p210 ? "cfhd_wavelet_p210.spv" : "cfhd_wavelet.spv", "cfhd_count.spv", "cfhd_scan.spv",
                                             "cfhd_zero.spv", "cfhd_lowpass.spv", "cfhd_write.spv"};
    std::vector<std::vector<char>> code(cfhd::kShaderCount);
    cfhd::EncoderConfig cfg;
    cfg.width = w; cfg.height = h; cfg.passTimes = true; cfg.p210 = p210; cfg.chroma420 = p010;
    if (const char* cap = getenv("CFHD_CAP")) cfg.initialCapBytes = size_t(atoll(cap));
    for (int i = 0; i < cfhd::kShaderCount; ++i) {
        std::ifstream f(sdir + "/" + names[i], std::ios::binary);
        if (!f) { fprintf(stderr, "missing %s\n", names[i]); return 1; }
        code[i].assign(std::istreambuf_iterator<char>(f), {});
        cfg.spv[i] = reinterpret_cast<const uint32_t*>(code[i].data());
        cfg.spvBytes[i] = code[i].size();
    }
    std::string err;
    cfhd::Encoder* enc = cfhd::Encoder::create(cfg, &err);
    if (!enc) { fprintf(stderr, "init: %s\n", err.c_str()); return 1; }
    fprintf(stderr, "GPU: %s\n", enc->deviceName());
    // CFHD_CLOBBER: overwrite the input as soon as the encoder says it has read
    // it (the app recycles the staging buffer there); output must not change.
    std::vector<uint16_t> junk;
    if (getenv("CFHD_CLOBBER")) {
        junk.assign(size_t(w) * h * 2, 0x5555);
        enc->onInputConsumed = [&]() { enc->uploadPlanar(junk.data(), junk.data() + size_t(w) * h, junk.data() + size_t(w) * h * 3 / 2); };
    }
    FILE* fi = fopen(argv[1], "rb");
    if (!fi) { perror(argv[1]); return 1; }
    MovWriter mw;
    if (frames > 1 && !mw.open(argv[5], w, h, 30000, 1001)) { perror(argv[5]); return 1; }
    const size_t ny = size_t(w) * h;
    std::vector<uint16_t> in(p010 ? ny * 3 / 2 : ny * 2);
    std::vector<uint8_t> sample;
    double gpu = 0, wall = 0, pass[7] = {};
    int runs = 0, nPass = 0;
    size_t total = 0;
    for (int i = 0; i < frames; ++i) {
        if (fread(in.data(), 2, in.size(), fi) != in.size()) {
            rewind(fi);
            if (fread(in.data(), 2, in.size(), fi) != in.size()) { fprintf(stderr, "short input\n"); return 1; }
        }
        if (p210) {
            const uint8_t* y = reinterpret_cast<const uint8_t*>(in.data());
            enc->uploadP210(y, size_t(w) * 2, y + ny * 2, size_t(w) * 2);
        } else {
            enc->uploadPlanar(in.data(), in.data() + ny, in.data() + ny + ny / 2);
        }
        for (int rep = 0; rep < repeats; ++rep) {
            sample.clear();
            cfhd::EncodeTimes t;
            if (!enc->encode(q, sample, &t, &err)) { fprintf(stderr, "encode: %s\n", err.c_str()); return 1; }
            if (rep > 0 || repeats == 1) {
                gpu += t.gpuMs; wall += t.wallMs; runs++; nPass = t.passes;
                for (int k = 0; k < t.passes; ++k) pass[k] += t.passMs[k];
            }
        }
        total += sample.size();
        if (frames > 1) mw.addFrame(sample.data(), sample.size());
        else {
            FILE* fo = fopen(argv[5], "wb");
            if (!fo) { perror(argv[5]); return 1; }
            fwrite(sample.data(), 1, sample.size(), fo);
            fclose(fo);
        }
    }
    fclose(fi);
    if (frames > 1 && !mw.close()) { fprintf(stderr, "mov close failed\n"); return 1; }
    if (enc->grows()) fprintf(stderr, "output buffer grew %d time(s), now %zu bytes\n", enc->grows(), enc->maxSampleBytes());
    fprintf(stderr, "%d frame(s), %zu bytes | GPU %.2f ms/frame, wall %.2f\n", frames, total,
            runs ? gpu / runs : 0.0, runs ? wall / runs : 0.0);
    if (runs && nPass) {
        static const char* pn[] = {"wavelet L1", "L2", "L3", "count", "scan", "zero+lowpass", "write"};
        fprintf(stderr, " ");
        for (int k = 0; k < nPass; ++k) fprintf(stderr, " %s %.2f", pn[k], pass[k] / runs);
        fprintf(stderr, " ms\n");
    }
    delete enc;
    return 0;
}
