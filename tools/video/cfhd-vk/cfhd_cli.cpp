// cfhd_cli enc in.yuv w h quality chunk out.cfhd [p210|p010] (one yuv422p10le frame, or p210le / p010le)
// cfhd_cli wrap in.cfhd w h out.mov
// cfhd_cli mov in.yuv w h quality chunk frames out.mov  (frames from in.yuv, looped)
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "cfhd_ref.h"
#include "mov_writer.h"

int main(int argc, char** argv) {
    if (argc == 6 && !strcmp(argv[1], "wrap")) {  // wrap in.cfhd w h out.mov
        FILE* f = fopen(argv[2], "rb"); if (!f) return 1;
        std::vector<uint8_t> d; int ch; while ((ch = fgetc(f)) != EOF) d.push_back((uint8_t)ch); fclose(f);
        MovWriter mw; if (!mw.open(argv[5], atoi(argv[3]), atoi(argv[4]), 30000, 1001)) return 1;
        mw.addFrame(d.data(), d.size()); return mw.close() ? 0 : 1;
    }
    if (argc < 8) { fprintf(stderr, "usage: enc|mov in.yuv w h quality chunk [frames] out\n"); return 2; }
    const bool mov = !strcmp(argv[1], "mov");
    cfhd::Params p;
    p.width = atoi(argv[3]); p.height = atoi(argv[4]); p.quality = atoi(argv[5]); p.chunk = atoi(argv[6]);
    const int frames = mov ? atoi(argv[7]) : 1;
    const char* out = argv[mov ? 8 : 7];
    const bool p010 = !mov && argc > 8 && !strcmp(argv[8], "p010");  // 4:2:0, chroma rows repeated
    const bool p210 = p010 || (!mov && argc > 8 && !strcmp(argv[8], "p210"));
    FILE* f = fopen(argv[2], "rb");
    if (!f) { perror(argv[2]); return 1; }
    const size_t fs = (size_t)p.width * p.height * 2;
    std::vector<uint16_t> yuv(fs);
    MovWriter mw;
    if (mov && !mw.open(out, p.width, p.height, 30000, 1001)) return 1;
    size_t total = 0;
    for (int i = 0; i < frames; i++) {
        const size_t rd = p010 ? fs * 3 / 4 : fs;
        if (fread(yuv.data(), 2, rd, f) != rd) { rewind(f); if (fread(yuv.data(), 2, rd, f) != rd) return 1; }
        if (p010) {  // repeat each chroma row: P010 -> P210
            const size_t ny = (size_t)p.width * p.height, row = p.width;
            for (int r = p.height - 1; r >= 0; r--)
                memmove(&yuv[ny + r * row], &yuv[ny + (r / 2) * row], row * 2);
        }
        if (p210) {  // Y rows + one interleaved U,V row per luma row, 10 bits in the high bits
            std::vector<uint16_t> planar(fs);
            const size_t ny = (size_t)p.width * p.height, nc = ny / 2;
            for (size_t k = 0; k < ny; k++) planar[k] = yuv[k] >> 6;
            for (size_t k = 0; k < nc; k++) {
                planar[ny + k] = yuv[ny + 2 * k] >> 6;
                planar[ny + nc + k] = yuv[ny + 2 * k + 1] >> 6;
            }
            yuv.swap(planar);
        }
        const uint16_t* y = yuv.data();
        const uint16_t* u = y + (size_t)p.width * p.height;
        const uint16_t* v = u + (size_t)p.width / 2 * p.height;
        auto s = cfhd::encodeSample(p, y, p.width, u, v, p.width / 2);
        total += s.size();
        if (mov) mw.addFrame(s.data(), s.size());
        else { FILE* o = fopen(out, "wb"); fwrite(s.data(), 1, s.size(), o); fclose(o); }
    }
    fclose(f);
    if (mov) mw.close();
    printf("cfhd %d frame(s) %zu bytes\n", frames, total);
    return 0;
}
