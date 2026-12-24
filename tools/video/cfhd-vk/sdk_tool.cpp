// Test harness around the GoPro CineForm SDK (Apache-2.0 OR MIT), used only
// as the reference encoder/decoder for check.sh. Raw files are yuv422p10le.
//   sdk_tool enc in.yuv w h quality(1..6) out.cfhd
//   sdk_tool dec in.cfhd w h out.yuv
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include "CFHDDecoder.h"
#include "CFHDEncoder.h"

static std::vector<uint8_t> readAll(const char* p) {
    FILE* f = fopen(p, "rb"); if (!f) { perror(p); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> v(n); if (fread(v.data(), 1, n, f) != (size_t)n) exit(1); fclose(f); return v;
}
static void writeAll(const char* p, const void* d, size_t n) {
    FILE* f = fopen(p, "wb"); fwrite(d, 1, n, f); fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 6) { fprintf(stderr, "usage: enc in.yuv w h q out | dec in w h out\n"); return 2; }
    int w = atoi(argv[3]), h = atoi(argv[4]);
    if (!strcmp(argv[1], "enc")) {
        auto in = readAll(argv[2]);
        const uint16_t* Y = (const uint16_t*)in.data();
        const uint16_t* U = Y + (size_t)w * h;
        const uint16_t* V = U + (size_t)w / 2 * h;
        int pitch = w * 4;  // YU64: Y0 U Y1 V, 16-bit each
        std::vector<uint16_t> buf((size_t)w * 2 * h);
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w / 2; x++) {
                uint16_t* o = &buf[(size_t)y * w * 2 + x * 4];
                o[0] = Y[(size_t)y * w + 2 * x] << 6;
                o[1] = V[(size_t)y * w / 2 + x] << 6;   // CineForm YU64: Cr in the first chroma slot
                o[2] = Y[(size_t)y * w + 2 * x + 1] << 6;
                o[3] = U[(size_t)y * w / 2 + x] << 6;
            }
        CFHD_EncoderRef enc;
        if (CFHD_OpenEncoder(&enc, NULL)) return 3;
        int q = atoi(argv[5]);
        CFHD_Error e = CFHD_PrepareToEncode(enc, w, h, CFHD_PIXEL_FORMAT_YU64, CFHD_ENCODED_FORMAT_YUV_422,
                                            CFHD_ENCODING_FLAGS_NONE, (CFHD_EncodingQuality)q);
        if (e) { fprintf(stderr, "prepare %d\n", e); return 3; }
        if ((e = CFHD_EncodeSample(enc, buf.data(), pitch))) { fprintf(stderr, "encode %d\n", e); return 3; }
        void* data; size_t size;
        CFHD_GetSampleData(enc, &data, &size);
        writeAll(argv[6], data, size);
        printf("sdk enc %zu bytes\n", size);
        CFHD_CloseEncoder(enc);
    } else {
        auto in = readAll(argv[2]);
        CFHD_DecoderRef dec;
        if (CFHD_OpenDecoder(&dec, NULL)) return 3;
        int aw, ah; CFHD_PixelFormat af;
        CFHD_Error e = CFHD_PrepareToDecode(dec, w, h, CFHD_PIXEL_FORMAT_YU64, CFHD_DECODED_RESOLUTION_FULL, 0,
                                            in.data(), in.size(), &aw, &ah, &af);
        if (e) { fprintf(stderr, "prepare %d\n", e); return 3; }
        std::vector<uint16_t> buf((size_t)aw * 2 * ah);
        if ((e = CFHD_DecodeSample(dec, in.data(), in.size(), buf.data(), aw * 4))) { fprintf(stderr, "decode %d\n", e); return 3; }
        std::vector<uint16_t> out((size_t)aw * ah * 2);
        uint16_t* Y = out.data(); uint16_t* U = Y + (size_t)aw * ah; uint16_t* V = U + (size_t)aw / 2 * ah;
        long low = 0;
        for (int y = 0; y < ah; y++)
            for (int x = 0; x < aw / 2; x++) {
                const uint16_t* s = &buf[(size_t)y * aw * 2 + x * 4];
                for (int k = 0; k < 4; k++) low += (s[k] & 63) != 0;
                Y[(size_t)y * aw + 2 * x] = s[0] >> 6; V[(size_t)y * aw / 2 + x] = s[1] >> 6;
                Y[(size_t)y * aw + 2 * x + 1] = s[2] >> 6; U[(size_t)y * aw / 2 + x] = s[3] >> 6;
            }
        writeAll(argv[5], out.data(), out.size() * 2);
        printf("sdk dec %dx%d fmt %08x, samples with low 6 bits set: %ld\n", aw, ah, (unsigned)af, low);
        CFHD_CloseDecoder(dec);
    }
    return 0;
}
