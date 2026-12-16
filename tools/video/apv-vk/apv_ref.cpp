// SPDX-License-Identifier: Apache-2.0
// APV 422-10 CPU reference encoder + container writer (RFC 9924 Appendix A).
#include "apv_ref.h"
#include <cstdio>
#include <cstdlib>
#include <string>

namespace apv {

static void put32(std::vector<uint8_t>& o, uint32_t v) {
    for (int i = 3; i >= 0; --i) o.push_back((uint8_t)(v >> (i * 8)));
}
static void set32(std::vector<uint8_t>& o, size_t at, uint32_t v) {
    for (int i = 0; i < 4; ++i) o[at + i] = (uint8_t)(v >> ((3 - i) * 8));
}

std::vector<uint8_t> frameHeader(const Frame422& f, const TileGrid& g) {
    Bits b;
    b.put(33, 8);       // profile_idc 422-10
    b.put(180, 8);      // level_idc (level 6)
    b.put(0, 3);        // band_idc
    b.put(0, 5);
    b.put(f.w, 24);
    b.put(f.h, 24);
    b.put(2, 4);        // chroma_format_idc 4:2:2
    b.put(2, 4);        // bit_depth_minus8
    b.put(0, 8);        // capture_time_distance
    b.put(0, 8);
    b.put(0, 8);        // reserved
    b.put(0, 1);        // color_description_present_flag
    b.put(0, 1);        // use_q_matrix
    b.put(g.tw, 20);
    b.put(g.th, 20);
    b.put(0, 1);        // tile_size_present_in_fh_flag
    b.put(0, 8);
    b.align();
    return b.buf;
}

static void tileComp(const Frame422& f, const TileGrid& g, int tc, int tr, int c, int qp,
                     Bits& b, Frame422* rec) {
    const int mb0x = tc * g.tw, mb0y = tr * g.th;
    const int mbw = std::min(g.tw, g.wMbs - mb0x), mbh = std::min(g.th, g.hMbs - mb0y);
    const uint16_t* src = c == 0 ? f.y.data() : c == 1 ? f.cb.data() : f.cr.data();
    uint16_t* dst = !rec ? nullptr : c == 0 ? rec->y.data() : c == 1 ? rec->cb.data() : rec->cr.data();
    const int stride = c == 0 ? f.pw : f.pw / 2;
    const int bw = c == 0 ? 16 : 8;
    EntropyState st;
    for (int m = 0; m < mbw * mbh; ++m) {
        int xMb = (mb0x + m % mbw) * bw;
        int yMb = (mb0y + m / mbw) * 16;
        for (int by = 0; by < 16; by += 8)
            for (int bx = 0; bx < bw; bx += 8) {
                int res[64], lvl[64];
                for (int y = 0; y < 8; ++y)
                    for (int x = 0; x < 8; ++x)
                        res[y * 8 + x] = src[(yMb + by + y) * stride + xMb + bx + x] - 512;
                fwdQuant(res, qp, lvl);
                codeBlock(b, st, lvl);
                if (dst) {
                    int out[64];
                    dequantInv(lvl, qp, out);
                    for (int y = 0; y < 8; ++y)
                        for (int x = 0; x < 8; ++x)
                            dst[(yMb + by + y) * stride + xMb + bx + x] = (uint16_t)out[y * 8 + x];
                }
            }
    }
    b.align();
}

std::vector<uint8_t> assembleFrame(const Frame422& f, const TileGrid& g, const int qp[3],
                                   const std::vector<std::vector<uint8_t>>& comps) {
    std::vector<uint8_t> fr = frameHeader(f, g);
    for (int t = 0; t < g.cols * g.rows; ++t) {
        std::vector<uint8_t> tile;
        tile.push_back(0); tile.push_back(20);                 // tile_header_size
        tile.push_back((uint8_t)(t >> 8)); tile.push_back((uint8_t)t);
        for (int c = 0; c < 3; ++c) put32(tile, (uint32_t)comps[t * 3 + c].size());
        for (int c = 0; c < 3; ++c) tile.push_back((uint8_t)qp[c]);
        tile.push_back(0);
        for (int c = 0; c < 3; ++c) tile.insert(tile.end(), comps[t * 3 + c].begin(), comps[t * 3 + c].end());
        put32(fr, (uint32_t)tile.size());
        fr.insert(fr.end(), tile.begin(), tile.end());
    }
    return fr;
}

std::vector<uint8_t> encodeFrame(const Frame422& f, const TileGrid& g, const int qp[3],
                                 Frame422* rec) {
    if (rec) *rec = f;
    std::vector<std::vector<uint8_t>> comps(g.cols * g.rows * 3);
    for (int t = 0; t < g.cols * g.rows; ++t)
        for (int c = 0; c < 3; ++c) {
            Bits b;
            tileComp(f, g, t % g.cols, t / g.cols, c, qp[c], b, rec);
            comps[t * 3 + c] = std::move(b.buf);
        }
    return assembleFrame(f, g, qp, comps);
}

// AU = au_size | 'aPv1' | pbu_size | pbu_header(type 1, group 1) | frame
std::vector<uint8_t> wrapAu(const std::vector<uint8_t>& frame) {
    std::vector<uint8_t> o;
    put32(o, 0);
    put32(o, 0x61507631);
    put32(o, (uint32_t)(4 + frame.size()));
    o.push_back(1); o.push_back(0); o.push_back(1); o.push_back(0);
    o.insert(o.end(), frame.begin(), frame.end());
    set32(o, 0, (uint32_t)(o.size() - 4));
    return o;
}

Frame422 loadPadded(const uint16_t* yuv, int w, int h) {
    Frame422 f;
    f.w = w; f.h = h;
    f.pw = (w + 15) / 16 * 16;
    f.ph = (h + 15) / 16 * 16;
    f.y.resize((size_t)f.pw * f.ph);
    f.cb.resize((size_t)f.pw / 2 * f.ph);
    f.cr.resize(f.cb.size());
    const uint16_t* sy = yuv;
    const uint16_t* scb = sy + (size_t)w * h;
    const uint16_t* scr = scb + (size_t)(w / 2) * h;
    for (int y = 0; y < f.ph; ++y) {
        int yy = std::min(y, h - 1);
        for (int x = 0; x < f.pw; ++x) f.y[(size_t)y * f.pw + x] = sy[(size_t)yy * w + std::min(x, w - 1)];
        for (int x = 0; x < f.pw / 2; ++x) {
            int xx = std::min(x, w / 2 - 1);
            f.cb[(size_t)y * (f.pw / 2) + x] = scb[(size_t)yy * (w / 2) + xx];
            f.cr[(size_t)y * (f.pw / 2) + x] = scr[(size_t)yy * (w / 2) + xx];
        }
    }
    return f;
}

// Camera P010 (Y rows + interleaved UV rows at half height, 10 bits in the
// high bits) -> padded planar 4:2:2: chroma rows repeated, edge replication.
// chroma422: one UV row per luma row (P210, true 4:2:2), else P010 4:2:0
// rows repeated vertically.
Frame422 loadP010(const uint16_t* p010, int w, int h, bool chroma422) {
    Frame422 f;
    f.w = w; f.h = h;
    f.pw = (w + 15) / 16 * 16;
    f.ph = (h + 15) / 16 * 16;
    f.y.resize((size_t)f.pw * f.ph);
    f.cb.resize((size_t)f.pw / 2 * f.ph);
    f.cr.resize(f.cb.size());
    const uint16_t* uv = p010 + (size_t)w * h;
    for (int y = 0; y < f.ph; ++y) {
        int yy = std::min(y, h - 1);
        for (int x = 0; x < f.pw; ++x) f.y[(size_t)y * f.pw + x] = p010[(size_t)yy * w + std::min(x, w - 1)] >> 6;
        for (int x = 0; x < f.pw / 2; ++x) {
            int xx = std::min(x, w / 2 - 1);
            f.cb[(size_t)y * (f.pw / 2) + x] = uv[(size_t)(chroma422 ? yy : yy >> 1) * w + xx * 2] >> 6;
            f.cr[(size_t)y * (f.pw / 2) + x] = uv[(size_t)(chroma422 ? yy : yy >> 1) * w + xx * 2 + 1] >> 6;
        }
    }
    return f;
}

void storeCropped(const Frame422& f, std::vector<uint16_t>& out) {
    int w = f.w, h = f.h;
    out.resize((size_t)w * h * 2);
    uint16_t* cb = out.data() + (size_t)w * h;
    uint16_t* cr = cb + (size_t)(w / 2) * h;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) out[(size_t)y * w + x] = f.y[(size_t)y * f.pw + x];
        for (int x = 0; x < w / 2; ++x) {
            cb[(size_t)y * (w / 2) + x] = f.cb[(size_t)y * (f.pw / 2) + x];
            cr[(size_t)y * (w / 2) + x] = f.cr[(size_t)y * (f.pw / 2) + x];
        }
    }
}

}  // namespace apv

#ifndef APV_NO_MAIN
// usage: apv_ref in.yuv W H FRAMES QP out.apv recon.yuv [p010]
// input: yuv422p10le, or p010le / p210le with a trailing "p010" / "p210" argument
int main(int argc, char** argv) {
    if (argc < 8) { fprintf(stderr, "usage: %s in.yuv W H FRAMES QP out.apv recon.yuv [p010]\n", argv[0]); return 2; }
    const bool p210 = argc > 8 && std::string(argv[8]) == "p210";
    const bool p010 = p210 || (argc > 8 && std::string(argv[8]) == "p010");
    int w = atoi(argv[2]), h = atoi(argv[3]), n = atoi(argv[4]), q = atoi(argv[5]);
    FILE* fi = fopen(argv[1], "rb");
    FILE* fo = fopen(argv[6], "wb");
    FILE* fr = fopen(argv[7], "wb");
    if (!fi || !fo || !fr) { perror("open"); return 1; }
    std::vector<uint16_t> in(p010 && !p210 ? (size_t)w * h * 3 / 2 : (size_t)w * h * 2), out;
    int qp[3] = {q, q, q};
    apv::TileGrid g = apv::makeGrid(w, h);
    size_t total = 0;
    for (int i = 0; i < n && fread(in.data(), 2, in.size(), fi) == in.size(); ++i) {
        apv::Frame422 f = p010 ? apv::loadP010(in.data(), w, h, p210) : apv::loadPadded(in.data(), w, h), rec;
        auto au = apv::wrapAu(apv::encodeFrame(f, g, qp, &rec));
        fwrite(au.data(), 1, au.size(), fo);
        total += au.size();
        apv::storeCropped(rec, out);
        fwrite(out.data(), 2, out.size(), fr);
    }
    fprintf(stderr, "tiles %dx%d (%dx%d MBs), %zu bytes\n", g.cols, g.rows, g.tw, g.th, total);
    fclose(fi); fclose(fo); fclose(fr);
    return 0;
}
#endif
