// Minimal QuickTime (.mov) writer for one CFHD video track: mdat streamed,
// moov written at close. Enough for ffmpeg / NLE playback; audio comes later.
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

class MovWriter {
public:
    bool open(const char* path, int width, int height, uint32_t timescale, uint32_t frameDuration) {
        f_ = fopen(path, "wb");
        if (!f_) return false;
        w_ = width; h_ = height; ts_ = timescale; dur_ = frameDuration;
        Box ftyp; ftyp.u32(0); ftyp.str("ftyp"); ftyp.str("qt  "); ftyp.u32(0x20050300); ftyp.str("qt  ");
        ftyp.patchSize(0); write(ftyp.b);
        // 64-bit mdat header: size patched at close
        mdatAt_ = pos_;
        Box m; m.u32(1); m.str("mdat"); m.u64(0); write(m.b);
        return true;
    }
    void addFrame(const uint8_t* data, size_t size) {
        offsets_.push_back(pos_); sizes_.push_back((uint32_t)size);
        fwrite(data, 1, size, f_); pos_ += size;
    }
    bool close() {
        const uint64_t mdatSize = pos_ - mdatAt_;
        Box moov = buildMoov();
        write(moov.b);
        fseek(f_, (long)(mdatAt_ + 8), SEEK_SET);
        Box sz; sz.u64(mdatSize); fwrite(sz.b.data(), 1, 8, f_);
        return fclose(f_) == 0;
    }

private:
    struct Box {
        std::vector<uint8_t> b;
        void u8(uint8_t v) { b.push_back(v); }
        void u16(uint16_t v) { u8(v >> 8); u8(v & 0xff); }
        void u32(uint32_t v) { u16(v >> 16); u16(v & 0xffff); }
        void u64(uint64_t v) { u32((uint32_t)(v >> 32)); u32((uint32_t)v); }
        void str(const char* s) { for (int i = 0; i < 4; i++) u8((uint8_t)s[i]); }
        size_t begin(const char* type) { size_t at = b.size(); u32(0); str(type); return at; }
        void end(size_t at) { patchSize(at); }
        void patchSize(size_t at) {
            const uint32_t n = (uint32_t)(b.size() - at);
            b[at] = n >> 24; b[at + 1] = (n >> 16) & 0xff; b[at + 2] = (n >> 8) & 0xff; b[at + 3] = n & 0xff;
        }
        void matrix() { const uint32_t m[9] = {0x10000, 0, 0, 0, 0x10000, 0, 0, 0, 0x40000000}; for (uint32_t v : m) u32(v); }
    };
    void write(const std::vector<uint8_t>& v) { fwrite(v.data(), 1, v.size(), f_); pos_ += v.size(); }

    Box buildMoov() {
        const uint32_t n = (uint32_t)sizes_.size(), duration = n * dur_;
        Box x;
        size_t moov = x.begin("moov");
        size_t a = x.begin("mvhd"); x.u32(0); x.u32(0); x.u32(0); x.u32(ts_); x.u32(duration);
        x.u32(0x10000); x.u16(0x100); for (int i = 0; i < 10; i++) x.u8(0); x.matrix();
        for (int i = 0; i < 6; i++) x.u32(0); x.u32(2); x.end(a);
        size_t trak = x.begin("trak");
        a = x.begin("tkhd"); x.u32(0x3); x.u32(0); x.u32(0); x.u32(1); x.u32(0); x.u32(duration);
        x.u32(0); x.u32(0); x.u16(0); x.u16(0); x.u16(0); x.u16(0); x.matrix();
        x.u32((uint32_t)w_ << 16); x.u32((uint32_t)h_ << 16); x.end(a);
        size_t mdia = x.begin("mdia");
        a = x.begin("mdhd"); x.u32(0); x.u32(0); x.u32(0); x.u32(ts_); x.u32(duration); x.u16(0); x.u16(0); x.end(a);
        a = x.begin("hdlr"); x.u32(0); x.str("mhlr"); x.str("vide"); x.u32(0); x.u32(0); x.u32(0);
        pascal(x, "VideoHandler"); x.end(a);
        size_t minf = x.begin("minf");
        a = x.begin("vmhd"); x.u32(1); x.u16(0x40); x.u16(0x8000); x.u16(0x8000); x.u16(0x8000); x.end(a);
        a = x.begin("hdlr"); x.u32(0); x.str("dhlr"); x.str("alis"); x.u32(0); x.u32(0); x.u32(0);
        pascal(x, "DataHandler"); x.end(a);
        size_t dinf = x.begin("dinf");
        a = x.begin("dref"); x.u32(0); x.u32(1);
        size_t al = x.begin("alis"); x.u32(1); x.end(al); x.end(a);
        x.end(dinf);
        size_t stbl = x.begin("stbl");
        a = x.begin("stsd"); x.u32(0); x.u32(1);
        size_t e = x.begin("CFHD");
        for (int i = 0; i < 6; i++) x.u8(0);
        x.u16(1);                       // data reference index
        x.u16(0); x.u16(0); x.u32(0);   // version, revision, vendor
        x.u32(0); x.u32(0x200);         // temporal, spatial quality
        x.u16((uint16_t)w_); x.u16((uint16_t)h_);
        x.u32(0x480000); x.u32(0x480000); x.u32(0); x.u16(1);
        std::string name = "CineForm";
        x.u8((uint8_t)name.size()); for (char ch : name) x.u8((uint8_t)ch);
        for (size_t i = name.size(); i < 31; i++) x.u8(0);
        x.u16(24); x.u16(0xffff);
        size_t c = x.begin("fiel"); x.u8(1); x.u8(0); x.end(c);
        c = x.begin("colr"); x.str("nclc"); x.u16(1); x.u16(1); x.u16(1); x.end(c);
        c = x.begin("pasp"); x.u32(1); x.u32(1); x.end(c);
        x.end(e); x.end(a);
        a = x.begin("stts"); x.u32(0); x.u32(1); x.u32(n); x.u32(dur_); x.end(a);
        a = x.begin("stsc"); x.u32(0); x.u32(1); x.u32(1); x.u32(1); x.u32(1); x.end(a);
        a = x.begin("stsz"); x.u32(0); x.u32(0); x.u32(n); for (uint32_t s : sizes_) x.u32(s); x.end(a);
        a = x.begin("co64"); x.u32(0); x.u32(n); for (uint64_t o : offsets_) x.u64(o); x.end(a);
        x.end(stbl); x.end(minf); x.end(mdia); x.end(trak); x.end(moov);
        return x;
    }
    static void pascal(Box& x, const char* s) { std::string t(s); x.u8((uint8_t)t.size()); for (char ch : t) x.u8((uint8_t)ch); }

    FILE* f_ = nullptr;
    int w_ = 0, h_ = 0;
    uint32_t ts_ = 0, dur_ = 0;
    uint64_t pos_ = 0, mdatAt_ = 0;
    std::vector<uint64_t> offsets_;
    std::vector<uint32_t> sizes_;
};
