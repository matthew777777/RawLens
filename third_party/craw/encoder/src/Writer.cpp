// SPDX-License-Identifier: Apache-2.0
#include <craw/Writer.h>

#include "Crc32c.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace craw {
namespace {

template <typename T>
void put(std::vector<uint8_t>& o, T v) {
    for (size_t i = 0; i < sizeof(T); ++i) o.push_back(static_cast<uint8_t>(uint64_t(v) >> (8 * i)));
}

constexpr uint32_t kMaxThumbnailEdge = 4096;

void putF32(std::vector<uint8_t>& o, float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    put(o, u);
}

void putBytes(std::vector<uint8_t>& o, const void* p, size_t n) {
    auto b = static_cast<const uint8_t*>(p);
    o.insert(o.end(), b, b + n);
}

}  // namespace

Writer::Writer(const std::string& path, std::string_view metaJson, unsigned threads)
    : threads_(threads) {
    f_ = std::fopen(path.c_str(), "wb");
    if (!f_) throw std::runtime_error("craw::Writer: cannot open " + path);
    std::vector<uint8_t> head{'C', 'R', 'A', 'W'};
    put<uint16_t>(head, 0);
    put<uint16_t>(head, 2);
    put<uint32_t>(head, 0);
    put<uint32_t>(head, 0);
    if (std::fwrite(head.data(), 1, head.size(), f_) != head.size())
        throw std::runtime_error("craw::Writer: write failed");
    pos_ = head.size();
    scratch_.assign(metaJson.begin(), metaJson.end());
    putChunk("META", 0, scratch_);
    index_.clear();  // META is not indexed
}

Writer::~Writer() {
    if (f_) {
        try { close(); } catch (...) {}
    }
}

void Writer::putChunk(const char* fourcc, int64_t ts, const std::vector<uint8_t>& payload) {
    const Part part{payload.data(), payload.size()};
    putChunkParts(fourcc, ts, &part, 1);
}

void Writer::putChunkParts(const char* fourcc, int64_t ts, const Part* parts, size_t count) {
    if (!f_) throw std::runtime_error("craw::Writer: closed");
    IndexEntry e{};
    std::memcpy(e.fourcc, fourcc, 4);
    e.offset = pos_;
    e.ts = ts;
    uint64_t size = 0;
    uint32_t crc = 0;
    for (size_t i = 0; i < count; ++i) {
        size += parts[i].size;
        crc = detail::crc32c(parts[i].data, parts[i].size, crc);
    }
    std::vector<uint8_t> head;
    putBytes(head, fourcc, 4);
    put<uint32_t>(head, 0);
    put<uint64_t>(head, size);
    std::vector<uint8_t> tail;
    put<uint32_t>(tail, crc);
    bool ok = std::fwrite(head.data(), 1, head.size(), f_) == head.size();
    for (size_t i = 0; ok && i < count; ++i)
        ok = std::fwrite(parts[i].data, 1, parts[i].size, f_) == parts[i].size;
    ok = ok && std::fwrite(tail.data(), 1, tail.size(), f_) == tail.size();
    if (!ok) throw std::runtime_error("craw::Writer: write failed");
    pos_ += head.size() + size + tail.size();
    index_.push_back(e);
}

void Writer::addFrame(const uint16_t* raw, size_t stride, const FrameDesc& desc,
                      int64_t ts, std::string_view frameMetaJson) {
    encodeFrame(raw, stride, desc, codec_, threads_);
    addEncodedFrame(codec_.data(), codec_.size(), ts, frameMetaJson);
}

void Writer::addEncodedFrame(const uint8_t* payload, size_t size, int64_t ts,
                             std::string_view frameMetaJson) {
    if (!payload || size == 0) throw std::invalid_argument("craw::Writer: empty payload");
    if (ts <= lastFrameTs_) throw std::logic_error("craw::Writer: frame timestamp regression");
    scratch_.clear();
    put<uint64_t>(scratch_, frames_);
    put<int64_t>(scratch_, ts);
    put<uint32_t>(scratch_, static_cast<uint32_t>(frameMetaJson.size()));
    const Part parts[] = {{scratch_.data(), scratch_.size()},
                          {frameMetaJson.data(), frameMetaJson.size()},
                          {payload, size}};
    putChunkParts("FRAM", ts, parts, 3);
    lastFrameTs_ = ts;
    ++frames_;
}

void Writer::addAudio(int64_t ts, AudioFormat fmt, uint8_t channels, uint32_t rate,
                      const void* samples, uint32_t frameCount) {
    const size_t bps = fmt == AudioFormat::S16 ? 2 : fmt == AudioFormat::S24 ? 3 : 4;
    scratch_.clear();
    put<int64_t>(scratch_, ts);
    put<uint8_t>(scratch_, static_cast<uint8_t>(fmt));
    put<uint8_t>(scratch_, channels);
    put<uint16_t>(scratch_, 0);
    put<uint32_t>(scratch_, rate);
    put<uint32_t>(scratch_, frameCount);
    putBytes(scratch_, samples, bps * channels * frameCount);
    putChunk("AUDI", ts, scratch_);
}

void Writer::addImu(ImuSensor sensor, const ImuSample* s, uint32_t count) {
    scratch_.clear();
    put<uint8_t>(scratch_, static_cast<uint8_t>(sensor));
    put<uint8_t>(scratch_, 0);
    put<uint16_t>(scratch_, 0);
    put<uint32_t>(scratch_, count);
    for (uint32_t i = 0; i < count; ++i) {
        put<int64_t>(scratch_, s[i].timestampNs);
        putF32(scratch_, s[i].x);
        putF32(scratch_, s[i].y);
        putF32(scratch_, s[i].z);
    }
    putChunk("IMU_", count ? s[0].timestampNs : 0, scratch_);
}

void Writer::addShading(int64_t ts, uint32_t id, uint16_t w, uint16_t h, const float* gains) {
    scratch_.clear();
    put<int64_t>(scratch_, ts);
    put<uint32_t>(scratch_, id);
    put<uint16_t>(scratch_, w);
    put<uint16_t>(scratch_, h);
    for (size_t i = 0; i < size_t{4} * w * h; ++i) putF32(scratch_, gains[i]);
    putChunk("LSHD", ts, scratch_);
}

void Writer::addThumbnail(int64_t ts, const uint8_t* picture, size_t size) {
    const bool jpeg = picture && size >= 4 && picture[0] == 0xFF && picture[1] == 0xD8;
    // Payload header: codec, bit depth, CFA.
    const bool rgb = picture && size >= 4 && picture[0] >= 2 && picture[0] <= 6 && picture[1] == 8 &&
                     picture[2] == static_cast<uint8_t>(Cfa::RGB);
    if (!jpeg && !rgb)
        throw std::invalid_argument("craw::Writer: thumbnail is neither a JPEG nor from encodeThumbnail");
    scratch_.clear();
    put<int64_t>(scratch_, ts);
    const Part parts[] = {{scratch_.data(), scratch_.size()}, {picture, size}};
    putChunkParts("THMB", ts, parts, 2);
}

std::vector<uint8_t> encodeThumbnail(const uint8_t* rgb, uint32_t width, uint32_t height) {
    if (!rgb || !width || !height || width > kMaxThumbnailEdge || height > kMaxThumbnailEdge)
        throw std::invalid_argument("craw::encodeThumbnail: bad size");
    // RGB cells (SPEC 3.8): R, G / B, unused.
    const size_t stride = size_t{2} * width;
    std::vector<uint16_t> cells(stride * 2 * height);
    for (uint32_t y = 0; y < height; ++y) {
        uint16_t* top = cells.data() + 2 * y * stride;
        for (uint32_t x = 0; x < width; ++x, rgb += 3) {
            top[2 * x] = rgb[0];
            top[2 * x + 1] = rgb[1];
            top[stride + 2 * x] = rgb[2];
        }
    }
    FrameDesc d;
    d.width = 2 * width;
    d.height = 2 * height;
    d.bitDepth = 8;
    d.cfa = Cfa::RGB;
    d.codec = 5;
    d.frameCrc = false;  // the chunk has its own
    std::vector<uint8_t> out;
    encodeFrame(cells.data(), stride, d, out);
    return out;
}

void Writer::close() {
    if (!f_) return;
    const uint64_t indexOffset = pos_;
    scratch_.clear();
    put<uint32_t>(scratch_, static_cast<uint32_t>(index_.size()));
    for (auto& e : index_) {
        putBytes(scratch_, e.fourcc, 4);
        put<uint32_t>(scratch_, 0);
        put<uint64_t>(scratch_, e.offset);
        put<int64_t>(scratch_, e.ts);
    }
    putChunk("INDX", 0, scratch_);
    std::vector<uint8_t> trailer;
    put<uint64_t>(trailer, indexOffset);
    putBytes(trailer, "CRAWEND\0", 8);
    const bool ok = std::fwrite(trailer.data(), 1, trailer.size(), f_) == trailer.size();
    const bool closed = std::fclose(f_) == 0;
    f_ = nullptr;
    if (!ok || !closed) throw std::runtime_error("craw::Writer: close failed");
}

std::string hotPixelsJson(const uint32_t* xy, size_t count) {
    std::vector<std::pair<uint32_t, uint32_t>> p;  // (y, x): row-major order
    p.reserve(count);
    for (size_t i = 0; xy && i < count; ++i) p.emplace_back(xy[2 * i + 1], xy[2 * i]);
    std::sort(p.begin(), p.end());
    p.erase(std::unique(p.begin(), p.end()), p.end());
    std::string out = "[";
    for (const auto& [y, x] : p) {
        if (out.size() > 1) out += ',';
        out += '[' + std::to_string(x) + ',' + std::to_string(y) + ']';
    }
    return out + ']';
}

std::string jsonWithMember(std::string_view json, std::string_view key, std::string_view value) {
    std::string out(json);
    const size_t open = out.find_first_not_of(" \t\r\n"), close = out.find_last_not_of(" \t\r\n");
    if (value.empty() || open == std::string::npos || out[open] != '{' || out[close] != '}') return out;
    const std::string quoted = '"' + std::string(key) + '"';
    if (out.find(quoted) != std::string::npos) return out;
    const bool empty = out.find_first_not_of(" \t\r\n", open + 1) == close;
    out.insert(close, (empty ? "" : ",") + quoted + ':' + std::string(value));
    return out;
}

}  // namespace craw
