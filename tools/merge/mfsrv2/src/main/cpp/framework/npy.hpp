// SPDX-License-Identifier: Apache-2.0
// Minimal .npy (v1/v2, little-endian, C order) reader/writer for float32 fixtures.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace mfsrv2 {

struct NpyF32 {
    std::vector<size_t> shape;
    std::vector<float> data;
    size_t count() const {
        size_t n = 1;
        for (auto s : shape) n *= s;
        return n;
    }
};

inline NpyF32 loadNpyF32(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::abort(); }
    char magic[6];
    in.read(magic, 6);
    if (std::memcmp(magic, "\x93NUMPY", 6) != 0) { std::fprintf(stderr, "%s: not npy\n", path.c_str()); std::abort(); }
    uint8_t ver[2];
    in.read(reinterpret_cast<char*>(ver), 2);
    uint32_t hlen = 0;
    if (ver[0] == 1) { uint16_t h; in.read(reinterpret_cast<char*>(&h), 2); hlen = h; }
    else in.read(reinterpret_cast<char*>(&hlen), 4);
    std::string hdr(hlen, '\0');
    in.read(hdr.data(), hlen);
    if (hdr.find("'<f4'") == std::string::npos || hdr.find("'fortran_order': False") == std::string::npos) {
        std::fprintf(stderr, "%s: need <f4 C-order, got %s\n", path.c_str(), hdr.c_str());
        std::abort();
    }
    NpyF32 a;
    auto lp = hdr.find('(', hdr.find("'shape'")), rp = hdr.find(')', lp);
    std::string s = hdr.substr(lp + 1, rp - lp - 1);
    size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && (s[pos] == ' ' || s[pos] == ',')) ++pos;
        if (pos >= s.size()) break;
        a.shape.push_back(std::strtoull(s.c_str() + pos, nullptr, 10));
        while (pos < s.size() && s[pos] != ',') ++pos;
    }
    a.data.resize(a.count());
    in.read(reinterpret_cast<char*>(a.data.data()), (std::streamsize)(a.data.size() * 4));
    if (!in) { std::fprintf(stderr, "%s: short read\n", path.c_str()); std::abort(); }
    return a;
}

inline void saveNpyF32(const std::string& path, const std::vector<size_t>& shape, const float* data) {
    std::string sh = "(";
    size_t n = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        sh += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
        n *= shape[i];
    }
    sh += ")";
    std::string hdr = "{'descr': '<f4', 'fortran_order': False, 'shape': " + sh + ", }";
    size_t total = 10 + hdr.size() + 1;
    hdr += std::string((64 - total % 64) % 64, ' ') + "\n";
    std::ofstream out(path, std::ios::binary);
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t hl = (uint16_t)hdr.size();
    out.write(reinterpret_cast<const char*>(&hl), 2);
    out.write(hdr.data(), (std::streamsize)hdr.size());
    out.write(reinterpret_cast<const char*>(data), (std::streamsize)(n * 4));
}

}  // namespace mfsrv2
