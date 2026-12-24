// SPDX-License-Identifier: Apache-2.0
// .npy reader for the fixture types (<f4, <f8, <u2, C order) and writer for float / double node outputs.
#pragma once
#include "../framework/fatal.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace mfsrv2 {

struct Npy {
    std::vector<size_t> shape;
    std::string type;        // "f4" | "f8" | "u2"
    std::vector<char> bytes;
    size_t count() const { size_t n = 1; for (auto s : shape) n *= s; return n; }
    template <class R> std::vector<R> as() const {
        std::vector<R> o(count());
        for (size_t i = 0; i < o.size(); ++i) {
            if (type == "f8") { double v; std::memcpy(&v, &bytes[i * 8], 8); o[i] = (R)v; }
            else if (type == "f4") { float v; std::memcpy(&v, &bytes[i * 4], 4); o[i] = (R)v; }
            else { uint16_t v; std::memcpy(&v, &bytes[i * 2], 2); o[i] = (R)v; }
        }
        return o;
    }
};

[[noreturn]] inline void npyFail(const std::string& p, const char* why) {
    fatal(1, "%s: %s", p.c_str(), why);
}

// A little-endian uint16 .npy read in place: the pages belong to the file cache, not to this process.
struct RawFile {
    std::vector<size_t> shape;
    const uint16_t* p = nullptr;
    const uint16_t* data() const { return p; }
    const uint16_t* begin() const { return p; }
    uint16_t operator[](size_t i) const { return p[i]; }
};
inline RawFile mapRaw(const std::string& path) {
    RawFile r;
    int fd = open(path.c_str(), O_RDONLY);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) != 0) npyFail(path, "cannot open");
    const char* m = (const char*)mmap(nullptr, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == (const char*)MAP_FAILED || std::memcmp(m, "\x93NUMPY", 6) != 0) npyFail(path, "not a .npy file");
    uint32_t n = 0;
    const size_t at = m[6] == 1 ? 10 : 12;
    std::memcpy(&n, m + 8, at - 8);
    const std::string h(m + at, n);
    if (h.find("'<u2'") == std::string::npos || h.find("'fortran_order': False") == std::string::npos) npyFail(path, "must be little-endian uint16, C order");
    size_t total = 1;
    for (size_t i = h.find('(') + 1, e = h.find(')'); i < e;) {
        char* q;
        r.shape.push_back(std::strtoull(h.c_str() + i, &q, 10)), total *= r.shape.back();
        i = (size_t)(q - h.c_str());
        while (i < e && (h[i] == ',' || h[i] == ' ')) ++i;
    }
    if (at + n + total * 2 > (size_t)st.st_size) npyFail(path, "truncated");
    r.p = reinterpret_cast<const uint16_t*>(m + at + n);
    return r;
}

inline Npy loadNpy(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) npyFail(path, "cannot open");
    char m[8];
    in.read(m, 8);
    if (std::memcmp(m, "\x93NUMPY", 6) != 0) npyFail(path, "not a .npy file");
    uint32_t n = 0;
    in.read(reinterpret_cast<char*>(&n), m[6] == 1 ? 2 : 4);
    std::string h(n, ' ');
    in.read(h.data(), n);
    Npy a;
    for (const char* t : {"f4", "f8", "u2"})
        if (h.find(std::string("'<") + t + "'") != std::string::npos) a.type = t;
    if (a.type.empty() || h.find("'fortran_order': False") == std::string::npos) npyFail(path, "need <f4, <f8 or <u2 in C order");
    size_t lp = h.find('('), rp = h.find(')', lp);
    for (const char* s = h.c_str() + lp + 1; s < h.c_str() + rp;) {
        char* e;
        unsigned long long v = std::strtoull(s, &e, 10);
        if (e == s) { ++s; continue; }
        a.shape.push_back(v);
        s = e;
    }
    a.bytes.resize(a.count() * (a.type[1] - '0'));
    in.read(a.bytes.data(), (std::streamsize)a.bytes.size());
    if (!in) npyFail(path, "short read");
    return a;
}

// Float32 file from anything that can hand out runs of floats: fill(first, count, out)
template <class Fill>
void saveNpyParts(const std::string& path, const std::vector<size_t>& shape, Fill fill) {
    std::string s;
    size_t n = 1;
    for (auto d : shape) s += std::to_string(d) + ",", n *= d;
    std::string h = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + s + "), }";
    h += std::string((64 - (11 + h.size()) % 64) % 64, ' ') + "\n";
    std::ofstream out(path, std::ios::binary);
    const uint16_t l = (uint16_t)h.size();
    out.write("\x93NUMPY\x01\x00", 8), out.write(reinterpret_cast<const char*>(&l), 2), out.write(h.data(), l);
    std::vector<float> t(1 << 18);
    for (size_t i = 0; i < n; i += t.size()) {
        const size_t c = std::min(t.size(), n - i);
        fill(i, c, t.data()), out.write(reinterpret_cast<const char*>(t.data()), (std::streamsize)(c * 4));
    }
    if (!out) npyFail(path, "cannot write");
}

template <class R>
void saveNpy(const std::string& path, const std::vector<size_t>& shape, const std::vector<R>& v) {
    static_assert(std::is_same_v<R, float> || std::is_same_v<R, double>);
    std::string s;
    for (auto d : shape) s += std::to_string(d) + ",";
    std::string h = std::string("{'descr': '<f") + (sizeof(R) == 8 ? "8" : "4") + "', 'fortran_order': False, 'shape': (" + s + "), }";
    h += std::string((64 - (11 + h.size()) % 64) % 64, ' ') + "\n";
    std::ofstream out(path, std::ios::binary);
    uint16_t n = (uint16_t)h.size();
    out.write("\x93NUMPY\x01\x00", 8);
    out.write(reinterpret_cast<const char*>(&n), 2);
    out.write(h.data(), n);
    out.write(reinterpret_cast<const char*>(v.data()), (std::streamsize)(v.size() * sizeof(R)));
    if (!out) npyFail(path, "cannot write");
}

}  // namespace mfsrv2
