// SPDX-License-Identifier: Apache-2.0
// Ends the run on an error nothing can recover from, and prints progress. A command-line tool stops with an exit code; built as a library
// (MFSRV2_LIBRARY) it throws instead, so the host app survives and can fall back, and text goes to `sink` line by line.
#pragma once
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace mfsrv2 {

inline void (*&sink())(const char*) { static void (*s)(const char*) = nullptr; return s; }

__attribute__((format(printf, 1, 2))) inline void say(const char* f, ...) {
    va_list a;
    va_start(a, f);
#ifdef MFSRV2_LIBRARY
    static std::mutex m;
    static std::string line;
    char b[1024];
    std::vsnprintf(b, sizeof b, f, a);
    std::lock_guard<std::mutex> l(m);
    line += b;
    for (size_t e; (e = line.find('\n')) != std::string::npos; line.erase(0, e + 1))
        if (sink()) sink()(line.substr(0, e).c_str());
#else
    std::vprintf(f, a);
#endif
    va_end(a);
}

[[noreturn]] __attribute__((format(printf, 2, 3))) inline void fatal(int code, const char* f, ...) {
    char b[512];
    va_list a;
    va_start(a, f), std::vsnprintf(b, sizeof b, f, a), va_end(a);
#ifdef MFSRV2_LIBRARY
    (void)code;
    throw std::runtime_error(b);
#else
    std::fprintf(stderr, "%s\n", b), std::fflush(stdout);
    if (code == 134) std::abort();
    std::_Exit(code);                                          // no destructors: after a GPU hang the driver would wait in them
#endif
}

// SPIR-V built into the program (the app library); nullptr = read the files of the shader folder.
struct SpvEntry { const char* name; const unsigned int* words; size_t count; };
inline const SpvEntry*& embeddedSpv() { static const SpvEntry* e = nullptr; return e; }   // ends with name == nullptr

}  // namespace mfsrv2
