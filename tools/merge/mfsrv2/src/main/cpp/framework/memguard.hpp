// SPDX-License-Identifier: Apache-2.0
// Memory guard (Linux / Android): MFSRv2 must never push a phone into low memory. On 2026-12-17 a full-resolution FP32 run
// on an 8 GB phone made Android's low-memory killer close ~15 apps and the home screen (black screen). The guard:
//  - keeps a reserve of max(768 MiB, 10 % of RAM) of MemAvailable that this process never eats into;
//  - refuses every GPU buffer that would take GPU bytes + anonymous resident memory (mapped files can be dropped) past the budget = MemAvailable at start - reserve
//    (or --max-mb if lower), before allocating it;
//  - polls MemAvailable every 50 ms and stops the process at once (exit 3) if it falls below the reserve for any reason
//    (CPU allocations, other apps).
// Elsewhere (macOS) it is off: /proc is missing.
#pragma once
#include "fatal.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace mfsrv2::memguard {

inline uint64_t procKb(const char* file, const char* key) {  // 0 = not found
    std::ifstream in(file);
    for (std::string l; std::getline(in, l);)
        if (l.rfind(key, 0) == 0 && l.size() > std::char_traits<char>::length(key) && l[std::char_traits<char>::length(key)] == ':')
            return std::strtoull(l.c_str() + std::char_traits<char>::length(key) + 1, nullptr, 10);
    return 0;
}

struct State {
    bool on = false;
    uint64_t budget = 0, reserve = 0;  // bytes
    std::atomic<uint64_t> gpu{0}, peak{0};
};
inline State& state() {
    static State s;
    return s;
}

[[noreturn]] inline void stop(const char* why, uint64_t need, uint64_t limit) {
#ifdef MFSRV2_LIBRARY
    fatal(3, "memory guard: %s (%llu MiB, limit %llu MiB)", why, (unsigned long long)(need >> 20), (unsigned long long)(limit >> 20));
#endif
    std::fprintf(stderr, "memory guard: %s (%llu MiB, limit %llu MiB); stopped to keep the phone responsive\n", why,
                 (unsigned long long)(need >> 20), (unsigned long long)(limit >> 20));
    std::fflush(stderr), std::fflush(stdout);
    _exit(3);
}

// Call once at start; maxMb > 0 lowers the budget further.
inline void start(uint64_t maxMb = 0) {
    State& s = state();
    const uint64_t avail = procKb("/proc/meminfo", "MemAvailable") << 10, total = procKb("/proc/meminfo", "MemTotal") << 10;
    if (!avail || !total) return;
    s.reserve = std::max<uint64_t>(768ull << 20, total / 10);
    if (avail <= s.reserve + (128ull << 20)) stop("too little free memory to start", avail, s.reserve);
    s.budget = avail - s.reserve;
    if (maxMb) s.budget = std::min<uint64_t>(s.budget, maxMb << 20);
    s.on = true;
    say("memory guard: %llu MiB available, reserve %llu MiB, budget %llu MiB\n", (unsigned long long)(avail >> 20),
                (unsigned long long)(s.reserve >> 20), (unsigned long long)(s.budget >> 20));
    std::thread([] {
        State& g = state();
        for (;;) {
            const uint64_t a = procKb("/proc/meminfo", "MemAvailable") << 10;
            if (a && a < g.reserve) stop("free memory fell below the reserve", a, g.reserve);
            const uint64_t rss = procKb("/proc/self/status", "RssAnon") << 10;
            if (rss + g.gpu > g.budget) stop("memory use past the budget", rss + g.gpu, g.budget);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }).detach();
}

// Less than 256 MiB of the budget left after `bytes` more.
inline bool tight(uint64_t bytes) {
    const State& s = state();
    return s.on && (procKb("/proc/self/status", "RssAnon") << 10) + s.gpu + bytes + (256ull << 20) > s.budget;
}

// Before allocating `bytes` of GPU memory (counted on top of resident memory: on unified-memory phones they are the same RAM).
inline void allocate(uint64_t bytes, const char* name) {
    State& s = state();
    if (!s.on) { s.peak = std::max<uint64_t>(s.peak, s.gpu += bytes); return; }
    const uint64_t need = (procKb("/proc/self/status", "RssAnon") << 10) + s.gpu + bytes;
    if (need > s.budget) {
        std::fprintf(stderr, "memory guard: buffer '%s' of %llu MiB refused\n", name, (unsigned long long)(bytes >> 20));
        stop("this run needs more memory than the budget", need, s.budget);
    }
    s.peak = std::max<uint64_t>(s.peak, s.gpu += bytes);
}
inline void release(uint64_t bytes) {
    state().gpu -= bytes;
}

}  // namespace mfsrv2::memguard
