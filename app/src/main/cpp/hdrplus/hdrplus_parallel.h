// SPDX-FileCopyrightText: 2026 RawLens contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Work of the hdrplus host split over a few threads.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

template <class F>
void hdrplus_parallel(int rows, F&& body) {  // body(first, last, worker), at most four workers
    const int workers = std::clamp(int(std::thread::hardware_concurrency()), 1, 4);
    std::vector<std::thread> threads;
    for (int k = 1; k < workers; ++k)
        threads.emplace_back([&, k] { body(int(rows * std::ptrdiff_t(k) / workers), int(rows * std::ptrdiff_t(k + 1) / workers), k); });
    body(0, rows / workers, 0);
    for (auto& t : threads) t.join();
}

inline void hdrplus_copy(void* to, const void* from, std::size_t bytes) {
    constexpr std::size_t block = 1u << 16;
    hdrplus_parallel(int((bytes + block - 1) / block), [&](int a, int b, int) {
        const std::size_t first = std::size_t(a) * block, last = std::min(std::size_t(b) * block, bytes);
        if (last > first) std::memcpy(static_cast<char*>(to) + first, static_cast<const char*>(from) + first, last - first);
    });
}
